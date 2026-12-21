"""One-time conversion of the active GHSL count pack into an isolated density candidate."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from io import BytesIO
from pathlib import Path
import argparse
import os
import shutil
import gzip
import json
import sqlite3

import numpy as np
from storage import field_store as fs
from storage.field_sources import BUILD, DATA, cache
from storage.operator_library import operators
from storage.pack_gc import state, offline

OLD, NEW = '人口场', '人口密度场'
UNIT = 'people/km^2'


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode()


def prepare():
    root = Path(DATA).resolve()
    stage = Path(BUILD)/'density-migration'
    cache.require_staging(stage)
    fs.check_pack_only(root)
    source = state(root)
    if NEW+'.pack' in source:
        raise ValueError('Density pack already present')
    stage.mkdir(parents=True)
    with closing(fs.reader(root)) as live, closing(sqlite3.connect(stage/fs.DB)) as db:
        live.backup(db)
        db.execute('PRAGMA temp_store=MEMORY')
        parent, = db.execute('SELECT rev FROM active').fetchone()
        files = dict(db.execute('SELECT path,object FROM files JOIN active USING(rev)'))
        old = {k[len(OLD)+1:]:files.pop(k) for k in list(files) if k.startswith(OLD+'/')}
        # The legacy layer is accepted only by this importer.
        def load(path):
            return b''.join(fs.chunks(db,root,old[path],layer=OLD))
        meta, detail = (json.loads(load(k)) for k in ('field.json','detail/index.json'))
        if meta['channels']!=['population','admin1'] or meta['units']!=['people','index'] or detail['grid']['units']!='people':
            raise ValueError('Expected resident counts')
        with (stage/(NEW+'.pack')).open('xb') as pack:
            def save(name, blob):
                key = fs.intern(db,pack,BytesIO(blob))
                files[NEW+'/'+name] = key
                return key

            total = 0.
            step = meta['sampleSpacing']
            raw_path = stage/'base.bin'
            blocks = iter(fs.chunks(db,root,old['tiles.bin'],layer=OLD))
            with raw_path.open('xb') as out:
                for row in range(64):
                    band = np.frombuffer(b''.join(next(blocks) for _ in range(256)),'<f4').reshape(128,256,256,2)
                    north = 90-row*256*step
                    grid = operators().import_population(band,[north]*128,step)
                    np.testing.assert_array_equal(grid[:,:,:,1],band[:,:,:,1])
                    total += verify(grid[:,:,:,0],band[:,:,:,0],np.full(128,north),step)
                    for x, tile in enumerate(grid):
                        key = f'{row}-{x}.bin'
                        if fs.hash_bytes(band[x]) != meta['sha256'][key]:
                            raise ValueError(key)
                        meta['sha256'][key] = fs.hash_bytes(tile)
                    out.write(grid)
            with raw_path.open('rb') as stream:
                files[NEW+'/tiles.bin'] = fs.intern(db,pack,stream,meta)
            raw_path.unlink()
            print('Base integral',total,'reference',meta['total'],flush=True)
            np.testing.assert_allclose(total,meta['total'],rtol=1e-7)
            meta.update(id='populationDensity',channels=['populationDensity','admin1'],units=[UNIT,'index'],
                        generation='GHSL 2025 per spherical km², co-registered ADM1 by cell centre')
            base = save('field.json',encode(meta))
            tiles = detail['tiles']
            fine = [(k,v) for k,v in tiles.items() if k.startswith('3-') and v!='empty']
            def compress(arr):
                return gzip.compress(arr,compresslevel=1,mtime=0)
            total = 0.
            with ThreadPoolExecutor(10) as pool:
                for i in range(0,len(fine),16):
                    batch = fine[i:i+16]
                    pending = [pool.submit(gzip.decompress,load('detail/'+v+'.f32.gz')) for _,v in batch]
                    counts = np.stack([np.frombuffer(f.result(),'<f4').reshape(1200,1200) for f in pending])
                    north = np.array([detail['north']-int(k.split('-')[2]) for k,_ in batch])
                    grid = operators().import_population(counts,north,1/1200)
                    total += verify(grid,counts,north,1/1200)
                    for (k,_),blob in zip(batch,pool.map(compress,grid)):
                        token = fs.hash_bytes(blob)[:24]
                        save('detail/'+token+'.f32.gz',blob)
                        tiles[k] = token
                    if i%1024==0:
                        print('Fine',i,len(fine),flush=True)
            print('Fine integral',total,'reference',detail['nativeTotal'],flush=True)
            np.testing.assert_allclose(total,detail['nativeTotal'],rtol=1e-7)
            detail['grid']['units'] = UNIT
            index = save('detail/index.json',encode(detail))
            for name in old:
                if name.endswith('.r8.gz'):
                    save(name,load(name))
        db.execute("UPDATE spatial SET source=?,path=? WHERE source=?",(base,NEW+'/tiles.bin',old['field.json']))
        db.execute('DELETE FROM spatial WHERE source=?',(old['detail/index.json'],))
        db.executemany("INSERT INTO spatial VALUES(?,'detail',?,?,0,0,?,?,?,?)",
                       ((index,k,path,*bounds) for k,path,_,bounds in fs.detail_slots(detail,NEW+'/detail/')))
        rev = fs.hash_bytes(json.dumps([fs.GRID,sorted(files.items())],separators=(',',':')).encode())
        db.execute('DELETE FROM files')
        db.execute('DELETE FROM revisions')
        db.execute('INSERT INTO revisions VALUES(?,?,1,?)',(rev,None,json.dumps(fs.GRID)))
        db.executemany('INSERT INTO files VALUES(?,?,?)',((rev,n,v) for n,v in files.items()))
        db.execute('UPDATE active SET rev=?',(rev,))
        db.execute('DELETE FROM blocks WHERE layer=?',(OLD,))
        db.execute('DELETE FROM objects WHERE hash NOT IN (SELECT object FROM files)')
        db.execute('DELETE FROM pieces WHERE object NOT IN (SELECT hash FROM objects)')
        db.commit()
        if db.execute('PRAGMA quick_check').fetchone()[0]!='ok':
            raise ValueError('Catalog integrity')
        for path,obj in files.items():
            if path.startswith(NEW+'/'):
                h = fs.sha256()
                for part in fs.chunks(db,stage,obj,layer=NEW):
                    h.update(part)
                if h.hexdigest()!=obj:
                    raise ValueError(path)
    if state(root)!=source:
        raise ValueError('Source changed')
    (stage/'verified.json').write_bytes(encode(dict(source=source,candidate=state(stage),parent=parent,rev=rev)))
    print('Verified',rev,stage,flush=True)
    compile_tiles()


def compile_tiles():
    from storage.compile_display import build
    stage=Path(BUILD)/'density-migration'
    cache.require_staging(stage)
    with closing(fs.reader(stage)) as db:
        for product in ('population','population-fine'):
            build(db,product,False,root=stage)


def verify(grid, counts, north, step):
    # Independent validation only. Integrate over exact row edge spans.
    edge = np.deg2rad(north[:,None]-np.arange(grid.shape[1]+1)*step)
    areas = -np.diff(np.sin(edge),axis=1)*6371.0088**2*np.deg2rad(step)
    if not np.array_equal(np.isnan(grid),np.isnan(counts)):
        raise ValueError('Missing mask changed')
    rows = np.nansum(grid,axis=2,dtype='f8')*areas
    np.testing.assert_allclose(rows,np.nansum(counts,axis=2,dtype='f8'),rtol=1e-6,atol=1e-6)
    return rows.sum()


def activate():
    root = Path(DATA).resolve()
    stage = Path(BUILD)/'density-migration'
    cache.require_staging(stage)
    report = json.loads((stage/'verified.json').read_bytes())
    fs.check_pack_only(root)
    if state(root)!=report['source'] or state(stage)!=report['candidate']:
        raise ValueError('Input changed since verification')
    if offline(root)!=report['parent'] or offline(stage)!=report['rev']:
        raise ValueError('Unexpected active revision')
    from storage.compile_display import build
    with closing(fs.reader(stage)) as db:
        for product in ('population','population-fine'):
            build(db,product,True)
    for base in (root,stage):
        if any((base/(fs.DB+s)).exists() for s in ('-wal','-shm','-journal')):
            raise ValueError('Stop readers before publication')
    old, new = OLD+'.pack', NEW+'.pack'
    backup = root.parent/'b-Backup'/('population-'+report['parent'][:16])
    if backup.resolve().parent.parent!=root.parent or backup.resolve().is_relative_to(root):
        raise ValueError('Invalid backup location')
    backup.mkdir(parents=True)
    moved, written = [], []
    try:
        for name in (fs.DB,old):
            (root/name).rename(backup/name)
            moved.append(name)
        for name in (new,fs.DB):
            with (stage/name).open('rb') as src, (root/name).open('xb') as dest:
                written.append(name)
                shutil.copyfileobj(src,dest,8*1024*1024)
                dest.flush()
                os.fsync(dest.fileno())
            if fs.filehash(root/name)!=fs.filehash(stage/name):
                raise ValueError('Failed publication checksum '+name)
        fs.check_pack_only(root)
    except BaseException:
        for name in reversed(written):
            (root/name).rename(backup/('failed-'+name))
        for name in reversed(moved):
            (backup/name).rename(root/name)
        raise
    print('Activated', report['rev'], 'previous', backup)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--activate',action='store_true')
    args=parser.parse_args()
    activate() if args.activate else prepare()
