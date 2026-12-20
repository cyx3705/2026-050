"""DATA-077. Offline, lossless split of a legacy water catalog. Never writes to the input."""
import argparse
from contextlib import closing, ExitStack
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from storage.field_store import (DATA, CHUNK, GRID, catalog, reader, intern, chunks,
                                 pack_path, hash_bytes, water_path)

LAYERS = ('海岸场', '内水场')


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()


def original_tiles(db, root, obj, start, end):
    """Old snapshots retain their object ids. Reconstruct only requested blocks."""
    import cupy as cp
    import numpy as np
    pair = db.execute('SELECT coast,river FROM water_pairs WHERE object=?', (obj,)).fetchone()
    if not pair:
        raise ValueError('Missing legacy water pair')
    unit = CHUNK*2
    for pos in range(start//unit*unit, end, unit*32):
        stop = min(pos+unit*32, (end+unit-1)//unit*unit)
        planes = [b''.join(chunks(db,root,key,pos//2,stop//2,layer=layer))
                  for layer,key in zip(LAYERS,pair)]
        joined = cp.stack([cp.asarray(np.frombuffer(b,'<u4')) for b in planes], axis=1)
        raw = joined.get().tobytes()
        yield raw[max(0,start-pos):end-pos]


def split_grid(db, root, packs, files, folder):
    import cupy as cp
    import numpy as np
    meta = json.loads(b''.join(chunks(db,root,files['水系场/field.json'],layer='水系场')))
    if (meta['channels'] != ['coast-sdf','river-coverage'] or meta['units'] != ['km','1']
            or meta['encoding'] != 'f32-le' or len(meta['sha256']) != 8192):
        raise ValueError('Unexpected combined grid')
    original = files['水系场/tiles.bin']
    stream = iter(chunks(db,root,original,layer='水系场'))
    hashes = [{},{}]
    with ExitStack() as stack:
        outputs = [stack.enter_context((folder/layer).open('xb')) for layer in LAYERS]
        for row in range(64):
            raw = b''.join(next(stream) for _ in range(256))
            # Treat floats as opaque 32-bit words, including all NaN payloads.
            pairs = cp.asarray(np.frombuffer(raw,'<u4')).reshape(-1,2)
            for i,out in enumerate(outputs):
                plane = cp.ascontiguousarray(pairs[:,i]).get().tobytes()
                out.write(plane)
                for x in range(128):
                    hashes[i][f'{row}-{x}.bin'] = hash_bytes(plane[x*CHUNK:(x+1)*CHUNK])
            for x in range(128):
                if hash_bytes(raw[x*2*CHUNK:(x+1)*2*CHUNK]) != meta['sha256'][f'{row}-{x}.bin']:
                    raise ValueError('Damaged input tile')
        if next(stream,None) is not None:
            raise ValueError('Extra tiles')
    result = {}
    for i,layer in enumerate(LAYERS):
        desc = dict(meta,id=('coast','river')[i],sha256=hashes[i],
                    generation=meta['generation'].split('; ')[i])
        for name in ('channels','units','sources'):
            desc[name] = [meta[name][i]]
        result[layer+'/field.json'] = intern(db,packs[layer],BytesIO(encode(desc)+b'\n'))
        with (folder/layer).open('rb') as f:
            result[layer+'/tiles.bin'] = intern(db,packs[layer],f,desc)
    db.execute('CREATE TABLE water_pairs(object TEXT PRIMARY KEY, coast TEXT, river TEXT)')
    db.execute('INSERT INTO water_pairs VALUES(?,?,?)',(original,*(result[k+'/tiles.bin'] for k in LAYERS)))
    return result


def split_water(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.is_relative_to(root):
        raise ValueError('Stage outside live data')
    output.mkdir(parents=True, exist_ok=False)
    with closing(reader(root)) as src, closing(sqlite3.connect(catalog(output))) as db:
        src.backup(db)
        db.execute('PRAGMA journal_mode=DELETE')
        db.execute('BEGIN IMMEDIATE')
        parent, = db.execute('SELECT rev FROM active').fetchone()
        files = dict(db.execute('SELECT path,object FROM files WHERE rev=?',(parent,)))
        if '水系场/tiles.bin' not in files or db.execute(
                "SELECT 1 FROM blocks WHERE layer IN ('内水场','海岸场') LIMIT 1").fetchone():
            raise ValueError('Expected unsplit catalog')
        old = db.execute("SELECT DISTINCT path,object FROM files WHERE path LIKE '水系场/%'").fetchall()
        # A given legacy raster id must always map to the same pair.
        for path,key in old:
            if path in ('水系场/tiles.bin','水系场/field.json') and files[path]!=key:
                raise ValueError('Multiple legacy grid generations require separate mappings')
        with ExitStack() as stack:
            packs = {k:stack.enter_context(pack_path(output,k).open('xb')) for k in LAYERS}
            with TemporaryDirectory(dir=output) as scratch:
                new = split_grid(db,root,packs,files,Path(scratch))
            print('Separated 8192 tiles per layer',flush=True)
            # Copy whole vector/index blocks once per owning layer, including old revisions.
            for layer,pack in packs.items():
                objects = {key for path,key in old if path!='水系场/tiles.bin'
                           and (layer=='海岸场')==(path=='水系场/water-coast.bin')}
                keys = {b for obj in objects for b, in db.execute('SELECT block FROM pieces WHERE object=?',(obj,))}
                with pack_path(root,'水系场').open('rb') as source:
                    for key,pos,size in db.execute("SELECT hash,pos,size FROM blocks WHERE layer='水系场' ORDER BY pos"):
                        if key not in keys:
                            continue
                        source.seek(pos)
                        raw = source.read(size)
                        if len(raw)!=size or hash_bytes(raw)!=key:
                            raise ValueError('Damaged block '+key)
                        if db.execute('INSERT OR IGNORE INTO blocks VALUES(?,?,?,?)',(layer,key,size,pack.tell())).rowcount:
                            pack.write(raw)
                        keys.remove(key)
                if keys:
                    raise ValueError('Missing water blocks')
            meta = json.loads(b''.join(chunks(src,root,files['水系场/water-lines.json'],layer='水系场')))
            desc = meta['waterField']
            # Keep the hashed OSM source catalog (including its deduplication provenance)
            # identical to the one used to construct the river-name SQLite index.
            coast = desc['assets'].pop('water-coast.bin')
            if coast['sha256'] != files['水系场/water-coast.bin']:
                raise ValueError('Wrong coast source')
            desc.pop('coast')
            desc['raster']['channels'] = ['river-coverage']
            desc['sources']['raster'] = desc['sources']['raster'][1:]
            key = new['内水场/field.json']
            size, = db.execute('SELECT size FROM objects WHERE hash=?',(key,)).fetchone()
            desc['assets']['field.json'] = dict(bytes=size,sha256=key)
            desc.pop('revision')
            desc['revision'] = hash_bytes(encode(desc))
            new['内水场/water-lines.json'] = intern(db,packs['内水场'],BytesIO(encode(meta)))
            for pack in packs.values():
                pack.flush()
                os.fsync(pack.fileno())
        for layer in LAYERS:
            count = db.execute("""INSERT INTO spatial SELECT ?,kind,slot,?,pos/2,size/2,west,south,east,north
                FROM spatial WHERE source=? AND kind='grid'""",
                (new[layer+'/field.json'],layer+'/tiles.bin',files['水系场/field.json'])).rowcount
            if count!=8192:
                raise ValueError('Incomplete grid index')
        db.execute("""INSERT INTO spatial SELECT ?,kind,slot,replace(path,'水系场/','内水场/'),pos,size,west,south,east,north
                      FROM spatial WHERE source=?""",(new['内水场/water-lines.json'],files['水系场/water-lines.json']))
        db.execute("UPDATE river_source SET path=replace(path,'水系场/','内水场/')")
        db.execute("DELETE FROM blocks WHERE layer='水系场'")
        active = {water_path(p):k for p,k in files.items() if p not in ('水系场/field.json','水系场/tiles.bin')}
        active.update(new)
        rev = hash_bytes(json.dumps([GRID,sorted(active.items())],separators=(',',':')).encode())
        db.execute('INSERT INTO revisions VALUES(?,?,1,?)',(rev,parent,json.dumps(GRID)))
        db.executemany('INSERT INTO files VALUES(?,?,?)',((rev,p,k) for p,k in active.items()))
        db.execute('UPDATE active SET rev=?',(rev,))
        for path,obj in [*old,*new.items()]:
            layer = path.split('/')[0] if path in new else None
            h = sha256()
            for raw in chunks(db,output,obj,layer=layer):
                h.update(raw)
            if h.hexdigest()!=obj:
                raise ValueError('Round trip mismatch '+path)
        if db.execute('PRAGMA quick_check').fetchone()!=('ok',):
            raise ValueError('Invalid catalog')
        if src.execute('SELECT rev FROM active').fetchone()!=(parent,):
            raise ValueError('Active revision changed')
        db.commit()
        print('Verified old and new hashes',parent,'->',rev,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    split_water(DATA,parser.parse_args().output)
