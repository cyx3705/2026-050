"""DATA-094. Build an isolated catalog and replacement packs against the live parent.

Unchanged packs are inherited from the pinned parent. No live files are written.
"""
from contextlib import closing
from hashlib import sha256
from pathlib import Path, PurePosixPath
import json
import math
import sqlite3

from storage.field_sources import logical_files, DATA, cache
from storage import field_store as fs, pack_gc
from storage.point_cache import store_cache
from storage.point_units import MEMBERS, validate_mapping
from storage.point_names import COMPOSITION, check_names


def build(work):
    work = cache.require_staging(Path(work))
    root = Path(DATA).resolve()
    release = work / 'release'
    stage = cache.require_staging(work.with_name(work.name+'-candidate'))
    parent = (work / 'parent').read_text(encoding='utf-8').strip()
    before = pack_gc.state(root)
    if not release.is_dir() or release.is_symlink():
        raise ValueError('Expected isolated release directory')
    paths = {}
    for p in release.rglob('*'):
        if p.is_symlink():
            raise ValueError('Release links are forbidden')
        if p.is_file():
            name = p.relative_to(release).as_posix()
            parts = PurePosixPath(name).parts
            if len(parts)<2 or not fs.valid_file(name) or name.startswith(fs.LEGACY_POINT_PREFIX) or '..' in parts or '\\' in name:
                raise ValueError('Invalid logical path '+name)
            paths[name] = p
    if not paths:
        raise ValueError('Empty release')
    stage.mkdir()
    with closing(fs.reader(root)) as live, closing(sqlite3.connect(stage/fs.DB)) as db:
        live.backup(db)
        db.execute('PRAGMA journal_mode=DELETE')
        db.execute('PRAGMA temp_store=MEMORY')
        rev, = db.execute('SELECT rev FROM active').fetchone()
        if rev != parent:
            raise ValueError('Parent revision changed')
        original = logical_files(db)
        files = original.copy()
        copied = set()
        db.executescript('CREATE TEMP TABLE prior(layer,hash,pos,PRIMARY KEY(layer,hash)) WITHOUT ROWID;'
                         'INSERT INTO prior SELECT layer,hash,pos FROM blocks;')

        def read(name):
            obj = files[name]
            layer = fs.physical_layer(db,name)
            folder = stage if layer in copied else root
            raw = b''.join(fs.chunks(db,folder,obj,layer=layer))
            if fs.hash_bytes(raw)!=obj:
                raise ValueError('Invalid object '+name)
            return json.loads(raw)

        def put(name, source):
            layer = fs.physical_layer(db,name)
            if layer == cache.POINT_LAYER:
                return store_cache(db, source)
            if layer not in ('省份归属场','政权归属场','边界场'):
                raise ValueError('Unexpected replacement pack '+layer)
            copied.add(layer)
            with fs.pack_path(stage,layer).open('ab') as dst, source.open('rb') as src:
                return fs.intern(db,dst,src)

        if COMPOSITION in paths and paths.keys() <= MEMBERS | {COMPOSITION} and paths.keys() & MEMBERS:
            from storage.point_units import rebind_imprints
            raw = paths[COMPOSITION].read_bytes()
            for key, body in rebind_imprints(read(COMPOSITION), json.loads(raw), read,
                                             original, fs.hash_bytes(raw)):
                target = cache.require_staging(release/key)
                target.parent.mkdir(exist_ok=True)
                with cache.write_space(len(body)):
                    with target.open('xb') as handle:
                        handle.write(body)
                paths[key] = target

        for name, path in sorted(paths.items()):
            if name not in original and name not in MEMBERS:
                raise ValueError('New logical paths require explicit indexing: '+name)
            obj = put(name,path)
            if obj != fs.filehash(path):
                raise ValueError('Release changed during ingestion: '+name)
            files[name] = obj

        # Validate both calendars against their own snapshots. The projection
        # supplies the new periods and input hashes; preserve them verbatim.
        old_raw = b''.join(fs.chunks(live,root,original[COMPOSITION],layer=cache.POINT_LAYER))
        if fs.hash_bytes(old_raw)!=original[COMPOSITION]:
            raise ValueError('Invalid parent composition')
        old_plan = json.loads(old_raw)
        old_plan['inputs'] = fs.logical_keys(old_plan['inputs'])
        if any(original.get(k)!=v for k,v in old_plan['inputs'].items()):
            raise ValueError('Stale parent composition')
        if COMPOSITION not in paths:
            raise ValueError('Missing projected composition')
        plan = read(COMPOSITION)
        validate_mapping(plan,files)
        if set(plan['inputs'])!=(set(old_plan['inputs']) | MEMBERS) or any(files.get(k)!=v for k,v in plan['inputs'].items()):
            raise ValueError('Stale projected composition')
        periods = plan['periods']
        if not periods or any(p['start']>=p['end'] or (i and periods[i-1]['end']!=p['start'])
                              for i,p in enumerate(periods)):
            raise ValueError('Invalid projected calendar')

        def geographic(x,y):
            return math.degrees(x/6378137),math.degrees(math.atan(math.sinh(y/6378137)))

        for name,obj in files.items():
            if obj == original.get(name):
                continue
            old = original.get(name)
            indexed = db.execute('SELECT 1 FROM spatial WHERE source=? LIMIT 1',(old,)).fetchone()
            if not indexed:
                continue
            db.execute('DELETE FROM spatial WHERE source=?',(old,))
            if name=='边界场/field.json':
                meta = read(name)
                edges,outer = '边界场/edges.bin','边界场/exterior.bin'
                face = meta['exterior']
                if meta['sha256']!=files[edges] or face['sha256']!=files[outer]:
                    raise ValueError('Stale boundary input')
                for i,page in enumerate(meta['pages']):
                    x0,y0,x1,y1 = page['bounds']
                    db.execute('INSERT INTO spatial VALUES(?,?,?,?,?,?,?,?,?,?)',
                               (obj,'boundary',str(i),edges,page['offset'],page['size'],
                                *geographic(x0,y0),*geographic(x1,y1)))
                db.execute('INSERT INTO spatial VALUES(?,?,?,?,?,?,?,?,?,?)',
                           (obj,'exterior','0',outer,0,face['size'],-180,-90,180,90))
                continue
            if name == COMPOSITION:
                meta = plan['history']
                binary = '内点政权场/'+meta['binFile']
                if files[binary]!=meta['binSha256']:
                    raise ValueError('Stale history segments')
                size, = db.execute('SELECT size FROM objects WHERE hash=?',(files[binary],)).fetchone()
                for i,t in enumerate(meta['records']):
                    pos,n = t['byteOffset'],t['byteLength']
                    if pos<0 or n<0 or pos+n>size:
                        raise ValueError('Invalid history span')
                    x0,y0,x1,y1 = t['bounds']
                    db.execute('INSERT OR REPLACE INTO spatial VALUES(?,?,?,?,?,?,?,?,?,?)',
                        (obj,'history',str(i),binary,pos,n,*geographic(x0,y0),*geographic(x1,y1)))
                continue
            if name not in ('内点政权场/region-field.json','内点政权场/region-perimeters.json'):
                raise ValueError('Changed indexed source requires explicit reindex: '+name)
            meta = read(name)
            if meta['crs']!='EPSG:3857' or '/' in meta['segments'] or '\\' in meta['segments']:
                raise ValueError('Invalid region index')
            binary = name.rsplit('/',1)[0]+'/'+meta['segments']
            if files[binary]!=meta['segmentSha256']:
                raise ValueError('Stale region segments')
            size, = db.execute('SELECT size FROM objects WHERE hash=?',(files[binary],)).fetchone()
            for i,t in enumerate(meta['chunks']):
                pos,n = t['offset'],t['count']*32
                if pos<0 or n<0 or pos+n>size:
                    raise ValueError('Invalid region span')
                db.execute('INSERT OR REPLACE INTO spatial VALUES(?,?,?,?,?,?,?,?,?,?)',
                    (obj,'chunks',str(i),binary,pos,n,*t['bounds']))

        from storage.point_names import encode
        revision = fs.hash_bytes(encode([fs.GRID,sorted(files.items())]))
        db.execute('DELETE FROM files')
        db.execute('DELETE FROM revisions')
        db.execute('INSERT INTO revisions VALUES(?,NULL,1,?)',(revision,json.dumps(fs.GRID)))
        db.executemany('INSERT INTO files VALUES(?,?,?)',((revision,k,v) for k,v in files.items()))
        db.execute('UPDATE active SET rev=?',(revision,))
        fs.migrate_spatial(db)
        pack_gc.mark(db)
        db.execute('DELETE FROM blocks WHERE NOT EXISTS (SELECT 1 FROM used u WHERE u.layer=blocks.layer AND u.hash=blocks.hash)')
        db.execute('DELETE FROM objects WHERE hash NOT IN (SELECT object FROM files)')
        db.execute('DELETE FROM pieces WHERE object NOT IN (SELECT hash FROM objects)')
        for layer in copied:
            pack_gc.collect_layer(db,root,stage,layer)
            size, = db.execute('SELECT sum(size) FROM blocks WHERE layer=?',(layer,)).fetchone()
            if fs.pack_path(stage,layer).stat().st_size!=size:
                raise ValueError('Unexpected pack size '+layer)
        check_names(read)
        for name,obj in files.items():
            if obj==original.get(name) and fs.physical_layer(db,name) not in copied:
                continue
            layer = fs.physical_layer(db,name)
            digest = sha256()
            for block in fs.chunks(db,stage if layer in copied else root,obj,layer=layer):
                digest.update(block)
            if digest.hexdigest()!=obj:
                raise ValueError('Candidate checksum: '+name)
        db.commit()
        if db.execute('PRAGMA integrity_check').fetchone()!=('ok',):
            raise ValueError('Candidate catalog integrity')
    if pack_gc.state(root)!=before:
        raise ValueError('Live Data changed during build')
    cache.finish_job(root,stage,parent=parent,rev=revision,source=before,candidate=pack_gc.state(stage))
    return dict(parent=parent,rev=revision,source=before,candidate=pack_gc.state(stage),
                inheritedPacks=sorted(k for k in before if k.endswith('.pack') and not (stage/k).exists()))
