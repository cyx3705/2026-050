"""DATA-091. Offline, byte-preserving collection for immutable field snapshots."""
from contextlib import closing
import argparse
import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile

from storage.field_sources import logical_files, stage_root, cache
from storage import field_store as fs


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


def select_pages(historical, modern):
    """Match the previous viewer's half-open date dispatch. Never split a compressed page."""
    from storage.boundary_field import HISTORICAL_END, day
    end = day('2001-01-01')
    selected = []
    for source, meta in enumerate((historical, modern)):
        pos = 0
        for page in meta['pages']:
            lo, hi = page['start'], page['end']
            if page['offset'] != pos or page['size'] <= 0 or lo >= hi:
                raise ValueError('Bad boundary range')
            pos += page['size']
            inside = HISTORICAL_END <= lo and hi <= end
            if not inside and (source or (hi > HISTORICAL_END and lo < end)):
                raise ValueError('Mixed boundary epochs require explicit splitting')
            if inside == bool(source):
                selected.append((source, page))
    if not all(any(s == i for s, _ in selected) for i in (0, 1)):
        raise ValueError('Incomplete boundary timeline')
    return selected


def timeline(root, files, stream):
    """Keep the exact ordered compressed payload for every date, including split lines."""
    from storage.boundary_field import verify_page
    base = fs.FieldPath(root) / '边界场'
    old, modern = [json.loads((base / (p + 'field.json')).read_bytes()) for p in ('', 'modern-')]
    for key in ('version','crs','encoding','epoch','interval','unit','exterior','inputs'):
        if old[key] != modern[key]:
            raise ValueError('Boundary source mismatch: ' + key)
    if old['exterior']['sha256'] != files['边界场/exterior.bin']:
        raise ValueError('Exterior changed')
    pages = []
    digest = fs.sha256()
    with (base/'edges.bin').open('rb') as first, (base/'modern-edges.bin').open('rb') as second:
        for index, src in enumerate((first, second)):
            meta = (old, modern)[index]
            if (meta['sha256'] != files['边界场/'+('modern-' if index else '')+'edges.bin']
                    or src.seek(0, 2) != sum(p['size'] for p in meta['pages'])):
                raise ValueError('Invalid source edges')
        for index, page in select_pages(old, modern):
            src = (first, second)[index]
            src.seek(page['offset'])
            data = src.read(page['size'])
            verify_page(data, page)
            pages.append(dict(page, offset=stream.tell()))
            stream.write(data)
            digest.update(data)
    count = sum(p['count'] for p in pages)
    if count != old['historicalCount'] + old['historicalSplits'] + modern['count']:
        raise ValueError('Unexpected number of dated boundaries')
    return dict(old, pages=pages, count=count, periods=sum(p['periods'] for p in pages),
                sha256=digest.hexdigest(), pointSplits=modern['pointSplits'],
                counts=dict(historical=count-modern['count'], modern=modern['count']))


def unify(db, root, stage, files):
    if '边界场/modern-field.json' not in files:
        if '边界场/modern-edges.bin' in files:
            raise ValueError('Missing modern field index')
        return
    original = files.copy()
    def get(name):
        raw = (fs.FieldPath(root)/name).read_bytes()
        if fs.hash_bytes(raw) != original[name]:
            raise ValueError(name)
        return json.loads(raw)

    scratch = stage_root(root)/'scratch'
    scratch.mkdir(parents=True,exist_ok=True)

    def put(name, obj):
        layer = fs.physical_layer(db, name)
        if layer not in fs.FIELDS:
            with tempfile.TemporaryDirectory(dir=scratch) as tmp:
                source = Path(tmp)/'composition.json'
                source.write_bytes(encode(obj))
                files[name] = fs.ingest(db, stage, source, name)
            return
        with fs.pack_path(stage, layer).open('ab') as pack:
            files[name] = fs.intern(db, pack, io.BytesIO(encode(obj)))

    with tempfile.TemporaryFile(dir=scratch) as raw:
        meta = timeline(root, files, raw)
        raw.seek(0)
        with fs.pack_path(stage, '边界场').open('ab') as pack:
            files['边界场/edges.bin'] = fs.intern(db, pack, raw)
    if files['边界场/edges.bin'] != meta['sha256']:
        raise ValueError('Timeline checksum')
    put('边界场/field.json', meta)
    del files['边界场/modern-field.json'], files['边界场/modern-edges.bin']
    for layer in ('省份归属场','政权归属场'):
        path = layer+'/points.json'
        points = get(path)
        for key, prefix in [('boundary','modern-'), ('historicalBoundary','')]:
            if points[key] != dict(edges=original['边界场/'+prefix+'edges.bin'], exterior=files['边界场/exterior.bin']):
                raise ValueError('Point source mismatch: '+path)
        del points['historicalBoundary']
        points['boundary']['edges'] = meta['sha256']
        put(path, points)
    path = '内点政权场/composition.json'
    plan = get(path)
    plan['inputs'] = fs.logical_keys(plan['inputs'])
    if any(original.get(k) != v for k,v in plan['inputs'].items()):
        raise ValueError('Composition had stale inputs')
    plan['inputs'] = {k:files[k] for k in plan['inputs'] if k in files}
    put(path, plan)


def state(root):
    wal = root/(fs.DB+'-wal')
    if wal.exists() and wal.stat().st_size:
        raise ValueError('Checkpoint the source catalog before publishing')
    result = {}
    for p in [fs.catalog(root), *sorted(root.glob('*.pack'))]:
        if p.is_symlink() or p.resolve().parent != root:
            raise ValueError('Unexpected field link: '+str(p))
        st = p.stat()
        result[p.name] = [st.st_ino, st.st_size, st.st_mtime_ns]
    return result


def mark(db):
    db.execute('DROP TABLE IF EXISTS temp.used')
    db.execute('CREATE TEMP TABLE used(layer,hash,PRIMARY KEY(layer,hash)) WITHOUT ROWID')
    # Only the storage binding knows which logical files reside in a pack.
    objects = {(fs.physical_layer(db, path), obj) for path,obj in
               db.execute('SELECT path,object FROM files JOIN active USING(rev)')}
    db.executemany('INSERT OR IGNORE INTO used SELECT ?,block FROM pieces WHERE object=?',
                   ((layer,obj) for layer,obj in objects if layer in fs.FIELDS))
    if db.execute('SELECT 1 FROM used LEFT JOIN blocks USING(layer,hash) WHERE pos IS NULL LIMIT 1').fetchone():
        raise ValueError('Missing active block')


def collect_layer(db, root, stage, layer, *, recode=False):
    source = fs.pack_path(root, layer)
    output = fs.pack_path(stage, layer)
    rows = db.execute("""SELECT hash,size,prior.pos FROM blocks JOIN used USING(layer,hash) LEFT JOIN prior USING(layer,hash)
                         WHERE layer=? ORDER BY prior.pos""", (layer,)).fetchall()
    original = source.stat().st_size
    if not recode and not output.exists() and original == sum(size for _,size,_ in rows):
        os.link(source, output)
        return
    if output.exists() and output.samefile(source):
        raise ValueError('Staging link is not writable')
    lengths = dict(db.execute("""SELECT p.block,min(?,o.size-p.pos) FROM files f
        JOIN active USING(rev) JOIN objects o ON f.object=o.hash JOIN pieces p ON p.object=f.object
        WHERE f.path GLOB ?""",(fs.CHUNK,layer+'/*')))
    def read():
        for key,size,offset in rows:
            if offset is None:  # already written by timeline migration
                continue
            src.seek(offset)
            data=src.read(size)
            if len(data)!=size:
                raise ValueError('Truncated source block '+key)
            yield key,data
    def transform(pair):
        key,data=pair
        raw=fs.decode_block(data,lengths[key],key)
        return key,fs.encode_block(raw) if recode else data
    from concurrent.futures import ThreadPoolExecutor
    with source.open('rb') as src, output.open('ab') as dest, ThreadPoolExecutor(max_workers=6) as pool:
        updates = []
        batches=pool.map(transform,read(),buffersize=24) if recode else map(transform,read())
        for key,packed in batches:
            updates.append((dest.tell(),len(packed),layer,key))
            dest.write(packed)
        dest.flush()
        os.fsync(dest.fileno())
    db.executemany('UPDATE blocks SET pos=?,size=? WHERE layer=? AND hash=?',updates)


def retire_river_copy(db, root, files):
    """Remove only verified copies of the five tables in the authoritative SQLite object."""
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='river_source'").fetchone():
        return
    path,key = db.execute('SELECT path,object FROM river_source').fetchone()
    if files.get(path)!=key:
        raise ValueError('Stale river source')
    raw=(fs.FieldPath(root)/path).read_bytes()
    if fs.hash_bytes(raw)!=key:
        raise ValueError('River image checksum mismatch')
    with closing(sqlite3.connect(':memory:')) as river:
        river.deserialize(raw)
        tables=('relations','members','ways','runs','metadata')
        for table in tables:
            order='1,2' if table=='members' else '1'
            sql=f'SELECT * FROM {table} ORDER BY {order}'
            a,b=db.execute(sql),river.execute(sql)
            while True:
                batch=a.fetchmany(8192)
                if batch!=b.fetchmany(8192):
                    raise ValueError('Diverging river table: '+table)
                if not batch:
                    break
        for table in (*tables,'river_source'):
            db.execute('DROP TABLE '+table)


def prepare(root, stage, *, recode=False):
    root, stage = Path(root).resolve(), Path(stage).resolve()
    if stage.is_relative_to(root):
        raise ValueError('Use a separate staging directory')
    stage.mkdir()
    before = state(root)
    with closing(fs.reader(root)) as src, closing(sqlite3.connect(fs.catalog(stage))) as db:
        src.backup(db)
        db.execute('PRAGMA journal_mode=DELETE')
        db.execute('PRAGMA temp_store=MEMORY')
        db.execute('PRAGMA cache_size=-384000')
        legacy = fs.legacy_snapshot(db)
        files = logical_files(db)
        parent, = db.execute('SELECT rev FROM active').fetchone()
        layers = sorted({fs.physical_layer(db,name) for name in files} - {fs.cache.POINT_LAYER})
        if set(layers) != set(fs.FIELDS) or {p.stem for p in root.glob('*.pack')} != set(layers):
            raise ValueError('Unexpected field inventory')
        # The published timeline is in the active objects, independent of deployment history.
        # Other catalog tables (including river topology and provenance) are left intact.
        db.executescript("""
            DROP TABLE files;
            DROP TABLE spatial;
            DELETE FROM revisions;
            CREATE TEMP TABLE prior(layer,hash,pos,PRIMARY KEY(layer,hash)) WITHOUT ROWID;
            INSERT INTO prior SELECT layer,hash,pos FROM blocks;
        """ + fs.SCHEMA)
        unify(db, root, stage, files)
        if recode:
            retire_river_copy(db,root,files)
        files = fs.snapshot_keys(files,legacy)
        rev = fs.hash_bytes(json.dumps([fs.GRID,sorted(files.items())],separators=(',',':')).encode())
        db.execute('INSERT INTO revisions VALUES(?,NULL,1,?)',(rev,json.dumps(fs.GRID)))
        db.executemany('INSERT INTO files VALUES(?,?,?)',((rev,k,v) for k,v in files.items()))
        db.execute('UPDATE active SET rev=?',(rev,))
        mark(db)
        db.execute('DELETE FROM blocks WHERE NOT EXISTS (SELECT 1 FROM used u WHERE u.layer=blocks.layer AND u.hash=blocks.hash)')
        db.execute('DELETE FROM objects WHERE hash NOT IN (SELECT object FROM files)')
        db.execute('DELETE FROM pieces WHERE object NOT IN (SELECT hash FROM objects)')
        print('Collecting',parent,'->',rev,flush=True)
        for layer in layers:
            collect_layer(db, root, stage, layer, recode=recode)
            n, = db.execute('SELECT sum(size) FROM blocks WHERE layer=?',(layer,)).fetchone()
            if fs.pack_path(stage,layer).stat().st_size != n:
                raise ValueError('Non-compact output: '+layer)
            print(layer,fs.pack_path(root,layer).stat().st_size,'->',n,flush=True)
        db.commit()
        db.execute('VACUUM')
    fs.refresh_spatial(stage)
    fs.check(stage)
    with closing(fs.reader(stage)) as result:
        mark(result)
        if result.execute("SELECT count(*) FROM blocks").fetchone() != result.execute("SELECT count(*) FROM used").fetchone():
            raise ValueError('Garbage remains in output')
    if state(root) != before:
        raise ValueError('Original files changed during collection')
    report = dict(parent=parent,rev=rev,source=before,candidate=state(stage))
    (stage/'verified.json').write_bytes(encode(report))
    return report

def offline(root):
    # The service must be stopped: a reader could retain offsets after the switch.
    with closing(sqlite3.connect(fs.catalog(root).as_uri()+'?mode=rw', uri=True, timeout=0)) as db:
        if db.execute('PRAGMA journal_mode').fetchone()[0]=='wal':
            if db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()[0]:
                raise sqlite3.OperationalError('Uncheckpointed WAL')
            db.execute('PRAGMA locking_mode=EXCLUSIVE')
        db.execute('BEGIN EXCLUSIVE')
        return db.execute('SELECT rev FROM active').fetchone()[0]


def exchange(root, stage, previous, names):
    # Move the catalog out first and publish the verified catalog last. Never
    # expose a new catalog with old offsets, or truncate an existing inode.
    previous.mkdir()
    moved = []
    try:
        for name in [fs.DB, *names]:
            (root/name).rename(previous/name)
            moved.append((previous/name,root/name))
        for name in [*names, fs.DB]:
            (stage/name).rename(root/name)
            moved.append((root/name,stage/name))
    except BaseException:
        for src,dst in reversed(moved):
            src.rename(dst)
        previous.rmdir()
        raise


def install(root, stage, *, rollback=False):
    root, stage = Path(root).resolve(), Path(stage).resolve()
    if stage.is_relative_to(root) or stage.stat().st_dev!=root.stat().st_dev:
        raise ValueError('Expected separate local staging directory on same volume')
    report = json.loads((stage/'verified.json').read_bytes())
    source = stage/'previous' if rollback else stage
    current, target = ('candidate','source') if rollback else ('source','candidate')
    names = [layer+'.pack' for layer in fs.FIELDS
             if report[current][layer+'.pack'] != report[target][layer+'.pack']]
    if state(root) != report[current]:
        raise ValueError('Live files changed since verification')
    data = state(source)
    if any(data.get(k)!=report[target][k] for k in [fs.DB,*names]):
        raise ValueError('Staged files changed since verification')
    if offline(root) != report['rev' if rollback else 'parent']:
        raise ValueError('Unexpected current revision')
    if offline(source) != report['parent' if rollback else 'rev']:
        raise ValueError('Unexpected staged revision')
    if state(root) != report[current] or state(source) != data:
        raise ValueError('Snapshot changed while acquiring exclusive access')
    for folder in (root,source):
        if any((folder/(fs.DB+suffix)).exists() for suffix in ('-shm','-wal','-journal')):
            raise ValueError('Catalog sidecar remains, stop all readers before switching')
    exchange(root,source,stage/('withdrawn' if rollback else 'previous'),names)
    print('Activated',report['parent' if rollback else 'rev'],flush=True)


def automatic(root):
    """Full offline source releases collect dead blocks; partial fixtures retain history."""
    root = Path(root).resolve()
    with closing(fs.reader(root)) as db:
        db.execute('PRAGMA temp_store=MEMORY')
        mark(db)
        counts = db.execute('SELECT (SELECT count(*) FROM used),count(*) FROM blocks').fetchone()
        sizes = dict(db.execute('SELECT layer,sum(size) FROM blocks GROUP BY layer'))
        if counts[0] == counts[1] and all(fs.pack_path(root,k).stat().st_size == sizes.get(k,0) for k in fs.FIELDS):
            return
    try:
        offline(root)
    except sqlite3.OperationalError as exc:
        print('Collection deferred until next offline sync:',exc,flush=True)
        return
    workspace = cache.pack_transaction(root)
    stage = workspace/'candidate'
    try:
        prepare(root,stage)
        install(root,stage)
    except BaseException:
        print('Collection stopped, inspect',workspace,flush=True)
        raise
    # Only remove files created or moved by this verified offline transaction.
    for folder in (stage/'previous',stage):
        for name in [fs.DB,*(layer+'.pack' for layer in fs.FIELDS)]:
            (folder/name).unlink(missing_ok=True)
    (stage/'verified.json').unlink()
    (stage/'previous').rmdir()
    stage.rmdir()
    workspace.rmdir()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare','encode','install','rollback'))
    parser.add_argument('stage',type=Path)
    args = parser.parse_args()
    if args.mode in ('prepare','encode'):
        prepare(fs.DATA,args.stage,recode=args.mode=='encode')
    else:
        install(fs.DATA,args.stage,rollback=args.mode=='rollback')
