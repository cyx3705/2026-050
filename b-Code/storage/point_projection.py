"""NOMOS-POINT-001. Rebind a catalog without rewriting immutable point objects."""
import argparse
from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
import sqlite3

from storage import field_store as fs, pack_gc
from storage.field_sources import BUILD, DATA, cache
from storage.point_names import COMPOSITION, encode, polity_projection
from storage.point_cache import check_external

INDEX = '政权归属场/index.json'


def verify(db, folder, expected):
    files = dict(db.execute('SELECT path,object FROM files JOIN active USING(rev)'))
    if files != expected or any(k.startswith(fs.LEGACY_POINT_PREFIX) for k in files):
        raise ValueError('Unexpected projection inventory')
    if db.execute('SELECT 1 FROM spatial WHERE path GLOB ? LIMIT 1',
                  (fs.LEGACY_POINT_PREFIX+'*',)).fetchone():
        raise ValueError('Legacy spatial target')
    if db.execute('SELECT 1 FROM blocks WHERE layer=? LIMIT 1',(fs.POINT_FIELD,)).fetchone():
        raise ValueError('Unexpected projection pack')
    check_external(db)
    for name,obj in files.items():
        if name!=INDEX and not name.startswith(fs.POINT_PREFIX):
            continue
        digest = sha256()
        for chunk in fs.chunks(db,folder,obj,layer=fs.physical_layer(db,name)):
            digest.update(chunk)
        if digest.hexdigest()!=obj:
            raise ValueError('Corrupt projection member '+name)
    root = fs.FieldPath(folder)
    plan = polity_projection(json.loads((root/COMPOSITION).read_bytes()))
    index = json.loads((root/INDEX).read_bytes())
    if (index['regions']!=COMPOSITION or
            index['count']!=plan['history']['recordCount'] or
            index['count']!=len(plan['history']['records']) or
            any(files.get(k)!=v for k,v in fs.logical_keys(plan['inputs']).items())):
        raise ValueError('Stale point projection')
    if db.execute('PRAGMA integrity_check').fetchone()!=('ok',):
        raise ValueError('Catalog integrity')


def check_candidate(root, stage):
    from storage.migrate_point_names import verified_job
    report = verified_job(root,stage)
    with closing(fs.reader(root)) as src, closing(fs.reader(stage)) as dst:
        # Historical offsets remain valid only if the old membership pack is an exact prefix.
        with fs.pack_path(root,'政权归属场').open('rb') as old_pack, fs.pack_path(stage,'政权归属场').open('rb') as new_pack:
            while data := old_pack.read(1<<20):
                if data!=new_pack.read(len(data)):
                    raise ValueError('Changed membership payload')
        files = fs.logical_files(src)
        old = json.loads((fs.FieldPath(root)/INDEX).read_bytes())
        old['regions'] = COMPOSITION
        files[INDEX] = fs.hash_bytes(encode(old))
        verify(dst,stage,files)
        # All rows, including offsets and bounds, must survive the namespace change.
        sql = 'SELECT * FROM spatial WHERE path GLOB ? ORDER BY source,kind,slot'
        before = src.execute(sql,(fs.LEGACY_POINT_PREFIX+'*',))
        after = dst.execute(sql,(fs.POINT_PREFIX+'*',))
        for original,current in zip(before,after,strict=True):
            if (*original[:3],fs.logical_key(original[3]),*original[4:])!=current:
                raise ValueError('Changed projection span')
        from storage import compile_display
        for product in (compile_display.POLITY,*compile_display.TOPOLOGY):
            inputs,key,target = compile_display.display_revision(dst,product)
            if (inputs,key,target)!=compile_display.display_revision(src,product):
                raise ValueError('Changed display identity '+product)
            compile_display.check_manifest(target,inputs)
    if report!=verified_job(root,stage):
        raise ValueError('Inputs changed during verification')
    print('Verified candidate',report['rev'])


def prepare(root, stage, parent):
    before = pack_gc.state(root)
    stage = cache.require_staging(stage)
    stage.mkdir()
    with closing(fs.reader(root)) as live, closing(sqlite3.connect(stage/fs.DB)) as db:
        live.backup(db)
        db.execute('PRAGMA journal_mode=DELETE')
        db.execute('PRAGMA temp_store=MEMORY')
        if db.execute('SELECT rev FROM active').fetchone()!=(parent,):
            raise ValueError('Changed projection parent')
        files = fs.logical_files(db)
        raw = b''.join(fs.chunks(db,root,files[INDEX],layer='政权归属场'))
        index = json.loads(raw)
        if (fs.hash_bytes(raw)!=files[INDEX] or index['version']!=2 or
                fs.logical_key(index['regions'])!=COMPOSITION or COMPOSITION not in files):
            raise ValueError('Unexpected projection pointer')
        # Preserve all prior offsets. Only the small membership index is appended.
        pack = fs.pack_path(stage,'政权归属场')
        shutil.copyfile(fs.pack_path(root,'政权归属场'),pack)
        index['regions'] = COMPOSITION
        with pack.open('ab') as target:
            files[INDEX] = fs.intern(db,target,BytesIO(encode(index)))
        rev = fs.hash_bytes(json.dumps([fs.GRID,sorted(files.items())],separators=(',',':')).encode())
        db.execute('INSERT INTO revisions VALUES(?,?,1,?)',(rev,parent,json.dumps(fs.GRID)))
        db.executemany('INSERT INTO files VALUES(?,?,?)',((rev,k,v) for k,v in files.items()))
        fs.migrate_spatial(db)
        db.execute('UPDATE active SET rev=?',(rev,))
        db.commit()
        verify(db,stage,files)
    if pack_gc.state(root)!=before:
        raise ValueError('Source changed during migration')
    cache.finish_job(root,stage,parent=parent,rev=rev,source=before,candidate=pack_gc.state(stage))
    print('Verified',rev,stage)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--activate',action='store_true')
    mode.add_argument('--check',action='store_true')
    args = parser.parse_args()
    root = Path(DATA).resolve()
    with closing(fs.reader(root)) as db:
        parent, = db.execute('SELECT rev FROM active').fetchone()
        if not db.execute('SELECT 1 FROM files WHERE rev=? AND path GLOB ? LIMIT 1',
                          (parent,fs.LEGACY_POINT_PREFIX+'*')).fetchone():
            raise SystemExit('No legacy projection in active catalog')
    stage = Path(BUILD)/('point-projection-'+parent[:16])
    if args.check or args.activate:
        check_candidate(root,stage)
    if args.activate:
        from storage.migrate_point_names import activate
        activate(root,stage,projection=True)
    elif not args.check:
        prepare(root,stage,parent)
