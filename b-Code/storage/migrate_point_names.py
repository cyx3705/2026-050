"""DATA-093. Publish bilingual label edits to the two point packs."""
from contextlib import closing
from pathlib import Path
from io import BytesIO
import argparse
import json
import os
import shutil
import sqlite3
import tempfile

from storage.field_sources import logical_files, DATA, BUILD, cache
from storage import field_store as fs, pack_gc
from storage.point_names import PROVINCE, MEMBERSHIP, COMPOSITION, encode, check_names, polity_projection

POINTS = ('省份归属场','政权归属场')


def add_labels(points, members, labels):
    rows = labels['provinces']
    if not rows or any(len(r)!=6 or not r[3] or not r[4] or not r[5] or r[2]<=0 or
                       (i and rows[i-1][2]<r[2]) for i,r in enumerate(rows)):
        raise ValueError('Invalid province labels')
    points['labels'] = rows
    for key in ('territoryNames','historicalNames'):
        table = labels[key]
        if not isinstance(table,dict) or not table or not all(isinstance(x,str) and x for x in table.values()):
            raise ValueError('Invalid polity labels')
        members[key] = table
    print('Map labels',len(rows),len(members['territoryNames']),len(members['historicalNames']),flush=True)


def prepare(root, stage, labels):
    before = pack_gc.state(root)
    stage.mkdir()
    with closing(fs.reader(root)) as live, closing(sqlite3.connect(stage/fs.DB)) as db:
        live.backup(db)
        db.execute('PRAGMA journal_mode=DELETE')
        db.execute('PRAGMA temp_store=MEMORY')
        parent, = db.execute('SELECT rev FROM active').fetchone()
        files = logical_files(db)
        def read(path):
            raw = b''.join(fs.chunks(live, root, files[path], layer=fs.physical_layer(live,path)))
            if fs.hash_bytes(raw)!=files[path]:
                raise ValueError(path)
            return json.loads(raw)
        plan = polity_projection(read(COMPOSITION))
        plan['inputs'] = fs.logical_keys(plan['inputs'])
        if any(files.get(k)!=v for k,v in plan['inputs'].items()):
            raise ValueError('Stale composition')
        changes = {k:read(k) for k in POINTS}
        add_labels(changes[PROVINCE],changes[MEMBERSHIP],labels)
        check_names(lambda k:changes[k] if k in changes else read(k))
        db.executescript('CREATE TEMP TABLE prior(layer,hash,pos,PRIMARY KEY(layer,hash)) WITHOUT ROWID;'
                         'INSERT INTO prior SELECT layer,hash,pos FROM blocks;')
        for k,value in changes.items():
            with fs.pack_path(stage,k.split('/')[0]).open('ab') as pack:
                obj = fs.intern(db,pack,BytesIO(encode(value)))
            db.execute('UPDATE spatial SET source=? WHERE source=?',(obj,files[k]))
            files[k] = obj
        plan['inputs'] = {k:files[k] for k in plan['inputs']}
        with tempfile.TemporaryDirectory(dir=stage) as tmp:
            path = Path(tmp)/'composition.json'
            path.write_bytes(encode(plan))
            obj = fs.ingest(db,stage,path,COMPOSITION)
            db.execute('UPDATE spatial SET source=? WHERE source=?',(obj,files[COMPOSITION]))
            files[COMPOSITION] = obj
        published = fs.snapshot_keys(files,fs.legacy_snapshot(db))
        rev = fs.hash_bytes(encode([fs.GRID, sorted(published.items())]))
        db.execute('DELETE FROM files')
        db.execute('DELETE FROM revisions')
        db.execute('INSERT INTO revisions VALUES(?,NULL,1,?)',(rev,json.dumps(fs.GRID)))
        db.executemany('INSERT INTO files VALUES(?,?,?)',((rev,k,v) for k,v in published.items()))
        db.execute('UPDATE active SET rev=?',(rev,))
        pack_gc.mark(db)
        db.execute('DELETE FROM blocks WHERE NOT EXISTS (SELECT 1 FROM used u WHERE u.layer=blocks.layer AND u.hash=blocks.hash)')
        db.execute('DELETE FROM objects WHERE hash NOT IN (SELECT object FROM files)')
        db.execute('DELETE FROM pieces WHERE object NOT IN (SELECT hash FROM objects)')
        for layer in POINTS:
            pack_gc.collect_layer(db,root,stage,layer)
            size, = db.execute('SELECT sum(size) FROM blocks WHERE layer=?',(layer,)).fetchone()
            if fs.pack_path(stage,layer).stat().st_size!=size:
                raise ValueError('Noncompact pack '+layer)
            print('Packed',layer,size,flush=True)
        db.commit()
        db.execute('VACUUM')
        if db.execute('PRAGMA integrity_check').fetchone()!=('ok',):
            raise ValueError('Catalog integrity')
        for path,obj in files.items():
            layer = fs.physical_layer(db,path)
            if layer not in POINTS and path!=COMPOSITION:
                continue
            h = fs.sha256()
            for part in fs.chunks(db,stage,obj,layer=layer):
                h.update(part)
            if h.hexdigest()!=obj:
                raise ValueError(path)
        print('Verified all changed field objects',flush=True)
    if pack_gc.state(root)!=before:
        raise ValueError('Source changed during compilation')
    cache.finish_job(root,stage,parent=parent,rev=rev,source=before,candidate=pack_gc.state(stage))
    print('Verified',rev,stage,flush=True)


def verified_job(root,stage):
    report = cache.finished_job(root,stage)
    if pack_gc.state(root)!=report['source'] or pack_gc.state(stage)!=report['candidate']:
        raise ValueError('Input changed since verification')
    return report


def activate(root,stage,*,include_boundary=False,projection=False,units_only=False):
    report = verified_job(root,stage)
    prefix = 'near-islands-' if include_boundary else 'point-names-'
    if projection:
        if include_boundary:
            raise ValueError('Projection migration cannot replace boundaries')
        prefix = 'point-projection-'
    if units_only:
        if include_boundary or projection:
            raise ValueError('Unexpected point mapping release options')
        from storage.point_units import validate_release
        with closing(fs.reader(root)) as live, closing(fs.reader(stage)) as db:
            before, after = logical_files(live), logical_files(db)
            plan = json.loads(b''.join(fs.chunks(db,stage,after[COMPOSITION],layer=cache.POINT_LAYER)))
            validate_release(before, after, plan)
        prefix = 'point-units-'
    previous = root.parent/'b-Backup'/(prefix+report['parent'][:16])
    if previous.resolve().parent.parent!=root.parent or previous.resolve().is_relative_to(root):
        raise ValueError('Invalid backup location')
    names = ['政权归属场.pack'] if projection else [k+'.pack' for k in POINTS]
    if include_boundary:
        names.append('边界场.pack')
    if set(report['candidate'])!={*names,fs.DB}:
        raise ValueError('Incomplete point name packages')
    if units_only:
        from storage.field_sources import FieldPath
        from storage.admin_imprint import check
        snapshot = FieldPath(stage)
        for key, digest in check(snapshot, snapshot).items():
            if after[key]!=digest:
                raise ValueError('Invalid point mapping imprint '+key)
    # A read-only connection to a WAL parent can recreate the journal files.
    # Checkpoint and check for remaining readers after the last validation read.
    if pack_gc.offline(root)!=report['parent'] or pack_gc.offline(stage)!=report['rev']:
        raise ValueError('Unexpected active revision')
    for folder in (root,stage):
        if any((folder/(fs.DB+s)).exists() for s in ('-wal','-shm','-journal')):
            raise ValueError('Stop all readers before activation')
    previous.mkdir(parents=True)
    moved, written = [], []
    try:
        for name in [fs.DB,*names]:
            (root/name).rename(previous/name)
            moved.append(name)
        for name in [*names,fs.DB]:
            with (stage/name).open('rb') as src,(root/name).open('xb') as dest:
                written.append(name)
                shutil.copyfileobj(src,dest,8<<20)
                dest.flush()
                os.fsync(dest.fileno())
        fs.check_pack_only(root)
        cache.promote_job(root,stage,report)
    except BaseException:
        for name in reversed(written):
            (root/name).rename(previous/('failed-'+name))
        for name in reversed(moved):
            (previous/name).rename(root/name)
        raise
    print('Activated',report['rev'],'previous',previous)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--activate',action='store_true')
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    root = Path(DATA).resolve()
    fs.check_pack_only(root)
    if args.check:
        check_names(lambda k:json.loads((DATA/k).read_bytes()))
    else:
        with closing(fs.reader(root)) as db:
            revision, = db.execute('SELECT rev FROM active').fetchone()
        folder = Path(BUILD)/('point-labels-'+revision[:16])
        cache.require_staging(folder)
        if args.activate:
            activate(root,folder)
        else:
            import sys
            prepare(root,folder,json.load(sys.stdin))
