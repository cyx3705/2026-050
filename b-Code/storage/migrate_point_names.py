"""DATA-093. One-time removal of name copies, with a verified four-pack switch."""
from contextlib import closing
from pathlib import Path
from io import BytesIO
import argparse
import json
import os
import shutil
import sqlite3
import tempfile

from storage import field_store as fs, pack_gc
from storage.field_sources import DATA, BUILD, cache
from storage.point_names import (PROVINCE, MEMBERSHIP, DENSITY, HISTORY, PROPERTIES, COMPOSITION,
                                 encode, bind_admin, take_labels, bind_owners, check_names)

POINTS = ('省份归属场','政权归属场')
LAYERS = (*POINTS,'政权属性场','人口密度场')
OLD = '政权属性场/index.json'


def transform(files, read):
    points, owners, density = read(PROVINCE), read(MEMBERSHIP), read(DENSITY)
    history, properties = read(HISTORY), read(PROPERTIES)
    result = {PROVINCE:points, MEMBERSHIP:owners, DENSITY:density, HISTORY:history, PROPERTIES:properties}
    bind_admin(points, density, density.pop('divisions'))
    for path in files:
        if path.startswith('省份归属场/province-history') and path.endswith('.json'):
            result[path] = read(path)
            take_labels(points, path, result[path])
    bind_owners(owners, read(OLD), properties, history)
    return result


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


def prepare(root, stage, labels, *, labels_only=False):
    layers = POINTS if labels_only else LAYERS
    before = pack_gc.state(root)
    stage.mkdir()
    with closing(fs.reader(root)) as live, closing(sqlite3.connect(stage/fs.DB)) as db:
        live.backup(db)
        db.execute('PRAGMA journal_mode=DELETE')
        db.execute('PRAGMA temp_store=MEMORY')
        parent, = db.execute('SELECT rev FROM active').fetchone()
        files = dict(db.execute('SELECT path,object FROM files JOIN active USING(rev)'))
        def read(path):
            raw = b''.join(fs.chunks(live, root, files[path], layer=fs.physical_layer(live,path)))
            if fs.hash_bytes(raw)!=files[path]:
                raise ValueError(path)
            return json.loads(raw)
        plan = read(COMPOSITION)
        if any(files.get(k)!=v for k,v in plan['inputs'].items()):
            raise ValueError('Stale composition')
        if labels_only:
            changes = {k:read(k) for k in (PROVINCE,MEMBERSHIP)}
        else:
            changes = transform(files,read)
            del files[OLD]
        add_labels(changes[PROVINCE],changes[MEMBERSHIP],labels)
        check_names(lambda k:changes[k] if k in changes else read(k))
        db.executescript('CREATE TEMP TABLE prior(layer,hash,pos,PRIMARY KEY(layer,hash)) WITHOUT ROWID;'
                         'INSERT INTO prior SELECT layer,hash,pos FROM blocks;')
        for k,value in changes.items():
            with fs.pack_path(stage,k.split('/')[0]).open('ab') as pack:
                obj = fs.intern(db,pack,BytesIO(encode(value)))
            db.execute('UPDATE spatial SET source=? WHERE source=?',(obj,files[k]))
            files[k] = obj
        plan['inputs'] = {k:files[k] for k in plan['inputs'] if k != OLD}
        with tempfile.TemporaryDirectory(dir=stage) as tmp:
            path = Path(tmp)/'composition.json'
            path.write_bytes(encode(plan))
            files[COMPOSITION] = fs.ingest(db,stage,path,COMPOSITION)
        rev = fs.hash_bytes(encode([fs.GRID, sorted(files.items())]))
        db.execute('DELETE FROM files')
        db.execute('DELETE FROM revisions')
        db.execute('INSERT INTO revisions VALUES(?,NULL,1,?)',(rev,json.dumps(fs.GRID)))
        db.executemany('INSERT INTO files VALUES(?,?,?)',((rev,k,v) for k,v in files.items()))
        db.execute('UPDATE active SET rev=?',(rev,))
        pack_gc.mark(db)
        db.execute('DELETE FROM blocks WHERE NOT EXISTS (SELECT 1 FROM used u WHERE u.layer=blocks.layer AND u.hash=blocks.hash)')
        db.execute('DELETE FROM objects WHERE hash NOT IN (SELECT object FROM files)')
        db.execute('DELETE FROM pieces WHERE object NOT IN (SELECT hash FROM objects)')
        for layer in layers:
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
            if layer not in layers and path!=COMPOSITION:
                continue
            h = fs.sha256()
            for part in fs.chunks(db,stage,obj,layer=layer):
                h.update(part)
            if h.hexdigest()!=obj:
                raise ValueError(path)
        print('Verified all changed field objects',flush=True)
    if pack_gc.state(root)!=before:
        raise ValueError('Source changed during compilation')
    report = dict(parent=parent,rev=rev,source=before,candidate=pack_gc.state(stage))
    (stage/'verified.json').write_bytes(encode(report))
    print('Verified',rev,stage,flush=True)


def activate(root,stage):
    report = json.loads((stage/'verified.json').read_bytes())
    if pack_gc.state(root)!=report['source'] or pack_gc.state(stage)!=report['candidate']:
        raise ValueError('Input changed since verification')
    if pack_gc.offline(root)!=report['parent'] or pack_gc.offline(stage)!=report['rev']:
        raise ValueError('Unexpected active revision')
    for folder in (root,stage):
        if any((folder/(fs.DB+s)).exists() for s in ('-wal','-shm','-journal')):
            raise ValueError('Stop all readers before activation')
    previous = root.parent/'b-Backup'/('point-names-'+report['parent'][:16])
    if previous.resolve().parent.parent!=root.parent or previous.resolve().is_relative_to(root):
        raise ValueError('Invalid backup location')
    previous.mkdir(parents=True)
    names = [k+'.pack' for k in LAYERS if k+'.pack' in report['candidate']]
    if len(names) not in (2,4) or set(report['candidate'])!={*names,fs.DB}:
        raise ValueError('Incomplete point name packages')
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
            if fs.filehash(root/name)!=fs.filehash(stage/name):
                raise ValueError('Checksum mismatch '+name)
        fs.check_pack_only(root)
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
    parser.add_argument('--labels',action='store_true',help='Update only bilingual labels on a migrated catalog')
    args = parser.parse_args()
    root = Path(DATA).resolve()
    fs.check_pack_only(root)
    if args.check:
        check_names(lambda k:json.loads((DATA/k).read_bytes()))
    else:
        with closing(fs.reader(root)) as db:
            revision, = db.execute('SELECT rev FROM active').fetchone()
        folder = Path(BUILD)/(('point-labels-' if args.labels else 'point-names-')+revision[:16])
        cache.require_staging(folder)
        if args.activate:
            activate(root,folder)
        else:
            import sys
            prepare(root,folder,json.load(sys.stdin),labels_only=args.labels)
