"""DATA-076. Compile and publish version-pinned relation tables without modifying legacy packs."""
import argparse
from contextlib import closing
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3

from storage.field_store import DATA, GRID, catalog, chunks, reader, intern, hash_bytes
from storage.political_regions import Sources, LAYERS, global_tables, check_semantics, encode, audit


def revision(files):
    return hash_bytes(json.dumps([GRID,sorted(files.items())],separators=(',',':')).encode())


def active(db):
    return db.execute('SELECT rev FROM active').fetchone()[0]


def append(db,root,values,parent):
    if active(db)!=parent:
        raise ValueError('Parent revision changed')
    files = dict(db.execute('SELECT path,object FROM files WHERE rev=?',(parent,)))
    write_tables(db,root,files,values)
    rev = revision(files)
    if rev!=parent:
        if db.execute('INSERT OR IGNORE INTO revisions VALUES(?,?,1,?)',(rev,parent,json.dumps(GRID))).rowcount:
            db.executemany('INSERT INTO files VALUES(?,?,?)',((rev,k,v) for k,v in files.items()))
        db.execute('UPDATE active SET rev=? WHERE rev=?',(rev,parent))
    return rev


def write_tables(db,root,files,values):
    for name,data in values.items():
        layer = name.split('/')[0]
        if layer not in LAYERS.values():
            raise ValueError(name)
        with (root/(layer+'.pack')).open('ab') as stream:
            obj = intern(db,stream,io.BytesIO(data))
            stream.flush()
            os.fsync(stream.fileno())
        if b''.join(chunks(db,root,obj,layer=layer))!=data:
            raise ValueError('Corrupt relation table '+name)
        files[name] = obj


def refresh_boundary_dependencies(db,root,files):
    # Share the boundary install transaction. A standalone boundary revision
    # would invalidate the two geometry digests in the membership index.
    src = Sources(db,root=root,pending_files=files)
    changes = {k:v for k,v in compile_tables(src).items() if files.get(k)!=hash_bytes(v)}
    write_tables(db,root,files,changes)


def compile_tables(src):
    rows = global_tables(src)
    stats = check_semantics(rows)
    # A footprint can represent many administrative faces. Keep the original
    # atlas order so their union gives exactly the old overlap precedence.
    refs = {}
    for row in rows['membership']:
        if row['source'].startswith('NMHR/'):
            index = int(row['source'].split('/')[1])
            refs[str(index)] = row['region']
    # Every change point, including gaps, is independently seekable.
    changes = sorted({d for r in rows['membership'] if r['relation']=='atlas'
                      for d in (r['start'],r['end'])})
    print('Assignment coverage',stats,len(changes),'change dates',flush=True)
    sources = {**src.meta['inputs'],'边界场/field.json':src.files['边界场/field.json'],
               '边界场/edges.bin':src.files['边界场/edges.bin'],
               '边界场/exterior.bin':src.files['边界场/exterior.bin']}
    # Pre-point atlas import. Carry names with ownership until point IDs are assigned.
    dated = [dict(owner=r['owner'],start=r['start'],end=r['end'],name=r.pop('name'))
             for r in rows['attributes']]
    directory = dict(polities=src.h['polities'],aliases=src.h.get('countryAliases',{}),
                     codes=src.h.get('countryCodes',{}),dated=dated)
    values = {layer+'/records.json':encode(sorted(rows[key],key=encode)) for key,layer in LAYERS.items()}
    # Store only references and semantics. All point arrays stay in their original files.
    values['政权归属场/index.json'] = encode(dict(version=1,inputs=sources,regions=refs,
        modern=src.h['modernSnapshot'],origins=sorted(src.origins),directory=directory))
    return values


def prepare(out):
    root = Path(DATA).resolve()
    if out.is_relative_to(root):
        raise ValueError('Choose a new folder outside Data')
    out.mkdir(parents=True,exist_ok=False)
    with closing(reader(root)) as db:
        db.execute('BEGIN')
        src = Sources(db)
        values = compile_tables(src)
        summary = audit(src)
        print('Verified',summary,flush=True)
        # The test root has its own catalog. Large immutable inputs are
        # read-only shares; only the three new tables may be appended.
        newpacks = {v+'.pack' for v in LAYERS.values()}
        for path in root.glob('*.pack'):
            if path.name in newpacks:
                shutil.copyfile(path,out/path.name)
            else:
                os.link(path,out/path.name)
        # Display products are shared by source digest on F:, never linked into Data.
        with closing(sqlite3.connect(catalog(out))) as target,target:
            db.backup(target)
            target.execute('BEGIN IMMEDIATE')
            rev = append(target,out,values,src.rev)
        stamp = dict(parent=src.rev,revision=rev,objects={k:hash_bytes(v) for k,v in values.items()},audit=summary)
        (out/'political-release.json').write_bytes(encode(stamp))
        print('Prepared',rev,out,flush=True)


def install(out):
    root = Path(DATA).resolve()
    stamp = json.loads((out/'political-release.json').read_bytes())
    if root==out:
        raise ValueError('Invalid release path')
    expected = {layer+'/records.json' for layer in LAYERS.values()} | {'政权归属场/index.json'}
    if set(stamp['objects'])!=expected:
        raise ValueError('Incomplete political release')
    with closing(reader(out)) as candidate:
        candidate.execute('BEGIN')
        if active(candidate)!=stamp['revision'] or stamp['revision']==stamp['parent']:
            raise ValueError('Candidate changed or already active')
        files = dict(candidate.execute('SELECT path,object FROM files WHERE rev=?',(stamp['revision'],)))
        if revision(files)!=stamp['revision'] or any(files.get(k)!=v for k,v in stamp['objects'].items()):
            raise ValueError('Candidate object list changed')
        values = {name:b''.join(chunks(candidate,out,obj,layer=name.split('/')[0]))
                  for name,obj in stamp['objects'].items()}
        if any(hash_bytes(v)!=stamp['objects'][k] for k,v in values.items()):
            raise ValueError('Candidate hash mismatch')
    previous = out/'previous'
    with closing(sqlite3.connect(catalog(root))) as db,db:
        if active(db)!=stamp['parent']:
            raise ValueError('Recompile against current revision')
        parent = dict(db.execute('SELECT path,object FROM files WHERE rev=?',(stamp['parent'],)))
        if revision({**parent,**stamp['objects']})!=stamp['revision']:
            raise ValueError('Release contains unrelated changes')
        previous.mkdir(exist_ok=False)
        with closing(sqlite3.connect(catalog(previous))) as backup:
            db.backup(backup)
        db.execute('BEGIN IMMEDIATE')
        rev = append(db,root,values,stamp['parent'])
        if rev!=stamp['revision']:
            raise ValueError('Catalog changed')
    print('Installed',rev,'backup',previous)


def rollback(out):
    stamp = json.loads((out/'political-release.json').read_bytes())
    with closing(sqlite3.connect(catalog(Path(DATA)))) as db,db:
        db.execute('BEGIN IMMEDIATE')
        if active(db)!=stamp['revision'] or not db.execute('SELECT 1 FROM revisions WHERE id=?',(stamp['parent'],)).fetchone():
            raise ValueError('Not the installed release')
        db.execute('UPDATE active SET rev=?',(stamp['parent'],))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','install','rollback'))
    parser.add_argument('folder',type=Path)
    args = parser.parse_args()
    {'prepare':prepare,'install':install,'rollback':rollback}[args.action](args.folder.resolve())
