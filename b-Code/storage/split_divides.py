"""DATA-079. Repack HydroBASINS independently, without changing any source bytes."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from storage.field_store import (DATA, DIVIDES, GRID, catalog, chunks, divide_path,
                                 hash_bytes, pack_path, reader, split_pair, stored)

HEIGHT = '高度场'
DIVIDE = '分水岭场'


def prepare(root, output):
    with closing(reader(root)) as db:
        for name in DIVIDES:
            stored(db, HEIGHT+'/'+name)
    split_pair(root, output, HEIGHT, DIVIDE, divide_path)


def verify_objects(db, stage):
    # Verify every historic object against its original digest, including
    # objects which no longer occur in the active snapshot.
    with closing(reader(stage)) as candidate:
        rev, parent = candidate.execute(
            'SELECT revisions.id,parent FROM revisions JOIN active ON rev=revisions.id').fetchone()
        if (parent,) != db.execute('SELECT rev FROM active').fetchone():
            raise ValueError('Active revision changed, prepare a new split')
        objects = set(db.execute("SELECT DISTINCT path,object FROM files WHERE path LIKE '高度场/%'"))
        for path, obj in objects:
            layer = divide_path(path).split('/')[0]
            digest = sha256()
            for raw in chunks(candidate, stage, obj, layer=layer):
                digest.update(raw)
            if digest.hexdigest() != obj:
                raise ValueError('Split digest mismatch: '+path)
        for layer in (HEIGHT, DIVIDE):
            size, = candidate.execute('SELECT sum(size) FROM blocks WHERE layer=?', (layer,)).fetchone()
            if not size or size != pack_path(stage, layer).stat().st_size:
                raise ValueError('Incorrect pack size: '+layer)
        return parent, rev


def install(root, stage):
    """Offline only. Retain the previous pack and a transaction-consistent catalog backup."""
    root, stage = Path(root).resolve(), Path(stage).resolve()
    if stage.is_relative_to(root) or stage.stat().st_dev != root.stat().st_dev:
        raise ValueError('Use a separate staging directory on the same volume')
    if pack_path(root, DIVIDE).exists():
        raise ValueError('Divide pack already exists')
    if any(pack_path(stage, layer).is_symlink() for layer in (HEIGHT, DIVIDE)):
        raise ValueError('Expected ordinary staged packs')
    previous = stage/'previous'
    with closing(sqlite3.connect(catalog(root).as_uri()+'?mode=rw', uri=True)) as db:
        db.execute('PRAGMA synchronous=FULL')
        db.execute('ATTACH DATABASE ? AS prepared', (catalog(stage).as_uri()+'?mode=ro',))
        db.execute('BEGIN IMMEDIATE')
        if db.execute('SELECT 1 FROM main.blocks WHERE layer=? LIMIT 1', (DIVIDE,)).fetchone():
            raise ValueError('Divide objects already installed')
        parent, rev = verify_objects(db, stage)
        files = sorted((divide_path(p), obj) for p, obj in db.execute(
            'SELECT path,object FROM main.files WHERE rev=?', (parent,)))
        if hash_bytes(json.dumps([GRID, files], separators=(',', ':')).encode()) != rev:
            raise ValueError('Split does not match current inputs')
        previous.mkdir()
        with closing(reader(root)) as src, closing(sqlite3.connect(catalog(previous))) as backup:
            src.backup(backup)
            backup.execute('PRAGMA journal_mode=DELETE')
        db.execute('DELETE FROM main.blocks WHERE layer=?', (HEIGHT,))
        db.execute('INSERT INTO main.blocks SELECT * FROM prepared.blocks WHERE layer IN (?,?)',
                   (HEIGHT, DIVIDE))
        db.execute('INSERT INTO main.revisions VALUES(?,?,1,?)', (rev, parent, json.dumps(GRID)))
        db.executemany('INSERT INTO main.files VALUES(?,?,?)', ((rev, p, obj) for p, obj in files))
        for name in DIVIDES:
            db.execute('UPDATE main.spatial SET path=? WHERE path=?', (DIVIDE+'/'+name, HEIGHT+'/'+name))
        db.execute('UPDATE main.active SET rev=? WHERE rev=?', (rev, parent))
        moved = []
        try:
            for origin, dest, layer in [(root, previous, HEIGHT), (stage, root, HEIGHT), (stage, root, DIVIDE)]:
                source, target = pack_path(origin, layer), pack_path(dest, layer)
                if target.exists():
                    raise FileExistsError(target)
                source.rename(target)
                moved.append((source, target))
            db.commit()
        except BaseException:
            if db.in_transaction or db.execute('SELECT rev FROM main.active').fetchone() == (parent,):
                for source, target in reversed(moved):
                    target.rename(source)
                db.rollback()
            raise
        print('Installed', rev, 'previous pack and catalog:', previous)
        return rev


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest='mode', required=True)
    actions.add_parser('prepare').add_argument('--output', required=True, type=Path)
    actions.add_parser('install').add_argument('--input', required=True, type=Path)
    args = cli.parse_args()
    if args.mode == 'prepare':
        prepare(DATA, args.output)
    else:
        install(DATA, args.input)
