"""DATA-012-RIVER-001: index OSM names against the installed water-lines.bin, without rerendering."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile

from water.osm_water_source import PLANET, WATER, extract, digest
from water.osm_river_names import compile_names
from water.osm_river_segments import align

PLANET_SHA = '297f73cc2bb81b753442debb24e5cb0e664236835356dfc578c6e24c1372cf19'


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf8')


def fingerprint(value):
    return hashlib.sha256(encode(value)).hexdigest()


def catalog(folder):
    data = json.loads((folder / 'water-lines.json').read_bytes())
    field = data.pop('waterField')
    revision = field.pop('revision')
    if (fingerprint(field) != revision or fingerprint(data) != field['catalogSha256']
            or data['sha256'] != field['assets']['water-lines.bin']['sha256']
            or digest(folder / 'water-lines.bin') != data['sha256']):
        raise ValueError("Water field checksum mismatch")
    field['revision'] = revision
    data['waterField'] = field
    return data


def summarize(db):
    stats = {}
    for kind in ('river', 'canal'):
        count, named, direct, derived, distinct = db.execute("""
            SELECT count(*),count(name),sum(name_source='name'),sum(name_source='relation'),count(DISTINCT name)
            FROM ways WHERE kind=?""", (kind,)).fetchone()
        stats[kind] = dict(ways=count, named=named, direct=direct or 0, relation=derived or 0,
                           distinctNames=distinct, unnamed=count-named)
    stats['relations'] = db.execute('SELECT count(*) FROM relations').fetchone()[0]
    for overview, key in enumerate(('detail','overview')):
        count, named = db.execute("""SELECT sum(r.count),sum(CASE WHEN w.name IS NOT NULL THEN r.count ELSE 0 END)
            FROM runs r JOIN ways w ON w.id=r.way_id WHERE r.overview=?""", (overview,)).fetchone()
        stats[key] = dict(segments=count, namedSegments=named)
    return stats


def validate(db, meta):
    if db.execute('PRAGMA quick_check').fetchone() != ('ok',):
        raise ValueError('SQLite integrity error')
    if db.execute('SELECT 1 FROM runs r LEFT JOIN ways w ON w.id=r.way_id WHERE w.id IS NULL LIMIT 1').fetchone():
        raise ValueError("A segment has no way")
    if db.execute("""SELECT 1 FROM ways w WHERE NOT EXISTS
        (SELECT 1 FROM runs r WHERE r.way_id=w.id AND r.overview=0) LIMIT 1""").fetchone():
        raise ValueError("A way has no detail geometry")
    if db.execute("""SELECT 1 FROM ways w LEFT JOIN relations r ON w.name_relation=r.id
        WHERE w.name_source='relation' AND (r.id IS NULL OR r.name<>w.name) LIMIT 1""").fetchone():
        raise ValueError("Invalid relation fallback")
    stats = summarize(db)
    for key in ('river','canal'):
        if meta['counts']['riverWays'][key] != stats[key]['ways']:
            raise ValueError(f"Unexpected {key} way count: {stats[key]}")
    if stats['detail']['segments'] != meta['counts']['river']:
        raise ValueError("Detail segment count mismatch")
    return stats


def check(folder):
    meta = catalog(folder)
    info = meta['waterField']['riverNames']
    path = folder / ('water-rivers-' + info['sha256'] + '.sqlite')
    if (info['file'] != path.name or info['linesSha256'] != meta['sha256'] or
            info['sourceSha256'] != PLANET_SHA or digest(path) != info['sha256']):
        raise ValueError("Wrong river name index")
    if not Path(path).is_file():
        path=folder.parent/'catalog.sqlite'
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
        if dict(db.execute('SELECT key,value FROM metadata')) != {
                'linesSha256':meta['sha256'], 'sourceSha256':PLANET_SHA, 'catalogSha256':meta['waterField']['catalogSha256']}:
            raise ValueError("Mismatched input hashes")
        if validate(db, meta) != info['stats']:
            raise ValueError("Name coverage mismatch")
    print(json.dumps(info, ensure_ascii=False, indent=2))


def publish(folder, meta, index):
    with closing(sqlite3.connect(index)) as db:
        stats = validate(db, meta)
        db.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
        db.executemany('INSERT INTO metadata VALUES (?,?)', [
            ('sourceSha256',PLANET_SHA), ('linesSha256',meta['sha256']),
            ('catalogSha256',meta['waterField']['catalogSha256'])])
        db.commit()
    sha = digest(index)
    name = 'water-rivers-' + sha + '.sqlite'
    info = dict(schemaVersion=1, file=name, bytes=index.stat().st_size, sha256=sha,
                linesSha256=meta['sha256'], source=PLANET.name, sourceSha256=PLANET_SHA,
                attribution=meta['attribution'], stats=stats)
    # Publish the content-addressed payload before atomically switching the descriptor.
    descriptor = folder / 'water-lines.json'
    if json.loads(descriptor.read_bytes()) != meta:
        raise ValueError('Water field changed during build')
    field = meta['waterField']
    del field['revision']
    field['riverNames'] = info
    field['revision'] = fingerprint(field)
    pending = index.with_suffix('.json')
    pending.write_bytes(encode(meta)+b'\n')
    target = folder / name
    if not target.exists() or digest(target) != sha:
        index.replace(target)
    pending.replace(descriptor)
    print(json.dumps(info, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    if args.check:
        return check(WATER)
    meta = catalog(WATER)
    if digest(PLANET) != PLANET_SHA:
        raise ValueError("Expected the pinned OSM Planet 2026-11-16")
    ways, nodes = extract()
    WATER.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=WATER, prefix='river-build-') as work:
        index = Path(work)/'rivers.sqlite'
        compile_names(ways, index)
        with closing(sqlite3.connect(index)) as db:
            db.executescript('PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;')
            align(ways, nodes, WATER, meta, db)
            db.commit()
        publish(WATER, meta, index)


if __name__ == '__main__':
    main()
