"""Check registered source objects against the pack writer and optionally live files."""
import json
import os
from pathlib import Path
import sqlite3
import sys

from project_paths import PROJECT_ROOT
from storage.field_sources import cache, stage_root
from storage.field_store import DERIVED, FIELDS, RASTERS, check_pack_only


def verify(physical=False):
    rows = json.loads((PROJECT_ROOT/'b-Code/storage/source-fields.json').read_text('utf8'))
    root = Path(os.environ.get('NOMOS_DATA_DIR') or PROJECT_ROOT/'b-Data')
    check_pack_only(root)
    manifest = json.loads((PROJECT_ROOT/'project.manifest.json').read_text('utf-8-sig'))
    paths = manifest['paths']
    packs = paths['fieldStorage']['payloads']
    if paths['fieldStorage']['stagingId'] != 'field.staging':
        raise ValueError('Field staging folder mismatch')
    if any(Path(p).parts[:2] == ('b-Data', field) for p in paths['generatedRoots'] for field in FIELDS):
        raise ValueError('Live fields cannot be generated roots')
    print('NOMOS-STAGE-001', stage_root(root), flush=True)
    if sorted(packs) != sorted(name+'.pack' for name in FIELDS):
        raise ValueError('Pack writer and project manifest disagree')
    by_pack = {}
    for row in rows:
        path = row['file']
        pack, name = path.split('/')
        if pack not in FIELDS or path in DERIVED:
            raise ValueError('Not a source object: '+path)
        if row['geometry'] == 'raster' and (name != 'tiles.bin' or pack not in RASTERS):
            raise ValueError('Invalid raster input: '+path)
        by_pack.setdefault(pack, []).append(row['id'])
    if set(FIELDS) != set(by_pack):
        raise ValueError('Pack registry drift: '+str(set(FIELDS) ^ set(by_pack)))
    shared = {name: ids for name, ids in by_pack.items() if len(ids) > 1}
    if shared:
        raise ValueError('Shared source pack: '+str(shared))
    # A checkout may contain only source code. When Data is mounted, require
    # every logical source file in the active revision even in the normal gate.
    if physical or (root/'catalog.sqlite').is_file():
        uri = (root/'catalog.sqlite').resolve().as_uri()+'?mode=ro'
        with sqlite3.connect(uri, uri=True) as db:
            db.execute('BEGIN')
            rev, = db.execute('SELECT rev FROM active').fetchone()

            if physical:
                from storage.compile_display import PRODUCTS, display_revision, check_manifest
                from storage.point_cache import check_external
                cache.check_data(root)
                indexed, = db.execute("SELECT coalesce(sum(size),0) FROM blocks WHERE layer='省份归属场'").fetchone()
                if (root/'省份归属场.pack').stat().st_size != indexed:
                    raise ValueError('Unexpected unindexed province bytes')
                print('NOMOS-CACHE-001',check_external(db),'point objects on F:',flush=True)
                for product in PRODUCTS:
                    inputs, _, directory = display_revision(db, product)
                    check_manifest(directory, inputs)
                print('NOMOS-CACHE-001', len(PRODUCTS), 'active display products on F:', flush=True)
                for layer in ('政权分区场','海岸场','区域场','政权场','人口场','政权属性场','控制等级场'):
                    if (root/(layer+'.pack')).exists() or (root/layer).exists() or db.execute(
                            'SELECT 1 FROM files WHERE rev=? AND path GLOB ?', (rev,layer+'/*')).fetchone():
                        raise ValueError('Retired field still mounted: '+layer)

            def present(path):
                return (root/(path.split('/')[0]+'.pack')).is_file() and bool(db.execute(
                    'SELECT 1 FROM files WHERE rev=? AND path=?', (rev, path)).fetchone())

            for row in rows:
                if not present(row['file']):
                    raise ValueError('Missing active input: '+row['file'])
        print(len(rows), 'active source objects,', len(by_pack), 'packs', flush=True)


if __name__ == '__main__':
    verify('--physical' in sys.argv)
