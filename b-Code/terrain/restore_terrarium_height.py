"""Restore DATA-010 height blocks from native Terrarium z7."""
from project_paths import PROJECT_ROOT
import hashlib
import json
import tempfile
from pathlib import Path
from storage.field_sources import BuildPath, TERRARIUM

from storage.height_field_install import install

BASE = BuildPath(PROJECT_ROOT) / 'b-Data' / '高度场'
from terrain import build_global_fields as gis
W, H, TILE = gis.W, gis.H, gis.TILE


def restore():
    original = TERRARIUM / 'terrarium-z7.json'
    manifest = json.loads(original.read_bytes())
    for record in manifest['tiles']:
        record['file'] = (original.parent / Path(record['file']).name).relative_to(BASE.parent).as_posix()
    with tempfile.TemporaryDirectory(dir=BASE) as directory:
        stage = Path(directory)
        native = stage/BASE.name
        native.mkdir()
        hashes = {}
        with (native / 'tiles.bin').open('wb') as out:
            for row, band in enumerate(gis.height_rows(manifest)):
                for col in range(W//TILE):
                    raw = band[:, col*TILE:(col+1)*TILE].tobytes()
                    hashes[f'{row}-{col}.bin'] = hashlib.sha256(raw).hexdigest()
                    out.write(raw)
        if len(hashes) != (W//TILE) * (H//TILE):
            raise ValueError('Incomplete native height layer')

        meta = json.loads((BASE/'field.json').read_bytes())
        meta.pop('divideSource', None)
        meta.update(sha256=hashes, generation='Native Terrarium z7 decode and latitude reprojection')
        meta['sources'][0]['file'] = original.relative_to(BASE.parent).as_posix()
        meta['sources'][0]['sha256'] = gis.digest(original)
        gis.write_json(native/'field.json',meta)
        install(stage, BASE.parent, [Path(BASE.name)/'tiles.bin', Path(BASE.name)/'field.json'])
        print('Restored native heights', flush=True)


if __name__ == '__main__':
    restore()
