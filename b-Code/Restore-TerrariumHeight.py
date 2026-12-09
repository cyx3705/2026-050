"""Restore DATA-010 height blocks, display halos and overview from native Terrarium z7."""
from contextlib import ExitStack
import hashlib
import json
import runpy
import tempfile
from pathlib import Path

import numpy as np

from height_field_install import install
from field_sources import TERRARIUM, SHARED_DISPLAY
from raster_tiles import read_tile

BASE = Path(__file__).resolve().parents[1] / 'b-Data' / '高度场'
gis = runpy.run_path(str(Path(__file__).with_name('Build-GlobalFields.py')))
W, H, TILE = gis['W'], gis['H'], gis['TILE']


def restore():
    original = TERRARIUM / 'terrarium-z7.json'
    manifest = json.loads(original.read_bytes())
    for record in manifest['tiles']:
        record['file'] = (original.parent / Path(record['file']).name).relative_to(BASE.parent).as_posix()
    with tempfile.TemporaryDirectory(dir=BASE) as directory, ExitStack() as handles:
        stage = Path(directory)
        native = stage/BASE.name
        shared = stage/SHARED_DISPLAY
        native.mkdir()
        shared.mkdir()
        display = BASE.parent/SHARED_DISPLAY
        raster = np.memmap(stage / 'height.raw', mode='w+', dtype='<f4', shape=(H, W))
        handles.callback(raster._mmap.close)
        hashes = {}
        with (native / 'tiles.bin').open('wb') as out:
            for row, band in enumerate(gis['height_rows'](manifest)):
                raster[row*TILE:(row+1)*TILE] = band
                for col in range(W//TILE):
                    raw = band[:, col*TILE:(col+1)*TILE].tobytes()
                    hashes[f'{row}-{col}.bin'] = hashlib.sha256(raw).hexdigest()
                    out.write(raw)
        if len(hashes) != (W//TILE) * (H//TILE):
            raise ValueError('Incomplete native height layer')

        def update_tile(raw, heights):
            packed = np.frombuffer(raw, '<f4').reshape(*heights.shape, 4)
            if np.array_equal(packed[:,:,0], heights, equal_nan=True):
                return raw
            packed = packed.copy()
            packed[:,:,0] = heights
            return packed.tobytes()

        overview = np.empty((1024,2048), '<f4')
        with (shared/'display.bin').open('wb') as out:
            for row in range(H//TILE):
                band = raster[row*TILE:(row+1)*TILE]
                for i in range(16):
                    block = band[i*16:(i+1)*16].reshape(16,2048,16)
                    count = np.isfinite(block).sum(axis=(0,2))
                    overview[row*16+i] = np.divide(np.nansum(block,axis=(0,2)), count,
                        out=np.full(2048,np.nan,np.float32), where=count>0)
                rows = np.clip(np.arange(row*TILE-2,(row+1)*TILE+2),0,H-1)
                for col in range(W//TILE):
                    cols = np.arange(col*TILE-2,(col+1)*TILE+2) % W
                    raw = read_tile(display, row, col, W//TILE, len(rows)*len(cols)*16, pack_name='display.bin')
                    out.write(update_tile(raw, raster[np.ix_(rows,cols)]))
        original_overview = (display/'overview.bin').read_bytes()
        (shared/'overview.bin').write_bytes(update_tile(original_overview, overview))
        del band, block, raster
        meta = json.loads((BASE/'field.json').read_bytes())
        meta.pop('divideSource', None)
        meta.update(sha256=hashes, generation='Native Terrarium z7 decode and latitude reprojection')
        meta['sources'][0]['file'] = original.relative_to(BASE.parent).as_posix()
        meta['sources'][0]['sha256'] = gis['digest'](original)
        gis['write_json'](native/'field.json',meta)
        index = json.loads((display/'display.json').read_bytes())
        # Preserve the identity of the non-height channels across repeat builds.
        base_revision = index.setdefault('heightRestoreBaseRevision',index['revision'])
        identity = base_revision + gis['digest'](native/'field.json')
        index['revision'] = hashlib.sha256(identity.encode()).hexdigest()[:24]
        gis['write_json'](shared/'display.json',index)
        install(stage, BASE.parent, [Path(BASE.name)/'tiles.bin', Path(SHARED_DISPLAY)/'display.bin',
                                    Path(SHARED_DISPLAY)/'overview.bin', Path(BASE.name)/'field.json',
                                    Path(SHARED_DISPLAY)/'display.json'])
        print('Restored native heights, display tiles and overview', flush=True)


if __name__ == '__main__':
    restore()
