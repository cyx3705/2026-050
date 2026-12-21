"""DATA-025. Check the installed world index, archives, native density and density rasters."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import math
import re

import numpy as np
import rasterio
from rasterio.windows import Window

from storage.field_sources import ARCHIVE, DATA
from storage.field_store import detail_bytes

ROOT = DATA / '人口密度场/detail'
SOURCE = ARCHIVE / 'GHSL/R2023A'


def read_tile(tiles, level, x, y):
    key = f'{level}-{x}-{y}'
    token = tiles[key]
    if level == 3 and token == 'empty':
        return None
    if not re.fullmatch('[a-f0-9]{24}', token):
        raise ValueError(key)
    blob = detail_bytes(ROOT, token + ('.f32.gz' if level == 3 else '.r8.gz'))
    if hashlib.sha256(blob).hexdigest()[:24] != token:
        raise ValueError(f'Corrupt tile {key}')
    size = 1200 if level in (3, 30) else 600
    a = np.frombuffer(gzip.decompress(blob), dtype='<f4' if level == 3 else 'u1').reshape(size, size)
    if level == 3:
        if not np.isfinite(a).all() or a.min() < 0:
            raise ValueError(f'Invalid density in {key}')
    elif a.min() == 0:
        raise ValueError(f'Missing density in {key}')
    return a


def areas(meta, y):
    edges = np.deg2rad(meta['north']-y-np.arange(1201)/1200)
    return -np.diff(np.sin(edges))*6371.0088**2*np.deg2rad(1/1200)


def check_source(meta, name):
    src = meta['sources'][name]
    path = SOURCE / name
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != src['sha256']:
            raise ValueError(f'Archive hash mismatch {name}')
    tiles = meta['tiles']
    if src['seconds'] == 30:
        for y in range(18):
            for x in range(36):
                for level in (30, 60):
                    read_tile(tiles, level, x, y)
        return 0
    col = round((src['west'] - meta['fineWest']) / 10)
    row = round((meta['north'] - src['north']) / 10)
    total = 0.
    for y in range(10):
        for x in range(10):
            if x % 2 == y % 2 == 0:
                read_tile(tiles, 12, col*5+x//2, row*5+y//2)
            a = read_tile(tiles, 3, col*10+x, row*10+y)
            if a is not None:
                total += a.sum(axis=1,dtype='f8') @ areas(meta,row*10+y)
    # GHS-POP stores Float64 estimates. The installed grid uses Float32.
    if not math.isclose(total, src['people'], abs_tol=.001, rel_tol=1e-8):
        raise ValueError(f'Population mismatch {name}: {total} vs {src["people"]}')
    return float(total)


def check_location(meta, lon, lat):
    # Resolve the archive using its own bounds, independently of the tile directory.
    name, = [k for k, v in meta['sources'].items() if v['seconds'] == 3
             and 0 <= lon-v['west'] < 10 and 0 <= v['north']-lat < 10]
    path = SOURCE / name
    with rasterio.open(f'zip://{path.as_posix()}!{path.stem}.tif') as src:
        i, j = src.index(lon, lat)
        a = src.read(1, window=Window(j-4, i-4, 9, 9))
        center_lon, center_lat = src.xy(i, j)
    x, u = divmod(math.floor((center_lon-meta['fineWest'])*1200), 1200)
    y, v = divmod(math.floor((meta['north']-center_lat)*1200), 1200)
    tile = read_tile(meta['tiles'], 3, x, y)
    np.testing.assert_allclose(tile[v-4:v+5, u-4:u+5]*areas(meta,y)[v-4:v+5,None], np.where(np.isfinite(a) & (a > 0), a, 0).astype('<f4'))
    print(lon, lat, 'people/km²:', float(tile[v, u]))


def check_date_line(meta):
    # Fiji straddles 180°. Compare the whole overlap, including the
    # repeated populated seam pixel, with the canonical western tiles.
    edges = []
    for col, x in [(1, 0), (36, 12000)]:
        name, = [k for k in meta['sources'] if k.endswith(f'_R11_C{col}.zip')]
        path = SOURCE / name
        with rasterio.open(f'zip://{path.as_posix()}!{path.stem}.tif') as src:
            edges.append(src.read(1, window=Window(x, 0, 20, 12000)))
    merged = np.maximum(*edges).clip(min=0).astype('<f4')
    for i in range(10):
        tile = read_tile(meta['tiles'], 3, 0, 100+i)
        expected = merged[1200*i:1200*(i+1)]
        np.testing.assert_allclose(0 if tile is None else tile[:, :20]*areas(meta,100+i)[:,None], expected)


def main():
    meta = json.loads((ROOT / 'index.json').read_text(encoding='utf8'))
    if (meta['year'], meta['version'], len(meta['sources']), len(meta['tiles'])) != (2025, 1, 349, 44796):
        raise ValueError('Incomplete world population index')
    assert meta['grid']['units']=='people/km^2'
    check_date_line(meta)
    for lon, lat in [(4.35, 50.85), (121.47, 31.23), (-73.985, 40.748), (-46.63, -23.55),
                     (31.24, 30.05), (151.21, -33.87)]:
        check_location(meta, lon, lat)
    with ThreadPoolExecutor(max_workers=4) as pool:
        total = math.fsum(pool.map(lambda name: check_source(meta, name), meta['sources']))
    reference, = [v['people'] for v in meta['sources'].values() if v['seconds'] == 30]
    if abs(meta['nativeTotal'] - reference) > .001 or abs(total - reference) > 1:
        raise ValueError('Global population mismatch')
    print('DATA-025 verified', len(meta['tiles']), 'tiles,', total, 'people, difference from Float64:', total-meta['nativeTotal'])


if __name__ == '__main__':
    main()
