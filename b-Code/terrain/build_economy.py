"""DATA-064. Compile the 2023 GDP amounts without applying any colour transfer."""
import argparse
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np
from scipy.sparse import csr_matrix

from project_paths import PROJECT_ROOT
from storage.field_store import GRID
from terrain.build_global_fields import write_field, write_json, digest

NAME = 'gdp_500m_2023.tif'
SOURCE = PROJECT_ROOT / 'b-Backup' / 'GDP' / NAME
MD5 = '03e50c17a48fe55fd4168cc26408d592'
TILE = GRID['tile']
UNIT = 'USD2015/km²'
RADIUS = 6371.0088
PRODUCTS = ('field.json', 'tiles.bin', 'detail.json', 'detail.bin')


def fractions(start, step, count, vertical):
    """Fraction of each source pixel falling in each target cell, separable on a sphere."""
    n = GRID['height' if vertical else 'width']
    spacing = GRID['step']
    a = (start + np.arange(count) * step) / spacing
    b = a + step / spacing
    if step <= 0 or step > spacing or (vertical and (a[0] < 0 or b[-1] > n)):
        raise ValueError('Unexpected source extent')
    i = np.floor(a).astype(int)
    cut = np.minimum(b, i + 1)
    if vertical:
        # Colatitude, measured south from the north pole.
        cos = lambda v: np.cos(np.deg2rad(v * spacing))
        f = (cos(a) - cos(cut)) / (cos(a) - cos(b))
    else:
        f = (cut - a) / (b - a)
    indices = np.arange(count)
    m = csr_matrix((np.r_[f, 1-f], (np.r_[i, i+1] % n, np.r_[indices, indices])), shape=(n, count))
    m.eliminate_zeros()
    return m


def pixel_areas():
    d = np.deg2rad(GRID['step'])
    return RADIUS**2 * d * 2 * np.sin(d/2) * np.sin((np.arange(GRID['height']) + .5) * d)


def build(staging, source=SOURCE):
    import tifffile
    with source.open('rb') as fp:
        if hashlib.file_digest(fp, 'md5').hexdigest() != MD5:
            raise ValueError('Expected Zenodo 23201003 gdp_500m_2023.tif')
    dest = staging / 'economy'
    dest.mkdir(parents=True, exist_ok=True)
    totals = [0., 0.]
    areas = pixel_areas()
    index = {}
    with tifffile.TiffFile(source) as tif, (dest/'detail.bin').open('wb') as detail:
        page = tif.pages[0]
        h, w = page.shape
        if (h, w, page.tilewidth, page.tilelength, float(page.nodata)) != (31170, 80152, TILE, TILE, -1):
            raise ValueError('Wrong GDP layout')
        west, north = page.tags['ModelTiepointTag'].value[3:5]
        dx, dy = page.tags['ModelPixelScaleTag'].value[:2]
        if dx != dy:
            raise ValueError('Non-square source')
        mx = fractions(west+180, dx, w, False)
        my = fractions(90-north, dy, h, True)
        cols = (w+TILE-1)//TILE

        def bands():
            # A 256-row source strip contributes to at most two output strips.
            amounts = np.zeros((2*TILE, GRID['width']), dtype=np.float64)
            valid = np.zeros_like(amounts, dtype=bool)
            first = 0

            def finish():
                density = (amounts[:TILE] / areas[first:first+TILE, None]).astype('<f4')
                totals[1] += float(density.sum(axis=1, dtype=np.float64) @ areas[first:first+TILE])
                density[~valid[:TILE]] = np.nan
                for arr in (amounts, valid):
                    arr[:TILE] = arr[TILE:]
                    arr[TILE:] = 0
                return density

            for y in range(0, h, TILE):
                rows = min(TILE, h-y)
                ys = my[:, y:y+rows]
                r = ys.nonzero()[0]
                lo, hi = int(r.min()), int(r.max())+1
                while first+TILE <= lo:
                    yield finish()
                    first += TILE
                strip = np.empty((rows, w), dtype='<f4')
                for x in range(0, w, TILE):
                    i = y//TILE*cols + x//TILE
                    tif.filehandle.seek(page.dataoffsets[i])
                    raw = tif.filehandle.read(page.databytecounts[i])
                    block = page.decode(raw, i)[0].reshape(TILE, TILE)
                    width = min(TILE, w-x)
                    vals = block[:rows, :width]
                    strip[:, x:x+width] = vals
                    if (vals == -1).all():
                        continue
                    payload = zlib.compress(block.astype('<f4', copy=False).tobytes(), 1)
                    index[f'{x//TILE}-{y//TILE}'] = [detail.tell(), len(payload)]
                    detail.write(payload)
                if not np.isfinite(strip).all() or np.any((strip < 0) & (strip != -1)):
                    raise ValueError('Invalid GDP values')
                keep = strip >= 0
                strip[~keep] = 0
                totals[0] += float(strip.sum(dtype=np.float64))
                weights = ys[lo:hi]
                dst = slice(lo-first, hi-first)
                amounts[dst] += mx.dot(weights.dot(strip).T).T
                valid[dst] |= mx.dot(weights.dot(keep).T).T > 0
            while first < GRID['height']:
                yield finish()
                first += TILE

        src = dict(file=NAME, sha256=digest(source), md5=MD5, year=2023,
                   attribution='Ye, Yang. Global 500 m Annual GDP Gridded Dataset (1992–2024). CC BY 4.0',
                   url='https://doi.org/10.5281/zenodo.23201003', units='USD2015/pixel')
        write_field(staging, 'economy', bands(), ['economy'], [UNIT], [src],
                    '500 m nominal, EPSG:4326', [-180, north-h*dy, 180, north],
                    '2023 GDP density, constant 2015 USD per square kilometre. Spherical overlap allocation.')
    if abs(totals[0]-93546383858692.) > 1e-6*totals[0] or abs(totals[1]-totals[0]) > 1e-7*totals[0]:
        raise ValueError(f'GDP conservation failed: {totals}')
    write_json(dest/'detail.json', dict(year=2023, west=west, north=north, degrees=dx, width=w, height=h,
               tile=TILE, tiles=index, encoding='zlib-f32-le', units='USD2015/pixel', noData=-1))
    m = json.loads((dest/'field.json').read_bytes())
    m.update(year=2023, sourceTotal=totals[0], total=totals[1], radiusKm=RADIUS,
             detail={k:digest(dest/k) for k in ('detail.json', 'detail.bin')})
    write_json(dest/'field.json', m)
    print('GDP amounts (source, integral)', totals, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('staging', type=Path)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--activate', action='store_true')
    args = parser.parse_args()
    from storage.field_sources import require_staging
    args.staging = require_staging(args.staging)
    if args.activate:
        from storage.field_store import sync, DATA
        sync(DATA, economy=args.staging/'economy')
    else:
        build(args.staging, args.source)
