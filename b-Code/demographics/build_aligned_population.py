"""DATA-026. Optional 1x population cache built from the exact 3" counts, never the display texture."""
import gzip
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import zlib

import numpy as np
from storage.field_sources import DATA, cache_path
from storage.field_store import detail_bytes

WIDTH, HEIGHT, TILE = 32768, 16384, 256
DEG = 360 / WIDTH
SOURCE = DATA / '人口场' / 'detail'
CACHE = cache_path('population-v2')


def cuts(start, latitude=False):
    """Integrate partial source cells at target edges, with spherical latitude weights."""
    first = math.floor(start / DEG)
    stop = math.ceil((start + 1) / DEG)
    pos = ((np.arange(first, stop + 1) * DEG - start) * 1200).clip(0, 1200)
    index = np.minimum(pos.astype(int), 1199)
    fraction = pos - index
    if latitude:
        def sine(x):
            return np.sin(np.deg2rad(90 - start - x / 1200))
        fraction = (sine(pos) - sine(index)) / (sine(index + 1) - sine(index))
    return first, index, fraction


def integrate(a, edge):
    _, index, fraction = edge
    sums = np.empty((1201, a.shape[1]), dtype='f8')
    sums[0] = 0
    np.cumsum(a, axis=0, out=sums[1:], dtype='f8')
    return np.diff(sums[index] + fraction[:, None] * a[index], axis=0)


def project(job):
    key, x, y = job
    data = detail_bytes(SOURCE, key + '.f32.gz')
    if hashlib.sha256(data).hexdigest()[:24] != key:
        raise ValueError('Damaged population tile: ' + key)
    a = np.frombuffer(gzip.decompress(data), '<f4').reshape(1200, 1200)
    if not np.isfinite(a).all() or a.min() < 0:
        raise ValueError('Invalid population count')
    return integrate(integrate(a.T, x).T, y).clip(min=0)


def write_cache(folder, counts, flags):
    total = 0.
    tiles = {}
    with (folder / 'tiles.bin').open('wb') as out:
        for j in range(HEIGHT // TILE):
            for i in range(WIDTH // TILE):
                window = np.s_[j*TILE:(j+1)*TILE, i*TILE:(i+1)*TILE]
                values, status = counts[window], flags[window]
                if not (status & 1).any():
                    continue
                total += values.sum()
                payload = zlib.compress(values.tobytes() + status.tobytes(), 1)
                tiles[f'{i}-{j}'] = [out.tell(), len(payload), hashlib.sha256(payload).hexdigest()]
                out.write(payload)
    return float(total), tiles


def main():
    raw = (SOURCE / 'index.json').read_bytes()
    meta = json.loads(raw)
    revision = hashlib.sha256(raw).hexdigest()
    destination = cache_path('population-v2',revision)
    if (destination / 'index.json').is_file():
        print('Already built', destination)
        return
    grid = meta['grid']
    if (grid['pixelsPerDegree'], grid['tile'], grid['units'], grid['encoding'], grid['crs']) != (
            1200, 1200, 'people', 'f32-le', 'EPSG:4326'):
        raise ValueError('Unsupported DATA-025 grid')
    xs = [cuts(meta['fineWest'] + 180 + col) for col in range(360)]
    counts = np.zeros((HEIGHT, WIDTH), '<f8')
    # OR the footprints of present (1) and absent (2) tiles. 3 means partial coverage.
    flags = np.zeros((HEIGHT, WIDTH), 'u1')
    flags[:math.ceil((90 - meta['north']) / DEG)] = 2
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row in range(180):
            y = cuts(90 - meta['north'] + row, True)
            rows = slice(y[0], min(HEIGHT, y[0] + len(y[1]) - 1))
            jobs = []
            for col, x in enumerate(xs):
                key = meta['tiles'].get(f'3-{col}-{row}')
                cols = np.arange(x[0], x[0] + len(x[1]) - 1) % WIDTH
                flags[rows, cols] |= 1 if key else 2
                if key and key != 'empty':
                    jobs.append((key, x, y))
            for (_, x, _), a in zip(jobs, pool.map(project, jobs)):
                cols = np.arange(x[0], x[0] + a.shape[1]) % WIDTH
                counts[rows, cols] += a[:rows.stop - rows.start]
            if row % 15 == 14:
                print('Latitude bands:', row+1, '/ 180', flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=CACHE) as staging:
        folder = Path(staging) / 'pack'
        folder.mkdir()
        total, tiles = write_cache(folder, counts, flags)
        if not math.isfinite(total) or abs(total - meta['nativeTotal']) > 1:
            raise ValueError(f'Population mismatch: {total} vs {meta["nativeTotal"]}')
        index = dict(version=2, revision=revision, year=meta['year'], width=WIDTH, height=HEIGHT,
                     tile=TILE, total=total, tiles=tiles)
        (folder / 'index.json').write_text(json.dumps(index, separators=(',', ':')), encoding='utf8')
        folder.rename(destination)
        print(destination, len(tiles), 'tiles, people:', total, 'delta:', total-meta['nativeTotal'])


if __name__ == '__main__':
    main()
