"""DATA-025. Native GHS-POP display tiles, separate from ADM1 statistics."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from storage.field_sources import ARCHIVE, DATA
from storage.height_field_install import install

BASE = 'GHS_POP_E2025_GLOBE_R2023A_4326_'
SOURCE = ARCHIVE / 'GHSL' / 'R2023A'
GLOBAL = SOURCE / (BASE + '30ss_V1_0.zip')
GLOBAL_HASH = 'cec59a706722493bc670bb53503ce4a2f9b9850aab76dbf9f21fb94746d01195'
# SHA-256 of sorted "filename sha256\n" records from the JRC V1-0 tile set.
COLLECTION_HASH = '7e0eb6674bff6b27f5a356fbb1dbe127f07b0cf4537b39a926e0150ae7831b16'
URL = 'https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_POP_GLOBE_R2023A/'
DETAIL = Path('人口场/detail')
PATTERN = re.compile(BASE + r'3ss_V1_0_R(\d+)_C(\d+)\.zip')


def digest(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def encode(counts, north, seconds):
    """Zero is reserved for absent tiles. One is a measured empty cell."""
    edge = np.deg2rad(north - np.arange(counts.shape[0]+1) * seconds/3600)
    area = 6371.0088**2 * np.deg2rad(seconds/3600) * -np.diff(np.sin(edge))
    density = counts / np.maximum(area[:, None], 1e-10)
    return (1 + np.rint(254*np.log1p(density)/np.log(100001)).clip(0,254)).astype('uint8')


def save(folder, tiles, grid, x, y, pixels):
    name = f'{grid}-{x}-{y}'
    if grid == 3 and not pixels.any():
        tiles[name] = 'empty'
        return
    data = gzip.compress(pixels.tobytes(), compresslevel=1 if grid==3 else 3, mtime=0)
    key = hashlib.sha256(data).hexdigest()[:24]
    tiles[name] = key
    (folder / (key+('.f32.gz' if grid==3 else '.r8.gz'))).write_bytes(data)


def read(image, x, y, size):
    a = image.read(1, window=Window(x, y, size, size), boundless=y+size>image.height, fill_value=0)
    a[~np.isfinite(a) | (a < 0)] = 0
    return a


def date_line_strip(image):
    if image.width == 12000:
        return None
    a = image.read(1, window=Window(12000, 0, 20, 12000))
    a[~np.isfinite(a) | (a < 0)] = 0
    return a if a.any() else None


def eastern_neighbour(path, row):
    number = {2: 21, 3: 22}.get(row, row+1)
    name = BASE + f'3ss_V1_0_R{number}_C36.zip'
    neighbour = path.with_name(name)
    if not neighbour.exists():
        neighbour = SOURCE/name
    if neighbour.exists():
        with rasterio.open(f'zip://{neighbour.as_posix()}!{neighbour.stem}.tif') as image:
            return date_line_strip(image)


def generate(path, stage, meta):
    match = PATTERN.fullmatch(path.name)
    seconds = 3 if match else 30
    sha = digest(path)
    if not match and sha != GLOBAL_HASH:
        raise ValueError('Unexpected global population archive')
    url = URL + BASE + str(seconds) + 'ss/V1-0/' + ('tiles/' if match else '') + path.name
    with zipfile.ZipFile(path) as z, z.open(path.stem+'.tif') as src, (stage/'source.tif').open('wb') as dst:
        shutil.copyfileobj(src, dst, 1024*1024)
    folder = stage / DETAIL
    with rasterio.open(stage/'source.tif') as image:
        if image.crs.to_epsg()!=4326 or not np.allclose(image.res, seconds/3600) or not image.transform.is_rectilinear:
            raise ValueError('Unexpected raster projection')
        left, top = image.bounds.left, image.bounds.top
        total = 0.
        incoming = outgoing = duplicates = 0.
        if not match:
            if image.shape != (21384,43202):
                raise ValueError('Unexpected global raster extent')
            # Merge the two partial date-line cells into the last column.
            # Fiji has one identical nonzero cell on both sides of 180 degrees.
            first = image.read(1, window=Window(0, 0, 1, image.height))[:, 0]
            meta.update(west=left+image.res[0], north=top)
            for y in range(18):
                for x in range(36):
                    a = read(image, 1+1200*x, 1200*y, 1200)
                    if x == 35:
                        edge = first[1200*y:1200*(y+1)]
                        last = a[:len(edge), -1]
                        last += np.where((edge > 0) & (edge != last), edge, 0)
                    total += a.sum(dtype='f8')
                    save(folder, meta['tiles'], 30, x, y, encode(a, top-y*10, 30))
                    b = a.reshape(600,2,600,2).sum(axis=(1,3), dtype='f8')
                    save(folder, meta['tiles'], 60, x, y, encode(b, top-y*10, 60))
            ref = json.loads((DATA/'人口场/field.json').read_text(encoding='utf8'))['sourceTotal']
            if not np.isclose(total, ref, rtol=1e-6):
                raise ValueError(f'Population total mismatch {total} vs {ref}')
        else:
            # JRC names two date-line tiles R21/R22, although their actual
            # footprint is in the northern hemisphere. Trust the affine grid.
            row = round((meta['north']-top)/10)
            col = round((left+180)/10)
            if not (0 <= row < 18 and 0 <= col < 36 and image.height == 12000 and
                    image.width in ((12000,12020) if col==35 else (12000,))):
                raise ValueError('Unexpected 3 arc-second tile')
            # C36 extends 20 pixels past one world period. Some of these
            # cells on Fiji are populated and must be folded onto C1 once.
            extra = date_line_strip(image)
            if extra is not None:
                outgoing = float(extra.sum(dtype='f8'))
            strip = eastern_neighbour(path, row) if col == 0 else None
            if strip is not None:
                incoming = float(strip.sum(dtype='f8'))
            meta.setdefault('fineWest', left-col*10)
            if abs(left-meta['fineWest']-col*10)>1e-5 or abs(top-meta['north']+row*10)>1e-5:
                raise ValueError('Misaligned population tile')
            for y in range(5):
                for x in range(5):
                    a = read(image, x*2400, y*2400, 2400)
                    if strip is not None and x == 0:
                        left_edge = a[:, :20]
                        right_edge = strip[y*2400:(y+1)*2400]
                        overlap = (left_edge > 0) & (right_edge > 0)
                        if not np.allclose(left_edge[overlap], right_edge[overlap]):
                            raise ValueError('Conflicting population at the date line')
                        duplicates += float(right_edge[overlap].sum(dtype='f8'))
                        np.maximum(left_edge, right_edge, out=left_edge)
                    total += a.sum(dtype='f8')
                    # Sum residents before taking the logarithm at regional scale.
                    b = a.reshape(600,4,600,4).sum(axis=(1,3), dtype='f8')
                    save(folder, meta['tiles'], 12, col*5+x, row*5+y, encode(b, top-y*2, 12))
                    for i in range(2):
                        for j in range(2):
                            c = a[i*1200:(i+1)*1200, j*1200:(j+1)*1200]
                            save(folder, meta['tiles'], 3, col*10+x*2+j, row*10+y*2+i, c.astype('<f4', copy=False))
    meta['sources'][path.name] = dict(sha256=sha, url=url, people=float(total),
                                     west=left, north=top, seconds=seconds)
    if match and col in (0, 35):
        meta['sources'][path.name].update(incoming=incoming, outgoing=outgoing, duplicates=duplicates)
    print(path.name, sha, round(total), flush=True)


def import_tile(path, stage, meta):
    if not PATTERN.fullmatch(path.name):
        raise ValueError(path.name)
    target = SOURCE/path.name
    if target.exists() and digest(target)!=digest(path):
        raise ValueError('Archive already exists with different content')
    with tempfile.TemporaryDirectory(dir=stage) as tmp:
        work = Path(tmp)
        (work/DETAIL).mkdir(parents=True)
        part = dict(north=meta['north'], fineWest=-180.007916, tiles={}, sources={})
        generate(path, work, part)
        if not target.exists():
            shutil.copyfile(path, work/path.name)
            (work/path.name).rename(target)
        for tile in (work/DETAIL).iterdir():
            tile.replace(stage/DETAIL/tile.name)
        return part


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--add', type=Path, nargs='+', help='Validated JRC 3ss tile ZIP files to import')
    inputs.add_argument('--from-dir', type=Path, help='Import a complete JRC 3ss collection')
    args = parser.parse_args()
    dest = DATA / DETAIL
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as work:
        stage = Path(work)
        folder = stage / DETAIL
        folder.mkdir(parents=True)
        index = dest/'index.json'
        if (args.add or args.from_dir) and index.exists():
            meta = json.loads(index.read_text(encoding='utf8'))
            if meta.get('year')!=2025 or meta.get('version')!=1:
                raise ValueError('Incompatible population catalog')
        else:
            meta = dict(version=1, year=2025, tiles={}, sources={})
        if not args.add or '30-0-0' not in meta['tiles']:
            generate(GLOBAL, stage, meta)
        paths = args.add or sorted((args.from_dir or SOURCE).glob(BASE+'3ss_V1_0_R*_C*.zip'))
        if args.from_dir:
            if len(paths)!=348:
                raise ValueError('Expected 348 JRC 3ss archives')
            paths = [p for p in paths if meta['sources'].get(p.name,{}).get('seconds')!=3
                     or p.stem.endswith(('_C1', '_C36'))
                     or meta['sources'][p.name]['sha256']!=digest(p)]
        with ThreadPoolExecutor(max_workers=3) as pool:
            for part in pool.map(lambda p:import_tile(p, stage, meta), paths):
                meta['fineWest'] = part['fineWest']
                meta['tiles'].update(part['tiles'])
                meta['sources'].update(part['sources'])
        meta['nativeTotal'] = sum(v['people'] for k,v in meta['sources'].items() if PATTERN.fullmatch(k))
        meta['grid'] = dict(width=432000,height=216000,pixelsPerDegree=1200,tile=1200,
                            west=meta.get('fineWest'), north=meta['north'],
                            encoding='f32-le',units='people',crs='EPSG:4326')
        if not args.add:
            manifest = hashlib.sha256()
            for name, src in sorted(meta['sources'].items()):
                if PATTERN.fullmatch(name):
                    manifest.update(f"{name} {src['sha256']}\n".encode('ascii'))
            if manifest.hexdigest() != COLLECTION_HASH:
                raise ValueError('Unexpected GHS-POP 3ss archive inventory or content')
            balance = sum(v.get('incoming',0)-v.get('outgoing',0) for v in meta['sources'].values())
            if abs(balance) > 1e-6:
                raise ValueError('Incomplete date-line population coverage')
            reference = meta['sources'][GLOBAL.name]['people']
            if (len(meta['sources']) != 349 or len(meta['tiles']) != 44796
                    or abs(meta['nativeTotal'] - reference) > .001):
                raise ValueError('Incomplete world population coverage')
        (folder/'index.json').write_text(json.dumps(meta, sort_keys=True), encoding='utf8')
        install(stage, DATA, [p.relative_to(stage) for p in folder.glob('*.gz')]+[DETAIL/'index.json'])
        print('Population tiles:', len(meta['tiles']))
    from storage.field_store import catalog, sync
    if catalog(DATA).is_file():
        sync(DATA)
        # Retire only the new staging files after activation and complete read-back.
        from storage.field_sources import FieldPath
        for p in Path(dest).glob('*.gz'):
            if p.is_file() and not p.is_symlink() and p.read_bytes()==FieldPath(p).read_bytes():
                p.unlink()


if __name__ == '__main__':
    main()
