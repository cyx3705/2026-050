"""DATA-019. Sparse 2025 urban-centre cells and place names for arbitrary borders."""
import json
import shutil
import struct
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from storage.operator_library import operators
from storage.field_sources import native_array, ARCHIVE, BUILD
import rasterio
import shapefile
from scipy.spatial import cKDTree

from storage.height_field_install import install

from demographics.build_population import archive
from terrain.build_global_fields import W, H, TILE, digest, write_json
SMOD = ARCHIVE / 'GHSL/R2023A/GHS_SMOD_E2025_GLOBE_R2023A_4326_30ss_V2_0.zip'
PLACES = ARCHIVE / 'NaturalEarth/5.1.2/ne_10m_populated_places.zip'
MINOR = BUILD / '城市场/minor-cities.bin'
STEP = 360 / W


def urban_cells(image):
    dx, dy = image.res
    if not np.allclose([dx, dy], [1/120, 1/120]) or image.crs.to_epsg() != 4326:
        raise ValueError('Unexpected GHS-SMOD geometry')
    # Class 30 only. Sample the category at the centre of each population cell.
    xs = np.floor(((np.arange(W)+.5)*STEP-180-image.bounds.left)/dx).astype(int)
    ys = np.floor((image.bounds.top-90+(np.arange(H)+.5)*STEP)/dy).astype(int)
    for j in range(0, H, TILE):
        rows = ys[j:j+TILE]
        valid = np.flatnonzero((rows >= 0) & (rows < image.height))
        if not len(valid):
            continue
        start = int(rows[valid[0]])
        band = image.read(1, window=((start, int(rows[valid[-1]])+1), (0, image.width)))
        y, x = np.nonzero(band[np.ix_(rows[valid]-start, xs)] == 30)
        yield (j + valid[y])*W + x


def places():
    with shapefile.Reader(str(PLACES)) as reader:
        for item in reader.iterShapeRecords():
            r = item.record
            yield (*item.shape.points[0], r.NAME_ZH or r.NAME, r.POP_MAX or 0, True)
    with MINOR.open('rb') as f:
        magic, version, count = struct.unpack('<4sII', f.read(12))
        if (magic, version) != (b'NMCT', 1):
            raise ValueError('Unexpected minor city format')
        for _ in range(count):
            lon, lat, size, flags, length = struct.unpack('<ffIBB', f.read(14))
            name = f.read(length).decode('utf8')
            if not flags & 2:  # Natural Earth already supplied the translated name.
                yield lon, lat, name, size, False


def sphere(lon, lat):
    x, y = np.radians(lon), np.radians(lat)
    return np.column_stack((np.cos(x)*np.cos(y), np.sin(x)*np.cos(y), np.sin(y))) * 6371


def anchors(cells):
    y, x = np.divmod(cells, W)
    tree = cKDTree(sphere((x+.5)*STEP-180, 90-(y+.5)*STEP))
    candidates = sorted(places(), key=lambda p: (p[4], p[3]), reverse=True)
    distances, indices = tree.query(sphere(*np.array([p[:2] for p in candidates]).T))
    # Older place sizes only break naming ties. They never enter the population sum.
    return [[int(cells[i]), name, round(lon, 5), round(lat, 5), int(size) if major else 0]
            for (lon, lat, name, size, major), distance, i in zip(candidates, distances, indices)
            if name and distance <= 5]


def build():
    sources = [
        archive(SMOD, 'https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_SMOD_GLOBE_R2023A/GHS_SMOD_E2025_GLOBE_R2023A_4326_30ss/V2-0/'+SMOD.name,
                '0d6563b43d00187d8cfaf9c4c08460a4a2f4dc31c07a1efd12019bf5bad0dada',
                'GHS-SMOD R2023A E2025 v2', 'European Commission JRC, https://human-settlement.emergency.copernicus.eu/ghs_smod2023.php'),
        archive(PLACES, 'https://naturalearth.s3.amazonaws.com/10m_cultural/'+PLACES.name,
                'cd149186f03d2603e0410da399b980a4357d0ac32d3a2305a49ed3dffcc41d7b',
                '5.1.2', 'Natural Earth Populated Places, public domain'),
        dict(file='城市场/minor-cities.bin', sha256=digest(MINOR), attribution='© OpenStreetMap contributors, ODbL'),
    ]
    population = BUILD/'人口密度场'
    meta = json.loads((population/'field.json').read_text(encoding='utf8'))
    if (meta['year'], meta['width'], meta['height'], meta['tile'], meta['channels']) != (2025, W, H, TILE, ['populationDensity', 'admin1']):
        raise ValueError('Build the 2025 population field first')
    output = Path('城市场/urban-2025.bin')
    with tempfile.TemporaryDirectory(dir=BUILD) as work:
        stage = Path(work)
        with zipfile.ZipFile(SMOD) as z:
            tif = next(n for n in z.namelist() if n.endswith('.tif'))
            with z.open(tif) as src, (stage/'urban.tif').open('wb') as dst:
                shutil.copyfileobj(src, dst)
        with rasterio.open(stage/'urban.tif') as image:
            cells = np.concatenate(list(urban_cells(image))).astype('<u4')
        tiles = native_array(population/'tiles.bin', dtype='<f4', mode='r', shape=(H//TILE, W//TILE, TILE, TILE, 2))
        y, x = np.divmod(cells, W)
        counts = operators().urban_residents(tiles[y//TILE, x//TILE, y%TILE, x%TILE, 0], y, 360/W)
        if not len(cells) or np.any(cells[1:] <= cells[:-1]) or np.any(counts < 0) or not np.isfinite(counts).all():
            raise ValueError('Invalid urban population cells')
        names = anchors(cells)
        (stage/output.parent).mkdir()
        with (stage/output).open('wb') as f:
            cells.tofile(f)
            counts.tofile(f)
        sources.append(dict(file='人口密度场/field.json', sha256=digest(population/'field.json'), attribution='GHS-POP R2023A E2025'))
        info = dict(year=2025, width=W, height=H, count=len(cells), sha256=digest(stage/output), names=names, sources=sources)
        write_json(stage/output.with_suffix('.json'), info)
        install(stage, BUILD, [output, output.with_suffix('.json')])
        print(f'{len(cells)} urban cells, {len(names)} name anchors, {counts.sum(dtype="f8"):.0f} people')


if __name__ == '__main__':
    build()
