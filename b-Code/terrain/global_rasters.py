"""Native global raster sources and European overlap blending."""
import hashlib
import json
import math
from pathlib import Path
import struct
import zipfile

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter

from storage.field_sources import DATA, EUROPE_INPUTS, EUROSTAT_GDP, GHSL, SENTINEL
from storage.field_store import GRID
from storage.shapefile_zip import read_shapefile_zip
from terrain.europe_grid import LONGITUDE, LATITUDE
from terrain.landcover import AXIS_LOOKUP, mosaic
from water.water_sources import LAND, ensure_archive

EU_LON0, EU_LON1 = LONGITUDE
EU_LAT0, EU_LAT1 = LATITUDE
W, H = GRID['width'], GRID['height']
R_EARTH = 6378137.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def build_global_coast_sdf() -> tuple[np.ndarray, np.ndarray]:
    """Rasterize ne_10m_land.zip into (land_mask_bool, signed_dist_km_f32) of shape (H, W)."""
    print('Building global land mask & coastline SDF from ne_10m_land.zip...')
    land_zip = ensure_archive(LAND)
    features = read_shapefile_zip(land_zip)

    sw, sh = W, H
    # Separate outer rings (CW -> negative shoelace area) and holes (CCW -> positive area)
    outers = []
    holes = []
    for _rec, _stype, parts in features:
        for ring in parts:
            if len(ring) < 3:
                continue
            x = ring[:, 0]
            y = ring[:, 1]
            area2 = float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
            px = (x + 180.0) / 360.0 * sw
            py = (90.0 - y) / 180.0 * sh
            poly = list(zip(px.tolist(), py.tolist()))
            if area2 <= 0.0:
                outers.append(poly)
            else:
                holes.append(poly)

    img = Image.new('L', (sw, sh), 0)
    draw = ImageDraw.Draw(img)
    for poly in outers:
        draw.polygon(poly, fill=255)
    for poly in holes:
        draw.polygon(poly, fill=0)

    land = np.asarray(img) >= 128
    sdf = np.empty((H, W), np.float32)
    pad = 64
    km_per_px = 2 * math.pi * R_EARTH / (1000 * W)
    for y in range(0, H, 256):
        rows = np.clip(np.arange(y-pad, y+256+pad), 0, H-1)
        for x in range(0, W, 256):
            cols = np.arange(x-pad, x+256+pad) % W
            mask = land[np.ix_(rows, cols)]
            core = mask[pad:-pad, pad:-pad]
            block = sdf[y:y+256, x:x+256]
            if mask.all() or not mask.any():
                block[:] = (1 if core[0,0] else -1) * pad * km_per_px
            else:
                sign = np.where(core, 1, -1)
                distance = distance_transform_edt(mask)[pad:-pad, pad:-pad]
                distance += distance_transform_edt(~mask)[pad:-pad, pad:-pad]
                block[:] = sign * np.minimum(distance - .5, pad) * km_per_px
    return land, sdf


def blend_europe(field, name):
    """Reproject only the overlapping EPSG:3857 strip and feather its edges."""
    path = EUROPE_INPUTS / f'europe{name}.grid'
    with path.open('rb') as stream:
        gw, gh, x0, y0, x1, y1 = struct.unpack('<II4d', stream.read(40))
    source = np.memmap(path, mode='r', offset=40, dtype='<f4', shape=(gh, gw))
    lon = (np.arange(W) + .5) * 360 / W - 180
    lat = 90 - (np.arange(H) + .5) * 180 / H
    x = R_EARTH * np.radians(lon)
    y = R_EARTH * np.arcsinh(np.tan(np.radians(lat)))
    cols = np.flatnonzero((x >= x0) & (x <= x1))
    rows = np.flatnonzero((y >= y0) & (y <= y1))
    u = (x[cols] - x0) * (gw - 1) / (x1 - x0)
    ix = np.minimum(u.astype(int), gw - 2)
    fx = (u - ix).astype(np.float32)
    dx = np.minimum(lon[cols] - EU_LON0, EU_LON1 - lon[cols])
    for row in rows:
        v = (y1 - y[row]) * (gh - 1) / (y1 - y0)
        iy = min(int(v), gh - 2)
        fy = np.float32(v - iy)
        values = ((source[iy, ix] * (1 - fx) + source[iy, ix + 1] * fx) * (1 - fy) +
                  (source[iy + 1, ix] * (1 - fx) + source[iy + 1, ix + 1] * fx) * fy)
        dy = min(lat[row] - EU_LAT0, EU_LAT1 - lat[row])
        weight = np.clip(np.minimum(dx, dy) / 2.5, 0, 1).astype(np.float32)
        weight *= weight * (3 - 2 * weight)
        field[row, cols] += weight * (values - field[row, cols])


def build_global_landscape(land):
    print('Building global Sentinel-2 2024 land cover...', flush=True)
    prefix = f'sentinel2-global-2024-{W}'
    classes, sources = mosaic(SENTINEL, lambda y, x: f'{prefix}-{y}-{x}.tif',
                              W, H, (-180, -90, 180, 90), 4326)
    # Use the same observation-scale categorical-to-continuous reconstruction
    # as the Europe grids. Raw classes remain available in the source tiles.
    for source in sources:
        source['file'] = (SENTINEL / Path(source['file']).name).relative_to(DATA).as_posix()
    landscape = AXIS_LOOKUP[classes]
    del classes
    gaussian_filter(landscape, sigma=1.35, mode=('nearest', 'wrap'), output=landscape)
    landscape[~land] = AXIS_LOOKUP[1]
    blend_europe(landscape, '-landscape')
    return landscape, sources


def pool_built_surface(path):
    """Pool every GHSL source cell using its GeoTIFF pixel-center coordinates."""
    result = np.zeros((H, W), np.float32)
    # The global GHSL TIFF exceeds Pillow's default pixel limit.
    with zipfile.ZipFile(path) as archive:
        name = next(name for name in archive.namelist() if name.lower().endswith('.tif'))
        with archive.open(name) as stream:
            limit = Image.MAX_IMAGE_PIXELS
            try:
                Image.MAX_IMAGE_PIXELS = None
                image = Image.open(stream)
            finally:
                Image.MAX_IMAGE_PIXELS = limit
            with image:
                return pool_image(image, result)


def pool_image(image, result):
    gw, gh = image.size
    dx, dy, _ = image.tag_v2[33550]
    _, _, _, west, north, _ = image.tag_v2[33922]
    x_edges = np.clip(np.ceil((np.linspace(-180, 180, W + 1) - west) / dx - .5), 0, gw).astype(int)
    y_edges = np.clip(np.ceil((north - np.linspace(90, -90, H + 1)) / dy - .5), 0, gh).astype(int)
    rows = np.flatnonzero(np.diff(y_edges))
    for start in range(0, len(rows), 64):
        first, last = rows[start], rows[min(start + 63, len(rows) - 1)] + 1
        sy = y_edges[first:last + 1] - y_edges[first]
        block = np.array(image.crop((x_edges[0], y_edges[first], x_edges[-1], y_edges[last])), dtype=np.float32)
        block[(block < 0) | (block >= 1e7)] = 0
        sx = x_edges - x_edges[0]
        sums = np.add.reduceat(np.add.reduceat(block, sx[:-1], axis=1), sy[:-1], axis=0)
        result[first:last] = sums / (np.diff(sy)[:, None] * np.diff(sx))
    np.log1p(result, out=result)
    result /= math.log1p(550000)
    return np.clip(result, 0, 1, out=result)


def build_gdp_grid(countries, nuts, gdp_data):
    from terrain.prepare_europe_economy import parse_eurostat_jsonstat as parse_gdp
    canvas = Image.new('I', (W, H), 10000)
    draw = ImageDraw.Draw(canvas)

    def polygon(rings, score):
        coords = [list(zip((ring[:, 0] + 180) * W / 360 - .5,
                           (90 - ring[:, 1]) * H / 180 - .5)) for ring in rings]
        points = np.concatenate(coords)
        left, top = np.maximum(np.floor(points.min(axis=0)).astype(int), 0)
        right, bottom = np.minimum(np.ceil(points.max(axis=0)).astype(int) + 1, [W, H])
        if right <= left or bottom <= top:
            return
        mask = Image.new('1', (right - left, bottom - top))
        part = ImageDraw.Draw(mask)
        for index, ring in enumerate(coords):
            part.polygon([(x - left, y - top) for x, y in ring], fill=int(index == 0))
        canvas.paste(round(score * 10000), (left, top, right, bottom), mask)

    def score(value, maximum):
        return np.clip(math.log1p(value) / math.log1p(36000 * 2.2), .25, maximum)

    for properties, _, rings in read_shapefile_zip(countries):
        gdp, pop = properties.get('GDP_MD', 0), properties.get('POP_EST', 0)
        if gdp <= 0 or pop <= 0:
            continue
        group = []
        for ring in rings:
            x, y = ring.T
            clockwise = np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)) < 0
            if clockwise and group:
                polygon(group, score(gdp * 1e6 / pop, 1.35))
                group = []
            group.append(ring)
        if group:
            polygon(group, score(gdp * 1e6 / pop, 1.35))

    regional_gdp = parse_gdp(gdp_data)
    for feature in json.loads(nuts.read_text(encoding='utf8'))['features']:
        value = regional_gdp.get(feature['properties'].get('NUTS_ID') or feature['properties'].get('id'))
        if not value:
            continue
        geometry = feature['geometry']
        polygons = [geometry['coordinates']] if geometry['type'] == 'Polygon' else geometry['coordinates']
        for rings in polygons:
            polygon([np.asarray(ring) for ring in rings], score(value, 1.45))
    result = np.asarray(canvas, dtype=np.float32)
    result /= 10000
    return result


def build_global_economy(land, staging):
    print('Combining GHSL built-up area, metropolitan density and GDP...', flush=True)
    ghsl = GHSL
    countries = DATA / 'BoundaryExperiment' / 'original' / 'countries.zip'
    nuts = DATA / 'BoundaryLibrary' / 'original' / 'nuts3-2024.geojson'
    gdp_data = EUROSTAT_GDP
    local = pool_built_surface(ghsl)
    gdp = build_gdp_grid(countries, nuts, gdp_data)
    economy = np.memmap(staging / 'economy-work.tmp', dtype='<f4', mode='w+', shape=(H,W))
    for y in range(0, H, 128):
        end = min(H, y + 128)
        start_pad, end_pad = max(0,y-56), min(H,end+56)
        values = local[start_pad:end_pad]
        scale = W / 8192
        mode = ('nearest', 'wrap')
        metro = .6 * gaussian_filter(values, 1.2*scale, mode=mode) + .4 * gaussian_filter(values, 3.5*scale, mode=mode)
        core = slice(y-start_pad,end-start_pad)
        factor = gdp[y:end]
        economy[y:end] = np.power(np.clip(.72 * values[core] * factor + .28 * np.clip(metro[core] * factor, 0, 1), 0, 1), .78)
    blend_europe(economy, '-economy')
    economy[~land] = 0
    sources = [{'file': p.relative_to(DATA).as_posix(), 'sha256': sha256_file(p)}
               for p in (ghsl, countries, nuts, gdp_data)]
    return economy, sources
