"""Native global raster sources and European overlap blending."""
import hashlib
import math
from pathlib import Path
import struct

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter

from storage.field_sources import DATA, EUROPE_INPUTS, SENTINEL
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
