"""Native global raster sources and European overlap blending."""
from pathlib import Path
import struct

import numpy as np
from scipy.ndimage import gaussian_filter

from storage.field_sources import DATA, EUROPE_INPUTS, SENTINEL
from storage.field_store import GRID
from terrain.europe_grid import LONGITUDE, LATITUDE
from terrain.landcover import AXIS_LOOKUP, mosaic

EU_LON0, EU_LON1 = LONGITUDE
EU_LAT0, EU_LAT1 = LATITUDE
W, H = GRID['width'], GRID['height']
R_EARTH = 6378137.0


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


def build_global_landscape():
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
    blend_europe(landscape, '-landscape')
    import cupy as cp
    from storage.compile_display import exterior_land
    from storage.field_sources import COAST_RINGS
    land=exterior_land(COAST_RINGS.read_bytes())
    landscape=cp.asnumpy(cp.where(land,cp.asarray(landscape),np.float32(AXIS_LOOKUP[1])))
    return landscape, sources
