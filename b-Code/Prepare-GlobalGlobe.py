"""Build the observed global elevation, land-cover, economy and coastline atlas."""

from __future__ import annotations

import concurrent.futures
import datetime
import hashlib
import io
import json
import math
import runpy
import struct
import time
import urllib.request
import zipfile
from water_sources import LAND
from field_sources import TERRARIUM, SENTINEL, GHSL, EUROSTAT_GDP, CITY_PLACES
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter

from landcover import AXIS_LOOKUP, mosaic

Image.MAX_IMAGE_PIXELS = None

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'b-Data'
OUT = DATA / 'GlobalGlobe'

# Keep the equirectangular atlas within WebGL2's guaranteed 8192 texture edge
# while matching the requested global 2:1 sampling density.
# The current atlas remains the validated coarse global fallback until the
# tiled z7 source and GPU tile cache are implemented together.
W = 8192
H = 4096
R_EARTH = 6378137.0
MERC_MAX = math.pi * R_EARTH

# EuropeMediterranean geographic domain (from b-Data/EuropeMediterranean/dataset.json)
EU_LON0, EU_LON1 = -33.75, 56.25
EU_LAT0, EU_LAT1 = 21.9430455, 74.0195433


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_shapefile_zip(zip_path: Path):
    """Pure-Python ESRI Shapefile (.shp + .dbf) reader supporting Point/PolyLine/Polygon."""
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        shp_name = next(n for n in names if n.lower().endswith('.shp'))
        dbf_name = next(n for n in names if n.lower().endswith('.dbf'))
        shp = zf.read(shp_name)
        dbf = zf.read(dbf_name)

    # Parse DBF header
    nrec = struct.unpack_from('<I', dbf, 4)[0]
    hlen = struct.unpack_from('<H', dbf, 8)[0]
    rlen = struct.unpack_from('<H', dbf, 10)[0]
    fields = []
    pos = 32
    while pos < hlen - 1 and dbf[pos] != 0x0D:
        fname = dbf[pos:pos + 11].split(b'\x00')[0].decode('latin1').strip()
        ftype = chr(dbf[pos + 11])
        flen = dbf[pos + 16]
        fields.append((fname, ftype, flen))
        pos += 32

    records = []
    for i in range(nrec):
        off = hlen + i * rlen + 1  # skip deletion flag
        rec = {}
        for fname, ftype, flen in fields:
            raw = dbf[off:off + flen]
            off += flen
            try:
                s = raw.decode('utf-8').strip()
            except UnicodeDecodeError:
                s = raw.decode('latin1', errors='replace').strip()
            if ftype in ('N', 'F'):
                if not s:
                    rec[fname] = 0.0
                else:
                    try:
                        rec[fname] = float(s)
                    except ValueError:
                        rec[fname] = 0.0
            else:
                rec[fname] = s
        records.append(rec)

    # Parse SHP records
    spos = 100
    slen = len(shp)
    idx = 0
    out = []
    while spos + 8 <= slen:
        _rec_no, content_words = struct.unpack_from('>II', shp, spos)
        spos += 8
        content_bytes = content_words * 2
        next_pos = spos + content_bytes
        rec = records[idx] if idx < len(records) else {}
        idx += 1
        if content_bytes < 4:
            spos = next_pos
            continue
        stype = struct.unpack_from('<I', shp, spos)[0]
        if stype == 0:
            spos = next_pos
            continue
        if stype in (1, 11, 21):  # Point
            x, y = struct.unpack_from('<dd', shp, spos + 4)
            out.append((rec, stype, [np.array([[x, y]], dtype=np.float64)]))
        elif stype in (3, 5, 13, 15, 23, 25):  # PolyLine / Polygon
            nparts, npts = struct.unpack_from('<II', shp, spos + 36)
            parts = list(struct.unpack_from(f'<{nparts}I', shp, spos + 44))
            pts_off = spos + 44 + 4 * nparts
            pts = np.frombuffer(shp, dtype='<f8', count=npts * 2, offset=pts_off).reshape(npts, 2)
            parts.append(npts)
            part_arrays = [pts[parts[k]:parts[k + 1]] for k in range(nparts) if parts[k + 1] > parts[k]]
            out.append((rec, stype, part_arrays))
        spos = next_pos
    return out


def douglas_peucker(pts: np.ndarray, tol: float) -> np.ndarray:
    """Fast iterative Douglas-Peucker simplification for (N, 2) lon/lat polylines."""
    n = len(pts)
    if n <= 2:
        return pts
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    tol2 = tol * tol
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        p0, p1 = pts[a], pts[b]
        v = p1 - p0
        v2 = float(v[0] * v[0] + v[1] * v[1])
        seg = pts[a + 1:b]
        if v2 < 1e-18:
            d2 = np.sum((seg - p0) ** 2, axis=1)
        else:
            t = np.clip(((seg[:, 0] - p0[0]) * v[0] + (seg[:, 1] - p0[1]) * v[1]) / v2, 0.0, 1.0)
            dx = seg[:, 0] - (p0[0] + t * v[0])
            dy = seg[:, 1] - (p0[1] + t * v[1])
            d2 = dx * dx + dy * dy
        rel_idx = int(np.argmax(d2))
        if d2[rel_idx] > tol2:
            mid = a + 1 + rel_idx
            keep[mid] = True
            stack.append((a, mid))
            stack.append((mid, b))
    return pts[keep]


def build_global_coast_sdf() -> tuple[np.ndarray, np.ndarray]:
    """Rasterize ne_10m_land.zip into (land_mask_bool, signed_dist_km_f32) of shape (H, W)."""
    print('1/6 Building global land mask & coastline SDF from ne_10m_land.zip...')
    land_zip = LAND
    features = read_shapefile_zip(land_zip)

    ss = 2 if W <= 8192 else 1
    sw, sh = W * ss, H * ss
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

    if ss == 1:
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

    # Downsample to (H, W) with fractional coverage >= 0.5 -> crisp land mask
    arr_hi = np.asarray(img).reshape(H, ss, W, ss).sum(axis=(1, 3), dtype=np.uint16).astype(np.float32) / (255 * ss * ss)
    land = arr_hi >= 0.5

    # Horizontal wraparound padding for seamless +-180 antimeridian SDF
    pad = 96
    land_pad = np.concatenate([land[:, -pad:], land, land[:, :pad]], axis=1)
    d_in = distance_transform_edt(land_pad)[:, pad:-pad].astype(np.float32)
    d_out = distance_transform_edt(~land_pad)[:, pad:-pad].astype(np.float32)
    # Approximate km per pixel at equator (~19.56 km at W=2048); store signed km (+land, -sea)
    km_per_px = (2.0 * math.pi * R_EARTH / 1000.0) / W
    sdf = (d_in - d_out) * km_per_px
    # Subpixel refinement right at the coastline using arr_hi coverage
    border_band = (arr_hi > 0.0) & (arr_hi < 1.0)
    sdf = np.where(border_band, (arr_hi - 0.5) * km_per_px, sdf)
    print(f'  Land coverage: {land.mean() * 100:.2f}%, SDF range: [{sdf.min():.1f}, {sdf.max():.1f}] km')
    return land, sdf.astype(np.float32)


def blend_europe(field, name):
    """Reproject only the overlapping EPSG:3857 strip and feather its edges."""
    path = DATA / 'EuropeMediterranean' / 'higher-resolution' / f'europe{name}.grid'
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

def fetch_terrarium_z5() -> tuple[np.ndarray, list[dict]]:
    """Fetch the 1024 public Mapzen Terrarium z5 tiles with local cache."""
    TERRARIUM.mkdir(parents=True, exist_ok=True)
    z = 5
    n = 1 << z
    tasks = [(z, x, y) for y in range(n) for x in range(n)]

    def fetch_one(task):
        zz, tx, ty = task
        fname = f'terrarium-{zz}-{tx}-{ty}.png'
        path = TERRARIUM / fname
        url = f'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{zz}/{tx}/{ty}.png'
        for attempt in range(3):
            try:
                if path.exists() and path.stat().st_size > 100:
                    data = path.read_bytes()
                else:
                    req = urllib.request.Request(url, headers={'User-Agent': 'Nomos-GlobalGlobe/1.0'})
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        data = resp.read()
                im = Image.open(io.BytesIO(data)).convert('RGB')
                im.load()
                if im.size != (256, 256):
                    raise RuntimeError('Unexpected tile size')
                if not path.exists():
                    temp = path.with_suffix(".tmp")
                    temp.write_bytes(data)
                    temp.replace(path)
                a = np.asarray(im, dtype=np.float32)
                elev = a[:, :, 0] * 256.0 + a[:, :, 1] + a[:, :, 2] / 256.0 - 32768.0
                return tx, ty, elev, {'file': path.relative_to(DATA).as_posix(), 'url': url, 'sha256': sha256_bytes(data)}
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(0.6 * (attempt + 1))

    mosaic = np.empty((n * 256, n * 256), dtype=np.float32)
    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for tx, ty, tile, rec in pool.map(fetch_one, tasks):
            mosaic[ty * 256:(ty + 1) * 256, tx * 256:(tx + 1) * 256] = tile
            records.append(rec)
    return mosaic, records


def build_global_height():
    print('2/6 Building elevation and bathymetry from Terrarium z5...', flush=True)
    tiles, sources = fetch_terrarium_z5()
    lats = 90 - (np.arange(H) + .5) * 180 / H
    # Mercator stops at 85.05 degrees. Extend the last observed rows to the poles.
    merc = np.arcsinh(np.tan(np.radians(np.clip(lats, -85.05112878, 85.05112878))))
    v = np.clip((1 - merc / math.pi) * W / 2 - .5, 0, W - 1)
    elev = np.empty((H, W), np.float32)
    for row, pos in enumerate(v):
        i = int(pos)
        fraction = np.float32(pos - i)
        elev[row] = tiles[i] * (1 - fraction) + tiles[min(i + 1, W - 1)] * fraction
    blend_europe(elev, '')
    return elev, sources


def quantize_unit(field):
    return np.rint(field * 255).astype(np.uint8)


def build_global_landscape(land):
    print('3/6 Building global Sentinel-2 2024 land cover...', flush=True)
    prefix = 'sentinel2-global-2024' if W == 8192 else f'sentinel2-global-2024-{W}'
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
    return (quantize_unit(landscape) if W <= 8192 else landscape), sources


def pool_built_surface(path):
    """Pool every GHSL source cell using its GeoTIFF pixel-center coordinates."""
    result = np.zeros((H, W), np.float32)
    with zipfile.ZipFile(path) as archive:
        name = next(name for name in archive.namelist() if name.lower().endswith('.tif'))
        with archive.open(name) as stream, Image.open(stream) as image:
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
    parse_gdp = runpy.run_path(str(ROOT / 'b-Code' / 'Prepare-EuropeEconomy.py'))['parse_eurostat_jsonstat']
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


def build_global_economy(land):
    print('4/6 Combining GHSL built-up area, metropolitan density and GDP...', flush=True)
    ghsl = GHSL
    countries = DATA / 'BoundaryExperiment' / 'original' / 'countries.zip'
    nuts = DATA / 'BoundaryLibrary' / 'original' / 'nuts3-2024.geojson'
    gdp_data = EUROSTAT_GDP
    local = pool_built_surface(ghsl)
    gdp = build_gdp_grid(countries, nuts, gdp_data)
    economy = local if W <= 8192 else np.memmap(OUT / 'economy-work.tmp', dtype='<f4', mode='w+', shape=(H,W))
    for y in range(0, H, 128) if W > 8192 else [0]:
        end = min(H, y + 128) if W > 8192 else H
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
    return (quantize_unit(economy) if W <= 8192 else economy), sources

def inside_europe_core(lon: float, lat: float, margin: float = 0.8) -> bool:
    return (EU_LON0 + margin <= lon <= EU_LON1 - margin) and (EU_LAT0 + margin <= lat <= EU_LAT1 - margin)


def build_global_borders() -> tuple[np.ndarray, int]:
    print('5/6 Extracting global coarse borders & major rivers...')
    zpath = DATA / 'ModernBorders' / 'original' / 'ne_10m_admin_0_boundary_lines_land.zip'
    feats = read_shapefile_zip(zpath)
    rows = []
    for rec, _stype, parts in feats:
        cls = str(rec.get('FEATURECLA', '') or rec.get('TYPE', ''))
        disputed = 1.0 if any(k in cls.lower() for k in ('disput', 'indefinite', 'line of control', 'claim')) else 0.0
        for pts in parts:
            if len(pts) < 2:
                continue
            simp = douglas_peucker(pts, tol=0.035)
            for i in range(1, len(simp)):
                a, b = simp[i - 1], simp[i]
                # Skip antimeridian wrap jumps
                if abs(a[0] - b[0]) > 180.0:
                    continue
                # Skip segments fully inside Europe high-res border area (avoid double stroke)
                if inside_europe_core(a[0], a[1], 1.0) and inside_europe_core(b[0], b[1], 1.0):
                    continue
                rows.append((
                    math.radians(a[0]), math.radians(a[1]),
                    math.radians(b[0]), math.radians(b[1]),
                    disputed,
                ))
    arr = np.asarray(rows, dtype=np.float32)
    print(f'  Global coarse border segments (outside Europe core): {len(arr)}')
    return arr, len(arr)


def build_global_rivers() -> tuple[np.ndarray, int]:
    zpath = DATA / 'BoundaryLibrary' / 'original' / 'rivers.zip'
    feats = read_shapefile_zip(zpath)
    rows = []
    for rec, _stype, parts in feats:
        srank = float(rec.get('scalerank', 9))
        if srank > 7.0:
            continue
        fcla = str(rec.get('featurecla', '')).lower()
        if 'lake' in fcla:
            continue
        width_weight = max(0.35, min(1.6, 1.55 - 0.16 * srank))
        for pts in parts:
            if len(pts) < 2:
                continue
            simp = douglas_peucker(pts, tol=0.04)
            for i in range(1, len(simp)):
                a, b = simp[i - 1], simp[i]
                if abs(a[0] - b[0]) > 180.0:
                    continue
                if inside_europe_core(a[0], a[1], 1.0) and inside_europe_core(b[0], b[1], 1.0):
                    continue
                rows.append((
                    math.radians(a[0]), math.radians(a[1]),
                    math.radians(b[0]), math.radians(b[1]),
                    width_weight,
                ))
    arr = np.asarray(rows, dtype=np.float32)
    print(f'  Global coarse river segments (outside Europe core): {len(arr)}')
    return arr, len(arr)


def build_global_cities() -> tuple[list[dict], list[dict]]:
    print('6/6 Extracting global major cities from ne_10m_populated_places_simple.zip...')
    zpath = CITY_PLACES
    feats = read_shapefile_zip(zpath)
    all_cities = []
    global_only = []
    for rec, _stype, parts in feats:
        if not parts:
            continue
        lon = float(parts[0][0, 0])
        lat = float(parts[0][0, 1])
        name = str(rec.get('name', '') or rec.get('nameascii', '')).strip()
        if not name:
            continue
        adm0_a3 = str(rec.get('adm0_a3', '') or '').strip().upper()
        featurecla = str(rec.get('featurecla', '') or '').strip()
        cap = int(round(float(rec.get('adm0cap', 0)))) == 1
        # Standard Chinese cartography: Taipei is a provincial capital, not a national capital.
        if adm0_a3 == 'TWN' or name == 'Taipei':
            cap = False
        provincial = (name == 'Taipei') or (
            adm0_a3 == 'CHN'
            and featurecla == 'Admin-1 capital'
            and name not in ('Zhaotang', 'Fushun')
        )
        mega = int(round(float(rec.get('megacity', 0)))) == 1
        pop = int(round(float(rec.get('pop_max', 0))))
        entry = {'name': name, 'lon': round(lon, 4), 'lat': round(lat, 4), 'capital': cap, 'pop': pop}
        if provincial:
            entry['provincial'] = True
        all_cities.append(entry)
        # Keep world capitals & major global cities outside Europe high-res city coverage
        if (cap or mega or pop >= 550000) and not inside_europe_core(lon, lat, 0.2):
            global_only.append(entry)
    global_only.sort(key=lambda c: (1 if c['capital'] else 0, c['pop']), reverse=True)
    print(f'  Global cities outside Europe: {len(global_only)} (scanned {len(all_cities)} total)')
    return global_only, all_cities


def write_bin_grid(path: Path, arr: np.ndarray):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        f.write(struct.pack('<II', arr.shape[1], arr.shape[0]))
        arr.tofile(f)
    tmp.replace(path)


def write_bin_segments(path: Path, arr: np.ndarray):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        f.write(struct.pack('<I', len(arr)))
        arr.astype(np.float32).tofile(f)
    tmp.replace(path)


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)

    land, sdf = build_global_coast_sdf()
    elev, terrarium_sources = build_global_height()
    landscape_u8, landcover_sources = build_global_landscape(land)
    global_cities, _ = build_global_cities()
    economy_u8, economy_sources = build_global_economy(land)
    borders, border_count = build_global_borders()

    write_bin_grid(OUT / 'global-coast-sdf.bin', sdf)
    write_bin_grid(OUT / 'global-height.bin', elev)
    write_bin_grid(OUT / 'global-landscape.bin', landscape_u8)
    write_bin_grid(OUT / 'global-economy.bin', economy_u8)
    write_bin_segments(OUT / 'global-borders.bin', borders)
    (OUT / 'global-cities.json').write_text(
        json.dumps({'crs': 'EPSG:4326', 'count': len(global_cities), 'cities': global_cities}, ensure_ascii=False),
        encoding='utf-8',
    )

    meta = {
        'id': 'nomos-global-globe',
        'schemaVersion': 2,
        'crs': 'EPSG:4326',
        'gridSize': [W, H],
        'europeFusionBoundsDeg': [EU_LON0, EU_LAT0, EU_LON1, EU_LAT1],
        'elevationSource': 'mapzen-terrarium-z5',
        'polarElevation': 'Nearest Mercator boundary row beyond 85.05112878 degrees',
        'landcoverYear': 2024,
        'sources': {'height': terrarium_sources, 'landcover': landcover_sources, 'economy': economy_sources},
        'terrariumTiles': len(terrarium_sources),
        'borderSegments': border_count,
        'globalCities': len(global_cities),
        'generatedUTC': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'files': {
            name: {
                'bytes': (OUT / name).stat().st_size,
                'sha256': sha256_file(OUT / name),
            }
            for name in [
                'global-height.bin',
                'global-landscape.bin',
                'global-coast-sdf.bin',
                'global-economy.bin',
                'global-borders.bin',
                'global-cities.json',
            ]
        },
        'attributions': [
            'Natural Earth 1:10m land, admin 0 borders, rivers, populated places (Public Domain)',
            'Mapzen Terrarium public elevation tiles (see EuropeMediterranean/original/terrain-attribution.txt)',
            'JRC Copernicus GHSL R2023A global built-up surface 30ss',
            'Europe high-resolution fusion aligned with EuropeMediterranean (Sentinel-2 CC BY 4.0 + Mapzen Terrarium)',
        ],
    }
    (OUT / 'dataset.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Done in {time.perf_counter() - t0:.1f}s -> {OUT}')


if __name__ == '__main__':
    main()
