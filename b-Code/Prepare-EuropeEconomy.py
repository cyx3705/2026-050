"""Download European urban construction (GHSL 30ss ~655x927m in Europe) & regional GDP big data
(Eurostat NUTS3 + World Bank) and flatten them into a single high-resolution 16384x16384 continuous
scalar field (europe-economy.grid, ~611.5m spacing)."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import struct
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from field_sources import ARCHIVE, GHSL, EUROSTAT_GDP

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

Image.MAX_IMAGE_PIXELS = None

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / 'b-Data' / 'EuropeMediterranean' / 'higher-resolution'

GRID_W = 16384
GRID_H = 16384
R_EARTH = 6378137.0

GHSL_30SS_NAME = 'GHS_BUILT_S_E2025_GLOBE_R2023A_4326_30ss_V1_0.zip'
GHSL_30SS_URL = (
    'https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/'
    'GHS_BUILT_S_GLOBE_R2023A/GHS_BUILT_S_E2025_GLOBE_R2023A_4326_30ss/V1-0/'
    + GHSL_30SS_NAME
)
EUROSTAT_URL = 'https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/nama_10r_3gdp?format=JSON&lang=EN&unit=PPS_HAB_EU27_2020'
EUROSTAT_FALLBACK_URL = 'https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/nama_10r_3gdp?format=JSON&lang=EN&unit=PPS_EU27_2020_HAB'
WORLDBANK_URL = 'https://api.worldbank.org/v2/country/all/indicator/NY.GDP.PCAP.PP.CD?format=json&per_page=20000&date=2018:2024'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which('curl.exe') or shutil.which('curl'):
        curl = shutil.which('curl.exe') or 'curl'
        res = subprocess.run(
            [curl, '-f', '-L', '--retry', '3', '--retry-delay', '2', '-C', '-', '-o', str(dest), url],
        )
        if res.returncode == 0 and dest.is_file() and dest.stat().st_size > 0:
            return
        if dest.exists():
            dest.unlink()
    tmp = dest.with_suffix(dest.suffix + '.part')
    for attempt in range(4):
        req = urllib.request.Request(url, headers={'User-Agent': 'Nomos-GIS-Prep/1.0'})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                with tmp.open('wb') as f:
                    while True:
                        chunk = resp.read(1 << 18)
                        if not chunk:
                            break
                        f.write(chunk)
            tmp.replace(dest)
            return
        except Exception:
            if tmp.exists():
                tmp.unlink()
            if attempt == 3:
                raise
            time.sleep(2.0 * (attempt + 1))


def load_ghsl_europe_crop(zip_path: Path, lon_range: tuple[float, float], lat_range: tuple[float, float]):
    print(f'Reading {zip_path.name} and cropping Europe & Mediterranean...')
    with zipfile.ZipFile(zip_path) as zf:
        tif_name = next(n for n in zf.namelist() if n.lower().endswith('.tif'))
        with zf.open(tif_name) as f:
            img = Image.open(f)
            scale = img.tag_v2.get(33550)
            tie = img.tag_v2.get(33922)
            dx = float(scale[0])
            dy = float(scale[1])
            lon0 = float(tie[3])
            lat0 = float(tie[4])
            w, h = img.size

            x0 = max(0, int(math.floor((lon_range[0] - 0.5 - lon0) / dx)))
            x1 = min(w, int(math.ceil((lon_range[1] + 0.5 - lon0) / dx)) + 1)
            y0 = max(0, int(math.floor((lat0 - (lat_range[1] + 0.5)) / dy)))
            y1 = min(h, int(math.ceil((lat0 - (lat_range[0] - 0.5)) / dy)) + 1)

            crop = img.crop((x0, y0, x1, y1))
            arr = np.asarray(crop, dtype=np.float32)

    # Mask nodata (negative or >= 2e9) and normalize log-density
    arr = np.where((arr >= 0.0) & (arr < 1e7), arr, 0.0)
    # 30ss cell in Europe is ~600,000 m2; log1p(550,000) gives rich dynamic range from villages to city cores
    norm = np.log1p(arr) / math.log1p(550000.0)
    np.clip(norm, 0.0, 1.0, out=norm)

    crop_lon0 = lon0 + x0 * dx
    crop_lat0 = lat0 - y0 * dy
    print(f'  Cropped GHSL shape: {norm.shape}, origin=({crop_lon0:.4f}, {crop_lat0:.4f}), step=({dx:.6f}, {dy:.6f})')
    return norm.astype(np.float32), crop_lon0, crop_lat0, dx, dy


def parse_eurostat_jsonstat(path: Path) -> dict[str, float]:
    data = json.loads(path.read_text(encoding='utf-8'))
    ids = data['id']
    sizes = data['size']
    dims = data['dimension']
    geo_idx = ids.index('geo')
    time_idx = ids.index('time')
    geo_cats = dims['geo']['category']['index']
    time_cats = dims['time']['category']['index']
    sorted_times = sorted(time_cats.items(), key=lambda kv: kv[0], reverse=True)
    values = data['value']
    strides = [1] * len(sizes)
    for i in range(len(sizes) - 2, -1, -1):
        strides[i] = strides[i + 1] * sizes[i + 1]

    out: dict[str, float] = {}
    for code, gi in geo_cats.items():
        if len(code) < 4:
            continue
        for _, ti in sorted_times:
            flat = gi * strides[geo_idx] + ti * strides[time_idx]
            val = values.get(str(flat))
            if val is not None and float(val) > 0:
                out[code] = float(val)
                break
    return out


def load_economic_data() -> tuple[dict[str, float], dict[str, float], list[Path]]:
    extra_sources: list[Path] = []
    euro_path = EUROSTAT_GDP
    if not euro_path.is_file():
        euro_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=euro_path.parent) as work:
            for url in (EUROSTAT_URL, EUROSTAT_FALLBACK_URL):
                candidate = Path(work)/euro_path.name
                try:
                    download_file(url, candidate)
                    if len(parse_eurostat_jsonstat(candidate)) >= 50:
                        candidate.replace(euro_path)
                        break
                except Exception:
                    if url == EUROSTAT_FALLBACK_URL:
                        raise
                candidate.unlink(missing_ok=True)
            else:
                raise ValueError('Eurostat response contains too few NUTS3 regions')
    nuts3_gdp = parse_eurostat_jsonstat(euro_path)
    if len(nuts3_gdp) < 50:
        raise ValueError(f'Eurostat archive contains too few NUTS3 regions: {euro_path}')
    extra_sources.append(euro_path)
    print(f'Loaded Eurostat NUTS3 GDP for {len(nuts3_gdp)} regions')

    wb_path = ARCHIVE / 'WorldBank' / 'worldbank_gdp_pcap.json'
    wb_gdp: dict[str, float] = {}
    try:
        download_file(WORLDBANK_URL, wb_path)
        wb_raw = json.loads(wb_path.read_text(encoding='utf-8'))
        if isinstance(wb_raw, list) and len(wb_raw) > 1:
            best_year: dict[str, int] = {}
            for row in wb_raw[1]:
                iso3 = row.get('countryiso3code')
                val = row.get('value')
                yr = int(row.get('date', 0))
                if iso3 and val is not None and float(val) > 0:
                    if yr > best_year.get(iso3, -1):
                        best_year[iso3] = yr
                        wb_gdp[iso3] = float(val)
        extra_sources.append(wb_path)
        print(f'Loaded World Bank GDP/capita (PPP) for {len(wb_gdp)} countries')
    except Exception as e:
        print(f'World Bank API unavailable ({e}); proceeding with Eurostat NUTS3 + GHSL 30ss')
    return nuts3_gdp, wb_gdp, extra_sources


def lonlat_to_3857(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = R_EARTH * np.radians(lon)
    lat_c = np.clip(lat, -85.05112878, 85.05112878)
    y = R_EARTH * np.log(np.tan(math.pi / 4.0 + np.radians(lat_c) / 2.0))
    return x, y


def build_regional_gdp_grid(bounds: list[float], nuts3_gdp: dict[str, float], wb_gdp: dict[str, float]) -> np.ndarray:
    rw, rh = 2048, 2048
    x0, y0, x1, y1 = bounds
    dx = (x1 - x0) / rw
    dy = (y1 - y0) / rh

    EU_REF = 36000.0
    img = Image.new('F', (rw, rh), 0.0)
    draw = ImageDraw.Draw(img)

    def poly_to_px(ring):
        arr = np.asarray(ring, dtype=np.float64)
        px = (arr[:, 0] - x0) / dx
        py = (y1 - arr[:, 1]) / dy
        return list(zip(px.tolist(), py.tolist()))

    countries_path = ROOT / 'b-Data' / 'ModernBorders' / 'generated' / 'countries.json'
    if countries_path.is_file():
        countries = json.loads(countries_path.read_text(encoding='utf-8')).get('countries', [])
        for c in countries:
            iso3 = c.get('iso3') or c.get('code') or ''
            val = wb_gdp.get(iso3)
            if val is None or val <= 0:
                continue
            score = float(np.clip(math.log1p(val) / math.log1p(EU_REF * 2.2), 0.25, 1.35))
            for ring in c.get('rings', []):
                if len(ring) >= 3:
                    draw.polygon(poly_to_px(ring), fill=score)

    nuts_path = ROOT / 'b-Data' / 'BoundaryLibrary' / 'original' / 'nuts3-2024.geojson'
    if nuts_path.is_file():
        nuts = json.loads(nuts_path.read_text(encoding='utf-8'))
        for feat in nuts.get('features', []):
            props = feat.get('properties', {})
            nid = props.get('NUTS_ID') or props.get('id') or ''
            val = nuts3_gdp.get(nid)
            if val is None or val <= 0:
                continue
            score = float(np.clip(math.log1p(val) / math.log1p(EU_REF * 2.2), 0.25, 1.45))
            geom = feat.get('geometry', {})
            gtype = geom.get('type')
            coords = geom.get('coordinates', [])
            polys = [coords] if gtype == 'Polygon' else coords if gtype == 'MultiPolygon' else []
            for poly in polys:
                if poly and len(poly[0]) >= 3:
                    arr = np.asarray(poly[0], dtype=np.float64)
                    mx, my = lonlat_to_3857(arr[:, 0], arr[:, 1])
                    px = (mx - x0) / dx
                    py = (y1 - my) / dy
                    draw.polygon(list(zip(px.tolist(), py.tolist())), fill=score)

    gdp_grid = np.asarray(img, dtype=np.float32)
    gdp_grid = np.where(gdp_grid > 0.01, gdp_grid, 0.55).astype(np.float32)
    gdp_grid = gaussian_filter(gdp_grid, sigma=4.5).astype(np.float32)
    return gdp_grid


def sample_bilinear(arr: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    h, w = arr.shape
    ix = np.clip(np.floor(gx).astype(np.int32), 0, w - 2)
    iy = np.clip(np.floor(gy).astype(np.int32), 0, h - 2)
    fx = np.clip(gx - ix, 0.0, 1.0).astype(np.float32)
    fy = np.clip(gy - iy, 0.0, 1.0).astype(np.float32)
    v00 = arr[iy, ix]
    v10 = arr[iy, ix + 1]
    v01 = arr[iy + 1, ix]
    v11 = arr[iy + 1, ix + 1]
    return (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy) + (v01 * (1.0 - fx) + v11 * fx) * fy


def main():
    meta = json.loads((ROOT / 'b-Data' / 'EuropeMediterranean' / 'dataset.json').read_text(encoding='utf-8'))
    bounds = meta['extentEdges']  # [x0, y0, x1, y1]
    lon_range = tuple(meta['longitudeRange'])
    lat_range = tuple(meta['latitudeRange'])
    x0, y0, x1, y1 = bounds

    ghsl_zip = GHSL
    download_file(GHSL_30SS_URL, ghsl_zip)

    built_arr, crop_lon0, crop_lat0, dlon, dlat = load_ghsl_europe_crop(ghsl_zip, lon_range, lat_range)
    nuts3_gdp, wb_gdp, econ_sources = load_economic_data()
    gdp_2048 = build_regional_gdp_grid(bounds, nuts3_gdp, wb_gdp)

    print(f'Reprojecting GHSL 30ss onto {GRID_W}x{GRID_H} EPSG:3857 grid...')
    dx = (x1 - x0) / (GRID_W - 1)
    dy = (y1 - y0) / (GRID_H - 1)
    xs_world = x0 + np.arange(GRID_W, dtype=np.float64) * dx
    lons = np.degrees(xs_world / R_EARTH)
    gx_src = ((lons - crop_lon0) / dlon)[None, :]

    u_local = np.zeros((GRID_H, GRID_W), dtype=np.float32)
    band = 256
    for row0 in range(0, GRID_H, band):
        row1 = min(GRID_H, row0 + band)
        ys_world = y1 - np.arange(row0, row1, dtype=np.float64) * dy
        lats = np.degrees(2.0 * np.arctan(np.exp(ys_world / R_EARTH)) - math.pi / 2.0)
        gy_src = ((crop_lat0 - lats) / dlat)[:, None]
        bx, by = np.broadcast_arrays(gx_src, gy_src)
        u_local[row0:row1] = sample_bilinear(built_arr, bx, by)

    del built_arr

    print('Computing multi-scale metropolitan agglomeration & regional GDP fusion...')
    u_2048 = u_local.reshape(2048, 8, 2048, 8).mean(axis=(1, 3))
    u_metro_2048 = (
        0.6 * gaussian_filter(u_2048, sigma=1.2) +
        0.4 * gaussian_filter(u_2048, sigma=3.5)
    ).astype(np.float32)
    metro_boost_2048 = np.clip(u_metro_2048 * gdp_2048, 0.0, 1.0).astype(np.float32)

    gx_2048 = np.linspace(0.0, 2047.0, GRID_W, dtype=np.float64)[None, :]
    for row0 in range(0, GRID_H, band):
        row1 = min(GRID_H, row0 + band)
        gy_2048 = (np.arange(row0, row1, dtype=np.float64) / (GRID_H - 1) * 2047.0)[:, None]
        bx, by = np.broadcast_arrays(gx_2048, gy_2048)
        g_val = sample_bilinear(gdp_2048, bx, by)
        m_val = sample_bilinear(metro_boost_2048, bx, by)
        raw = 0.72 * u_local[row0:row1] * g_val + 0.28 * m_val
        u_local[row0:row1] = np.clip(np.power(np.clip(raw, 0.0, 1.0), 0.78), 0.0, 1.0)

    if not np.isfinite(u_local).all():
        raise ValueError('Non-finite values in economy grid')

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_grid = OUT_DIR / 'europe-economy.grid'
    print(f'Writing {out_grid} ({GRID_W}x{GRID_H} Float32)...')
    with out_grid.open('wb') as f:
        f.write(struct.pack('<II4d', GRID_W, GRID_H, x0, y0, x1, y1))
        for row0 in range(0, GRID_H, band):
            row1 = min(GRID_H, row0 + band)
            f.write(u_local[row0:row1].astype('<f4', copy=False).tobytes())

    spacing = min(dx, dy)
    out_meta = {
        'id': 'europe-economy',
        'crs': 'EPSG:3857',
        'bounds': bounds,
        'size': [GRID_W, GRID_H],
        'spacing': spacing,
        'format': 'NOMGRD / Float32 north-first',
        'reconstruction': 'cubic-bspline-v2',
        'definition': 'Flattened continuous European urban construction (GHSL R2023A 30ss GHS_BUILT_S_E2025) and regional economic output (Eurostat nama_10r_3gdp NUTS3 + World Bank NY.GDP.PCAP.PP.CD), fused with multi-scale metropolitan agglomeration.',
        'sources': [
            {'file': ghsl_zip.relative_to(ROOT).as_posix(), 'sha256': sha256_file(ghsl_zip), 'license': 'CC BY 4.0'},
            *[{'file': p.relative_to(ROOT).as_posix(), 'sha256': sha256_file(p)} for p in econ_sources],
        ],
        'gridSha256': sha256_file(out_grid),
    }
    (OUT_DIR / 'europe-economy.json').write_text(json.dumps(out_meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Done! {out_grid.name}: {out_grid.stat().st_size / (1024**2):.1f} MiB, spacing={spacing:.2f} m')


if __name__ == '__main__':
    main()
