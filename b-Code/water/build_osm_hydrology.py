"""Build global OSM hydrology fields (water-lines.bin, water-lakes.bin, water-lines.json)
directly from the 90GB OSM Planet PBF snapshot via staged hydro-only.osm.pbf.

Uses WSL osmium for streaming PBF filtering/polygon export, CuPy GPU (RTX 4080)
for vectorized coastline overlap distance evaluation, and multi-core multiprocessing
for parallel tile clipping & constrained Delaunay triangulation.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import time

import numpy as np
import osmium
import shapely
from shapely import constrained_delaunay_triangles, make_valid
from shapely.geometry import LineString, Polygon, box, shape
from shapely.strtree import STRtree

cp = None
HAS_CUPY = False

from regions.region_index_io import MAX_LAT, RADIUS, ROOT
from storage.field_sources import COAST_RINGS, BUILD, require_staging
from water.water_vector_tiles import midpoint_cells, write_tiled_binaries

STAGE_DIR = BUILD / "ModernBorders/generated/osm-planet-stage"
PLANET_PBF = BUILD / "ModernBorders/generated/osm-test/planet-261116.osm.pbf"
HYDRO_PBF = STAGE_DIR / "hydro-only.osm.pbf"
HYDRO_AREAS_PBF = STAGE_DIR / "hydro-water-areas.osm.pbf"
HYDRO_RIVERS_PBF = STAGE_DIR / "hydro-rivers.osm.pbf"
HYDRO_POLYS_GEOJSON = STAGE_DIR / "hydro-polys.geojsonseq"
COAST_BIN = COAST_RINGS
OUT_DIR = STAGE_DIR / "内水场"

EXCLUDED_WATER_TYPES = frozenset({
    "pool", "swimming_pool", "fountain", "reflecting_pool",
    "wastewater", "fish_pass", "dock", "lock", "slurry", "sewage",
})
WIDTH_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)")
POLAR_LIMIT = 85.05112878


def run_osmium(paths: list[Path], *args: str | int) -> None:
    if shutil.which("osmium"):
        cmd = ["osmium"]
        files = [str(p) for p in paths]
    else:
        cmd = ["wsl", "-e", "osmium"]
        files = [
            subprocess.check_output(["wsl", "-e", "wslpath", "-a", str(p)], text=True, encoding="utf-8").strip()
            for p in paths
        ]
    resolved = [files[a] if isinstance(a, int) else a for a in args]
    subprocess.run([*cmd, *resolved], check=True)


def stage_hydro_pbf(planet_pbf: Path, hydro_pbf: Path, force: bool = False) -> None:
    if hydro_pbf.is_file() and not force:
        return
    if not planet_pbf.is_file():
        raise FileNotFoundError(f"OSM Planet PBF not found: {planet_pbf}")
    hydro_pbf.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"[Stage 1] Filtering hydrology from {planet_pbf.name} -> {hydro_pbf.name}...", flush=True)
    run_osmium(
        [planet_pbf, hydro_pbf],
        "tags-filter", 0,
        "w/waterway=river,canal,stream",
        "wr/natural=water",
        "wr/waterway=riverbank",
        "--overwrite", "-o", 1,
    )
    print(f"[Stage 1] Done in {time.perf_counter() - t0:.1f}s ({hydro_pbf.stat().st_size / 1e9:.2f} GB)", flush=True)


def split_hydro_subsets(hydro_pbf: Path, areas_pbf: Path, rivers_pbf: Path, force: bool = False) -> None:
    if not areas_pbf.is_file() or force:
        t0 = time.perf_counter()
        print(f"[Stage 1b] Splitting water areas -> {areas_pbf.name}...", flush=True)
        run_osmium([hydro_pbf, areas_pbf], "tags-filter", 0, "wr/natural=water", "wr/waterway=riverbank", "--overwrite", "-o", 1)
        print(f"[Stage 1b] Areas PBF: {areas_pbf.stat().st_size / 1e9:.2f} GB in {time.perf_counter() - t0:.1f}s", flush=True)
    if not rivers_pbf.is_file() or force:
        t0 = time.perf_counter()
        print(f"[Stage 1c] Splitting river/canal ways -> {rivers_pbf.name}...", flush=True)
        run_osmium([hydro_pbf, rivers_pbf], "tags-filter", 0, "w/waterway=river,canal", "--overwrite", "-o", 1)
        print(f"[Stage 1c] Rivers PBF: {rivers_pbf.stat().st_size / 1e9:.2f} GB in {time.perf_counter() - t0:.1f}s", flush=True)


def export_hydro_polygons(areas_pbf: Path, geojson_path: Path, force: bool = False) -> None:
    if geojson_path.is_file() and geojson_path.stat().st_size > 1024 and not force:
        return
    geojson_path.unlink(missing_ok=True)
    tmp_path = geojson_path.with_suffix(".geojsonseq.tmp")
    tmp_path.unlink(missing_ok=True)
    t0 = time.perf_counter()
    print(f"[Stage 2a] Exporting water polygons -> {geojson_path.name}...", flush=True)
    run_osmium(
        [areas_pbf, tmp_path],
        "export", 0,
        "-i", "sparse_mmap_array",
        "--geometry-types=polygon",
        "--attributes=type,id",
        "--overwrite",
        "-f", "geojsonseq",
        "-o", 1,
    )
    tmp_path.replace(geojson_path)
    print(f"[Stage 2a] Exported polygons in {time.perf_counter() - t0:.1f}s ({geojson_path.stat().st_size / 1e9:.2f} GB)", flush=True)


def load_coast_segments(coast_path: Path):
    """Load exterior.bin rings and return segment array (N, 4) in EPSG:3857."""
    raw = coast_path.read_bytes()
    n_rings = struct.unpack_from("<I", raw, 0)[0]
    off = 4
    seg_chunks = []
    for _ in range(n_rings):
        n_pts = struct.unpack_from("<I", raw, off)[0]
        off += 4
        pts = np.frombuffer(raw, dtype="<f8", count=n_pts * 2, offset=off).reshape(-1, 2)
        off += n_pts * 16
        if len(pts) >= 2:
            segs = np.column_stack((pts[:-1], pts[1:]))
            seg_chunks.append(segs)
    all_segs = np.vstack(seg_chunks) if seg_chunks else np.zeros((0, 4), dtype=np.float64)
    return all_segs


def _init_cupy():
    global cp, HAS_CUPY
    if cp is not None:
        return HAS_CUPY
    try:
        import cupy as _cp
        if _cp.cuda.runtime.getDeviceCount() > 0:
            cp = _cp
            HAS_CUPY = True
            return True
    except Exception:
        pass
    HAS_CUPY = False
    return False


def gpu_coast_overlap_mask(
    sample_pts_list: list[np.ndarray],
    coast_segs: np.ndarray,
    thresh_m: float = 150.0,
) -> list[bool]:
    """Check which candidate water polygons overlap >=85% with exterior.bin using CuPy GPU or CPU fallback."""
    if not sample_pts_list or len(coast_segs) == 0:
        return [False] * len(sample_pts_list)
    _init_cupy()

    # Spatial bucket index over coast segments (50 km grid)
    CELL = 50000.0
    cx0 = np.floor(np.minimum(coast_segs[:, 0], coast_segs[:, 2]) / CELL).astype(np.int32)
    cy0 = np.floor(np.minimum(coast_segs[:, 1], coast_segs[:, 3]) / CELL).astype(np.int32)
    cx1 = np.floor(np.maximum(coast_segs[:, 0], coast_segs[:, 2]) / CELL).astype(np.int32)
    cy1 = np.floor(np.maximum(coast_segs[:, 1], coast_segs[:, 3]) / CELL).astype(np.int32)

    grid: dict[tuple[int, int], list[int]] = {}
    for idx in range(len(coast_segs)):
        for gx in range(cx0[idx], cx1[idx] + 1):
            for gy in range(cy0[idx], cy1[idx] + 1):
                grid.setdefault((gx, gy), []).append(idx)

    thresh_sq = thresh_m * thresh_m
    results = [False] * len(sample_pts_list)

    if HAS_CUPY:
        coast_gpu = cp.asarray(coast_segs, dtype=cp.float64)
        for i, pts in enumerate(sample_pts_list):
            if len(pts) == 0:
                continue
            gx0 = int(math.floor((pts[:, 0].min() - thresh_m) / CELL))
            gy0 = int(math.floor((pts[:, 1].min() - thresh_m) / CELL))
            gx1 = int(math.floor((pts[:, 0].max() + thresh_m) / CELL))
            gy1 = int(math.floor((pts[:, 1].max() + thresh_m) / CELL))
            cand_ids = set()
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    ids = grid.get((gx, gy))
                    if ids:
                        cand_ids.update(ids)
            if not cand_ids:
                continue
            c_idx = cp.asarray(list(cand_ids), dtype=cp.int32)
            segs = coast_gpu[c_idx]  # (M, 4)
            p = cp.asarray(pts, dtype=cp.float64)  # (K, 2)
            ax, ay, bx, by = segs[:, 0][None, :], segs[:, 1][None, :], segs[:, 2][None, :], segs[:, 3][None, :]
            vx, vy = bx - ax, by - ay
            len_sq = vx * vx + vy * vy
            px, py = p[:, 0][:, None], p[:, 1][:, None]
            t = cp.where(len_sq > 0.0, cp.clip(((px - ax) * vx + (py - ay) * vy) / cp.maximum(len_sq, 1e-12), 0.0, 1.0), 0.0)
            dx = px - (ax + t * vx)
            dy = py - (ay + t * vy)
            min_d2 = cp.min(dx * dx + dy * dy, axis=1)
            frac = float(cp.mean(min_d2 <= thresh_sq))
            if frac >= 0.85:
                results[i] = True
    else:
        for i, pts in enumerate(sample_pts_list):
            if len(pts) == 0:
                continue
            gx0 = int(math.floor((pts[:, 0].min() - thresh_m) / CELL))
            gy0 = int(math.floor((pts[:, 1].min() - thresh_m) / CELL))
            gx1 = int(math.floor((pts[:, 0].max() + thresh_m) / CELL))
            gy1 = int(math.floor((pts[:, 1].max() + thresh_m) / CELL))
            cand_ids = set()
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    ids = grid.get((gx, gy))
                    if ids:
                        cand_ids.update(ids)
            if not cand_ids:
                continue
            segs = coast_segs[list(cand_ids)]
            ax, ay, bx, by = segs[:, 0][None, :], segs[:, 1][None, :], segs[:, 2][None, :], segs[:, 3][None, :]
            vx, vy = bx - ax, by - ay
            len_sq = vx * vx + vy * vy
            px, py = pts[:, 0][:, None], pts[:, 1][:, None]
            t = np.where(len_sq > 0.0, np.clip(((px - ax) * vx + (py - ay) * vy) / np.maximum(len_sq, 1e-12), 0.0, 1.0), 0.0)
            dx = px - (ax + t * vx)
            dy = py - (ay + t * vy)
            min_d2 = np.min(dx * dx + dy * dy, axis=1)
            if float(np.mean(min_d2 <= thresh_sq)) >= 0.85:
                results[i] = True
    return results


def project_lonlat(coords: np.ndarray) -> np.ndarray:
    lon = coords[:, 0]
    lat = np.clip(coords[:, 1], -POLAR_LIMIT, POLAR_LIMIT)
    return np.column_stack((RADIUS * np.radians(lon), RADIUS * np.arcsinh(np.tan(np.radians(lat)))))


def _iter_polygons(geom):
    if geom is None or geom.is_empty:
        return
    if geom.geom_type == "Polygon":
        yield geom
    elif hasattr(geom, "geoms"):
        for g in geom.geoms:
            yield from _iter_polygons(g)


def _raw_bbox(coords):
    """Fast lon/lat bbox over nested GeoJSON polygon/multipolygon coordinates without Shapely overhead."""
    minx = miny = 180.0
    maxx = maxy = -180.0
    stack = [coords]
    while stack:
        cur = stack.pop()
        if not cur:
            continue
        if isinstance(cur[0], (int, float)):
            x, y = cur[0], cur[1]
            if x < minx: minx = x
            if x > maxx: maxx = x
            if y < miny: miny = y
            if y > maxy: maxy = y
        else:
            stack.extend(cur)
    return minx, miny, maxx, maxy


def _process_poly_chunk(args_tuple):
    lines_batch, min_span_m, tol_m = args_tuple
    kept = []
    for raw_line in lines_batch:
        s = raw_line.strip()
        if s.startswith("\x1e"):
            s = s[1:].strip()
        if not s:
            continue
        try:
            feat = json.loads(s)
        except Exception:
            continue
        props = feat.get("properties") or {}
        wtype = str(props.get("water") or "").lower()
        if wtype in EXCLUDED_WATER_TYPES:
            continue
        geom_dict = feat.get("geometry")
        if not geom_dict:
            continue
        coords = geom_dict.get("coordinates")
        if not coords:
            continue
        w, so, e, n = _raw_bbox(coords)
        cos_l = max(0.1, math.cos(math.radians(0.5 * (so + n))))
        dx = (e - w) * 111320.0 * cos_l
        dy = (n - so) * 111320.0
        if max(dx, dy) < min_span_m:
            continue
        g = shape(geom_dict)
        if g.is_empty:
            continue
        if not g.is_valid:
            g = make_valid(g)
        for poly in _iter_polygons(g):
            ext = np.asarray(poly.exterior.coords, dtype=np.float64)
            if len(ext) < 4:
                continue
            ext_m = project_lonlat(ext)
            holes_m = [project_lonlat(np.asarray(h.coords, dtype=np.float64)) for h in poly.interiors if len(h.coords) >= 4]
            mp = Polygon(ext_m, holes_m)
            if tol_m > 0:
                mp = mp.simplify(tol_m, preserve_topology=True)
            for sp in _iter_polygons(mp):
                if sp.area < 4000.0:
                    continue
                kept.append((poly.bounds, sp.wkb))
    return kept


def _triangulate_tile_worker(args_tuple):
    row, col, step, wkb_list = args_tuple
    west, south = col * step - 180, row * step - 90
    x0 = RADIUS * math.radians(west)
    y0 = RADIUS * math.asinh(math.tan(math.radians(max(-POLAR_LIMIT, south))))
    x1 = RADIUS * math.radians(west + step)
    y1 = RADIUS * math.asinh(math.tan(math.radians(min(POLAR_LIMIT, south + step))))
    tile_box = box(x0, y0, x1, y1)

    tris = []
    for wkb in wkb_list:
        poly = shapely.from_wkb(wkb)
        if not poly.intersects(tile_box):
            continue
        clipped = poly.intersection(tile_box)
        for part in _iter_polygons(clipped):
            if part.area < 400.0:
                continue
            try:
                cdts = constrained_delaunay_triangles(part)
                for tri in cdts.geoms:
                    c = np.asarray(tri.exterior.coords, dtype=np.float64)
                    if len(c) >= 4:
                        tris.append(c[:3].ravel())
            except Exception:
                continue
    tri_arr = np.asarray(tris, dtype=np.float64) if tris else np.zeros((0, 6), dtype=np.float64)
    return row, col, tri_arr


def parse_width(tags) -> float:
    raw_w = tags.get("width")
    if raw_w:
        m = WIDTH_RE.match(str(raw_w))
        if m:
            try:
                return max(4.0, min(800.0, float(m.group(1))))
            except ValueError:
                pass
    ww = tags.get("waterway", "")
    if ww == "river":
        return 24.0 if tags.get("name") else 16.0
    if ww == "canal":
        return 14.0
    return 6.0


def extract_rivers_from_pbf(
    hydro_pbf: Path,
    step: int,
    river_tol_m: float,
    include_streams: bool,
    min_stream_len_m: float,
):
    t0 = time.perf_counter()
    buckets: dict[tuple[int, int], list[np.ndarray]] = {}
    ov_buckets: dict[tuple[int, int], list[np.ndarray]] = {}
    counts = {"river": 0, "canal": 0, "stream": 0}
    allowed = {"river", "canal"} | ({"stream"} if include_streams else set())

    def _bucket_line(target: dict, p_arr: np.ndarray, r_arr: np.ndarray, grid_step: int):
        rows, cols = midpoint_cells(p_arr[:-1], p_arr[1:], grid_step)
        segs = np.column_stack((p_arr[:-1], p_arr[1:], r_arr[:-1], r_arr[1:]))
        if len(segs) > 0:
            if rows.min() == rows.max() and cols.min() == cols.max():
                target.setdefault((int(rows[0]), int(cols[0])), []).append(segs)
            else:
                for r, c, seg in zip(rows.tolist(), cols.tolist(), segs):
                    target.setdefault((r, c), []).append(seg[None, :])

    class RiverHandler(osmium.SimpleHandler):
        def way(self, w):
            ww = w.tags.get("waterway")
            if ww not in allowed or len(w.nodes) < 2:
                return
            coords = [(n.lon, n.lat) for n in w.nodes if n.location.valid()]
            if len(coords) < 2:
                return
            arr = np.asarray(coords, dtype=np.float64)
            if np.any(np.abs(np.diff(arr[:, 0])) > 180.0):
                return
            proj = project_lonlat(arr)
            if ww == "stream":
                total_len = float(np.sum(np.hypot(np.diff(proj[:, 0]), np.diff(proj[:, 1]))))
                if total_len < min_stream_len_m and not w.tags.get("name"):
                    return
            if river_tol_m > 0 and len(proj) > 2:
                ls = LineString(proj).simplify(river_tol_m, preserve_topology=False)
                if ls.is_empty or len(ls.coords) < 2:
                    return
                proj = np.asarray(ls.coords, dtype=np.float64)
            width = parse_width(w.tags)
            mid_y = np.clip(proj[:, 1] / RADIUS, -10.0, 10.0)
            radii = (width * 0.5) * np.cosh(mid_y)
            _bucket_line(buckets, proj, radii, step)
            # Overview LOD: named rivers simplified at 300m in 10-deg tiles
            if ww == "river" and w.tags.get("name"):
                ov_ls = LineString(proj).simplify(300.0, preserve_topology=False) if len(proj) > 2 else LineString(proj)
                if not ov_ls.is_empty and len(ov_ls.coords) >= 2:
                    ov_p = np.asarray(ov_ls.coords, dtype=np.float64)
                    ov_r = (width * 0.5) * np.cosh(np.clip(ov_p[:, 1] / RADIUS, -10.0, 10.0))
                    _bucket_line(ov_buckets, ov_p, ov_r, 10)
            counts[ww] += 1

    print(f"[Stage 3] Streaming rivers from {hydro_pbf.name}...", flush=True)
    RiverHandler().apply_file(str(hydro_pbf), locations=True)
    print(f"[Stage 3] Rivers extracted in {time.perf_counter() - t0:.1f}s: {counts}", flush=True)
    return buckets, ov_buckets, counts


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--planet", type=Path, default=PLANET_PBF)
    parser.add_argument("--hydro-pbf", type=Path, default=HYDRO_PBF)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--step", type=int, default=5, help="Tile grid size in degrees (5 or 10)")
    parser.add_argument("--min-lake-span-m", type=float, default=300.0, help="Min water polygon span in metres")
    parser.add_argument("--lake-tolerance-m", type=float, default=50.0, help="Polygon simplification tolerance (m)")
    parser.add_argument("--river-tolerance-m", type=float, default=50.0, help="River simplification tolerance (m)")
    parser.add_argument("--include-streams", action="store_true", help="Also include named or >=1.5km waterway=stream")
    parser.add_argument("--min-stream-len-m", type=float, default=1500.0)
    parser.add_argument("--workers", type=int, default=min(8, max(2, (os.cpu_count() or 8) // 4)))
    parser.add_argument("--force-extract", action="store_true")
    args = parser.parse_args()
    args.hydro_pbf = require_staging(args.hydro_pbf)
    args.out_dir = require_staging(args.out_dir)

    t_all = time.perf_counter()
    print(f"Build-OSMHydrology: CPUs={os.cpu_count()}, workers={args.workers}", flush=True)

    stage_hydro_pbf(args.planet, args.hydro_pbf, force=args.force_extract)
    split_hydro_subsets(args.hydro_pbf, HYDRO_AREAS_PBF, HYDRO_RIVERS_PBF, force=args.force_extract)
    export_hydro_polygons(HYDRO_AREAS_PBF, HYDRO_POLYS_GEOJSON, force=args.force_extract)

    # Stage 2b: Streaming parallel parse & project water polygons (bounded memory)
    t0 = time.perf_counter()
    batch_size = 4000
    max_queued = args.workers * 2
    polys_wkb = []
    polys_bounds = []

    def _iter_batches():
        with HYDRO_POLYS_GEOJSON.open("r", encoding="utf-8") as f:
            buf = []
            for line in f:
                buf.append(line)
                if len(buf) >= batch_size:
                    yield (buf, args.min_lake_span_m, args.lake_tolerance_m)
                    buf = []
            if buf:
                yield (buf, args.min_lake_span_m, args.lake_tolerance_m)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = []
        for item in _iter_batches():
            pending.append(pool.submit(_process_poly_chunk, item))
            if len(pending) >= max_queued:
                done_fut = pending.pop(0)
                for b, wkb in done_fut.result():
                    polys_bounds.append(b)
                    polys_wkb.append(wkb)
        for done_fut in pending:
            for b, wkb in done_fut.result():
                polys_bounds.append(b)
                polys_wkb.append(wkb)
    print(f"[Stage 2b] Parsed {len(polys_wkb)} water polygons (>= {args.min_lake_span_m}m) in {time.perf_counter() - t0:.1f}s", flush=True)

    # Stage 2c: GPU-accelerated coastline deduplication (only check polygons >= 1500m span)
    t0 = time.perf_counter()
    coast_segs = load_coast_segments(COAST_BIN)
    cand_indices = []
    sample_pts_list = []
    for idx, ((w, s, e, n), wkb) in enumerate(zip(polys_bounds, polys_wkb)):
        cos_l = max(0.1, math.cos(math.radians(0.5 * (s + n))))
        if max((e - w) * 111320.0 * cos_l, (n - s) * 111320.0) < 1500.0:
            continue
        poly = shapely.from_wkb(wkb)
        ext = np.asarray(poly.exterior.coords, dtype=np.float64)
        if len(ext) > 64:
            ext = ext[np.linspace(0, len(ext) - 1, 64, dtype=np.int32)]
        cand_indices.append(idx)
        sample_pts_list.append(ext)
    overlap_flags = [False] * len(polys_wkb)
    for ci, ov in zip(cand_indices, gpu_coast_overlap_mask(sample_pts_list, coast_segs, thresh_m=150.0)):
        overlap_flags[ci] = ov
    filtered_polys = [(b, wkb) for (b, wkb, ov) in zip(polys_bounds, polys_wkb, overlap_flags) if not ov]
    polygon_count = len(filtered_polys)
    skipped_coast = sum(1 for ov in overlap_flags if ov)
    print(f"[Stage 2c] Coastline dedup ({len(cand_indices)} candidates >=1.5km) in {time.perf_counter() - t0:.1f}s: kept={len(filtered_polys)}, skipped_coast_overlap={skipped_coast}", flush=True)
    coast_seg_count = len(coast_segs)
    del polys_bounds, polys_wkb, cand_indices, sample_pts_list, overlap_flags, coast_segs
    gc.collect()

    # Stage 2d: Bucket polygons into tiles and triangulate in parallel
    t0 = time.perf_counter()
    tile_poly_map: dict[tuple[int, int], list[bytes]] = {}
    step = args.step
    max_col = 360 // step - 1
    max_row = 180 // step - 1
    for (w, s, e, n), wkb in filtered_polys:
        c0 = max(0, int((w + 180.0) // step))
        c1 = min(max_col, int((e + 180.0) // step))
        r0 = max(0, int((s + 90.0) // step))
        r1 = min(max_row, int((n + 90.0) // step))
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                tile_poly_map.setdefault((r, c), []).append(wkb)

    lake_buckets: dict[tuple[int, int], np.ndarray] = {}
    line_buckets: dict[tuple[int, int], list[np.ndarray]] = {}
    tasks = [(r, c, step, wkbs) for (r, c), wkbs in tile_poly_map.items()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r, c, tri_arr in pool.map(_triangulate_tile_worker, tasks, chunksize=2):
            if len(tri_arr):
                lake_buckets[(r, c)] = tri_arr
    # Bucket unclipped lake/riverbank shorelines by segment midpoint (no artificial tile-boundary edges)
    lake_seg_count = 0
    for _, wkb in filtered_polys:
        poly = shapely.from_wkb(wkb)
        for ring in (poly.exterior, *poly.interiors):
            rc = np.asarray(ring.coords, dtype=np.float64)
            if len(rc) < 2:
                continue
            rows, cols = midpoint_cells(rc[:-1], rc[1:], step)
            segs = np.column_stack((rc[:-1], rc[1:], np.zeros((len(rc) - 1, 2), dtype=np.float64)))
            lake_seg_count += len(segs)
            if len(segs) > 0:
                if rows.min() == rows.max() and cols.min() == cols.max():
                    line_buckets.setdefault((int(rows[0]), int(cols[0])), []).append(segs)
                else:
                    for rr, cc, seg in zip(rows.tolist(), cols.tolist(), segs):
                        line_buckets.setdefault((rr, cc), []).append(seg[None, :])
    print(f"[Stage 2d] Triangulated {len(lake_buckets)} lake tiles ({lake_seg_count} shoreline segs) in {time.perf_counter() - t0:.1f}s", flush=True)
    del tile_poly_map, tasks

    # Build overview lake buckets (>= 2 km, 300 m simplified, 10-deg tiles) before freeing filtered_polys
    ov_lake_map: dict[tuple[int, int], list[bytes]] = {}
    ov_line_buckets: dict[tuple[int, int], list[np.ndarray]] = {}
    for (w, s, e, n), wkb in filtered_polys:
        cos_l = max(0.1, math.cos(math.radians(0.5 * (s + n))))
        if max((e - w) * 111320.0 * cos_l, (n - s) * 111320.0) < 2000.0:
            continue
        sp = shapely.from_wkb(wkb).simplify(300.0, preserve_topology=True)
        for part in _iter_polygons(sp):
            if part.area < 4e5:
                continue
            ov_wkb = part.wkb
            for r in range(max(0, int((s + 90.0) // 10)), min(17, int((n + 90.0) // 10)) + 1):
                for c in range(max(0, int((w + 180.0) // 10)), min(35, int((e + 180.0) // 10)) + 1):
                    ov_lake_map.setdefault((r, c), []).append(ov_wkb)
            for ring in (part.exterior, *part.interiors):
                rc = np.asarray(ring.coords, dtype=np.float64)
                if len(rc) < 2:
                    continue
                rows, cols = midpoint_cells(rc[:-1], rc[1:], 10)
                segs = np.column_stack((rc[:-1], rc[1:], np.zeros((len(rc) - 1, 2), dtype=np.float64)))
                if rows.min() == rows.max() and cols.min() == cols.max():
                    ov_line_buckets.setdefault((int(rows[0]), int(cols[0])), []).append(segs)
                else:
                    for rr, cc, seg in zip(rows.tolist(), cols.tolist(), segs):
                        ov_line_buckets.setdefault((rr, cc), []).append(seg[None, :])
    del filtered_polys
    gc.collect()

    ov_lake_buckets: dict[tuple[int, int], np.ndarray] = {}
    ov_tasks = [(r, c, 10, wkbs) for (r, c), wkbs in ov_lake_map.items()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r, c, tri_arr in pool.map(_triangulate_tile_worker, ov_tasks, chunksize=2):
            if len(tri_arr):
                ov_lake_buckets[(r, c)] = tri_arr
    del ov_lake_map, ov_tasks

    # Flush water-lakes.bin immediately to free lake_buckets RAM before Stage 3
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lines_bin = args.out_dir / "water-lines.bin"
    lakes_bin = args.out_dir / "water-lakes.bin"
    lines_json = args.out_dir / "water-lines.json"
    lake_tiles, overview_lake_tiles = write_tiled_binaries(lakes_bin, [(step, lake_buckets), (10, ov_lake_buckets)], [0, 2, 4], [1, 3, 5])
    del lake_buckets, ov_lake_buckets
    gc.collect()

    # Stage 3: Rivers from staged PBF
    river_src = args.hydro_pbf if args.include_streams else HYDRO_RIVERS_PBF
    river_buckets, ov_river_buckets, river_counts = extract_rivers_from_pbf(
        river_src, step, args.river_tolerance_m, args.include_streams, args.min_stream_len_m
    )
    total_river_segs = sum(len(seg) for parts in river_buckets.values() for seg in parts)
    for rc, parts in river_buckets.items():
        line_buckets.setdefault(rc, []).extend(parts)
    del river_buckets
    for rc, parts in ov_river_buckets.items():
        ov_line_buckets.setdefault(rc, []).extend(parts)
    del ov_river_buckets
    gc.collect()

    # Stage 4: Stream water-lines.bin tile-by-tile and write metadata
    tiles, overview_tiles = write_tiled_binaries(lines_bin, [(step, line_buckets), (10, ov_line_buckets)], [0, 2], [1, 3])
    del line_buckets, ov_line_buckets
    gc.collect()

    total_lake_segs = lake_seg_count
    meta = {
        "version": 3,
        "crs": "EPSG:3857",
        "tiles": tiles,
        "lakeTiles": lake_tiles,
        "overviewTiles": overview_tiles,
        "overviewLakeTiles": overview_lake_tiles,
        "counts": {
            "coast": coast_seg_count,
            "river": total_river_segs,
            "lake": total_lake_segs,
            "polygons": polygon_count,
            "skippedCoastOverlap": skipped_coast,
            "riverWays": river_counts,
        },
        "coastSha256": sha256_file(COAST_BIN),
        "sha256": sha256_file(lines_bin),
        "lakeSha256": sha256_file(lakes_bin),
        "source": "OpenStreetMap Planet 2026-11-16",
        "attribution": "© OpenStreetMap contributors (ODbL 1.0)",
        "parameters": {
            "stepDegrees": step,
            "minLakeSpanMetres": args.min_lake_span_m,
            "lakeToleranceMetres": args.lake_tolerance_m,
            "riverToleranceMetres": args.river_tolerance_m,
            "includeStreams": args.include_streams,
        },
    }
    tmp_json = lines_json.with_suffix(".tmp")
    tmp_json.write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    tmp_json.replace(lines_json)
    rank_exe = ROOT.parent / "2026-052-NomosCore" / "b-code-内核" / "build" / "NomosWaterRanks.exe"
    if args.out_dir.name == "内水场":
        compiler = Path(__file__).resolve().parents[1] / "regions/BuildTopology.ps1"
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                        "-File", str(compiler), "-Part", "water"], check=True)
        subprocess.run([str(rank_exe), str(args.out_dir.parent)], check=True)
    print(
        f"Completed Build-OSMHydrology in {time.perf_counter() - t_all:.1f}s: "
        f"water-lines.bin={lines_bin.stat().st_size / 1e6:.2f} MB ({len(tiles)} tiles), "
        f"water-lakes.bin={lakes_bin.stat().st_size / 1e6:.2f} MB ({len(lake_tiles)} tiles)",
        flush=True,
    )


if __name__ == "__main__":
    main()
