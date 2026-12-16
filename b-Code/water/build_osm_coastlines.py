"""Reconstruct global water-coast.bin from staged OSM coastlines in EPSG:3857."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import struct
import time

import numpy as np
import osmium
import shapely
from shapely.geometry import Polygon

from regions.region_index_io import MAX_LAT, RADIUS, ROOT

WORLD = math.tau * RADIUS
HALF_WORLD = math.pi * RADIUS
POLAR_Y = RADIUS * math.asinh(math.tan(math.radians(89.999)))

STAGE_DIR = ROOT / "b-Data/ModernBorders/generated/osm-planet-stage"
DEFAULT_PBF = STAGE_DIR / "coast-only.osm.pbf"
DEFAULT_CACHE = "coast-stitched-raw.bin"
DEFAULT_OUT = STAGE_DIR / "water-coast.bin"


def stitch_coastline_pbf(pbf_path: Path, cache_path: Path):
    """Read OSM natural=coastline ways and chain open ways end-to-end by node ID."""
    t0 = time.perf_counter()
    closed_rings = []
    ways_by_start = defaultdict(list)
    ways_map = {}

    class CoastReader(osmium.SimpleHandler):
        def way(self, w):
            if w.tags.get("natural") != "coastline" or len(w.nodes) < 2:
                return
            coords = [(n.lon, n.lat) for n in w.nodes if n.location.valid()]
            if len(coords) < 2:
                return
            arr = np.asarray(coords, dtype=np.float64)
            s, e = w.nodes[0].ref, w.nodes[-1].ref
            if s == e:
                if len(arr) >= 4:
                    closed_rings.append(arr)
            else:
                wid = w.id
                ways_map[wid] = (s, e, arr)
                ways_by_start[s].append(wid)

    CoastReader().apply_file(str(pbf_path), locations=True)
    used = set()
    stitched = list(closed_rings)
    for wid in list(ways_map.keys()):
        if wid in used:
            continue
        s0, e0, arr0 = ways_map[wid]
        used.add(wid)
        parts = [arr0]
        curr = e0
        while curr != s0:
            nxt = next((cw for cw in ways_by_start.get(curr, ()) if cw not in used), None)
            if nxt is None:
                break
            used.add(nxt)
            _, ne, narr = ways_map[nxt]
            parts.append(narr[1:])
            curr = ne
        merged = np.vstack(parts)
        if curr == s0 and len(merged) >= 4:
            stitched.append(merged)

    tmp = cache_path.with_suffix(".tmp")
    with tmp.open("wb") as dst:
        dst.write(struct.pack("<I", len(stitched)))
        for arr in stitched:
            dst.write(struct.pack("<I", len(arr)))
            dst.write(arr.astype("<f8").tobytes())
    tmp.replace(cache_path)
    print(f"Stitched {len(stitched)} coastline rings to {cache_path.name} in {time.perf_counter() - t0:.2f}s", flush=True)


def load_raw_rings(cache_path: Path):
    raw = cache_path.read_bytes()
    n_rings = struct.unpack_from("<I", raw, 0)[0]
    off = 4
    rings = []
    for _ in range(n_rings):
        c = struct.unpack_from("<I", raw, off)[0]
        off += 4
        arr = np.frombuffer(raw, dtype="<f8", count=c * 2, offset=off).reshape(-1, 2)
        off += c * 16
        rings.append(arr)
    return rings


def project_coast_ring(ring: np.ndarray) -> np.ndarray:
    """Project WGS84 coastline ring to EPSG:3857, extending Antarctica's south seam to -89.999 deg."""
    lon_rad = np.radians(ring[:, 0])
    x = RADIUS * lon_rad
    lat_deg = ring[:, 1]
    is_antarctica_closure = lat_deg.min() <= -85.0 and (ring[:, 0].max() - ring[:, 0].min()) > 350.0
    if is_antarctica_closure:
        lat_clip = np.clip(lat_deg, -89.999, MAX_LAT)
        y = np.where(lat_deg <= -85.0, -POLAR_Y, RADIUS * np.asinh(np.tan(np.radians(lat_clip))))
        x = np.where((lat_deg <= -85.0) & (np.abs(ring[:, 0]) > 179.99), np.sign(ring[:, 0]) * HALF_WORLD, x)
    else:
        lat_clip = np.clip(lat_deg, -MAX_LAT, MAX_LAT)
        y = RADIUS * np.asinh(np.tan(np.radians(lat_clip)))
    return np.column_stack((x, y))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pbf", type=Path, default=DEFAULT_PBF)
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--min-span-m", type=float, default=150.0, help="Drop sub-islet rocks smaller than this ground span (m)")
    parser.add_argument("--tolerance-m", type=float, default=80.0, help="EPSG:3857 simplification tolerance (m)")
    args = parser.parse_args()
    from storage.field_sources import cache_path
    args.cache = cache_path(root=args.cache) if args.cache else cache_path('osm', DEFAULT_CACHE)
    args.cache.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if not args.cache.is_file():
        stitch_coastline_pbf(args.pbf, args.cache)

    rings = load_raw_rings(args.cache)
    t1 = time.perf_counter()

    polys = []
    for r in rings:
        cos_l = max(0.1, math.cos(math.radians(float(r[:, 1].mean()))))
        dx = float(r[:, 0].max() - r[:, 0].min()) * 111320.0 * cos_l
        dy = float(r[:, 1].max() - r[:, 1].min()) * 111320.0
        if max(dx, dy) < args.min_span_m:
            continue
        polys.append(Polygon(project_coast_ring(r)))

    if args.tolerance_m > 0:
        simplified = shapely.simplify(np.array(polys, dtype=object), tolerance=args.tolerance_m, preserve_topology=False)
    else:
        simplified = polys

    valid_rings = []
    min_y_seen = math.inf
    for g in simplified:
        if g is None or g.is_empty:
            continue
        sub_polys = list(g.geoms) if g.geom_type == "MultiPolygon" else ([g] if g.geom_type == "Polygon" else [])
        for poly in sub_polys:
            for ring in (poly.exterior, *poly.interiors):
                pts = np.asarray(ring.coords, dtype="<f8")
                if len(pts) < 4:
                    continue
                min_y_seen = min(min_y_seen, float(pts[:, 1].min()))
                valid_rings.append(pts)

    total_pts = sum(len(pts) for pts in valid_rings)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    with tmp.open("wb") as dst:
        dst.write(struct.pack("<I", len(valid_rings)))
        for pts in valid_rings:
            dst.write(struct.pack("<I", len(pts)))
            dst.write(pts.tobytes())
    tmp.replace(args.output)
    t2 = time.perf_counter()
    print(
        f"Built {args.output.name}: rings={len(valid_rings)}, pts={total_pts}, "
        f"edges={total_pts - len(valid_rings)}, size={args.output.stat().st_size / 1e6:.2f} MB, "
        f"min_y={min_y_seen:.1f} (polar={-POLAR_Y:.1f}) in {t2 - t1:.2f}s (total {t2 - t0:.2f}s)"
    )


if __name__ == "__main__":
    main()
