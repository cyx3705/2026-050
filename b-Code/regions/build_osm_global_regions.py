"""Compile global OSM administrative boundaries (tier 0/1/2) into staged region indexes.

Architecture:
1. Reads active boundaries once from admin-only.osm.pbf and caches to admin-active-cache.pkl.
2. Slices 边界场/exterior.bin via recursive quadtree into 2-deg land/coastal tiles (land-tiles-2deg.pkl).
3. Distributes ways into country-grouped shards executed in parallel via ProcessPoolExecutor,
   persisting each completed shard atomically to region-shards/shard-NNN.pkl for resume safety.
4. Merges completed shards in deterministic (country, tier, lod) order to region-perimeters & region-field.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
from pathlib import Path
import pickle
import struct
import time

import numpy as np
import osmium
import shapely
from shapely import STRtree, clip_by_rect, make_valid, node, polygonize, union_all
from shapely.geometry import LineString, Point, Polygon

from regions.region_index_io import (
    CELL,
    OUT,
    PERIMETER_LEVELS,
    RADIUS,
    bin_segment,
    load_land_border_tree,
    mercator_lat,
    project_3857_coords,
    write_json,
    write_perimeters_full,
    write_region_field_full,
)

STAGE_DIR = OUT / "osm-planet-stage"
DEFAULT_PBF = STAGE_DIR / "admin-only.osm.pbf"
DEFAULT_CACHE = "admin-active-cache.pkl"
DEFAULT_TILES = STAGE_DIR / "land-tiles-2deg.pkl"
DEFAULT_SHARDS = STAGE_DIR / "region-shards"

# Curated overrides where OSM national conventions differ from the count-based heuristic.
LEVEL_OVERRIDES = {
    "BEL": (4, 6),   # 3 Regions + 10 Provinces
    "NLD": (4, 8),   # 12 Provinces + 349 Municipalities
    "LUX": (6, 8),   # 13 Cantons + 100 Communes
    "HUN": (6, 7),   # 20 Counties + 174 Districts
    "ROU": (4, 8),   # 42 Counties + 3179 UAT (level 7 covers only Bucharest sectors)
    "BRA": (4, 8),   # 27 States + 5603 Municipalities
    "JPN": (4, 7),   # 47 Prefectures + 1742 Municipalities
    "IND": (4, 5),   # 36 States/UT + 785 Districts
    "GBR": (4, 6),   # 4 Nations + 139 Counties/Unitary Authorities
    "CHN": (4, 6),   # 32 Provinces + 2883 Counties/Districts
    "PRT": (6, 7),   # 18 Distritos + 308 Concelhos (level 4 only covers Azores & Madeira)
    "SRB": (6, 8),   # 25 Districts + 147 Municipalities (level 4 excludes Central Serbia)
    "SVN": (7, 8),   # 11 Regions + 218 Municipalities
    "MKD": (7, 8),   # 80 Municipalities + 1746 Sub-units
    "MLT": (7, 8),   # 6 Regions + 68 Local Councils
    "AND": (None, 7),  # 7 Parishes promoted via skipAdm1
}

_WORKER_GRID = None
_WORKER_BORDER_LINES = None


def _merc_x(lon_deg: float) -> float:
    return RADIUS * math.radians(lon_deg)


def _merc_y(lat_deg: float) -> float:
    lat_c = max(-85.0511287798066, min(85.0511287798066, lat_deg))
    return RADIUS * math.log(math.tan(math.pi / 4.0 + math.radians(lat_c) / 2.0))


def _cell_of_pt(x: float, y: float) -> tuple[int, int]:
    cx = max(0, min(179, math.floor((math.degrees(x / RADIUS) + 180.0) / CELL)))
    cy = max(0, min(89, math.floor((mercator_lat(y) + 90.0) / CELL)))
    return cx, cy


def _cells_of_bounds(bounds: tuple[float, float, float, float]) -> list[tuple[int, int]]:
    minx, miny, maxx, maxy = bounds
    c0 = max(0, math.floor((math.degrees(minx / RADIUS) + 180.0) / CELL))
    c1 = min(179, math.floor((math.degrees(maxx / RADIUS) + 180.0) / CELL))
    r0 = max(0, math.floor((mercator_lat(miny) + 90.0) / CELL))
    r1 = min(89, math.floor((mercator_lat(maxy) + 90.0) / CELL))
    return [(cx, cy) for cx in range(c0, c1 + 1) for cy in range(r0, r1 + 1)]


def pick_country_levels(iso: str, counts: dict[int, int]) -> tuple[int | None, int | None]:
    """Select provincial (tier 1) and county/district (tier 2) OSM admin_levels for a country."""
    if iso in LEVEL_OVERRIDES:
        p, c = LEVEL_OVERRIDES[iso]
        return (p if counts.get(p, 0) >= 2 else None, c if counts.get(c, 0) >= 2 else None)

    prov = None
    for cand in (4, 5, 6, 3):
        if counts.get(cand, 0) >= 2:
            prov = cand
            break

    county = None
    cands = [lvl for lvl in (5, 6, 7, 8) if (prov is None or lvl > prov) and counts.get(lvl, 0) >= 2]
    if cands:
        good = [lvl for lvl in cands if counts[lvl] <= 12000]
        if 6 in good and counts[6] >= 10 and not (prov and counts[6] < 3 * counts[prov] and 8 in good):
            county = 6
        elif good:
            county = max(good, key=lambda l: (1 if 5 <= l <= 7 else 0, counts[l]))
        else:
            county = min(cands)
    return prov, county


def build_or_load_land_tiles(coast_bin: Path, tiles_path: Path) -> dict:
    """Slice 边界场/exterior.bin into 2-deg tiles once (solid land cells vs coastal patches)."""
    if tiles_path.is_file():
        t0 = time.perf_counter()
        with tiles_path.open("rb") as f:
            grid = pickle.load(f)
        print(f"Loaded {tiles_path.name} ({len(grid)} land cells) in {time.perf_counter() - t0:.2f}s", flush=True)
        return grid

    t0 = time.perf_counter()
    raw = coast_bin.read_bytes()
    n_rings = struct.unpack_from("<I", raw, 0)[0]
    off = 4
    polys = []
    for _ in range(n_rings):
        c = struct.unpack_from("<I", raw, off)[0]
        off += 4
        arr = np.frombuffer(raw, dtype="<f8", count=c * 2, offset=off).reshape(-1, 2)
        off += c * 16
        if c >= 4 and arr[:, 1].min() > -3e7:
            polys.append(Polygon(arr))

    invalid_mask = ~shapely.is_valid(polys)
    if invalid_mask.any():
        idxs = np.where(invalid_mask)[0]
        fixed = shapely.make_valid(np.array([polys[i] for i in idxs], dtype=object))
        for i, g in zip(idxs, fixed):
            polys[i] = g

    tiles = defaultdict(list)

    def safe_clip(geom, x0, y0, x1, y1):
        try:
            return clip_by_rect(geom, x0, y0, x1, y1)
        except Exception:
            return make_valid(geom).intersection(shapely.box(x0, y0, x1, y1))

    def slice_quad(geom, c0, c1, r0, r1):
        if geom.is_empty:
            return
        if c1 - c0 == 1 and r1 - r0 == 1:
            tiles[(c0, r0)].append(geom)
            return
        if c1 - c0 >= r1 - r0:
            mid = (c0 + c1) // 2
            mx = _merc_x(mid * CELL - 180)
            minx, miny, maxx, maxy = geom.bounds
            left = geom if maxx <= mx else (Polygon() if minx >= mx else safe_clip(geom, minx - 1, miny - 1, mx, maxy + 1))
            right = geom if minx >= mx else (Polygon() if maxx <= mx else safe_clip(geom, mx, miny - 1, maxx + 1, maxy + 1))
            if not left.is_empty:
                slice_quad(left, c0, mid, r0, r1)
            if not right.is_empty:
                slice_quad(right, mid, c1, r0, r1)
        else:
            mid = (r0 + r1) // 2
            my = _merc_y(mid * CELL - 90)
            minx, miny, maxx, maxy = geom.bounds
            bot = geom if maxy <= my else (Polygon() if miny >= my else safe_clip(geom, minx - 1, miny - 1, maxx + 1, my))
            top = geom if miny >= my else (Polygon() if maxy <= my else safe_clip(geom, minx - 1, my, maxx + 1, maxy + 1))
            if not bot.is_empty:
                slice_quad(bot, c0, c1, r0, mid)
            if not top.is_empty:
                slice_quad(top, c0, c1, mid, r1)

    for p in polys:
        if p.is_empty:
            continue
        minx, miny, maxx, maxy = p.bounds
        c0 = max(0, math.floor((math.degrees(minx / RADIUS) + 180) / CELL))
        c1 = min(180, math.floor((math.degrees(maxx / RADIUS) + 180) / CELL) + 1)
        r0 = max(0, math.floor((mercator_lat(miny) + 90) / CELL))
        r1 = min(90, math.floor((mercator_lat(maxy) + 90) / CELL) + 1)
        if c0 < c1 and r0 < r1:
            slice_quad(p, c0, c1, r0, r1)

    grid = {}
    for (cx, cy), plist in tiles.items():
        x0, x1 = _merc_x(cx * CELL - 180), _merc_x((cx + 1) * CELL - 180)
        y0, y1 = _merc_y(cy * CELL - 90), _merc_y((cy + 1) * CELL - 90)
        cell_area = (x1 - x0) * (y1 - y0)
        u = union_all(plist) if len(plist) > 1 else plist[0]
        if u.area >= cell_area * 0.9999:
            grid[(cx, cy)] = (True, None)
        else:
            grid[(cx, cy)] = (False, u.buffer(150.0))

    tmp = tiles_path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(grid, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(tiles_path)
    print(f"Built {tiles_path.name} ({len(grid)} cells) in {time.perf_counter() - t0:.2f}s", flush=True)
    return grid


def extract_active_osm_data(pbf_path: Path, cache_path: Path, skip_adm1_km2: float):
    """Extract active ways (tier 0 + chosen tier 1/2 per country) and cache to disk."""
    t0 = time.perf_counter()
    rels = {}
    needed_ways = set()
    country_ways = set()

    class Pass1(osmium.SimpleHandler):
        def relation(self, r):
            t = r.tags
            if t.get("boundary") != "administrative":
                return
            ls = t.get("admin_level", "")
            if not ls.isdigit():
                return
            lvl = int(ls)
            if not (2 <= lvl <= 8):
                return
            iso3 = t.get("ISO3166-1:alpha3") or ""
            iso2 = t.get("ISO3166-1:alpha2") or t.get("ISO3166-1") or ""
            iso2_sub = t.get("ISO3166-2") or ""
            if lvl == 2 and len(iso3) != 3:
                return
            wrefs, subrefs = [], []
            for m in r.members:
                if m.type == "w" and m.role in ("outer", "inner", ""):
                    wrefs.append((m.ref, m.role))
                    needed_ways.add(m.ref)
                    if lvl == 2:
                        country_ways.add(m.ref)
                elif m.type == "r" and m.role in ("subarea", ""):
                    subrefs.append(m.ref)
            rels[r.id] = (lvl, iso3, iso2, iso2_sub, wrefs, subrefs)

    Pass1().apply_file(str(pbf_path))
    country_way_wgs, way_sample_pt = {}, {}

    class Pass2Sample(osmium.SimpleHandler):
        def way(self, w):
            wid = w.id
            if wid not in needed_ways:
                return
            if wid in country_ways:
                coords = [(n.lon, n.lat) for n in w.nodes if n.location.valid()]
                if len(coords) >= 2:
                    country_way_wgs[wid] = LineString(coords)
                    way_sample_pt[wid] = coords[len(coords) // 2]
            else:
                for n in w.nodes:
                    if n.location.valid():
                        way_sample_pt[wid] = (n.lon, n.lat)
                        break

    Pass2Sample().apply_file(str(pbf_path), locations=True)

    country_polys, country_isos, iso_to_poly, rel_owner, iso2_to_3 = [], [], {}, {}, {}
    for rid, (lvl, iso3, iso2, _, wrefs, subrefs) in rels.items():
        if lvl != 2:
            continue
        if iso2:
            iso2_to_3[iso2] = iso3
        lines = [country_way_wgs[wid] for wid, role in wrefs if wid in country_way_wgs and role != "inner"]
        if not lines:
            lines = [country_way_wgs[wid] for wid, _ in wrefs if wid in country_way_wgs]
        if not lines:
            continue
        noded = node(union_all(lines))
        poly_col = polygonize([noded])
        polys = list(poly_col.geoms) if hasattr(poly_col, "geoms") else ([poly_col] if not poly_col.is_empty else [])
        poly = make_valid(union_all(polys)) if polys else Polygon()
        if not poly.is_empty:
            country_polys.append(poly)
            country_isos.append(iso3)
            iso_to_poly[iso3] = poly
            rel_owner[rid] = iso3
            for sr in subrefs:
                rel_owner.setdefault(sr, iso3)

    for _ in range(5):
        changed = 0
        for rid, (_, _, _, _, _, subrefs) in rels.items():
            if rid in rel_owner:
                for sr in subrefs:
                    if sr not in rel_owner:
                        rel_owner[sr] = rel_owner[rid]
                        changed += 1
        if not changed:
            break

    country_tree = STRtree(country_polys)
    country_lvl_counts = defaultdict(Counter)
    for rid, (lvl, _, _, iso2_sub, wrefs, _) in rels.items():
        if lvl == 2:
            continue
        owner = rel_owner.get(rid)
        if not owner and iso2_sub and "-" in iso2_sub:
            owner = iso2_to_3.get(iso2_sub.split("-")[0])
        if not owner:
            pts = [way_sample_pt[wid] for wid, _ in wrefs if wid in way_sample_pt]
            if pts:
                cx = sum(p[0] for p in pts) / len(pts)
                cy = sum(p[1] for p in pts) / len(pts)
                hits = country_tree.query(Point(cx, cy), predicate="intersects")
                if len(hits) == 1:
                    owner = country_isos[int(hits[0])]
                else:
                    votes = Counter()
                    for p in pts[:20]:
                        for hi in country_tree.query(Point(p[0], p[1]), predicate="intersects"):
                            votes[country_isos[int(hi)]] += 1
                    if votes:
                        owner = votes.most_common(1)[0][0]
        if owner:
            rel_owner[rid] = owner
            country_lvl_counts[owner][lvl] += 1

    country_levels = {iso: pick_country_levels(iso, dict(country_lvl_counts[iso])) for iso in sorted(iso_to_poly)}
    skip_adm1_map = {}
    prov_areas = defaultdict(list)
    for rid, (lvl, _, _, _, wrefs, _) in rels.items():
        owner = rel_owner.get(rid)
        if not owner or lvl == 2:
            continue
        prov_lvl, county_lvl = country_levels[owner]
        if lvl != prov_lvl or county_lvl is None:
            continue
        pts = [way_sample_pt[wid] for wid, _ in wrefs if wid in way_sample_pt]
        if len(pts) >= 2:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            mean_lat = sum(ys) / len(ys)
            dx_km = (max(xs) - min(xs)) * 111.32 * max(0.1, math.cos(math.radians(mean_lat)))
            dy_km = (max(ys) - min(ys)) * 111.32
            prov_areas[owner].append(dx_km * dy_km * 0.55)
    for iso in iso_to_poly:
        prov_lvl, county_lvl = country_levels[iso]
        areas = prov_areas.get(iso)
        skip_adm1_map[iso] = bool(
            (prov_lvl is None and county_lvl is not None)
            or (areas and float(np.median(areas)) < skip_adm1_km2)
        )

    way_countries = defaultdict(set)
    way_subrels = defaultdict(lambda: defaultdict(set))
    for rid, (lvl, iso3, _, _, wrefs, _) in rels.items():
        if lvl == 2:
            for wid, _ in wrefs:
                way_countries[wid].add(iso3)
            continue
        owner = rel_owner.get(rid)
        if not owner:
            continue
        prov_lvl, county_lvl = country_levels[owner]
        tier = 1 if lvl == prov_lvl else (2 if lvl == county_lvl else None)
        if tier is None:
            continue
        for wid, _ in wrefs:
            way_subrels[wid][(owner, tier)].add(rid)

    active_wids = set(way_countries) | set(way_subrels)
    way_coords_3857 = {}

    class Pass3ActiveWays(osmium.SimpleHandler):
        def way(self, w):
            wid = w.id
            if wid not in active_wids:
                return
            tags = w.tags
            if (
                tags.get("maritime") == "yes"
                or tags.get("boundary_type") == "maritime"
                or tags.get("natural") == "coastline"
            ):
                return
            coords = [(n.lon, n.lat) for n in w.nodes if n.location.valid()]
            if len(coords) >= 2:
                way_coords_3857[wid] = project_3857_coords(np.asarray(coords, dtype=np.float64))

    Pass3ActiveWays().apply_file(str(pbf_path), locations=True)
    way_countries_plain = {wid: tuple(sorted(isos)) for wid, isos in way_countries.items() if wid in way_coords_3857}
    way_subrels_plain = {}
    for wid, sub in way_subrels.items():
        if wid not in way_coords_3857 or wid in way_countries_plain:
            continue
        best_iso, best_tier = min(sub.keys(), key=lambda k: (k[1], k[0]))
        ref_count = sum(len(rset) for rset in sub.values())
        way_subrels_plain[wid] = (best_iso, best_tier, ref_count)

    payload = (sorted(iso_to_poly), country_levels, skip_adm1_map, way_countries_plain, way_subrels_plain, way_coords_3857)
    tmp = cache_path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(cache_path)
    print(f"Cached {cache_path.name} in {time.perf_counter() - t0:.2f}s", flush=True)
    return payload


def _init_worker(tiles_path_str: str):
    global _WORKER_GRID, _WORKER_BORDER_LINES
    with Path(tiles_path_str).open("rb") as f:
        _WORKER_GRID = pickle.load(f)
    _WORKER_BORDER_LINES = load_land_border_tree()


def _process_shard(task):
    """Process one shard of ways against pre-sliced 2-deg land tiles and write checkpoint .pkl."""
    shard_idx, items, skip_adm1_map, out_path_str = task
    out_path = Path(out_path_str)
    if out_path.is_file():
        return shard_idx, True, 0, {}, {}

    grid = _WORKER_GRID
    land_border_tree = _WORKER_BORDER_LINES
    perim_bins = defaultdict(list)
    region_bins = defaultdict(list)
    kept_tier = Counter()
    dropped_coastal = Counter()

    for kind, wid, meta, arr in items:
        line = LineString(arr)
        cells = _cells_of_bounds(line.bounds)
        cell_entries = [grid[c] for c in cells if c in grid]
        if not cell_entries:
            tier = 0 if kind == 0 else meta[1]
            dropped_coastal[tier] += 1
            continue

        all_solid = (len(cell_entries) == len(cells)) and all(entry[0] for entry in cell_entries)

        if kind == 0:
            owners = meta
            if len(owners) == 1:
                if land_border_tree is None:
                    dropped_coastal[0] += 1
                    continue
                mid = line.interpolate(0.5, normalized=True)
                if len(land_border_tree.query(mid, predicate="dwithin", distance=8000.0)) == 0:
                    dropped_coastal[0] += 1
                    continue
            if not all_solid:
                patches = [entry[1] for entry in cell_entries if not entry[0] and entry[1] is not None]
                if patches and not any(entry[0] for entry in cell_entries):
                    if not line.intersects(union_all(patches) if len(patches) > 1 else patches[0]):
                        dropped_coastal[0] += 1
                        continue
            kept_tier[0] += 1
            iso = owners[0]
            for lod, tol in enumerate(PERIMETER_LEVELS):
                geom = line if tol == 0 else line.simplify(tol, preserve_topology=False)
                coords = list(geom.coords)
                for a, b in zip(coords, coords[1:]):
                    bin_segment(perim_bins, (iso, 0, False, lod), a, b)
            continue

        best_iso, best_tier, ref_count = meta
        if all_solid:
            clipped = line
        else:
            mid = line.interpolate(0.5, normalized=True)
            mid_cell = grid.get(_cell_of_pt(mid.x, mid.y))
            if mid_cell is None and ref_count == 1:
                dropped_coastal[best_tier] += 1
                continue

            if ref_count == 1 and mid_cell is not None and not mid_cell[0]:
                patch = mid_cell[1]
                if not (patch.contains(mid) and patch.boundary.distance(mid) > 350.0):
                    dropped_coastal[best_tier] += 1
                    continue

            patches = [entry[1] for entry in cell_entries if not entry[0] and entry[1] is not None]
            has_solid = any(entry[0] for entry in cell_entries)
            if not patches:
                clipped = line
            elif has_solid:
                solid_boxes = [
                    shapely.box(_merc_x(cx * CELL - 180), _merc_y(cy * CELL - 90), _merc_x((cx + 1) * CELL - 180), _merc_y((cy + 1) * CELL - 90))
                    for (cx, cy) in cells
                    if grid.get((cx, cy), (False,))[0]
                ]
                local_land = union_all([*patches, *solid_boxes])
                clipped = line.intersection(local_land)
            else:
                local_land = union_all(patches) if len(patches) > 1 else patches[0]
                clipped = line.intersection(local_land)
            if clipped.is_empty:
                dropped_coastal[best_tier] += 1
                continue

        early = skip_adm1_map[best_iso]
        out_level = 2 if (best_tier == 1 and early) else best_tier
        kept_tier[best_tier] += 1

        parts = list(clipped.geoms) if hasattr(clipped, "geoms") else [clipped]
        for lod in range(len(PERIMETER_LEVELS)):
            if lod >= 3 or (out_level == 2 and not early and lod == 2):
                continue
            tol = PERIMETER_LEVELS[lod]
            for part in parts:
                if part.geom_type != "LineString":
                    continue
                geom = part if tol == 0 else part.simplify(tol, preserve_topology=False)
                coords = list(geom.coords)
                for a, b in zip(coords, coords[1:]):
                    bin_segment(region_bins, (best_iso, out_level, early, lod), a, b)

    tmp = out_path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump((dict(perim_bins), dict(region_bins), dict(kept_tier), dict(dropped_coastal)), f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(out_path)
    return shard_idx, False, len(items), dict(kept_tier), dict(dropped_coastal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pbf", type=Path, default=DEFAULT_PBF)
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--tiles", type=Path, default=DEFAULT_TILES)
    parser.add_argument("--shards-dir", type=Path, default=DEFAULT_SHARDS)
    parser.add_argument("--output-dir", type=Path, default=STAGE_DIR)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--shard-size", type=int, default=15000, help="Target ways per persistent shard")
    parser.add_argument("--skip-adm1-km2", type=float, default=2500.0)
    parser.add_argument("--force-shards", action="store_true", help="Recompute shards even if checkpoint exists")
    args = parser.parse_args()
    from storage.field_sources import cache_path, COAST_RINGS, DATA, require_staging
    args.output_dir = require_staging(args.output_dir)
    # Keep administrative tiles and worker checkpoints tied to the same exterior.
    import json
    key = json.loads((DATA/'边界场/field.json').read_bytes())['exterior']['sha256']
    args.tiles = require_staging(args.tiles.with_name(f'{args.tiles.stem}-{key}{args.tiles.suffix}'))
    args.shards_dir = require_staging(args.shards_dir / key)
    args.cache = cache_path(root=args.cache) if args.cache else cache_path('osm', DEFAULT_CACHE)
    args.cache.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if args.cache.is_file():
        with args.cache.open("rb") as f:
            isos, country_levels, skip_adm1_map, way_countries, way_subrels, way_coords_3857 = pickle.load(f)
        print(f"Loaded {args.cache.name} ({len(way_coords_3857)} active ways) in {time.perf_counter() - t0:.2f}s", flush=True)
    else:
        isos, country_levels, skip_adm1_map, way_countries, way_subrels, way_coords_3857 = extract_active_osm_data(
            args.pbf, args.cache, args.skip_adm1_km2
        )

    build_or_load_land_tiles(COAST_RINGS, args.tiles)

    args.shards_dir.mkdir(parents=True, exist_ok=True)
    # Build deterministic ordered shards by (owner iso, wid)
    all_items = []
    for wid, owners in way_countries.items():
        all_items.append((owners[0], 0, wid, owners, way_coords_3857[wid]))
    for wid, meta in way_subrels.items():
        all_items.append((meta[0], 1, wid, meta, way_coords_3857[wid]))
    all_items.sort(key=lambda row: (row[0], row[1], row[2]))

    shards = []
    for start in range(0, len(all_items), args.shard_size):
        chunk = [(row[1], row[2], row[3], row[4]) for row in all_items[start : start + args.shard_size]]
        s_idx = start // args.shard_size
        s_path = args.shards_dir / f"shard-{s_idx:03d}.pkl"
        if args.force_shards:
            s_path.unlink(missing_ok=True)
        shards.append((s_idx, chunk, skip_adm1_map, str(s_path)))

    del all_items, way_coords_3857
    t1 = time.perf_counter()
    pending = [t for t in shards if not Path(t[3]).is_file()]
    print(f"Prepared {len(shards)} shards ({len(shards) - len(pending)} cached, {len(pending)} pending) on {args.workers} workers", flush=True)

    if pending:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(str(args.tiles),)) as pool:
            futs = [pool.submit(_process_shard, t) for t in pending]
            done_n = 0
            for fut in as_completed(futs):
                s_idx, cached, count, kept, dropped = fut.result()
                done_n += 1
                if done_n % 5 == 0 or done_n == len(pending):
                    print(f"  shard {done_n}/{len(pending)} done (#{s_idx:03d}, ways={count}, kept={kept}, dropped={dropped})", flush=True)

    t2 = time.perf_counter()
    perim_bins = defaultdict(list)
    region_bins = defaultdict(list)
    total_kept, total_dropped = Counter(), Counter()
    for s_idx in range(len(shards)):
        s_path = args.shards_dir / f"shard-{s_idx:03d}.pkl"
        with s_path.open("rb") as f:
            p_b, r_b, k_c, d_c = pickle.load(f)
        for k, v in p_b.items():
            perim_bins[k].extend(v)
        for k, v in r_b.items():
            region_bins[k].extend(v)
        total_kept.update(k_c)
        total_dropped.update(d_c)

    t3 = time.perf_counter()
    print(f"Merged {len(shards)} shards in {t3 - t2:.2f}s | kept={dict(total_kept)} | dropped={dict(total_dropped)}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sources = {
        iso: {
            "source": "OpenStreetMap Planet 2026-11-16",
            "provLevel": country_levels[iso][0],
            "countyLevel": country_levels[iso][1],
        }
        for iso in isos
    }
    p_count, p_name = write_perimeters_full(perim_bins, sources, out_dir=args.output_dir)
    r_count, r_name = write_region_field_full(region_bins, isos, sources, skip_adm1_map=skip_adm1_map, out_dir=args.output_dir)
    write_json(args.output_dir / "region-build-report.json", {
        "countries": len(isos),
        "shards": len(shards),
        "keptWaysByTier": dict(total_kept),
        "droppedCoastalByTier": dict(total_dropped),
        "perimeterChunks": p_count,
        "perimeterBinary": p_name,
        "regionChunks": r_count,
        "regionBinary": r_name,
        "elapsedSeconds": round(time.perf_counter() - t0, 2),
    })
    print(f"Done in {time.perf_counter() - t0:.2f}s: {p_name} ({p_count} chunks) & {r_name} ({r_count} chunks)", flush=True)


if __name__ == "__main__":
    main()
