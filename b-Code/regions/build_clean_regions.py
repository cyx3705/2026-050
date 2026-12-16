"""Build non-overlapping, topologically clean region field & perimeter chunks using GEOS coverage_clean/simplify."""
import argparse
from collections import defaultdict
import time

import numpy as np
from pyproj import Geod
from shapely import (
    STRtree,
    coverage_clean,
    coverage_is_valid,
    coverage_simplify,
    orient_polygons,
    points as make_points,
    union_all,
)
from shapely.geometry import shape
from shapely.ops import transform

from regions.region_index_io import (
    OUT,
    PERIMETER_LEVELS,
    bin_segment,
    load_land_border_tree,
    project_3857,
    read_json,
    to_polygonal,
    update_perimeters_partial,
    update_region_field_partial,
)

ORIG = OUT / "region-original/9469f09"
GEOD = Geod(ellps="WGS84")


def geodesic_area_km2(geom) -> float:
    if geom.is_empty:
        return 0.0
    return abs(GEOD.geometry_area_perimeter(geom)[0]) / 1e6


def load_level_3857(iso3: str, level: int):
    path = ORIG / f"geoBoundaries-{iso3}-ADM{level}.geojson"
    if not path.is_file():
        return [], [], []
    data = read_json(path)
    wgs_geoms, proj_geoms, ids = [], [], []
    for idx, feat in enumerate(data["features"]):
        raw = feat.get("geometry")
        if not raw:
            continue
        wg = to_polygonal(shape(raw))
        if wg.is_empty:
            continue
        pg = to_polygonal(transform(project_3857, wg))
        if pg.is_empty:
            continue
        wgs_geoms.append(wg)
        proj_geoms.append(pg)
        ids.append(feat.get("properties", {}).get("shapeID") or f"{iso3}-L{level}-{idx}")
    return wgs_geoms, proj_geoms, ids


def assign_parents(child_geoms, parent_geoms, parent_ids):
    if not parent_geoms or not child_geoms:
        return [None] * len(child_geoms)
    tree = STRtree(parent_geoms)
    assigned = []
    for cg in child_geoms:
        best_id, best_area = None, -1.0
        for pi in tree.query(cg, predicate="intersects"):
            inter_area = cg.intersection(parent_geoms[pi]).area
            if inter_area > best_area:
                best_area = inter_area
                best_id = parent_ids[pi]
        assigned.append(best_id)
    return assigned


def extract_binned_edges(cells_meta, cell_geoms, skip_adm1_map, lod: int, land_tree=None, coast_distance=3500.0):
    """Extract mutually exclusive tiered edges into cell bins for one LOD."""
    adj = defaultdict(list)
    for key, geom in zip(cells_meta, cell_geoms):
        if geom.is_empty:
            continue
        polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        for poly in polys:
            poly = orient_polygons(poly)
            for ring in [poly.exterior, *poly.interiors]:
                coords = list(ring.coords)
                for a, b in zip(coords, coords[1:]):
                    if a != b:
                        ep = (a, b) if a < b else (b, a)
                        adj[ep].append((a == ep[0], key))

    single_edges = []
    perim_bins = defaultdict(list)
    region_bins = defaultdict(list)
    for (a, b), sides in adj.items():
        if len(sides) == 1:
            iso = sides[0][1][0]
            if land_tree is None:
                bin_segment(perim_bins, (iso, 0, False, lod), a, b)
            else:
                single_edges.append((iso, a, b))
        elif len(sides) == 2 and sides[0][0] != sides[1][0]:
            left, right = sides[0][1], sides[1][1]
            if left[0] != right[0]:
                bin_segment(perim_bins, (min(left[0], right[0]), 0, False, lod), a, b)
            elif lod < 3:
                iso = left[0]
                early = skip_adm1_map[iso]
                if left[1] != right[1]:
                    bin_segment(region_bins, (iso, 2 if early else 1, early, lod), a, b)
                elif left[2] != right[2]:
                    if lod == 2 and not early:
                        continue
                    bin_segment(region_bins, (iso, 2, early, lod), a, b)

    if single_edges and land_tree is not None:
        mids = make_points([((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5) for _, a, b in single_edges])
        for idx in set(land_tree.query(mids, predicate="dwithin", distance=coast_distance)[0].tolist()):
            iso, a, b = single_edges[idx]
            bin_segment(perim_bins, (iso, 0, False, lod), a, b)
    return perim_bins, region_bins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--countries", nargs="+", required=True, help="ISO3 codes to clean together")
    parser.add_argument("--gap-width", type=float, default=50.0)
    parser.add_argument("--snap", type=float, default=2.0)
    parser.add_argument("--strip-coastlines", action="store_true", help="Drop coastal perimeter segments globally using land borders")
    parser.add_argument("--coast-distance", type=float, default=3500.0)
    parser.add_argument("--no-skip-adm1", action="store_true", help="Always show ADM1 at provincial zoom instead of promoting ADM2")
    args = parser.parse_args()

    t0 = time.perf_counter()
    land_tree = load_land_border_tree() if args.strip_coastlines else None
    target_isos = {c.upper() for c in args.countries}
    cells_meta, raw_cells, skip_adm1_map = [], [], {}

    for iso in sorted(target_isos):
        wgs1, proj1, ids1 = load_level_3857(iso, 1)
        wgs2, proj2, ids2 = load_level_3857(iso, 2)
        adm1_areas = [geodesic_area_km2(g) for g in wgs1]
        median_km2 = float(np.median(adm1_areas)) if adm1_areas else None
        skip = False
        if not args.no_skip_adm1 and median_km2 is not None and median_km2 < 2500.0 and wgs2:
            u1 = union_all(wgs1)
            total = geodesic_area_km2(u1)
            if total > 0 and geodesic_area_km2(u1.intersection(union_all(wgs2))) / total >= 0.95:
                skip = True
        skip_adm1_map[iso] = skip

        if proj2:
            parents = assign_parents(proj2, proj1, ids1)
            for p_id, c_id, geom in zip(parents, ids2, proj2):
                cells_meta.append((iso, p_id or c_id, c_id))
                raw_cells.append(geom)
        elif proj1:
            for p_id, geom in zip(ids1, proj1):
                cells_meta.append((iso, p_id, p_id))
                raw_cells.append(geom)
        print(f"Loaded {iso}: ADM1={len(proj1)}, ADM2={len(proj2)}, skipAdm1={skip}", flush=True)

    t1 = time.perf_counter()
    cleaned = coverage_clean(raw_cells, gap_width=args.gap_width, snapping_distance=args.snap)
    if not coverage_is_valid(cleaned):
        raise SystemExit("coverage_clean did not produce a valid coverage")
    t2 = time.perf_counter()
    print(f"Joint coverage_clean ({len(raw_cells)} cells): {t2 - t1:.3f}s", flush=True)

    all_perim_bins, all_region_bins = defaultdict(list), defaultdict(list)
    for lod, tol in enumerate(PERIMETER_LEVELS):
        geoms = cleaned if tol == 0 else coverage_simplify(cleaned, tol)
        p_bins, r_bins = extract_binned_edges(cells_meta, geoms, skip_adm1_map, lod, land_tree, args.coast_distance)
        for k, v in p_bins.items():
            all_perim_bins[k].extend(v)
        for k, v in r_bins.items():
            all_region_bins[k].extend(v)
    t3 = time.perf_counter()

    p_count, p_name = update_perimeters_partial(target_isos, all_perim_bins, land_tree=land_tree, coast_distance=args.coast_distance)
    r_count, r_name = update_region_field_partial(target_isos, all_region_bins, skip_adm1_map=skip_adm1_map)
    t4 = time.perf_counter()
    print(f"Updated indexes in {t4 - t3:.3f}s -> {p_name} ({p_count} chunks), {r_name} ({r_count} chunks)", flush=True)
    print(f"TOTAL elapsed: {t4 - t0:.3f}s", flush=True)


if __name__ == "__main__":
    main()
