"""Build clean, topologically edge-matched region-field and region-perimeters directly from GADM v4.1 GeoPackages."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import sqlite3
import time

import shapefile
from shapely import (
    box,
    coverage_clean,
    coverage_is_valid,
    coverage_simplify,
    from_wkb,
    intersection,
    make_valid,
    orient_polygons,
    points as make_points,
    transform as shapely_transform,
    union_all,
)
from shapely.geometry import shape
from water.water_sources import LAND as WATER_LAND

from regions.region_index_io import (
    OUT,
    PERIMETER_LEVELS,
    bin_segment,
    load_land_border_tree,
    project_3857_coords,
    to_polygonal,
    write_perimeters_full,
    write_region_field_full,
)

GADM_DIR = OUT / "gadm41"
ENVELOPE_SIZES = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}


def decode_gpkg_geom(blob: bytes):
    env_type = (blob[3] >> 1) & 0x07
    return from_wkb(blob[8 + ENVELOPE_SIZES[env_type]:])


def load_gadm_country(gpkg_path: Path):
    con = sqlite3.connect(str(gpkg_path))
    tables = {r[0] for r in con.execute("SELECT table_name FROM gpkg_contents")}
    if "ADM_ADM_2" in tables:
        rows = con.execute("SELECT GID_0, GID_1, GID_2, geom FROM ADM_ADM_2 WHERE geom IS NOT NULL").fetchall()
    elif "ADM_ADM_1" in tables:
        rows = [(g0, g1, g1, blob) for g0, g1, blob in con.execute("SELECT GID_0, GID_1, geom FROM ADM_ADM_1 WHERE geom IS NOT NULL")]
    elif "ADM_ADM_0" in tables:
        rows = [(g0, g0, g0, blob) for g0, blob in con.execute("SELECT GID_0, geom FROM ADM_ADM_0 WHERE geom IS NOT NULL")]
    else:
        rows = []
    con.close()

    meta, geoms = [], []
    for g0, g1, g2, blob in rows:
        geom = to_polygonal(shapely_transform(decode_gpkg_geom(blob), project_3857_coords))
        if not geom.is_empty:
            meta.append((g0, g1 or g0, g2 or g1 or g0))
            geoms.append(geom)
    return meta, geoms


def load_land_mask(geoms):
    if not WATER_LAND.is_file():
        return None
    minx = min(g.bounds[0] for g in geoms)
    miny = min(g.bounds[1] for g in geoms)
    maxx = max(g.bounds[2] for g in geoms)
    maxy = max(g.bounds[3] for g in geoms)
    clip_box = box(minx - 5000.0, miny - 5000.0, maxx + 5000.0, maxy + 5000.0)
    parts = []
    with shapefile.Reader(str(WATER_LAND)) as reader:
        for rec in reader.iterShapes():
            g = to_polygonal(shapely_transform(make_valid(shape(rec.__geo_interface__)), project_3857_coords))
            if not g.is_empty and g.intersects(clip_box):
                c = g.intersection(clip_box)
                if not c.is_empty:
                    parts.append(c)
    return union_all(parts) if parts else None


def extract_binned_edges(cells_meta, cell_geoms, lod: int, land_tree=None, coast_distance=3500.0):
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
    perim_bins, region_bins = defaultdict(list), defaultdict(list)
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
                if left[1] != right[1]:
                    bin_segment(region_bins, (iso, 1, False, lod), a, b)
                elif left[2] != right[2] and lod != 2:
                    bin_segment(region_bins, (iso, 2, False, lod), a, b)

    if single_edges and land_tree is not None:
        mids = make_points([((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5) for _, a, b in single_edges])
        for idx in set(land_tree.query(mids, predicate="dwithin", distance=coast_distance)[0].tolist()):
            iso, a, b = single_edges[idx]
            bin_segment(perim_bins, (iso, 0, False, lod), a, b)
    return perim_bins, region_bins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coast-distance", type=float, default=3500.0)
    args = parser.parse_args()

    t0 = time.perf_counter()
    gpkg_files = sorted(GADM_DIR.glob("gadm41_*.gpkg"))
    if not gpkg_files:
        raise SystemExit(f"No GADM GeoPackages found in {GADM_DIR}")

    all_meta, all_geoms, isos, sources = [], [], [], {}
    for path in gpkg_files:
        iso = path.stem.split("_")[1].upper()
        isos.append(iso)
        with path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        meta, geoms = load_gadm_country(path)
        all_meta.extend(meta)
        all_geoms.extend(geoms)
        sources[iso] = {"source": "GADM v4.1", "file": path.name, "sha256": sha, "units": len(geoms)}
        print(f"Loaded GADM {iso}: {len(geoms)} units", flush=True)

    t1 = time.perf_counter()
    land_mask = load_land_mask(all_geoms)
    if land_mask is not None:
        clipped_meta, clipped_geoms = [], []
        for m, g in zip(all_meta, intersection(all_geoms, land_mask)):
            cg = to_polygonal(g)
            if not cg.is_empty:
                clipped_meta.append(m)
                clipped_geoms.append(cg)
        all_meta, all_geoms = clipped_meta, clipped_geoms
        print(f"Clipped to ne_10m_land: {len(all_geoms)} land units", flush=True)

    cleaned = coverage_clean(all_geoms, gap_width=10.0, snapping_distance=0.5)
    if not coverage_is_valid(cleaned):
        raise SystemExit("coverage_clean failed to produce valid coverage")
    t2 = time.perf_counter()

    land_tree = load_land_border_tree()
    all_perim_bins, all_region_bins = defaultdict(list), defaultdict(list)
    for lod, tol in enumerate(PERIMETER_LEVELS):
        geoms = cleaned if tol == 0 else coverage_simplify(cleaned, tol)
        p_bins, r_bins = extract_binned_edges(all_meta, geoms, lod, land_tree, args.coast_distance)
        for k, v in p_bins.items():
            all_perim_bins[k].extend(v)
        for k, v in r_bins.items():
            all_region_bins[k].extend(v)

    p_count, p_name = write_perimeters_full(all_perim_bins, sources)
    r_count, r_name = write_region_field_full(all_region_bins, isos, sources)
    t3 = time.perf_counter()
    print(f"Wrote {p_name} ({p_count} chunks) & {r_name} ({r_count} chunks) | clean={t2 - t1:.2f}s, total={t3 - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
