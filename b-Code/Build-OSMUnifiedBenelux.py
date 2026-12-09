"""Compile unified OSM administrative borders, coastlines, and rivers for BEL/NLD/LUX."""
from collections import defaultdict
import hashlib
import math
from pathlib import Path
import pickle
import struct
import time

import numpy as np
import osmium
from shapely import (
    STRtree,
    box,
    difference,
    line_merge,
    orient_polygons,
    points as make_points,
    polygonize,
    prepare as prepare_geom,
    union_all,
)
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.ops import nearest_points

from region_index_io import (
    OUT as OUT_BORDER,
    PERIMETER_LEVELS,
    ROOT,
    bin_segment,
    project_lonlat,
    read_json,
    to_polygonal,
    write_json,
    write_perimeters_full,
    write_region_field_full,
)

OUT_WATER = ROOT / "b-Data/Coastline/generated"
OSM_DIR = OUT_BORDER / "osm-test"


def main():
    t0 = time.perf_counter()
    pbfs = [
        ("BEL", OSM_DIR / "belgium-latest.osm.pbf", {2, 4, 6}, 4, 6),
        ("NLD", OSM_DIR / "netherlands-latest.osm.pbf", {2, 4, 8}, 4, 8),
        ("LUX", OSM_DIR / "luxembourg-latest.osm.pbf", {2, 6, 8}, 6, 8),
    ]

    cache_path = OSM_DIR / "benelux-extracted.pkl"
    if cache_path.is_file():
        with cache_path.open("rb") as f:
            way_info, admin_lines, coast_lines, river_lines = pickle.load(f)
        t2 = time.perf_counter()
        print(f"Loaded cached OSM extract in {t2 - t0:.2f}s | admin={len(admin_lines)}, coast={len(coast_lines)}, rivers={len(river_lines)}", flush=True)
    else:
        way_info = {}
        for iso, pbf, valid_lvls, prov_lvl, county_lvl in pbfs:
            class RelScan(osmium.SimpleHandler):
                def relation(self, r):
                    tags = r.tags
                    if tags.get("boundary") != "administrative" or not tags.get("admin_level", "").isdigit():
                        return
                    lvl = int(tags["admin_level"])
                    if lvl not in valid_lvls:
                        return
                    for m in r.members:
                        if m.type == "w":
                            if m.ref not in way_info:
                                way_info[m.ref] = (iso, set(), prov_lvl, county_lvl)
                            way_info[m.ref][1].add(lvl)
            RelScan().apply_file(str(pbf))
        t1 = time.perf_counter()
        print(f"Pass 1 (relations): {t1 - t0:.2f}s, unique admin ways={len(way_info)}", flush=True)

        admin_lines, coast_lines, river_lines = {}, [], []

        class WayScan(osmium.SimpleHandler):
            def way(self, w):
                tags = w.tags
                is_coast = tags.get("natural") == "coastline"
                is_river = tags.get("waterway") == "river"
                is_admin = w.id in way_info and tags.get("maritime") != "yes" and not is_coast
                if not (is_coast or is_river or is_admin):
                    return
                coords = [project_lonlat(n.lon, n.lat) for n in w.nodes if n.location.valid()]
                if len(coords) < 2:
                    return
                if is_coast:
                    coast_lines.append(LineString(coords))
                if is_river:
                    river_lines.append(coords)
                if is_admin:
                    admin_lines[w.id] = LineString(coords)

        for _, pbf, _, _, _ in pbfs:
            WayScan().apply_file(str(pbf), locations=True)
        with cache_path.open("wb") as f:
            pickle.dump((way_info, admin_lines, coast_lines, river_lines), f)
        t2 = time.perf_counter()
        print(f"Pass 2 (ways): {t2 - t1:.2f}s | admin={len(admin_lines)}, coast={len(coast_lines)}, rivers={len(river_lines)}", flush=True)

    x0, y0 = project_lonlat(2.3, 49.4)
    x1, y1 = project_lonlat(7.3, 53.7)
    bbox_poly = box(x0, y0, x1, y1)

    coast_bin = OUT_WATER / "water-coast.bin"
    raw_bytes = coast_bin.read_bytes()
    num_rings = struct.unpack_from("<I", raw_bytes, 0)[0]
    off, existing_polys = 4, []
    for _ in range(num_rings):
        n_pts = struct.unpack_from("<I", raw_bytes, off)[0]
        off += 4
        pts = np.frombuffer(raw_bytes, dtype="<f8", count=n_pts * 2, offset=off).reshape(-1, 2)
        off += n_pts * 16
        if n_pts >= 4:
            existing_polys.append(Polygon(pts))

    merged_coast = line_merge(MultiLineString(coast_lines))
    coast_parts = list(merged_coast.geoms) if hasattr(merged_coast, "geoms") else [merged_coast]
    island_polys = [Polygon(g) for g in coast_parts if g.is_ring and len(g.coords) >= 4]
    connectors = [
        LineString([Point(pt), nearest_points(Point(pt), bbox_poly.boundary)[1]])
        for g in coast_parts if not g.is_ring
        for pt in (g.coords[0], g.coords[-1])
    ]
    faces = polygonize([union_all([bbox_poly.boundary, *coast_lines, *connectors])])

    left_pts, right_pts = [], []
    for cl in coast_lines:
        c = list(cl.coords)
        if len(c) >= 2:
            ax, ay = c[0]
            bx, by = c[1]
            dx, dy = bx - ax, by - ay
            length = math.hypot(dx, dy)
            if length > 0:
                left_pts.append(((ax + bx) * 0.5 - dy / length * 50.0, (ay + by) * 0.5 + dx / length * 50.0))
                right_pts.append(((ax + bx) * 0.5 + dy / length * 50.0, (ay + by) * 0.5 - dx / length * 50.0))
    left_tree = STRtree(make_points(left_pts)) if left_pts else None
    right_tree = STRtree(make_points(right_pts)) if right_pts else None

    osm_land_faces = list(island_polys)
    for face in faces.geoms:
        if not bbox_poly.buffer(1.0).contains(face.representative_point()):
            continue
        n_left = len(left_tree.query(face, predicate="contains")) if left_tree else 0
        n_right = len(right_tree.query(face, predicate="contains")) if right_tree else 0
        if n_left > n_right or (n_left == n_right and any(ep.intersects(face.representative_point()) for ep in existing_polys)):
            osm_land_faces.append(face)

    osm_land = to_polygonal(union_all(osm_land_faces).intersection(bbox_poly))
    land_buf = osm_land.buffer(5.0)
    prepare_geom(land_buf)
    t3 = time.perf_counter()
    print(f"Built OSM land mask in {t3 - t2:.2f}s (faces={len(osm_land_faces)})", flush=True)

    perim_bins, region_bins = defaultdict(list), defaultdict(list)
    kept_admin = dropped_sea_admin = 0
    for wid, line in admin_lines.items():
        iso, lvls, prov_lvl, _ = way_info[wid]
        tier = 0 if 2 in lvls else (1 if prov_lvl in lvls else 2)
        for lod, tol in enumerate(PERIMETER_LEVELS):
            if (tier > 0 and lod >= 3) or (tier == 2 and lod >= 2):
                continue
            geom = line if tol == 0 else line.simplify(tol, preserve_topology=False)
            if bbox_poly.intersects(geom):
                geom = geom.intersection(land_buf)
                if geom.is_empty:
                    if lod == 0:
                        dropped_sea_admin += len(line.coords) - 1
                    continue
            parts = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
            target = perim_bins if tier == 0 else region_bins
            for part in parts:
                if part.geom_type != "LineString":
                    continue
                coords = list(part.coords)
                for a, b in zip(coords, coords[1:]):
                    if lod == 0:
                        kept_admin += 1
                    bin_segment(target, (iso, tier, False, lod), a, b)

    print(f"Filtered admin segments (lod=0): kept={kept_admin}, dropped_sea={dropped_sea_admin}", flush=True)

    sources = {iso: {"source": "OpenStreetMap (Geofabrik)", "file": pbf.name} for iso, pbf, _, _, _ in pbfs}
    write_perimeters_full(perim_bins, sources)
    write_region_field_full(region_bins, sorted(sources), sources)

    updated_polys = []
    for ep in existing_polys:
        if ep.intersects(bbox_poly):
            diff = to_polygonal(difference(ep, bbox_poly))
            if not diff.is_empty:
                updated_polys.extend(list(diff.geoms) if hasattr(diff, "geoms") else [diff])
        else:
            updated_polys.append(ep)
    updated_polys = to_polygonal(union_all([*updated_polys, osm_land]))
    poly_list = list(updated_polys.geoms) if hasattr(updated_polys, "geoms") else [updated_polys]
    new_rings = [
        np.asarray(ring.coords, dtype="<f8")
        for poly in poly_list
        for ring in [orient_polygons(poly).exterior, *orient_polygons(poly).interiors]
        if len(ring.coords) >= 4
    ]

    coast_tmp = OUT_WATER / "water-coast.tmp"
    with coast_tmp.open("wb") as stream:
        stream.write(np.asarray([len(new_rings)], dtype="<u4").tobytes())
        for ring in new_rings:
            stream.write(np.asarray([len(ring)], dtype="<u4").tobytes())
            stream.write(ring.tobytes())
    coast_tmp.replace(coast_bin)

    w_meta = read_json(OUT_WATER / "water-lines.json")
    w_meta["coastSha256"] = hashlib.sha256(coast_bin.read_bytes()).hexdigest()
    write_json(OUT_WATER / "water-lines.json", w_meta)
    t4 = time.perf_counter()
    print(f"Updated water-coast.bin ({len(new_rings)} rings) & region indexes in {t4 - t3:.2f}s (total {t4 - t0:.2f}s)")


if __name__ == "__main__":
    main()
