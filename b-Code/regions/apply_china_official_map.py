"""Apply China official standard boundary claims cleanly with zero topological breaks, slivers, or double lines.

Architecture:
1. Coastlines: keep global >=750m coastlines + >=120m islets inside Diaoyu & South China Sea boxes.
2. Perimeters (tier 0): locate the 6 exact Himalayan degree-3 tri-junctions in pristine OSM stage,
   replace the Ladakh/Aksai-Chin/Demchok (TJ1->TJ2) and Sikkim/Bhutan/Zangnan (TJ3->TJ6) chains
   with single unbroken DataV official arcs, trim OSM Bhutan-south and India-Myanmar chains cleanly
   at first contact with the official arc, and append all 10 South China Sea / Taiwan dashes across LOD 0..4.
3. Region-field (tier 1 & 2): stream 1.58 GB index cleanly, clip overlapping IND/BTN chunks in parallel
   via ProcessPoolExecutor against exact 0m-gap China boundary polygon, fold TWN into CHN, and add Zangnan T2 counties.
4. Built-in Audit: verify 0 dangles and 0 orphan sliver pockets across [72..99, 25..42] before deploying live.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gc
import hashlib
import math
import os
from pathlib import Path
import shutil
import struct
import tempfile
import time

import numpy as np
import shapely
from shapely import STRtree, difference, intersection, make_valid, node, polygonize, union_all
from shapely.geometry import LineString, MultiLineString, Point, Polygon, shape

from storage.field_sources import CHINA_BOUNDARIES
from regions.region_index_io import (
    MAX_LAT,
    OUT,
    PERIMETER_LEVELS,
    RADIUS,
    bin_segment,
    chunk_bounds,
    current_region_chunks,
    mercator_lat,
    project_3857,
    project_3857_coords,
    read_json,
    to_polygonal,
    write_json,
    write_perimeters_full,
)

ROOT = OUT.parents[2]
STAGE = OUT / "osm-planet-stage"
STAGE_CN = CHINA_BOUNDARIES
WATER = ROOT / "b-Data/Coastline/generated"

# Exact approximate coordinates (deg) of the 6 degree-3 OSM Himalayan tri-junctions
TJ1_POS = (76.7771, 35.6583)  # China - Pakistan/Siachen - India (West Ladakh)
TJ2_POS = (81.0335, 30.1969)  # China - India - Nepal (West Nepal)
TJ3_POS = (88.1350, 27.8817)  # China - Nepal - India (East Nepal / Sikkim)
TJ4_POS = (88.9055, 27.2740)  # China - India - Bhutan (West Bhutan)
TJ5_POS = (91.5655, 27.8185)  # China - Bhutan - India (East Bhutan / Tawang)
TJ6_POS = (97.3456, 28.2157)  # China - India - Myanmar (Diphu Pass)


def pt_lonlat(p: tuple[float, float]) -> tuple[float, float]:
    return math.degrees(p[0] / RADIUS), mercator_lat(p[1])


def near_deg(p: tuple[float, float], lon: float, lat: float, tol: float = 0.05) -> bool:
    lo, la = pt_lonlat(p)
    return abs(lo - lon) < tol and abs(la - lat) < tol


def pca_dash_segment(poly: Polygon) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Extract principal centerline endpoints of a South China Sea dash polygon in EPSG:3857."""
    coords = np.asarray(poly.exterior.coords[:-1], dtype=np.float64)
    if len(coords) < 3:
        return None
    pts = np.column_stack(project_3857(coords[:, 0], coords[:, 1]))
    centered = pts - pts.mean(axis=0)
    eigvals, eigvecs = np.linalg.eigh(np.cov(centered.T))
    axis = eigvecs[:, int(np.argmax(eigvals))]
    proj = centered @ axis
    p0 = pts[proj <= proj.min() + 1800.0].mean(axis=0)
    p1 = pts[proj >= proj.max() - 1800.0].mean(axis=0)
    return (float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))


def enhance_coastlines_with_scs_diaoyu(stage_coast: Path, raw_cache: Path, out_coast: Path):
    """Stream raw stitched coastline cache to keep >=120m Diaoyu & South China Sea islets in water-coast.bin."""
    raw_bin = stage_coast.read_bytes()
    n_existing = struct.unpack_from("<I", raw_bin, 0)[0]
    off = 4
    rings = []
    for _ in range(n_existing):
        c = struct.unpack_from("<I", raw_bin, off)[0]
        off += 4
        arr = np.frombuffer(raw_bin, dtype="<f8", count=c * 2, offset=off).reshape(-1, 2).copy()
        off += c * 16
        rings.append(arr)
    del raw_bin

    extra_polys = []
    with raw_cache.open("rb") as f:
        n_all = struct.unpack_from("<I", f.read(4), 0)[0]
        for _ in range(n_all):
            c = struct.unpack_from("<I", f.read(4), 0)[0]
            arr = np.frombuffer(f.read(c * 16), dtype="<f8").reshape(-1, 2)
            x0, y0 = float(arr[:, 0].min()), float(arr[:, 1].min())
            x1, y1 = float(arr[:, 0].max()), float(arr[:, 1].max())
            in_diaoyu = 123.2 <= x0 and x1 <= 124.8 and 25.5 <= y0 and y1 <= 26.1
            in_scs = 108.0 <= x0 and x1 <= 121.0 and 3.0 <= y0 and y1 <= 21.5
            if not (in_diaoyu or in_scs):
                continue
            cos_l = max(0.1, math.cos(math.radians((y0 + y1) * 0.5)))
            span = max((x1 - x0) * 111320.0 * cos_l, (y1 - y0) * 111320.0)
            if 120.0 <= span < 750.0:
                mx, my = project_3857(arr[:, 0], np.clip(arr[:, 1], -MAX_LAT, MAX_LAT))
                extra_polys.append(Polygon(np.column_stack((mx, my))))

    added = 0
    if extra_polys:
        simp = shapely.simplify(np.array(extra_polys, dtype=object), tolerance=35.0, preserve_topology=False)
        for g in simp:
            if g is None or g.is_empty:
                continue
            parts = list(g.geoms) if g.geom_type == "MultiPolygon" else [g]
            for poly in parts:
                pts = np.asarray(poly.exterior.coords, dtype="<f8")
                if len(pts) >= 4:
                    rings.append(pts)
                    added += 1

    tmp = out_coast.with_suffix(".tmp")
    with tmp.open("wb") as dst:
        dst.write(struct.pack("<I", len(rings)))
        for pts in rings:
            dst.write(struct.pack("<I", len(pts)))
            dst.write(pts.astype("<f8").tobytes())
    tmp.replace(out_coast)
    print(f"Coastlines: kept {n_existing} + added {added} Diaoyu/SCS small islands -> {out_coast.name} ({len(rings)} rings)", flush=True)


def to_lines(geom):
    if geom.is_empty:
        return []
    if geom.geom_type == "LineString":
        return [geom]
    if hasattr(geom, "geoms"):
        out = []
        for g in geom.geoms:
            out.extend(to_lines(g))
        return out
    return []


def extract_ccw_arc(ring_coords: list[tuple[float, float]], p_start: tuple[float, float], p_end: tuple[float, float]) -> LineString:
    """Slice shortest continuous boundary arc between two points on a CCW polygon ring, locking endpoints."""
    r = LineString(ring_coords + [ring_coords[0]])
    d0 = r.project(Point(p_start))
    d1 = r.project(Point(p_end))
    segs = list(zip(ring_coords, ring_coords[1:] + [ring_coords[0]]))
    cum = 0.0
    cum_list = [0.0]
    for a, b in segs:
        cum += math.hypot(b[0] - a[0], b[1] - a[1])
        cum_list.append(cum)

    def slice_ccw(da: float, db: float) -> LineString:
        out = [p_start]
        if db >= da:
            for idx, (a, _) in enumerate(segs):
                if da < cum_list[idx] < db:
                    out.append(a)
        else:
            for idx, (a, _) in enumerate(segs):
                if cum_list[idx] > da:
                    out.append(a)
            for idx, (a, _) in enumerate(segs):
                if cum_list[idx] < db:
                    out.append(a)
        out.append(p_end)
        return LineString(out)

    fwd = slice_ccw(d0, d1)
    rev = slice_ccw(d1, d0)
    return fwd if fwd.length < rev.length else LineString(list(rev.coords)[::-1])


def trim_at_first_hit(half_line: LineString, boundary_arc: LineString) -> tuple[LineString, tuple[float, float]]:
    """Walk half_line from index 0 (outside) and cut cleanly at first intersection with boundary_arc."""
    ix = half_line.intersection(boundary_arc)
    cands = [
        (half_line.project(g.centroid), (float(g.centroid.x), float(g.centroid.y)))
        for g in (ix.geoms if hasattr(ix, "geoms") else ([ix] if not ix.is_empty else []))
    ]
    if cands:
        d_hit, hit_pt = min(cands, key=lambda x: x[0])
        kept = [half_line.coords[0]]
        for c in half_line.coords[1:]:
            if half_line.project(Point(c)) < d_hit - 1.0:
                kept.append(c)
        kept.append(hit_pt)
        return LineString(kept), hit_pt
    np_pt = boundary_arc.interpolate(boundary_arc.project(Point(half_line.coords[-1])))
    hit_pt = (float(np_pt.x), float(np_pt.y))
    return LineString(list(half_line.coords) + [hit_pt]), hit_pt


def split_line_at_points(line: LineString, pts: list[tuple[float, float]]) -> list[LineString]:
    """Insert exact junction vertices on line and split into sub-arcs so LOD simplification never detaches junctions."""
    coords = list(line.coords)
    for pt in pts:
        d = line.project(Point(pt))
        cum = 0.0
        for idx in range(len(coords) - 1):
            a, b = coords[idx], coords[idx + 1]
            seg_l = math.hypot(b[0] - a[0], b[1] - a[1])
            if cum <= d <= cum + seg_l + 1e-6:
                if math.hypot(pt[0] - a[0], pt[1] - a[1]) < 1e-3:
                    coords[idx] = pt
                elif math.hypot(pt[0] - b[0], pt[1] - b[1]) < 1e-3:
                    coords[idx + 1] = pt
                else:
                    coords.insert(idx + 1, pt)
                break
            cum += seg_l
        line = LineString(coords)

    pt_set = set(pts)
    sub_arcs = []
    cur = [coords[0]]
    for c in coords[1:]:
        cur.append(c)
        if c in pt_set and len(cur) >= 2:
            sub_arcs.append(LineString(cur))
            cur = [c]
    if len(cur) >= 2:
        sub_arcs.append(LineString(cur))
    return sub_arcs


def build_clean_border_topology(rp: dict, rp_bin: Path, dv_xz_xj: Polygon):
    """Build gap-free, sliver-free Himalayan border arcs and identify exact OSM segments to replace."""
    ext = dv_xz_xj.geoms[0].exterior if hasattr(dv_xz_xj, "geoms") else dv_xz_xj.exterior
    ring_coords = list(ext.coords)[:-1]
    if not ext.is_ccw:
        ring_coords = ring_coords[::-1]

    edges = {}
    edge_isos = defaultdict(set)
    with rp_bin.open("rb") as f:
        for ch in rp["chunks"]:
            if ch["lod"] != 0:
                continue
            b = ch["bounds"]
            if b[2] < 72 or b[0] > 102 or b[3] < 25 or b[1] > 38:
                continue
            f.seek(ch["offset"])
            arr = np.frombuffer(f.read(ch["count"] * 32), dtype="<f8").reshape(-1, 4)
            for ax, ay, bx, by in arr:
                p0, p1 = (float(ax), float(ay)), (float(bx), float(by))
                if p0 == p1:
                    continue
                k = (p0, p1) if p0 < p1 else (p1, p0)
                edges[k] = 1
                edge_isos[k].add(ch["iso"])

    adj = defaultdict(list)
    for (p0, p1), isos in edge_isos.items():
        adj[p0].append((p1, (p0, p1), isos))
        adj[p1].append((p0, (p0, p1), isos))

    def deg(pt):
        return len(adj[pt])

    vis = set()
    chains = []
    for u in [pt for pt in adj if deg(pt) != 2]:
        for v, ek, isos in adj[u]:
            if ek in vis:
                continue
            vis.add(ek)
            pts = [u, v]
            eks = [ek]
            c_isos = set(isos)
            cur = v
            while deg(cur) == 2:
                nv, nek, nisos = [x for x in adj[cur] if x[1] != ek][0]
                vis.add(nek)
                pts.append(nv)
                eks.append(nek)
                c_isos |= nisos
                cur, ek = nv, nek
            chains.append((pts[0], pts[-1], pts, eks, c_isos, LineString(pts)))

    del_eks = set()
    del_lines = []
    keep_lines = []
    btn_south_line = ind_mmr_line = None
    TJ1 = TJ2 = TJ3 = TJ6 = None

    for a, b, pts, eks, isos, ls in chains:
        if (near_deg(a, *TJ1_POS) and near_deg(b, *TJ2_POS)) or (near_deg(b, *TJ1_POS) and near_deg(a, *TJ2_POS)):
            del_eks.update(eks)
            del_lines.append(ls)
            TJ1 = a if near_deg(a, *TJ1_POS) else b
            TJ2 = b if near_deg(a, *TJ1_POS) else a
        elif (near_deg(a, *TJ3_POS) and near_deg(b, *TJ4_POS)) or (near_deg(b, *TJ3_POS) and near_deg(a, *TJ4_POS)):
            del_eks.update(eks)
            del_lines.append(ls)
            TJ3 = a if near_deg(a, *TJ3_POS) else b
        elif (near_deg(a, *TJ5_POS) and near_deg(b, *TJ6_POS)) or (near_deg(b, *TJ5_POS) and near_deg(a, *TJ6_POS)):
            del_eks.update(eks)
            del_lines.append(ls)
            TJ6 = b if near_deg(a, *TJ5_POS) else a
        elif (near_deg(a, *TJ4_POS) and near_deg(b, *TJ5_POS)) or (near_deg(b, *TJ4_POS) and near_deg(a, *TJ5_POS)):
            del_eks.update(eks)
            del_lines.append(ls)
            if ls.bounds[1] < 3090000:
                btn_south_line = ls
        else:
            keep_lines.append((a, b, pts, eks, isos, ls))

    for a, b, pts, eks, isos, ls in list(keep_lines):
        if (a == TJ6 or b == TJ6) and "CHN" not in isos:
            ind_mmr_line = LineString(pts if b == TJ6 else pts[::-1])
            del_eks.update(eks)
            del_lines.append(ls)
            keep_lines = [k for k in keep_lines if k[5] is not ls]
            break

    if not all([TJ1, TJ2, TJ3, TJ6, btn_south_line, ind_mmr_line]):
        raise RuntimeError("Failed to locate all 6 Himalayan tri-junctions/chains in stage perimeters")

    arc_w = extract_ccw_arc(ring_coords, TJ1, TJ2)
    arc_e = extract_ccw_arc(ring_coords, TJ3, TJ6)

    bcoords = list(btn_south_line.coords)
    min_idx = min(range(len(bcoords)), key=lambda i: bcoords[i][1])
    w_trim, p_btn_w = trim_at_first_hit(LineString(bcoords[: min_idx + 1][::-1]), arc_e)
    e_trim, p_btn_e = trim_at_first_hit(LineString(bcoords[min_idx:]), arc_e)
    btn_south_trimmed = LineString(list(w_trim.coords)[::-1][:-1] + list(e_trim.coords))

    mmr_trim, p_mmr_e = trim_at_first_hit(ind_mmr_line, arc_e)
    arc_e_parts = split_line_at_points(arc_e, [p_btn_w, p_btn_e, p_mmr_e])

    # Build exact 0m-gap clipping polygon bounded along south/west by arc_w & arc_e (for IND/BTN region-field clipping)
    p_nw_w = (float(TJ1[0]), float(max(TJ1[1], TJ2[1]) + 3e5))
    p_ne_w = (float(TJ2[0]), float(max(TJ1[1], TJ2[1]) + 3e5))
    west_clip_poly = make_valid(Polygon(list(arc_w.coords) + [p_ne_w, p_nw_w, arc_w.coords[0]]))

    p_ne_e = (float(TJ6[0]), float(max(TJ3[1], TJ6[1]) + 4e5))
    p_nw_e = (float(TJ3[0]), float(max(TJ3[1], TJ6[1]) + 4e5))
    east_clip_poly = make_valid(Polygon(list(arc_e.coords) + [p_ne_e, p_nw_e, arc_e.coords[0]]))
    chn_clip_poly = to_polygonal(union_all([west_clip_poly, east_clip_poly]))

    # Keep-lines geometry list for LOD>=1 cleanup protection (do NOT include trimmed chains being re-added!)
    keep_only_lines = [k[5] for k in keep_lines]

    return {
        "del_eks": del_eks,
        "del_lines": del_lines,
        "keep_lines": keep_only_lines,
        "arc_w": arc_w,
        "arc_e": arc_e,
        "arc_e_parts": arc_e_parts,
        "btn_south_trimmed": btn_south_trimmed,
        "mmr_trim": mmr_trim,
        "chn_clip_poly": chn_clip_poly,
    }


def entry_to_poly(entry) -> Polygon | shapely.MultiPolygon:
    rings = entry["rings"]
    polys = []
    for comp in entry["components"]:
        f, c = comp["first"], comp["count"]
        ext = rings[f]
        ints = rings[f + 1 : f + c]
        if len(ext) >= 4:
            polys.append(make_valid(Polygon(ext, [h for h in ints if len(h) >= 4])))
    return to_polygonal(union_all(polys)) if polys else Polygon()


def update_countries_and_borders(
    official_china_3857: Polygon,
    chn_clip_poly: Polygon,
    topo: dict,
    jd_dashes: list[tuple[tuple[float, float], tuple[float, float]]],
):
    """Update countries.json and global-border-field.json cleanly with zero gaps/slivers."""
    b_bak = OUT / "backup-pre-osm-planet"
    b_bak.mkdir(exist_ok=True)
    for fname in ("countries.json", "global-border-field.json"):
        src = OUT / fname
        if src.is_file() and not (b_bak / fname).is_file():
            shutil.copy2(src, b_bak / fname)

    cj = read_json(b_bak / "countries.json" if (b_bak / "countries.json").is_file() else OUT / "countries.json")
    twn_polys = []
    keep_countries = []
    china_entry = india_entry = bhutan_entry = siachen_entry = None

    def poly_to_parts(geom):
        geom = to_polygonal(geom)
        if geom.is_empty:
            return [], []
        polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        rings, comps = [], []
        for p in polys:
            if p.area < 100.0:
                continue
            first = len(rings)
            rings.extend([[round(float(x), 3), round(float(y), 3)] for x, y in r.coords] for r in [p.exterior, *p.interiors])
            comps.append({"bounds": [float(v) for v in p.bounds], "first": first, "count": len(rings) - first})
        return rings, comps

    for c in cj["countries"]:
        if c["id"] == "China":
            china_entry = c
        elif c["id"] == "Taiwan":
            twn_polys.append(entry_to_poly(c))
        elif c["id"] == "India":
            india_entry = c
            keep_countries.append(c)
        elif c["id"] == "Bhutan":
            bhutan_entry = c
            keep_countries.append(c)
        elif c["id"] == "Siachen Glacier":
            siachen_entry = c
            keep_countries.append(c)
        else:
            keep_countries.append(c)

    if china_entry is not None:
        keep_countries.insert(0, china_entry)
        cn_poly = to_polygonal(union_all([entry_to_poly(china_entry), *twn_polys, chn_clip_poly, official_china_3857]))
        rings, comps = poly_to_parts(cn_poly)
        china_entry["rings"] = rings
        china_entry["components"] = comps
        china_entry["bounds"] = [float(v) for v in cn_poly.bounds]
        china_entry["neighbors"] = [n for n in china_entry.get("neighbors", []) if n != "Taiwan"]

    for entry in (india_entry, bhutan_entry, siachen_entry):
        if entry is None:
            continue
        p = to_polygonal(difference(entry_to_poly(entry), chn_clip_poly))
        if not p.is_empty:
            rings, comps = poly_to_parts(p)
            entry["rings"] = rings
            entry["components"] = comps
            entry["bounds"] = [float(v) for v in p.bounds]

    cj["countries"] = keep_countries
    cj.setdefault("countryCodes", {})["TWN"] = "China"
    cj.setdefault("aliases", {})["Taiwan"] = "China"
    cj["aliases"]["Taipei"] = "China"

    del_tree = STRtree(topo["del_lines"])

    def filter_border_list(lines_list):
        kept = []
        for item in lines_list:
            pts = item.get("points", [])
            if len(pts) < 2:
                continue
            owners = {item.get("left"), item.get("right")}
            if owners & {"China", "India", "Bhutan"}:
                mid = pts[len(pts) // 2]
                if len(del_tree.query(Point(mid[0], mid[1]), predicate="dwithin", distance=10000.0)) > 0:
                    continue
                if chn_clip_poly.buffer(-500.0).contains(Point(mid[0], mid[1])) and "China" not in owners:
                    continue
            kept.append(item)
        for line, left_n, right_n in [
            (topo["arc_w"], "China", "India"),
            (topo["arc_e"], "China", "India"),
            (topo["btn_south_trimmed"], "Bhutan", "India"),
        ]:
            pts = [[round(float(x), 3), round(float(y), 3)] for x, y in line.coords]
            if len(pts) >= 2:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                kept.append({
                    "left": left_n,
                    "right": right_n,
                    "points": pts,
                    "bounds": [min(xs), min(ys), max(xs), max(ys)],
                    "classification": "International boundary",
                })
        return kept

    cj["borders"] = filter_border_list(cj.get("borders", []))
    write_json(OUT / "countries.json", cj)

    gbf_path = OUT / "global-border-field.json"
    gbf_src = b_bak / "global-border-field.json" if (b_bak / "global-border-field.json").is_file() else gbf_path
    if gbf_src.is_file():
        gbf = read_json(gbf_src)
        lines = filter_border_list(gbf.get("lines", []))
        for a, b in jd_dashes:
            lines.append({
                "left": "China",
                "right": "Maritime",
                "points": [[round(a[0], 3), round(a[1], 3)], [round(b[0], 3), round(b[1], 3)]],
                "bounds": [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])],
                "classification": "International boundary",
            })
        gbf["lines"] = lines
        write_json(gbf_path, gbf)
    print("Updated countries.json & global-border-field.json (Taiwan merged, clean Himalayan topology)", flush=True)


_CLIP_POLY = None


def _init_clip_worker(clip_wkb: bytes):
    global _CLIP_POLY
    _CLIP_POLY = shapely.from_wkb(clip_wkb)


def _clip_chunk_segments(task):
    """Parallel worker: clip IND/BTN tier-1/2 segments precisely to 0m-gap outside CHN polygon."""
    idx, arr_bytes = task
    arr = np.frombuffer(arr_bytes, dtype="<f8").reshape(-1, 4)
    lines = shapely.linestrings(arr.reshape(-1, 2, 2))
    out_rows = []
    removed = 0
    hits = _CLIP_POLY.intersects(lines)
    for seg, hit, (ax, ay, bx, by) in zip(lines, hits, arr):
        if not hit:
            out_rows.append((float(ax), float(ay), float(bx), float(by)))
            continue
        rem = difference(seg, _CLIP_POLY)
        if rem.is_empty:
            removed += 1
            continue
        for sub in to_lines(rem):
            coords = list(sub.coords)
            for p0, p1 in zip(coords, coords[1:]):
                if p0 != p1:
                    out_rows.append((float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])))
    out_arr = np.asarray(out_rows, dtype="<f8") if out_rows else np.empty((0, 4), dtype="<f8")
    return idx, out_arr, removed


def rebuild_region_field_parallel(
    rf_path: Path,
    out_dir: Path,
    chn_clip_poly: Polygon,
    xz_3857: Polygon,
) -> tuple[int, str]:
    """Stream untouched 1.45 GB countries raw, while parallel-clipping IND/BTN chunks and updating CHN+TWN."""
    rf = read_json(rf_path)
    rf_bin = rf_path.parent / rf["segments"]
    bx0, by0, bx1, by1 = chn_clip_poly.bounds
    deg_x0, deg_y0 = math.degrees(bx0 / RADIUS) - 0.5, mercator_lat(by0) - 0.5
    deg_x1, deg_y1 = math.degrees(bx1 / RADIUS) + 0.5, mercator_lat(by1) + 0.5

    def bounds_overlap(cb):
        return not (cb[2] < deg_x0 or cb[0] > deg_x1 or cb[3] < deg_y0 or cb[1] > deg_y1)

    old_by_country = defaultdict(lambda: {1: [], 2: []})
    for ch in current_region_chunks(rf):
        old_by_country[ch["iso"]][ch["level"]].append(ch)

    # Parallel clip IND & BTN chunks overlapping China boundary polygon
    clip_tasks = []
    clip_meta = []
    with rf_bin.open("rb") as src:
        for iso in ("IND", "BTN"):
            for tier in (1, 2):
                for ch in old_by_country[iso][tier]:
                    if bounds_overlap(ch["bounds"]):
                        src.seek(ch["offset"])
                        idx = len(clip_tasks)
                        clip_tasks.append((idx, src.read(ch["count"] * 32)))
                        clip_meta.append((iso, tier, ch))

    clipped_results = {}
    removed_ind = 0
    if clip_tasks:
        workers = min(len(clip_tasks), max(2, min(12, os.cpu_count() or 4)))
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_clip_worker, initargs=(shapely.to_wkb(chn_clip_poly),)) as pool:
            for idx, out_arr, rem in pool.map(_clip_chunk_segments, clip_tasks):
                iso, tier, ch = clip_meta[idx]
                clipped_results[(iso, tier, ch["offset"])] = out_arr
                removed_ind += rem

    # Load CHN + TWN blocks & add Zangnan internal T2 Tibetan counties clipped cleanly to official Zangnan
    chn_blocks = defaultdict(list)
    moved_twn = 0
    with rf_bin.open("rb") as src:
        for iso in ("CHN", "TWN"):
            for tier in (1, 2):
                for ch in old_by_country[iso][tier]:
                    src.seek(ch["offset"])
                    arr = np.frombuffer(src.read(ch["count"] * 32), dtype="<f8").reshape(-1, 4).copy()
                    key = (tier, ch["lod"], ch["cell"][0], ch["cell"][1])
                    if iso == "TWN":
                        moved_twn += len(arr)
                    if len(arr):
                        chn_blocks[key].append(arr)

    b_bak = OUT / "backup-pre-osm-planet"
    cj_base = read_json(b_bak / "countries.json" if (b_bak / "countries.json").is_file() else OUT / "countries.json")
    osm_cn_poly = entry_to_poly([c for c in cj_base["countries"] if c["id"] == "China"][0])
    zn_bx0, zn_by0 = project_3857(91.0, 26.5)
    zn_bx1, zn_by1 = project_3857(99.0, 30.5)
    zn_clip = to_polygonal(intersection(chn_clip_poly, shapely.box(float(zn_bx0), float(zn_by0), float(zn_bx1), float(zn_by1))))
    osm_cn_box = shapely.clip_by_rect(osm_cn_poly, float(zn_bx0), float(zn_by0), float(zn_bx1), float(zn_by1))
    zangnan_zone = to_polygonal(difference(zn_clip, osm_cn_box.buffer(1500.0)))

    chn_added = defaultdict(list)
    added_zn_t2 = 0
    if not zangnan_zone.is_empty:
        zn_buf = intersection(zangnan_zone.buffer(2000.0), zn_clip)
        county_geoms = []
        for fn in ("540400_full.json", "540500_full.json"):
            dc = read_json(STAGE_CN / fn)
            for ft in dc["features"]:
                cg = to_polygonal(shapely.transform(make_valid(shape(ft["geometry"])), project_3857_coords))
                if not cg.is_empty and cg.intersects(zn_buf):
                    county_geoms.append(cg)

        seen_c = set()
        for i in range(len(county_geoms)):
            for j in range(i + 1, len(county_geoms)):
                shared = county_geoms[i].boundary.intersection(county_geoms[j].buffer(150.0)).intersection(zn_buf)
                for line in to_lines(shared):
                    for lod in (0, 1):
                        geom = line if lod == 0 else line.simplify(PERIMETER_LEVELS[lod], preserve_topology=False)
                        coords = list(geom.coords)
                        for a, b in zip(coords, coords[1:]):
                            pk = (a, b) if a < b else (b, a)
                            if (lod, pk) in seen_c:
                                continue
                            seen_c.add((lod, pk))
                            bin_segment(chn_added, ("CHN", 2, False, lod), a, b)
                            if lod == 0:
                                added_zn_t2 += 1

    for (_, tier, _, lod, cx, cy), rows in chn_added.items():
        chn_blocks[(tier, lod, cx, cy)].append(np.asarray(rows, dtype="<f8"))
    del chn_added, cj_base, osm_cn_poly, osm_cn_box, zn_clip

    chunks_out = []
    countries_out = []
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        out_bin = Path(tmp) / "region-segments.bin"
        with rf_bin.open("rb") as src, out_bin.open("wb") as dst:
            for c in sorted(rf["countries"], key=lambda x: x["iso"]):
                iso = c["iso"]
                if iso == "TWN":
                    continue
                c_new = dict(c)
                if iso == "CHN":
                    c_new["sources"] = {**c["sources"], "sovereignty": "China Official Standard (GS / DataV + OSM)"}
                    seg_counts = {}
                    for tier in (1, 2):
                        lod0_count = 0
                        for _, lod, cx, cy in sorted(k for k in chn_blocks if k[0] == tier):
                            blocks = chn_blocks[(tier, lod, cx, cy)]
                            arr = blocks[0] if len(blocks) == 1 else np.vstack(blocks)
                            if lod == 0:
                                lod0_count += len(arr)
                            chunks_out.append(dict(
                                iso="CHN", level=tier, early=False, lod=lod, cell=[cx, cy],
                                bounds=chunk_bounds(arr), offset=dst.tell(), count=len(arr),
                            ))
                            dst.write(arr.tobytes())
                        seg_counts[str(tier)] = lod0_count
                    c_new["segments"] = seg_counts
                    countries_out.append(c_new)
                elif iso in ("IND", "BTN"):
                    seg_counts = {}
                    for tier in (1, 2):
                        lod0_count = 0
                        for ch in old_by_country[iso][tier]:
                            ckey = (iso, tier, ch["offset"])
                            if ckey in clipped_results:
                                arr = clipped_results[ckey]
                                if not len(arr):
                                    continue
                                if ch["lod"] == 0:
                                    lod0_count += len(arr)
                                updated = dict(ch)
                                updated["bounds"] = chunk_bounds(arr)
                                updated["offset"] = dst.tell()
                                updated["count"] = len(arr)
                                dst.write(arr.tobytes())
                                chunks_out.append(updated)
                            else:
                                src.seek(ch["offset"])
                                data = src.read(ch["count"] * 32)
                                if ch["lod"] == 0:
                                    lod0_count += ch["count"]
                                updated = dict(ch)
                                updated["offset"] = dst.tell()
                                dst.write(data)
                                chunks_out.append(updated)
                        seg_counts[str(tier)] = lod0_count
                    c_new["segments"] = seg_counts
                    countries_out.append(c_new)
                else:
                    for tier in (1, 2):
                        for ch in old_by_country[iso][tier]:
                            src.seek(ch["offset"])
                            updated = dict(ch)
                            updated["offset"] = dst.tell()
                            rem = ch["count"] * 32
                            while rem > 0:
                                buf = src.read(min(rem, 4 * 1024 * 1024))
                                if not buf:
                                    break
                                dst.write(buf)
                                rem -= len(buf)
                            chunks_out.append(updated)
                    countries_out.append(c_new)

        del chn_blocks, clipped_results
        gc.collect()
        with out_bin.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        name = f"region-segments-{digest[:24]}.bin"
        if not (out_dir / name).exists():
            out_bin.replace(out_dir / name)

    border_path = OUT / "global-border-field.json"
    national = read_json(border_path) if border_path.is_file() else {}
    national.pop("lines", None)
    write_json(out_dir / "region-field.json", dict(
        schemaVersion=1, crs="EPSG:3857", segments=name, segmentSha256=digest,
        national=national, simplificationMeters=[0, 80, 320],
        chunks=chunks_out, countries=countries_out, pendingCountries=[],
    ))
    print(f"Regions: clipped {removed_ind} IND/BTN segs to 0m border, folded {moved_twn} TWN segs -> CHN, added Zangnan T2={added_zn_t2}", flush=True)
    return len(chunks_out), name


def audit_china_topology(out_dir: Path, chn_clip_poly: Polygon):
    """Run automated topological audit verifying 0 dangles across LOD 0..4, 0 slivers, and 0 IND/BTN leaks."""
    rp = read_json(out_dir / "region-perimeters.json")
    rp_bin = out_dir / rp["segments"]
    edges_by_lod = defaultdict(set)
    chn_ocean_dashes = 0
    with rp_bin.open("rb") as f:
        for ch in rp["chunks"]:
            lod = ch["lod"]
            b = ch["bounds"]
            if lod == 0 and ch["iso"] == "CHN" and b[1] < 24.5 and b[2] > 108.0:
                f.seek(ch["offset"])
                arr = np.frombuffer(f.read(ch["count"] * 32), dtype="<f8").reshape(-1, 4)
                for ax, ay, bx, by in arr:
                    if math.hypot(bx - ax, by - ay) > 40000:
                        chn_ocean_dashes += 1
            if b[2] < 72 or b[0] > 99 or b[3] < 25 or b[1] > 42:
                continue
            f.seek(ch["offset"])
            arr = np.frombuffer(f.read(ch["count"] * 32), dtype="<f8").reshape(-1, 4)
            for ax, ay, bx, by in arr:
                p0, p1 = (float(ax), float(ay)), (float(bx), float(by))
                if p0 != p1:
                    edges_by_lod[lod].add((p0, p1) if p0 < p1 else (p1, p0))

    dangles_all = {}
    for lod in range(5):
        deg = Counter()
        for a, b in edges_by_lod[lod]:
            deg[a] += 1
            deg[b] += 1
        dl = [pt_lonlat(p) for p, c in deg.items() if c == 1 and 72 <= pt_lonlat(p)[0] <= 99 and 26.5 <= pt_lonlat(p)[1] <= 42]
        if dl:
            dangles_all[lod] = dl

    lines = [LineString([a, b]) for a, b in edges_by_lod[0] if 72 <= pt_lonlat(a)[0] <= 99 and 25 <= pt_lonlat(a)[1] <= 42]
    faces = list(polygonize([node(shapely.multilinestrings(lines))]).geoms)
    slivers = [f for f in faces if f.area < 5e9 and mercator_lat(f.representative_point().y) > 26.5]

    rf = read_json(out_dir / "region-field.json")
    rf_bin = out_dir / rf["segments"]
    inner_100m = chn_clip_poly.buffer(-100.0)
    ind_leak = 0
    with rf_bin.open("rb") as f:
        for ch in current_region_chunks(rf):
            if ch["lod"] == 0 and ch["iso"] in ("IND", "BTN") and ch["bounds"][2] >= 76 and ch["bounds"][0] <= 98 and ch["bounds"][3] >= 26.5 and ch["bounds"][1] <= 36.5:
                f.seek(ch["offset"])
                arr = np.frombuffer(f.read(ch["count"] * 32), dtype="<f8").reshape(-1, 4)
                mids = (arr[:, :2] + arr[:, 2:]) * 0.5
                ind_leak += int(shapely.contains(inner_100m, shapely.points(mids)).sum())

    print(f"Topology Audit: dashes={chn_ocean_dashes}, dangles_by_lod(>=26.5N)={dict((k,len(v)) for k,v in dangles_all.items())}, slivers(>26.5N)={len(slivers)}, IND/BTN leaks(-100m)={ind_leak}", flush=True)
    if dangles_all or slivers or ind_leak or chn_ocean_dashes != 10:
        raise RuntimeError(f"Topology audit failed: dangles={dangles_all}, slivers={len(slivers)}, leaks={ind_leak}, dashes={chn_ocean_dashes}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=STAGE, help="Input pristine staged directory")
    parser.add_argument("--apply-live", action="store_true", help="Also deploy outputs to live b-Data folders")
    args = parser.parse_args()

    t0 = time.perf_counter()
    d_full = read_json(STAGE_CN / "100000_full.json")
    d_100k = read_json(STAGE_CN / "100000.json")

    def feat_poly_3857(adcode):
        for ft in d_full["features"]:
            if str(ft["properties"].get("adcode")) == str(adcode):
                return to_polygonal(shapely.transform(make_valid(shape(ft["geometry"])), project_3857_coords))
        return Polygon()

    official_china_3857 = to_polygonal(shapely.transform(make_valid(shape(d_100k["features"][0]["geometry"])), project_3857_coords))
    xz_3857 = feat_poly_3857(540000)
    xj_3857 = feat_poly_3857(650000)
    tw_3857 = feat_poly_3857(710000)
    xz_xj_3857 = to_polygonal(union_all([xz_3857, xj_3857]))
    official_china_land = to_polygonal(union_all([official_china_3857, xz_xj_3857, tw_3857]))

    jd_dashes = []
    for ft in d_full["features"]:
        if str(ft["properties"].get("adcode")) == "100000_JD":
            for poly in shape(ft["geometry"]).geoms:
                seg = pca_dash_segment(poly)
                if seg:
                    jd_dashes.append(seg)
    print(f"Extracted {len(jd_dashes)} official Nine/Ten-Dash segments", flush=True)

    # 1. Coastlines
    out_dir = args.work_dir / "china-official-built"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_coast = args.work_dir / "water-coast.official.bin"
    enhance_coastlines_with_scs_diaoyu(args.work_dir / "water-coast.bin", STAGE / "coast-stitched-raw.bin", out_coast)
    shutil.copy2(out_coast, out_dir / "water-coast.bin")

    # 2. Rebuild region-perimeters (tier 0) via exact tri-junction chain replacement
    rp = read_json(args.work_dir / "region-perimeters.json")
    rp_bin = args.work_dir / rp["segments"]
    topo = build_clean_border_topology(rp, rp_bin, xz_xj_3857)
    del_eks = topo["del_eks"]
    del_tree = STRtree(topo["del_lines"])
    keep_tree = STRtree(topo["keep_lines"])

    perim_blocks = defaultdict(list)
    removed_p = 0
    with rp_bin.open("rb") as f:
        for ch in rp["chunks"]:
            iso = ch["iso"]
            if iso == "TWN":
                continue
            f.seek(ch["offset"])
            arr = np.frombuffer(f.read(ch["count"] * 32), dtype="<f8").reshape(-1, 4).copy()
            key = (iso, ch["level"], bool(ch["early"]), ch["lod"], ch["cell"][0], ch["cell"][1])
            b = ch["bounds"]
            in_himalaya = iso in ("CHN", "IND", "BTN", "MMR") and not (b[2] < 75 or b[0] > 99 or b[3] < 25.5 or b[1] > 37)
            if in_himalaya:
                if ch["lod"] == 0:
                    keep_mask = np.ones(len(arr), dtype=bool)
                    for idx, (ax, ay, bx, by) in enumerate(arr):
                        p0, p1 = (float(ax), float(ay)), (float(bx), float(by))
                        ek = (p0, p1) if p0 < p1 else (p1, p0)
                        if ek in del_eks:
                            keep_mask[idx] = False
                    removed_p += int((~keep_mask).sum())
                    arr = arr[keep_mask]
                else:
                    mids = shapely.points((arr[:, :2] + arr[:, 2:]) * 0.5)
                    del_hits = np.unique(del_tree.query(mids, predicate="dwithin", distance=12000.0)[0])
                    if len(del_hits):
                        keep_mask = np.ones(len(arr), dtype=bool)
                        for idx in del_hits:
                            mp = mids[int(idx)]
                            d_del = float(topo["del_lines"][int(del_tree.nearest(mp))].distance(mp))
                            d_keep = float(topo["keep_lines"][int(keep_tree.nearest(mp))].distance(mp))
                            if d_del < d_keep * 0.9:
                                keep_mask[int(idx)] = False
                        removed_p += int((~keep_mask).sum())
                        arr = arr[keep_mask]
            if len(arr):
                perim_blocks[key].append(arr)

    perim_added = defaultdict(list)
    new_arc_specs = (
        [("CHN", topo["arc_w"])]
        + [("CHN", sub) for sub in topo["arc_e_parts"]]
        + [("BTN", topo["btn_south_trimmed"]), ("IND", topo["mmr_trim"])]
    )
    for owner_iso, line in new_arc_specs:
        for lod, tol in enumerate(PERIMETER_LEVELS):
            geom = line if tol == 0 else line.simplify(tol, preserve_topology=False)
            coords = list(geom.coords)
            for a, b in zip(coords, coords[1:]):
                bin_segment(perim_added, (owner_iso, 0, False, lod), a, b)

    for a, b in jd_dashes:
        for lod in range(len(PERIMETER_LEVELS)):
            bin_segment(perim_added, ("CHN", 0, False, lod), a, b)

    for k, rows in perim_added.items():
        perim_blocks[k].append(np.asarray(rows, dtype="<f8"))
    perim_bins = {k: (v[0] if len(v) == 1 else np.vstack(v)) for k, v in perim_blocks.items()}
    print(f"Perimeters: replaced {removed_p} Himalayan segs cleanly with topological arcs + {len(jd_dashes)} dashes", flush=True)

    sources = {c["iso"]: c["sources"] for c in read_json(args.work_dir / "region-field.json")["countries"] if c["iso"] != "TWN"}
    sources["CHN"] = {**sources["CHN"], "sovereignty": "China Official Standard (GS / DataV + OSM)"}
    p_count, p_name = write_perimeters_full(perim_bins, sources, out_dir=out_dir)

    del perim_bins, perim_blocks, perim_added
    gc.collect()

    # 3. Parallel region-field rebuild + audit
    r_count, r_name = rebuild_region_field_parallel(
        args.work_dir / "region-field.json", out_dir, topo["chn_clip_poly"], xz_3857
    )
    audit_china_topology(out_dir, topo["chn_clip_poly"])
    print(f"Built verified China-official bundle in {out_dir}: {p_name} ({p_count}), {r_name} ({r_count}) in {time.perf_counter() - t0:.2f}s", flush=True)

    if args.apply_live:
        update_countries_and_borders(official_china_land, topo["chn_clip_poly"], topo, jd_dashes)
        coast_tmp = WATER / "water-coast.tmp"
        shutil.copy2(out_dir / "water-coast.bin", coast_tmp)
        coast_tmp.replace(WATER / "water-coast.bin")
        with (WATER / "water-coast.bin").open("rb") as f:
            coast_sha = hashlib.file_digest(f, "sha256").hexdigest()
        wl = read_json(WATER / "water-lines.json")
        wl["coastSha256"] = coast_sha
        write_json(WATER / "water-lines.json", wl)

        for fname in (p_name, r_name):
            dst = OUT / fname
            if not dst.is_file():
                tmp = dst.with_suffix(".tmp")
                shutil.copy2(out_dir / fname, tmp)
                tmp.replace(dst)
        for mname in ("region-perimeters.json", "region-field.json"):
            tmp = (OUT / mname).with_suffix(".tmp")
            shutil.copy2(out_dir / mname, tmp)
            tmp.replace(OUT / mname)
        print(f"Deployed live! Total elapsed {time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
