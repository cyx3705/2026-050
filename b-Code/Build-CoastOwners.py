"""Build compact pure-ownership metadata (coast-owners.bin) for all global coastline rings and split-face anchors.

Architecture:
- Reads b-Data/Coastline/generated/water-coast.bin (EPSG:3857 coastline rings)
- Reads/caches 216 ADM0 national polygons from admin-only.osm.pbf (adm0-polys.pkl)
- Applies China official standard boundary overrides (100000_full.json + Taiwan/Diaoyu/South China Sea)
- Writes b-Data/ModernBorders/generated/coast-owners.bin (~350 KB total, zero polygon geometry duplication):
  * Magic "NMSO" (4B), uint32 version=1, uint32 ringCount, uint32 anchorCount
  * Section 1: ringCount * 4B ASCII ISO3 owner tag aligned 1:1 with water-coast.bin
               ("" for inland water holes such as Caspian Sea so seas never paint as land)
  * Section 2: anchorCount * (float64 x, float64 y, char iso4[4]) interior representative anchors
               on a 2-deg cell partition for split landmasses (West Timor, Sabah, Northern Ireland, etc.)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import pickle
import struct
import time

import osmium
import shapely
from shapely import STRtree, clip_by_rect, difference, make_valid, node, polygonize, union_all
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, shape
from field_sources import CHINA_BOUNDARIES

RADIUS = 6378137.0
MAX_LAT = 85.0511287798066

ROOT = Path(__file__).resolve().parents[1]
COAST_BIN = ROOT / "b-Data" / "Coastline" / "generated" / "water-coast.bin"
BORDER_GEN = ROOT / "b-Data" / "ModernBorders" / "generated"
STAGE_DIR = BORDER_GEN / "osm-planet-stage"
ADM0_PKL = STAGE_DIR / "adm0-polys.pkl"
ADM_PBF = STAGE_DIR / "admin-only.osm.pbf"
CN_OFFICIAL_JSON = CHINA_BOUNDARIES / "100000_full.json"
OUT_BIN = BORDER_GEN / "coast-owners.bin"


def merc_to_lonlat(x: float, y: float) -> tuple[float, float]:
    lon = math.degrees(x / RADIUS)
    lat = math.degrees(2.0 * math.atan(math.exp(y / RADIUS)) - math.pi / 2.0)
    return lon, lat


def lonlat_to_merc(lon: float, lat: float) -> tuple[float, float]:
    clat = max(-MAX_LAT, min(MAX_LAT, lat))
    return RADIUS * math.radians(lon), RADIUS * math.log(math.tan(math.pi / 4.0 + math.radians(clat) / 2.0))


def normalize_iso(iso: str) -> str:
    if iso == "TWN":
        return "CHN"
    if iso in ("XKK", "XKX"):
        return "SRB"
    return iso


def is_in_china_island_box(lon: float, lat: float) -> bool:
    # Diaoyu Islands (strict 45 km around 123.475, 25.745 so Yonaguni/Sakishima remain JPN)
    if math.hypot((lon - 123.475) * 100.0, (lat - 25.745) * 111.0) <= 45.0:
        return True
    # Hainan + Qiongzhou Strait islets
    if 108.4 <= lon <= 111.4 and 18.0 <= lat <= 20.4:
        return True
    # Dongsha Islands
    if 116.4 <= lon <= 117.1 and 20.4 <= lat <= 20.9:
        return True
    # Xisha Islands
    if 111.0 <= lon <= 113.2 and 15.5 <= lat <= 17.3:
        return True
    # Zhongsha / Huangyan Island
    if 113.5 <= lon <= 118.2 and 14.8 <= lat <= 16.5:
        return True
    # Nansha Islands (excl. Sabah/Sarawak/Palawan main coasts)
    if 111.0 <= lon <= 116.9 and 6.2 <= lat <= 12.2:
        # Exclude southern Palawan coastal shelf
        if lon > 116.3 and lat > 7.5:
            return False
        # Exclude Sabah/Brunei mainland coastal belt
        if lat < 7.0 and lon > 115.0:
            return False
        return True
    return False


def load_or_build_adm0():
    if ADM0_PKL.is_file():
        t0 = time.perf_counter()
        adm0_polys, adm0_isos = pickle.loads(ADM0_PKL.read_bytes())
        print(f"Loaded {ADM0_PKL.name} ({len(adm0_isos)} ADM0 polys) in {time.perf_counter() - t0:.2f}s", flush=True)
        return adm0_polys, adm0_isos

    if not ADM_PBF.is_file():
        raise FileNotFoundError(f"Missing both {ADM0_PKL} and {ADM_PBF}")

    t0 = time.perf_counter()
    rels, cw = {}, set()

    class P1(osmium.SimpleHandler):
        def relation(self, r):
            t = r.tags
            if t.get("boundary") == "administrative" and t.get("admin_level") == "2":
                iso3 = t.get("ISO3166-1:alpha3") or ""
                if len(iso3) == 3:
                    wrefs = [(m.ref, m.role) for m in r.members if m.type == "w" and m.role in ("outer", "inner", "")]
                    for wid, _ in wrefs:
                        cw.add(wid)
                    rels[r.id] = (iso3, wrefs)

    P1().apply_file(str(ADM_PBF))
    ways = {}

    class P2(osmium.SimpleHandler):
        def way(self, w):
            if w.id in cw:
                pts = [(n.lon, n.lat) for n in w.nodes if n.location.valid()]
                if len(pts) >= 2:
                    ways[w.id] = LineString(pts)

    P2().apply_file(str(ADM_PBF), locations=True)
    adm0_polys, adm0_isos = [], []
    for _, (iso3, wrefs) in rels.items():
        lines = [ways[wid] for wid, role in wrefs if wid in ways and role != "inner"]
        if not lines:
            lines = [ways[wid] for wid, _ in wrefs if wid in ways]
        if not lines:
            continue
        noded = node(union_all(lines))
        pc = polygonize([noded])
        ps = list(pc.geoms) if hasattr(pc, "geoms") else ([pc] if not pc.is_empty else [])
        if ps:
            poly = make_valid(union_all(ps))
            if not poly.is_empty:
                adm0_polys.append(poly)
                adm0_isos.append(iso3)

    ADM0_PKL.parent.mkdir(parents=True, exist_ok=True)
    tmp = ADM0_PKL.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps((adm0_polys, adm0_isos), protocol=pickle.HIGHEST_PROTOCOL))
    tmp.replace(ADM0_PKL)
    print(f"Built {ADM0_PKL.name} ({len(adm0_isos)} ADM0 polys) in {time.perf_counter() - t0:.2f}s", flush=True)
    return adm0_polys, adm0_isos


def load_china_official_poly() -> shapely.Geometry:
    data = json.loads(CN_OFFICIAL_JSON.read_text(encoding="utf-8"))
    feats = data.get("features", [data] if "geometry" in data else [])
    polys = [make_valid(shape(f["geometry"])) for f in feats if f.get("geometry")]
    return make_valid(union_all(polys))


def iter_polygons(geom):
    if geom.is_empty:
        return
    if isinstance(geom, Polygon):
        yield geom
    elif hasattr(geom, "geoms"):
        for g in geom.geoms:
            yield from iter_polygons(g)


def main() -> None:
    t0 = time.perf_counter()
    raw_adm0_polys, raw_adm0_isos = load_or_build_adm0()
    cn_poly = load_china_official_poly()

    # Merge ADM0 polygons per normalized ISO (replacing CHN/TWN with China official poly)
    by_iso: dict[str, list] = {}
    for poly, iso in zip(raw_adm0_polys, raw_adm0_isos):
        niso = normalize_iso(iso)
        if niso == "CHN":
            continue
        by_iso.setdefault(niso, []).append(poly)

    adm0_isos: list[str] = ["CHN"]
    adm0_polys: list = [cn_poly]
    for iso in sorted(by_iso):
        lst = by_iso[iso]
        geom = lst[0] if len(lst) == 1 else make_valid(union_all(lst))
        if not geom.is_empty:
            adm0_isos.append(iso)
            adm0_polys.append(geom)

    adm0_tree = STRtree(adm0_polys)
    adm0_areas = [g.area for g in adm0_polys]
    shapely.prepare(cn_poly)

    # Parse water-coast.bin rings & compute even-odd nesting depth to exclude inland water holes (Caspian Sea etc.)
    raw = COAST_BIN.read_bytes()
    n_rings = struct.unpack_from("<I", raw, 0)[0]
    off = 4
    ring_polys: list[Polygon | None] = [None] * n_rings
    ring_areas = [0.0] * n_rings
    ring_spans = [0.0] * n_rings
    ring_reps: list[tuple[float, float]] = [(0.0, 0.0)] * n_rings
    ring_lonlats: list[tuple[float, float]] = [(0.0, 0.0)] * n_rings

    for rid in range(n_rings):
        ln = struct.unpack_from("<I", raw, off)[0]
        off += 4
        coords = struct.unpack_from(f"<{ln * 2}d", raw, off)
        off += ln * 16
        if ln < 4:
            continue
        pts = [(coords[i * 2], coords[i * 2 + 1]) for i in range(ln)]
        xs = coords[0::2]
        ys = coords[1::2]
        span = max(max(xs) - min(xs), max(ys) - min(ys))
        ring_spans[rid] = span
        # Signed area in EPSG:3857 (always valid fast shoelace)
        s_area = 0.0
        for k in range(ln - 1):
            s_area += pts[k][0] * pts[k + 1][1] - pts[k + 1][0] * pts[k][1]
        ring_areas[rid] = abs(0.5 * s_area)
        p = Polygon(pts)
        if not p.is_empty:
            if span >= 20000.0:
                if not p.is_valid:
                    p = make_valid(p)
                if not p.is_empty:
                    ring_polys[rid] = p
            try:
                rp = p.representative_point()
                rx, ry = rp.x, rp.y
                ring_reps[rid] = (rx, ry)
                ring_lonlats[rid] = merc_to_lonlat(rx, ry)
                continue
            except Exception:
                pass
        rx = 0.5 * (min(xs) + max(xs))
        ry = 0.5 * (min(ys) + max(ys))
        ring_reps[rid] = (rx, ry)
        ring_lonlats[rid] = merc_to_lonlat(rx, ry)

    large_ids = [rid for rid, p in enumerate(ring_polys) if p is not None]
    large_tree = STRtree([ring_polys[rid] for rid in large_ids])

    ring_owners: list[str] = [""] * n_rings
    hole_count = 0
    antarctic_count = 0
    fallback_hits: list[tuple[int, float, float, float, str]] = []

    # Check all ADM0 polygons (including cn_poly at index 0) for fallback coastal islets just outside simplified shoreline
    for rid in range(n_rings):
        if ring_areas[rid] <= 0.0:
            continue
        rx, ry = ring_reps[rid]
        lon, lat = ring_lonlats[rid]

        # Check nesting depth inside strictly larger coastline rings
        depth = 0
        pt_m = Point(rx, ry)
        my_area = ring_areas[rid]
        for li in large_tree.query(pt_m, predicate="intersects"):
            parent_rid = large_ids[int(li)]
            if parent_rid != rid and ring_areas[parent_rid] > my_area * 1.05:
                depth += 1
        if (depth % 2) == 1:
            # Inland sea / lake water hole (e.g. Caspian Sea)
            hole_count += 1
            continue

        # 1. Explicit China official boundaries first (Taiwan, Diaoyu, SCS, Zangnan, Aksai Chin)
        pt_ll = Point(lon, lat)
        if is_in_china_island_box(lon, lat) or cn_poly.intersects(pt_ll):
            ring_owners[rid] = "CHN"
            continue

        # 2. ADM0 polygon containment
        hits = adm0_tree.query(pt_ll, predicate="intersects")
        cand_isos = []
        for hi in hits:
            h_idx = int(hi)
            if h_idx == 0:
                continue
            cand_isos.append((adm0_areas[h_idx], adm0_isos[h_idx]))
        if cand_isos:
            cand_isos.sort(key=lambda t: t[0])  # prefer tightest/most-specific territory (e.g. MCO/GIB/JEY/SGP)
            ring_owners[rid] = cand_isos[0][1]
            continue

        # 3. Antarctica below -60 deg S
        if lat <= -60.0:
            ring_owners[rid] = "ATA"
            antarctic_count += 1
            continue

        # 4. Rare isolated coastal islets just outside 12nm ADM0 / simplified CN shoreline (<= 1.6 deg)
        best_iso = ""
        best_d = 1.6  # degrees (~175 km max)
        for idx in range(0, len(adm0_polys)):
            poly = adm0_polys[idx]
            x0, y0, x1, y1 = poly.bounds
            if lon < x0 - best_d or lon > x1 + best_d or lat < y0 - best_d or lat > y1 + best_d:
                continue
            d = poly.distance(pt_ll)
            if d < best_d:
                best_d = d
                best_iso = adm0_isos[idx]
        if best_iso:
            ring_owners[rid] = best_iso
            if ring_spans[rid] >= 650.0:
                fallback_hits.append((rid, ring_spans[rid] / 1000.0, lon, lat, best_iso))

    # Build Section 2: interior representative anchors on a 2-deg grid for split landmasses & microstates
    anchors: list[tuple[float, float, str]] = []
    # Keep track of China boundary clipping for neighbors on Himalayan / maritime margins
    cn_neighbors = {"IND", "BTN", "NPL", "PAK", "MMR", "JPN", "PHL", "VNM", "MYS", "BRN", "KOR"}

    for iso, poly in zip(adm0_isos, adm0_polys):
        work_poly = poly
        if iso in cn_neighbors:
            try:
                work_poly = difference(poly, cn_poly)
            except Exception:
                work_poly = difference(make_valid(poly), make_valid(cn_poly))
        if work_poly.is_empty:
            continue

        minx, miny, maxx, maxy = work_poly.bounds
        step_deg = 2.0
        gx0 = math.floor(minx / step_deg)
        gx1 = math.floor(maxx / step_deg)
        gy0 = math.floor(miny / step_deg)
        gy1 = math.floor(maxy / step_deg)
        cell_count = (gx1 - gx0 + 1) * (gy1 - gy0 + 1)

        if cell_count <= 4 and work_poly.area < 4.0:
            for p in iter_polygons(work_poly):
                if p.area >= 1e-6:
                    rp = p.representative_point()
                    if iso == "CHN" or not is_in_china_island_box(rp.x, rp.y):
                        mx, my = lonlat_to_merc(rp.x, rp.y)
                        anchors.append((mx, my, iso))
            continue

        # Also ensure every top-level disconnected polygon component >= 0.002 deg2 (~20 km2) gets at least one anchor
        emitted_bbox_pts = 0
        for p in iter_polygons(work_poly):
            if p.area < 0.0005:
                continue
            rp = p.representative_point()
            if iso == "CHN" or not is_in_china_island_box(rp.x, rp.y):
                mx, my = lonlat_to_merc(rp.x, rp.y)
                anchors.append((mx, my, iso))
                emitted_bbox_pts += 1

        # Subdivide large polygons along 2-deg tiles so border-split faces (Borneo, Timor, Ireland, Tierra del Fuego, etc.) all get interior anchors
        for gx in range(gx0, gx1 + 1):
            x0, x1 = gx * step_deg, (gx + 1) * step_deg
            for gy in range(gy0, gy1 + 1):
                y0, y1 = gy * step_deg, (gy + 1) * step_deg
                try:
                    clipped = clip_by_rect(work_poly, x0, y0, x1, y1)
                except Exception:
                    continue
                if clipped.is_empty:
                    continue
                for p in iter_polygons(clipped):
                    if p.area < 0.002:
                        continue
                    rp = p.representative_point()
                    if iso == "CHN" or not is_in_china_island_box(rp.x, rp.y):
                        mx, my = lonlat_to_merc(rp.x, rp.y)
                        anchors.append((mx, my, iso))

    # Add explicit China island anchors & Antarctica interior anchors
    for lon, lat, iso in [
        (112.33, 16.83, "CHN"),   # Xisha (Yongxing)
        (114.50, 10.50, "CHN"),   # Nansha
        (117.76, 15.16, "CHN"),   # Huangyan
        (116.72, 20.70, "CHN"),   # Dongsha
        (123.475, 25.745, "CHN"), # Diaoyu
        (0.0, -82.0, "ATA"),      # Antarctica mainland
    ]:
        mx, my = lonlat_to_merc(lon, lat)
        anchors.append((mx, my, iso))

    # Write compact binary
    buf = bytearray()
    buf.extend(b"NMSO")
    buf.extend(struct.pack("<III", 1, n_rings, len(anchors)))
    for iso in ring_owners:
        raw_iso = iso.encode("ascii")[:3].ljust(4, b"\x00")
        buf.extend(raw_iso)
    for mx, my, iso in anchors:
        raw_iso = iso.encode("ascii")[:3].ljust(4, b"\x00")
        buf.extend(struct.pack("<dd4s", mx, my, raw_iso))

    tmp = OUT_BIN.with_suffix(".tmp")
    tmp.write_bytes(buf)
    tmp.replace(OUT_BIN)

    owned_cnt = sum(1 for s in ring_owners if s)
    owned_ge650 = sum(1 for i, s in enumerate(ring_owners) if s and ring_spans[i] >= 650.0)
    ge650_total = sum(1 for i in range(n_rings) if ring_spans[i] >= 650.0)
    print(
        f"Wrote {OUT_BIN.name}: {len(buf):,} bytes | "
        f"rings={n_rings} (owned={owned_cnt}, holes={hole_count}, ata={antarctic_count}, >=650m={owned_ge650}/{ge650_total}) | "
        f"anchors={len(anchors)} | fallback_ge650={len(fallback_hits)} in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    for rid, sp_km, lo, la, iso in sorted(fallback_hits, key=lambda r: -r[1])[:15]:
        print(f"  fallback ring={rid} span={sp_km:.2f}km lon={lo:.2f} lat={la:.2f} -> {iso}")


if __name__ == "__main__":
    main()
