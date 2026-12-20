"""Shared EPSG:3857 projection, 2-degree cell binning, and region/perimeter binary index I/O."""
from project_paths import PROJECT_ROOT
from storage.field_sources import BUILD
from collections import defaultdict
import hashlib
import json
import math
import struct
from pathlib import Path
import tempfile

import numpy as np
import shapely as sh
from shapely import STRtree, force_2d, make_valid, union_all
from shapely.geometry import LineString, Polygon

ROOT = PROJECT_ROOT
OUT = BUILD / "ModernBorders/generated"
RADIUS = 6378137.0
WORLD = math.tau * RADIUS
MAX_LAT = 85.0511287798066
CELL = 2
PERIMETER_LEVELS = (0.0, 80.0, 320.0, 1600.0, 6400.0)


def coast_bridges(points, boundary):
    if not len(points):
        return []
    if len(points) < 16 or sh.get_num_coordinates(boundary) < 256:
        return [line for line in sh.shortest_line(points, boundary) if 0 < line.length <= 15000]
    rings = [sh.get_coordinates(ring) for ring in sh.get_parts(boundary)]
    edges = sh.linestrings(np.concatenate([np.stack((ring[:-1], ring[1:]), axis=1) for ring in rings]))
    pairs, distances = STRtree(edges).query_nearest(points, max_distance=15000, return_distance=True)
    positive = distances > 0
    starts, ends = pairs[:, positive]
    if not len(starts):
        return []
    unique, first, counts = np.unique(starts, return_index=True, return_counts=True)
    direct = counts == 1
    closest = sh.shortest_line(points[unique[direct]], edges[ends[first[direct]]])
    ties = sh.shortest_line(points[unique[~direct]], boundary)
    bridges = np.empty(len(unique), dtype=object)
    bridges[direct] = closest
    bridges[~direct] = ties
    return list(bridges[sh.length(bridges) <= 15000])


def pack_parts(parts: list[Polygon]) -> tuple[bytes, list[float]]:
    comp_meta: list[tuple[float, float, float, float, int, int]] = []
    ring_counts: list[int] = []
    pt_chunks: list[np.ndarray] = []
    total_pts = 0
    gx0 = math.inf
    gy0 = math.inf
    gx1 = -math.inf
    gy1 = -math.inf

    for poly in parts:
        first_ring = len(ring_counts)
        cx0 = math.inf
        cy0 = math.inf
        cx1 = -math.inf
        cy1 = -math.inf
        poly_rings = [poly.exterior, *poly.interiors]
        added = 0
        for ring in poly_rings:
            arr = np.asarray(ring.coords, dtype=np.float32)
            if len(arr) >= 2 and np.allclose(arr[0], arr[-1]):
                arr = arr[:-1]
            if len(arr) < 3:
                continue
            rx0 = float(np.min(arr[:, 0]))
            ry0 = float(np.min(arr[:, 1]))
            rx1 = float(np.max(arr[:, 0]))
            ry1 = float(np.max(arr[:, 1]))
            cx0 = min(cx0, rx0)
            cy0 = min(cy0, ry0)
            cx1 = max(cx1, rx1)
            cy1 = max(cy1, ry1)
            ring_counts.append(len(arr))
            pt_chunks.append(arr[:, :2])
            total_pts += len(arr)
            added += 1
        if added > 0:
            comp_meta.append((cx0, cy0, cx1, cy1, first_ring, added))
            gx0 = min(gx0, cx0)
            gy0 = min(gy0, cy0)
            gx1 = max(gx1, cx1)
            gy1 = max(gy1, cy1)

    if not comp_meta:
        return b"", [0.0, 0.0, 0.0, 0.0]

    buf = bytearray()
    buf += struct.pack("<4dI", gx0, gy0, gx1, gy1, len(comp_meta))
    for cx0, cy0, cx1, cy1, first_ring, count in comp_meta:
        buf += struct.pack("<4f2I", cx0, cy0, cx1, cy1, first_ring, count)
    buf += struct.pack("<2I", len(ring_counts), total_pts)
    buf += np.asarray(ring_counts, dtype="<u4").tobytes()
    buf += np.vstack(pt_chunks).astype("<f4", copy=False).tobytes()
    while len(buf) % 4 != 0:
        buf.append(0)
    return bytes(buf), [gx0, gy0, gx1, gy1]


def read_json(path: Path):
    return json.loads(path.read_bytes())


def write_json(path: Path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    temporary.replace(path)


def current_region_chunks(index):
    return (chunk for chunk in index["chunks"] if chunk.get("toYear", 2000) == 2000)


def mercator_lat(y: float) -> float:
    return math.degrees(math.atan(math.sinh(y / RADIUS)))


def project_lonlat(lon: float, lat: float) -> tuple[float, float]:
    lat_c = max(-MAX_LAT, min(MAX_LAT, lat))
    return RADIUS * math.radians(lon), RADIUS * math.log(math.tan(math.pi / 4.0 + math.radians(lat_c) / 2.0))


def project_3857(x, y, z=None):
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.clip(np.asarray(y, dtype=np.float64), -MAX_LAT, MAX_LAT)
    return RADIUS * np.radians(x_arr), RADIUS * np.log(np.tan(np.pi / 4.0 + np.radians(y_arr) / 2.0))


def project_3857_coords(coords):
    lon = np.asarray(coords[:, 0], dtype=np.float64)
    lat = np.clip(np.asarray(coords[:, 1], dtype=np.float64), -MAX_LAT, MAX_LAT)
    mx = RADIUS * np.radians(lon)
    my = RADIUS * np.log(np.tan(np.pi / 4.0 + np.radians(lat) / 2.0))
    return np.column_stack((mx, my))


def to_polygonal(geom):
    geom = force_2d(geom)
    if not geom.is_valid:
        geom = make_valid(geom, method="structure")
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    polys = [g for g in getattr(geom, "geoms", []) if g.geom_type in ("Polygon", "MultiPolygon")]
    return union_all(polys) if polys else Polygon()


def load_land_border_tree(out_dir: Path = OUT):
    border_path = out_dir / "global-border-field.json"
    if not border_path.is_file():
        return None
    data = read_json(border_path)
    lines = [LineString(item["points"]) for item in data["lines"] if len(item.get("points", [])) >= 2]
    return STRtree(lines) if lines else None


def bin_segment(cells_dict, key_prefix, a, b):
    if a == b:
        return
    level = key_prefix[1]
    if level == 0 and abs(a[0] - b[0]) < 0.001 and abs(abs(a[0]) - WORLD / 2) < 0.01:
        return
    bx_unwrapped = b[0] + WORLD * round((a[0] - b[0]) / WORLD)
    world = math.floor(((a[0] + bx_unwrapped) / 2 + WORLD / 2) / WORLD)
    ax, bx = a[0] - world * WORLD, bx_unwrapped - world * WORLD
    cx = math.floor((math.degrees((ax + bx) / (2 * RADIUS)) + 180) / CELL)
    cy = math.floor((mercator_lat((a[1] + b[1]) / 2) + 90) / CELL)
    cells_dict[(*key_prefix, cx, cy)].append((ax, a[1], bx, b[1]))


def chunk_bounds(arr: np.ndarray) -> list[float]:
    return [
        math.degrees(float(arr[:, ::2].min()) / RADIUS),
        mercator_lat(float(arr[:, 1::2].min())),
        math.degrees(float(arr[:, ::2].max()) / RADIUS),
        mercator_lat(float(arr[:, 1::2].max())),
    ]


def write_perimeters_full(perim_bins: dict, sources: dict, out_dir: Path = OUT):
    """Write a complete region-perimeters.json + binary payload from binned segments."""
    chunks = []
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        out_bin = Path(tmp) / "region-perimeters.bin"
        with out_bin.open("wb") as dst:
            for (iso, level, early, lod, cx, cy), rows in sorted(perim_bins.items()):
                arr = np.asarray(rows, dtype="<f8")
                chunks.append(dict(
                    iso=iso, level=level, early=early, lod=lod, cell=[cx, cy],
                    bounds=chunk_bounds(arr), offset=dst.tell(), count=len(arr),
                ))
                dst.write(arr.tobytes())
        with out_bin.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        name = f"region-perimeters-{digest[:24]}.bin"
        if not (out_dir / name).exists():
            out_bin.replace(out_dir / name)

    write_json(out_dir / "region-perimeters.json", dict(
        schemaVersion=1, crs="EPSG:3857", segments=name, segmentSha256=digest,
        simplificationMeters=list(PERIMETER_LEVELS), chunks=chunks, sources=sources,
    ))
    return len(chunks), name


def write_region_field_full(region_bins: dict, isos: list[str], sources: dict, skip_adm1_map: dict | None = None, out_dir: Path = OUT):
    """Write a complete region-field.json + binary payload strictly ordered by (country, tier, lod)."""
    by_country = defaultdict(lambda: {1: [], 2: []})
    for (iso, level, early, lod, cx, cy), rows in sorted(region_bins.items()):
        by_country[iso][level].append((lod, cx, cy, early, rows))

    chunks, countries = [], []
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        out_bin = Path(tmp) / "region-segments.bin"
        with out_bin.open("wb") as dst:
            for iso in sorted(isos):
                seg_counts = {}
                for tier in (1, 2):
                    items = sorted(by_country[iso][tier], key=lambda x: (x[0], x[1], x[2]))
                    lod0_count = 0
                    for lod, cx, cy, early, rows in items:
                        arr = np.asarray(rows, dtype="<f8")
                        if lod == 0:
                            lod0_count += len(arr)
                        chunks.append(dict(
                            iso=iso, level=tier, early=early, lod=lod, cell=[cx, cy],
                            bounds=chunk_bounds(arr), offset=dst.tell(), count=len(arr),
                        ))
                        dst.write(arr.tobytes())
                    seg_counts[str(tier)] = lod0_count
                countries.append(dict(
                    iso=iso, sources=sources[iso], missing=[], pending=[], failures={},
                    skipAdm1=bool(skip_adm1_map.get(iso, False)) if skip_adm1_map else False,
                    segments=seg_counts,
                ))
        with out_bin.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        name = f"region-segments-{digest[:24]}.bin"
        if not (out_dir / name).exists():
            out_bin.replace(out_dir / name)

    border_path = out_dir / "global-border-field.json"
    national = read_json(border_path) if border_path.is_file() else {}
    national.pop("lines", None)
    write_json(out_dir / "region-field.json", dict(
        schemaVersion=1, crs="EPSG:3857", segments=name, segmentSha256=digest,
        national=national, simplificationMeters=[0, 80, 320],
        chunks=chunks, countries=countries, pendingCountries=[],
    ))
    return len(chunks), name


def update_perimeters_partial(target_isos: set[str], new_bins: dict, sources_patch: dict | None = None,
                              land_tree=None, coast_distance: float = 3500.0, out_dir: Path = OUT):
    """Replace perimeter chunks for target_isos while preserving all other countries."""
    from shapely import points as make_points

    index_path = out_dir / "region-perimeters.json"
    index = read_json(index_path)
    old_bin = out_dir / index["segments"]
    kept_segs = dropped_segs = 0

    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        out_bin = Path(tmp) / "region-perimeters.bin"
        chunks = []
        with old_bin.open("rb") as src, out_bin.open("wb") as dst:
            for chunk in index["chunks"]:
                if chunk.get("iso") in target_isos:
                    continue
                src.seek(chunk["offset"])
                data = src.read(chunk["count"] * 32)
                if land_tree is not None and chunk["count"] > 0:
                    arr = np.frombuffer(data, dtype="<f8").reshape(-1, 4)
                    mids = np.column_stack(((arr[:, 0] + arr[:, 2]) * 0.5, (arr[:, 1] + arr[:, 3]) * 0.5))
                    hits = np.unique(land_tree.query(make_points(mids), predicate="dwithin", distance=coast_distance)[0])
                    dropped_segs += len(arr) - len(hits)
                    if len(hits) == 0:
                        continue
                    arr = arr[hits]
                    kept_segs += len(arr)
                    updated = dict(chunk)
                    updated["offset"] = dst.tell()
                    updated["count"] = len(arr)
                    updated["bounds"] = chunk_bounds(arr)
                    dst.write(arr.tobytes())
                    chunks.append(updated)
                else:
                    updated = dict(chunk)
                    updated["offset"] = dst.tell()
                    dst.write(data)
                    chunks.append(updated)
            for (iso, level, early, lod, cx, cy), rows in sorted(new_bins.items()):
                arr = np.asarray(rows, dtype="<f8")
                chunks.append(dict(
                    iso=iso, level=level, early=early, lod=lod, cell=[cx, cy],
                    bounds=chunk_bounds(arr), offset=dst.tell(), count=len(arr),
                ))
                dst.write(arr.tobytes())
        with out_bin.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        final_name = f"region-perimeters-{digest[:24]}.bin"
        if not (out_dir / final_name).exists():
            out_bin.replace(out_dir / final_name)

    index["schemaVersion"] = 1
    index["segments"] = final_name
    index["segmentSha256"] = digest
    index["chunks"] = chunks
    if sources_patch:
        index.setdefault("sources", {}).update(sources_patch)
    write_json(index_path, index)
    if land_tree is not None:
        print(f"Stripped coastal perimeters: kept={kept_segs}, dropped={dropped_segs}", flush=True)
    return len(chunks), final_name


def update_region_field_partial(target_isos: set[str], new_bins: dict, skip_adm1_map: dict | None = None,
                                sources_patch: dict | None = None, out_dir: Path = OUT):
    """Replace region-field chunks for target_isos in strict (country, tier, lod) order."""
    index_path = out_dir / "region-field.json"
    index = read_json(index_path)
    old_bin = out_dir / index["segments"]
    modern = list(current_region_chunks(index))

    old_by_country = defaultdict(lambda: {1: [], 2: []})
    pos = 0
    for c in index["countries"]:
        iso = c["iso"]
        for tier in (1, 2):
            rem = c["segments"].get(str(tier), 0)
            if not rem:
                continue
            while rem > 0:
                ch = modern[pos]
                pos += 1
                old_by_country[iso][tier].append(ch)
                rem -= ch["count"]
            while pos < len(modern) and modern[pos]["level"] == tier and modern[pos]["lod"] > 0:
                old_by_country[iso][tier].append(modern[pos])
                pos += 1

    new_by_country = defaultdict(lambda: {1: [], 2: []})
    for (iso, level, early, lod, cx, cy), rows in sorted(new_bins.items()):
        new_by_country[iso][level].append((lod, cx, cy, early, rows))

    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        out_bin = Path(tmp) / "region-segments.bin"
        chunks = []
        with old_bin.open("rb") as src, out_bin.open("wb") as dst:
            for c in index["countries"]:
                iso = c["iso"]
                if iso in target_isos:
                    if skip_adm1_map and iso in skip_adm1_map:
                        c["skipAdm1"] = skip_adm1_map[iso]
                    if sources_patch and iso in sources_patch:
                        c["sources"] = sources_patch[iso]
                    seg_counts = {}
                    for tier in (1, 2):
                        items = sorted(new_by_country[iso][tier], key=lambda x: (x[0], x[1], x[2]))
                        lod0_count = 0
                        for lod, cx, cy, early, rows in items:
                            arr = np.asarray(rows, dtype="<f8")
                            if lod == 0:
                                lod0_count += len(arr)
                            chunks.append(dict(
                                iso=iso, level=tier, early=early, lod=lod, cell=[cx, cy],
                                bounds=chunk_bounds(arr), offset=dst.tell(), count=len(arr),
                            ))
                            dst.write(arr.tobytes())
                        seg_counts[str(tier)] = lod0_count
                    c["segments"] = seg_counts
                else:
                    for tier in (1, 2):
                        for ch in old_by_country[iso][tier]:
                            src.seek(ch["offset"])
                            data = src.read(ch["count"] * 32)
                            updated = dict(ch)
                            updated["iso"] = iso
                            updated["offset"] = dst.tell()
                            dst.write(data)
                            chunks.append(updated)

        with out_bin.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        final_name = f"region-segments-{digest[:24]}.bin"
        if not (out_dir / final_name).exists():
            out_bin.replace(out_dir / final_name)

    index["schemaVersion"] = 1
    index["segments"] = final_name
    index["segmentSha256"] = digest
    index.pop("modernSegmentSha256", None)
    index["chunks"] = chunks
    write_json(index_path, index)
    return len(chunks), final_name
