"""Snap matching historical European land frontiers to native administrative edges."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, box
from shapely.ops import substring

from storage.field_sources import admin_directory
from history.historical_hre import canonical_name, decode_shape, polygonal, record_priority, write_atlas
from regions.region_index_io import project_lonlat


SOURCE_KEY = "europeAdministrativeFrontiers"
FIRST_YEAR, LAST_YEAR = 1921, 1999
EUROPE = (-32, 34, 60, 82)
EUROPEAN_CODES = set(("ALA ALB AND AUT BEL BGR BIH BLR CHE CYP CZE DEU DNK ESP EST FIN FRA FRO GBR "
                      "GGY GIB GRC HRV HUN IMN IRL ISL ITA JEY LIE LTU LUX LVA MCO MDA MKD MLT "
                      "MNE NLD NOR POL PRT ROU RUS SMR SRB SVK SVN SWE TUR UKR VAT XKK XKX").split())
MATCH_DISTANCE = 3500
MIN_LENGTH = 15000
MAX_OUTSIDE_AREA = 1
NATIONAL_SIMPLIFICATION = 80
REVISION = 3


def reference_indexes(root):
    return ((1, admin_directory(root) / "region-field.json"), (0, root / "region-perimeters.json"))


def county_fit_scope(iso):
    if iso == "TUR":
        # Use the European side of the Dardanelles, Marmara and Bosphorus.
        return Polygon([project_lonlat(x, y) for x, y in (
            (22, 39.5), (25.9, 39.5), (26.15, 40.00), (26.40, 40.19), (26.67, 40.37),
            (27.00, 40.57), (28.00, 40.78), (28.976, 40.996), (29.13, 41.21),
            (29.25, 41.55), (29.45, 42.2), (22, 42.2))])
    if iso == "KAZ":
        # Follow the European side of the Ural River at the study area's scale.
        return Polygon([project_lonlat(x, y) for x, y in (
            (42, 45.5), (51.9, 45.5), (51.9, 47.0), (51.92, 47.12), (51.53, 48.02),
            (51.58, 49.45), (51.23, 50.30), (51.37, 51.20), (54.85, 51.79),
            (55.0, 53.0), (42, 53.0))])
    return box(*project_lonlat(*EUROPE[:2]), *project_lonlat(*EUROPE[2:]))


def read_reference_lines(root, catalog, level):
    west, south, east, north = EUROPE
    rows = []
    with (root / catalog["segments"]).open("rb") as stream:
        for chunk in catalog["chunks"]:
            x0, y0, x1, y1 = chunk["bounds"]
            iso = chunk["iso"]
            if (chunk["level"] != level or chunk["lod"] or iso not in EUROPEAN_CODES
                    or chunk.get("toYear", 2000) != 2000
                    or x1 < west or x0 > east or y1 < south or y0 > north
                    or (iso == "TUR" and (x0 > 29 or y1 < 40.5))):
                continue
            stream.seek(chunk["offset"])
            rows.append(np.frombuffer(stream.read(chunk["count"] * 32), "<f8").reshape((-1, 2, 2)))
    if not rows:
        raise ValueError(f"European ADM{level} reference lines are missing")
    segments = np.concatenate(rows)
    a, b = segments[:, 0], segments[:, 1]
    reverse = (a[:, 0] > b[:, 0]) | ((a[:, 0] == b[:, 0]) & (a[:, 1] > b[:, 1]))
    segments[reverse] = segments[reverse, ::-1]
    segments = np.unique(segments.reshape((-1, 4)), axis=0).reshape((-1, 2, 2))
    joined = shapely.line_merge(shapely.multilinestrings(shapely.linestrings(segments)))
    parts = shapely.get_parts(joined)
    # Smaller pieces cannot qualify for a matched 15 km run. Keep whole chains above that threshold.
    eligible = parts[shapely.length(parts) >= MIN_LENGTH * 0.7]
    if level == 0:
        # Simplify once at the source so both reconstructed sides reuse the same vertices.
        eligible = shapely.simplify(eligible, NATIONAL_SIMPLIFICATION, preserve_topology=True)
    return shapely.STRtree(eligible)


def line_parts(geometry):
    if geometry.geom_type == "LineString":
        if not geometry.is_empty:
            yield geometry
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from line_parts(part)


def candidate_matches(seam, references):
    corridor = seam.buffer(MATCH_DISTANCE, cap_style="flat", quad_segs=2)
    close = seam.buffer(MATCH_DISTANCE / 2, cap_style="flat", quad_segs=2)
    matches = []
    for priority, reference in enumerate(references):
        for i in sorted(reference.query(corridor, predicate="intersects")):
            for line in line_parts(reference.geometries[i].intersection(corridor)):
                if line.length < MIN_LENGTH * 0.7 or line.is_ring:
                    continue
                start, end = map(seam.project, (shapely.Point(line.coords[0]), shapely.Point(line.coords[-1])))
                if start > end:
                    start, end, line = end, start, shapely.reverse(line)
                length = end - start
                if length < MIN_LENGTH or not 0.65 <= line.length / length <= 1.65:
                    continue
                if line.intersection(close).length < line.length * 0.70:
                    continue
                old = substring(seam, start, end)
                if old.difference(line.buffer(MATCH_DISTANCE, quad_segs=2)).length > length * 0.03:
                    continue
                matches.append((priority, -length, start, end, old, line))
    return sorted(matches, key=lambda row: row[:4])


def replacement_strip(old, line):
    connector = [old.coords[0], *line.coords, old.coords[-1]]
    moved = LineString(connector)
    network = shapely.union_all([old, moved])
    return shapely.union_all(shapely.get_parts(shapely.polygonize(list(line_parts(network)))))


def shared_replacements(left, right, references):
    seam = shapely.line_merge(left.boundary.intersection(right.boundary))
    if seam.length < MIN_LENGTH:
        return ()
    joined = shapely.union(left, right)
    result = []
    for chain in line_parts(seam):
        if chain.length < MIN_LENGTH or chain.is_ring:
            continue
        accepted = []
        for priority, negative_length, start, end, old, line in candidate_matches(chain, references):
            if any(min(end, b) - max(start, a) > 1 for a, b in accepted):
                continue
            strip = replacement_strip(old, line)
            if strip.area <= 10:
                accepted.append((start, end))
                continue
            if (not strip.is_valid or strip.area > -negative_length * MATCH_DISTANCE
                    or strip.difference(joined).area > MAX_OUTSIDE_AREA
                    or strip.intersection(left).intersection(right).area > MAX_OUTSIDE_AREA):
                continue
            result.append((strip, priority, round(line.length)))
            accepted.append((start, end))
    return tuple(result)


def apply_frontiers(manifest, base, output, scope, references, pack_parts, polygon_parts, area_km2, workers):
    records, polities = manifest["records"], manifest["polities"]
    candidates = defaultdict(list)
    sx, sy, ex, ey = scope
    for i, record in enumerate(records):
        x0, y0, x1, y1 = record["bounds"]
        if (record["fromYear"] <= LAST_YEAR and record["toYear"] >= FIRST_YEAR
                and x0 < ex and y0 < ey and x1 > sx and y1 > sy):
            name = canonical_name(polities[record["polityIndex"]]["id"])
            candidates[name].append(i)
    for indexes in candidates.values():
        indexes.sort(key=lambda i: record_priority(polities, records[i]))

    def shape_key(i):
        return records[i]["byteOffset"], records[i]["byteLength"]

    @lru_cache(maxsize=90)
    def full(key):
        offset, length = key
        return decode_shape(base, {"byteOffset": offset, "byteLength": length})

    @lru_cache(maxsize=460)
    def local(key):
        cut = shapely.clip_by_rect(full(key), *scope)
        return polygonal(cut if cut.is_valid else shapely.make_valid(cut))

    matches = {}
    packed = {}
    divided_germany = {"East Germany", "West Germany"}

    @lru_cache(maxsize=None)
    def compile_scene(scene):
        shapes = [local(key) for _, key in scene]
        tree = shapely.STRtree(shapes)
        left, right = tree.query(shapes, predicate="intersects")
        neighbors = [(i, j, tuple(sorted((scene[i][1], scene[j][1])))) for i, j in zip(left, right)
                     if i < j and scene[i][1] != scene[j][1] and {scene[i][0], scene[j][0]} != divided_germany]
        missing = sorted({key for _, _, key in neighbors if key not in matches})
        if missing:
            inputs = [(local(a), local(b), references) for a, b in missing]
            with ThreadPoolExecutor(max_workers=min(workers, len(inputs))) as pool:
                outputs = pool.map(lambda params: shared_replacements(*params), inputs)
                matches.update(zip(missing, outputs))
        strips = defaultdict(list)
        stats = defaultdict(lambda: [0, 0, 0])
        for i, j, key in neighbors:
            for strip, priority, length in matches[key]:
                if any(k not in (i, j) and shapes[k].intersection(strip).area > MAX_OUTSIDE_AREA
                       for k in tree.query(strip, predicate="intersects")):
                    continue
                if any(previous.intersection(strip).area > MAX_OUTSIDE_AREA
                       for k in (i, j) for previous in strips[k]):
                    continue
                strips[i].append(strip)
                strips[j].append(strip)
                count = stats[tuple(sorted((scene[i][0], scene[j][0])))]
                count[0] += 1
                count[1] += priority == 0
                count[2] += length
        result = {}
        for i, edits in strips.items():
            if not edits:
                continue
            name, key = scene[i]
            cache_key = (key, tuple(id(geom) for geom in edits))
            if cache_key in packed:
                result[name] = packed[cache_key]
                continue
            geometry = polygonal(full(key).symmetric_difference(shapely.union_all(edits)))
            blob, bounds = pack_parts(polygon_parts(geometry))
            if not blob or not geometry.is_valid:
                raise ValueError(f"Invalid historical footprint after snapping {name}")
            result[name] = {"byteOffset": output.tell(), "byteLength": len(blob), "bounds": bounds,
                            "area": round(area_km2(geometry), 2)}
            packed[cache_key] = result[name]
            output.write(blob)
        return result, dict(stats)

    patches = defaultdict(dict)
    pairs = defaultdict(lambda: {"years": [], "adm1Runs": 0, "runs": 0, "length": 0})
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        active = {name: index for name, indexes in candidates.items()
                  if (index := next((i for i in indexes
                                     if records[i]["fromYear"] <= year <= records[i]["toYear"]), None)) is not None}
        scene = tuple((name, shape_key(i)) for name, i in sorted(active.items()))
        changed, stats = compile_scene(scene)
        for name, replacement in changed.items():
            patches[active[name]][year] = replacement
        for pair, (runs, adm1_runs, length) in stats.items():
            report = pairs[pair]
            report["years"].append(year)
            report["runs"] = max(runs, report["runs"])
            report["adm1Runs"] = max(adm1_runs, report["adm1Runs"])
            report["length"] = max(length, report["length"])
        if year in (1921, 1939, 1945, 1960, 1981, 1991, LAST_YEAR):
            print(f"  {year}: {len(changed)} European footprints, {len(stats)} matched borders", flush=True)

    updated = []
    for i, record in enumerate(records):
        if i not in patches:
            updated.append(record)
            continue
        first = record["fromYear"]
        span = patches[i]
        current = span.get(first, record)
        for year in range(first + 1, record["toYear"] + 2):
            next_record = span.get(year, record) if year <= record["toYear"] else None
            if next_record is current:
                continue
            updated.append({**record, **current, "fromYear": first, "toYear": year - 1})
            first, current = year, next_record
    if not pairs:
        raise ValueError("No historical European boundaries matched the region field")
    summary = [{"polities": pair, **stats} for pair, stats in sorted(pairs.items())]
    return polities, updated, summary


def refine(index_path: Path, pack_parts, polygon_parts, area_km2, workers):
    root = index_path.parent
    raw_index = index_path.read_bytes()
    manifest = json.loads(raw_index)
    catalogs = [(level, path.parent, json.loads(path.read_bytes())) for level, path in reference_indexes(root)]
    inputs = {f"ADM{level}": catalog.get("modernSegmentSha256", catalog["segmentSha256"])
              for level, _, catalog in catalogs}
    previous = manifest["source"].get(SOURCE_KEY)
    if previous:
        if previous["revision"] == REVISION and previous["inputs"] == inputs:
            print("European administrative frontiers are already active", flush=True)
            return
        raw_index = (root / previous["baseIndex"]).read_bytes()
        if hashlib.sha256(raw_index).hexdigest() != previous["baseIndexSha256"]:
            raise ValueError("The historical atlas before European snapping failed its checksum")
        manifest = json.loads(raw_index)

    digest = hashlib.sha256(raw_index).hexdigest()
    base_name = f"history-regions-europe-admin-base-{digest[:16]}.json"
    if not (root / base_name).is_file():
        with TemporaryDirectory(dir=root, prefix="europe-admin-") as folder:
            pending = Path(folder) / base_name
            pending.write_bytes(raw_index)
            pending.replace(root / base_name)
    scope = (*project_lonlat(*EUROPE[:2]), *project_lonlat(*EUROPE[2:]))
    references = [read_reference_lines(folder, catalog, level) for level, folder, catalog in catalogs]

    def compile_regions(base, output):
        return apply_frontiers(manifest, base, output, scope, references, pack_parts, polygon_parts, area_km2, workers)

    def source(summary):
        return {"yearRange": [FIRST_YEAR, LAST_YEAR], "revision": REVISION, "inputs": inputs,
                "baseIndex": base_name, "baseIndexSha256": digest, "maximumDistance": MATCH_DISTANCE,
                "minimumLength": MIN_LENGTH, "nationalSimplification": NATIONAL_SIMPLIFICATION,
                "pairs": summary}

    write_atlas(index_path, manifest, root / manifest["binFile"], compile_regions, SOURCE_KEY, source, "europe-admin")
