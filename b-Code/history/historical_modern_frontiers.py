"""Replace corresponding historical frontiers with raw modern ADM0 runs."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from functools import lru_cache
import hashlib
import json
import os

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import substring

from history.historical_europe import line_parts, replacement_strip
from history.historical_hre import canonical_name, iter_shape_parts, polygonal, record_priority
from regions.region_index_io import pack_parts


SOURCE_KEY = "modernLandFrontiers"
FIRST = date(1920, 1, 1)
UNTIL = date(2000, 1, 1)
MATCH_DISTANCE = 24000
NEAR_DISTANCE = 12000
MIN_LENGTH = 6000
NEAR_SHARE = 0.60
AREA_EPSILON = 1
MAX_TRIM_SHARE = 0.05
ALIGNMENT_REVISION = 3
REVISION = 4


def read_modern_frontiers(directory, catalog):
    """Join the precise national line segments without simplifying their vertices."""
    rows = []
    with (directory / catalog["segments"]).open("rb") as stream:
        for chunk in catalog["chunks"]:
            if chunk["level"] != 0 or chunk["lod"] != 0 or chunk.get("toYear", 2000) != 2000:
                continue
            stream.seek(chunk["offset"])
            rows.append(np.frombuffer(stream.read(chunk["count"] * 32), "<f8").reshape(-1, 2, 2))
    if not rows:
        raise ValueError("Missing the original modern ADM0 segments")
    segments = np.concatenate(rows)
    a, b = segments[:, 0], segments[:, 1]
    reverse = (a[:, 0] > b[:, 0]) | ((a[:, 0] == b[:, 0]) & (a[:, 1] > b[:, 1]))
    segments[reverse] = segments[reverse, ::-1]
    segments = np.unique(segments.reshape(-1, 4), axis=0).reshape(-1, 2, 2)
    merged = shapely.line_merge(shapely.multilinestrings(shapely.linestrings(segments)))
    return sorted((line.normalize() for line in line_parts(merged) if line.length >= MIN_LENGTH * 0.6),
                  key=lambda line: line.wkb)


def record_digest(records):
    recent = [record for record in records if record["toYear"] >= FIRST.year]
    return hashlib.sha256(json.dumps(recent, sort_keys=True).encode()).hexdigest()


def date_range(record):
    start = date(record["fromYear"], 1, 1)
    end = date(record["toYear"] + 1, 1, 1)
    if record.get("fromDate"):
        start = max(start, date.fromisoformat(record["fromDate"]))
    if record.get("untilDate"):
        end = min(end, date.fromisoformat(record["untilDate"]))
    return start, end


def for_dates(record, start, end):
    result = {key: value for key, value in record.items() if key not in ("fromDate", "untilDate")}
    result.update(fromYear=start.year, toYear=(end - timedelta(days=1)).year)
    if (start.month, start.day) != (1, 1):
        result["fromDate"] = start.isoformat()
    if (end.month, end.day) != (1, 1):
        result["untilDate"] = end.isoformat()
    return result


def trim_strip(strip, clipped):
    """Keep the run through small geometric conflicts and reject major cuts."""
    clipped = polygonal(clipped)
    if clipped.area <= AREA_EPSILON or strip.area - clipped.area > max(AREA_EPSILON, strip.area * MAX_TRIM_SHARE):
        return None
    return clipped


def usable_strip(strip, joined, outer, overlap, length):
    if not AREA_EPSILON < strip.area <= length * MATCH_DISTANCE or not strip.is_valid:
        return None
    if not joined.contains_properly(strip):
        strip = trim_strip(strip, strip.intersection(joined))
        if strip is None or strip.intersection(outer).length > min(8000, length * 0.10):
            return None
    if overlap.intersects(strip):
        return trim_strip(strip, strip.difference(overlap))
    return strip


def changed_strip(strip, old, modern):
    # Overlay nodes the modern line at every old crossing. Drop these inserted
    # points before Float32 packing so complete modern edges remain identical.
    crossings = set(map(tuple, shapely.get_coordinates(old.intersection(modern))))
    return strip, round(modern.length), crossings.difference(modern.coords, (old.coords[0], old.coords[-1]))


def corresponding_paths(chain, references):
    historical_guide = chain.simplify(120, preserve_topology=True)
    corridor = historical_guide.buffer(MATCH_DISTANCE, quad_segs=2)
    close = historical_guide.buffer(NEAR_DISTANCE, quad_segs=2)
    shapely.prepare(corridor)
    matches = []
    for index in sorted(references.query(corridor, predicate="intersects")):
        raw = references.geometries[index]
        # Prefer the whole source run. Cut it only where the old border leaves
        # the corridor, and keep all source vertices between the two ends.
        inside = raw if corridor.covers(raw) else raw.intersection(corridor)
        for line in line_parts(inside):
            if line.length < MIN_LENGTH * 0.6 or line.is_ring != chain.is_ring:
                continue
            guide = line.simplify(120, preserve_topology=True)
            if chain.is_ring:
                start, end, old = 0, chain.length, chain
            else:
                start, end = (chain.project(Point(line.coords[i])) for i in (0, -1))
                if start > end:
                    start, end, line, guide = end, start, line.reverse(), guide.reverse()
                if end - start < MIN_LENGTH:
                    continue
                old = substring(chain, start, end)
            length = end - start
            if length < MIN_LENGTH or not 0.60 <= guide.length / length <= 1.65:
                continue
            shared = guide.intersection(close).length
            if shared < guide.length * NEAR_SHARE:
                continue
            near_guide = guide.buffer(NEAR_DISTANCE, quad_segs=2)
            if old.intersection(near_guide).length < length * NEAR_SHARE:
                continue
            if old.difference(guide.buffer(MATCH_DISTANCE + 120, quad_segs=2)).length > length * 0.03:
                continue
            if not chain.is_ring:
                distances = np.linspace(0, guide.length, min(128, 2 + int(guide.length / 2500)))
                along = shapely.line_locate_point(old, shapely.line_interpolate_point(guide, distances))
                if np.any(np.diff(along) < -NEAR_DISTANCE):
                    continue
            matches.append((length, shared / guide.length, start, end, old, line))
    return sorted(matches, key=lambda row: (-row[0], -row[1], row[2], row[3]))


def fit_paths(old, modern, usable):
    """Keep a complete modern run where possible, splitting at native vertices near conflicts."""
    strip = (Polygon(old).symmetric_difference(Polygon(modern)) if old.is_ring
             else replacement_strip(old, modern))
    if strip.area <= AREA_EPSILON:
        return
    clipped = usable(strip, old.length)
    if clipped is not None:
        yield changed_strip(clipped, old, modern)
        return
    if old.is_ring or old.length < 2 * MIN_LENGTH or len(modern.coords) < 3:
        return

    coords = np.array(modern.coords)
    lengths = np.hypot(*(np.diff(coords, axis=0).T)).cumsum()
    middle = min(len(coords) - 2, 1 + int(np.searchsorted(lengths, lengths[-1] / 2)))
    anchor = old.project(Point(coords[middle]))
    if not 0 < anchor < old.length:
        return
    if anchor >= MIN_LENGTH:
        yield from fit_paths(substring(old, 0, anchor), LineString(coords[:middle + 1]), usable)
    if old.length - anchor >= MIN_LENGTH:
        yield from fit_paths(substring(old, anchor, old.length), LineString(coords[middle:]), usable)


def find_strips(left, right, references):
    if not left.intersects(right):
        return ()
    seam = shapely.line_merge(left.boundary.intersection(right.boundary))
    if seam.length < MIN_LENGTH:
        return ()

    @lru_cache(maxsize=1)
    def coverage():
        joined = left.union(right)
        outer = joined.boundary
        overlap = polygonal(left.intersection(right))
        shapely.prepare(joined)
        shapely.prepare(overlap)
        return joined, outer, overlap

    def usable(strip, length):
        return usable_strip(strip, *coverage(), length)

    strips = []
    for chain in line_parts(seam):
        if chain.length < MIN_LENGTH or not len(references.query(chain, predicate="dwithin", distance=MATCH_DISTANCE)):
            continue
        accepted = []
        for _, _, start, end, old, line in corresponding_paths(chain, references):
            if any(min(end, b) - max(start, a) > 1 for a, b in accepted):
                continue
            fitted = list(fit_paths(old, line, usable))
            if fitted:
                strips.extend(fitted)
                accepted.append((start, end))
    return tuple(strips)


def prune_crossings(geom, crossings):
    if not crossings:
        return geom

    def ring(ring):
        coords = [point for point in ring.coords[:-1] if point not in crossings]
        return coords if len(coords) >= 3 else ring.coords

    result = MultiPolygon([Polygon(ring(poly.exterior), [ring(hole) for hole in poly.interiors])
                           for poly in shapely.get_parts(geom)])
    return result if result.is_valid else geom


def align_regions(base, output, records, polities, modern_lines):
    references = shapely.STRtree(modern_lines)

    @lru_cache(maxsize=400)
    def components(shape_key):
        offset, length = shape_key
        parts = np.array(list(iter_shape_parts(base, {"byteOffset": offset, "byteLength": length})))
        # Islands and distant components cannot participate in this land-border
        # calculation. Keep their original rings, including subpixel features.
        near_border, _ = references.query(shapely.box(*shapely.bounds(parts).T),
                                          predicate="dwithin", distance=MATCH_DISTANCE)
        selected = np.zeros(len(parts), dtype=bool)
        selected[near_border] = True
        local = MultiPolygon(parts[selected].tolist())
        if not local.is_valid:
            local = shapely.make_valid(local, method="structure", keep_collapsed=False)
        return local, parts[~selected].tolist()

    def geometry(shape_key):
        return components(shape_key)[0]

    matches = {}
    crossing_nodes = {}

    @lru_cache(maxsize=None)
    def compile_scene(keys):
        shapes = np.array([geometry(shape_key) for shape_key in keys])
        tree = shapely.STRtree(shapes)
        # Check topological adjacency once per pair of source shapes. A pair
        # often persists through dozens of scenes even as other states change.
        left, right = tree.query(shapes)
        neighbors = sorted((i, j, tuple(sorted((keys[i], keys[j])))) for i, j in zip(left, right)
                           if i < j and keys[i] != keys[j])
        missing = sorted({key for _, _, key in neighbors if key not in matches})
        if missing:
            inputs = [(geometry(a), geometry(b), references) for a, b in missing]
            with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1, len(inputs))) as pool:
                matches.update(zip(missing, pool.map(lambda args: find_strips(*args), inputs)))

        edits = defaultdict(list)
        matched = {}
        for i, j, key in neighbors:
            for strip, length, nodes in matches[key]:
                occupied = [shapes[k] for k in tree.query(strip, predicate="intersects")
                            if k not in (i, j) and not strip.relate_pattern(shapes[k], "FF*F*****")]
                if occupied:
                    strip = trim_strip(strip, strip.difference(shapely.union_all(occupied)))
                    if strip is None:
                        continue
                if any(previous.intersection(strip).area > AREA_EPSILON
                       for k in (i, j) for previous in edits[k]):
                    continue
                edits[i].append(strip)
                edits[j].append(strip)
                crossing_nodes[strip] = nodes
                runs, total = matched.get((i, j), (0, 0))
                matched[i, j] = runs + 1, total + length
        return edits, matched

    @lru_cache(maxsize=None)
    def pack(shape_key, strips):
        updated = polygonal(geometry(shape_key).symmetric_difference(shapely.union_all(strips)))
        if not updated.is_valid or updated.is_empty:
            raise ValueError("Aligning a historical shared border produced an invalid footprint")
        updated = prune_crossings(updated, frozenset().union(*(crossing_nodes[strip] for strip in strips)))
        blob, bounds = pack_parts(components(shape_key)[1] + list(shapely.get_parts(updated)))
        patch = dict(byteOffset=output.tell(), byteLength=len(blob), bounds=bounds)
        output.write(blob)
        return patch

    def evaluate(keys):
        edits, matched = compile_scene(keys)
        return {i: pack(keys[i], tuple(strips)) for i, strips in edits.items()}, matched

    return apply_timeline(records, polities, evaluate, "aligned land borders")


def apply_timeline(records, polities, evaluate, label):
    names = [canonical_name(polity["id"]) for polity in polities]
    ranges = {i: date_range(record) for i, record in enumerate(records) if record["toYear"] >= FIRST.year}
    relevant = sorted(ranges, key=lambda i: record_priority(polities, records[i]))
    dates = sorted({FIRST, UNTIL} | {day for period in ranges.values() for day in period if FIRST < day < UNTIL})
    intervals = defaultdict(list)
    changed = set()
    pairs = defaultdict(dict)
    for day, stop in zip(dates, dates[1:]):
        active = {}
        for i in relevant:
            if ranges[i][0] <= day < ranges[i][1]:
                active.setdefault(names[records[i]["polityIndex"]], i)
        scene = sorted(active.items())
        keys = tuple((records[i]["byteOffset"], records[i]["byteLength"]) for _, i in scene)
        patches, matched = evaluate(keys)
        for (i, j), (runs, length) in matched.items():
            pair = scene[i][0], scene[j][0]
            report = pairs[pair]
            report.update(runs=max(runs, report.get("runs", 0)), length=max(length, report.get("length", 0)),
                          firstDate=report.get("firstDate", day.isoformat()), untilDate=stop.isoformat())
        for j, (name, i) in enumerate(scene):
            patch = patches.get(j)
            if patch is not None:
                changed.add(name)
            runs = intervals[i]
            if runs and runs[-1][1] == day and runs[-1][2] is patch:
                runs[-1] = runs[-1][0], stop, patch
            else:
                runs.append((day, stop, patch))
        if day.year in (1920, 1939, 1960, 1990, 1999):
            print(f"  {day}: {len(patches)} footprints, {len(matched)} {label}", flush=True)

    updated = []
    for i, record in enumerate(records):
        if i not in ranges or names[record["polityIndex"]] not in changed:
            updated.append(record)
            continue
        start, end = ranges[i]
        if start < FIRST:
            # Keep the original year span used to rank overlapping records.
            updated.append(dict(record, untilDate=FIRST.isoformat()) if end > FIRST else record)
        for start, end, patch in intervals[i]:
            updated.append(for_dates({**record, **(patch or {})}, start, end))
    summary = [{"polities": pair, **report} for pair, report in sorted(pairs.items())]
    return updated, summary
