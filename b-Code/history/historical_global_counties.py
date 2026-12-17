"""Build dated historical country faces from the native administrative line field."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
import hashlib
import json
from pathlib import Path
from storage.region_storage import open_atlas
import zlib

import numpy as np
from storage.field_sources import read_array, BuildPath, admin_directory
import shapely as sh
from shapely.geometry import Polygon, box

from history.historical_county_fit import MIN_SHARE, MAX_SHARE, allocate_parcels
from history.historical_hre import canonical_name, iter_shape_parts, polygonal, record_priority, write_atlas
from history.historical_modern_frontiers import SOURCE_KEY as ALIGNMENT, date_range, for_dates
from regions.region_index_io import ROOT, coast_bridges, current_region_chunks, pack_parts


SOURCE_KEY = "globalCountyFit"
EXPERIMENT = "europeCountyFit1930"
FIRST, UNTIL = date(1920, 1, 1), date(2000, 1, 1)
REVISION = 1


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def checked_index(directory, metadata):
    raw = (directory / metadata["baseIndex"]).read_bytes()
    if digest(raw) != metadata["baseIndexSha256"]:
        raise ValueError("Historical county-fit baseline checksum mismatch")
    return raw


def polygons(geometry):
    return [part for part in sh.get_parts(geometry) if part.geom_type == "Polygon" and not part.is_empty]


def native_float(x, y):
    return x.astype("<f4").astype(float), y.astype("<f4").astype(float)


def valid_polygons(geometry):
    if not geometry.is_valid:
        geometry = sh.make_valid(geometry, method="structure", keep_collapsed=False)
    return polygonal(geometry)


def clip_record(stream, record):
    parts = list(iter_shape_parts(stream, record))
    geometry = sh.multipolygons(parts)
    if geometry.is_valid:
        return geometry
    return valid_polygons(sh.union_all([valid_polygons(p) for p in parts]))


def dated_roster(atlas, first=FIRST, until=UNTIL):
    """Use the same precedence for aliases and overlapping records as the serving atlas."""
    names = atlas["polities"]
    records = []
    boundaries = {first, until}
    for row in sorted(atlas["records"], key=lambda record: record_priority(names, record)):
        if row["toYear"] < first.year or row["fromYear"] >= until.year:
            continue
        start, end = date_range(row)
        start, end = max(first, start), min(until, end)
        if start < end:
            name = canonical_name(names[row["polityIndex"]]["id"])
            boundaries.update((start, end))
            records.append((start, end, name, row))
    days = sorted(boundaries)
    for start, end in zip(days, days[1:]):
        active = {}
        for first, until, name, row in records:
            if first <= start < until:
                active.setdefault(name, row)
        yield start, end, active


def modern_records(records, polities, country_codes):
    by_id = {}
    for iso, country in sorted(country_codes.items()):
        # Several query codes can resolve to one country shape. Use the primary code
        # rather than silently replacing the mainland's administrative source.
        by_id.setdefault(country, iso)
    by_iso = {}
    for row in records:
        if row["fromYear"] != UNTIL.year:
            continue
        name = polities[row["polityIndex"]]["id"]
        if name in by_id:
            by_iso[by_id[name]] = row
    return by_iso


def modern_footprints(stream, records, polities, country_codes):
    modern = modern_records(records, polities, country_codes)
    by_iso = {iso: clip_record(stream, row) for iso, row in modern.items()}
    yield from exclusive_footprints(by_iso)


def exclusive_footprints(by_iso):
    names = sorted(by_iso, key=lambda iso: (by_iso[iso].area, iso))
    shapes = [by_iso[iso] for iso in names]
    tree = sh.STRtree(shapes)
    for i, iso in enumerate(names):
        land = shapes[i]
        cuts = [shapes[j] for j in tree.query(land, predicate="intersects")
                if j < i and land.relate_pattern(shapes[j], "T********")]
        if cuts:
            land = valid_polygons(land.difference(sh.union_all(cuts)))
        if not land.is_empty:
            yield iso, land


def source_lines(directory, fields, chunks):
    with (admin_directory(directory) / fields["segments"]).open("rb") as stream:
        groups = []
        for chunk in chunks:
            stream.seek(chunk["offset"])
            coords = read_array(stream, "<f8", chunk["count"] * 4)
            if coords.size != chunk["count"] * 4:
                raise ValueError("Truncated native administrative line chunk")
            groups.append(coords.astype("<f4").reshape(-1, 2, 2))
        if not groups:
            return None
        coords = np.concatenate(groups)
    keep = np.any(coords[:, 0] != coords[:, 1], axis=1)
    return sh.line_merge(sh.multilinestrings(sh.linestrings(coords[keep])))


def parcel_faces(land, lines):
    """Polygonize the original linework. Bridges close open lines at the land edge."""
    if lines is None or lines.is_empty:
        return polygons(land)
    boundary = land.boundary
    arcs = sh.get_parts(lines)
    ends = sh.boundary(arcs)
    endpoints = sh.get_parts(ends)
    # Merged paths also end at junctions. Only singleton endpoints need closure.
    points, counts = np.unique(sh.get_coordinates(endpoints), axis=0, return_counts=True)
    bridges = coast_bridges(sh.points(points[counts == 1]), boundary)
    extended = []
    for bridge in bridges:
        a, b = np.asarray(bridge.coords)
        delta = b - a
        extended.append(sh.linestrings([a, b + delta / np.linalg.norm(delta) * 0.01]))
    network = sh.union_all([boundary, lines, *extended])
    faces = sh.get_parts(sh.polygonize(sh.get_parts(network)))
    sh.prepare(land)
    inside = sh.covers(land, sh.point_on_surface(faces))
    return list(faces[inside])


class Evidence:
    """Read each distinct historical geometry once and index its individual land components."""

    def __init__(self, path, timeline, workers):
        self.features = {}
        self.part_keys = []
        self.parts = []
        records = {}
        for _, _, rows in timeline:
            for row in rows.values():
                records.setdefault(row["byteOffset"], row)

        def read_shape(record):
            with open_atlas(path) as stream:
                return clip_record(stream, record)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for key, geom in zip(records, pool.map(read_shape, records.values())):
                self.features[key] = geom.area
                pieces = polygons(geom)
                self.parts.extend(pieces)
                self.part_keys.extend([key] * len(pieces))
        self.parts = np.asarray(self.parts, dtype=object)
        self.tree = sh.STRtree(self.parts)

    def local(self, land):
        # Work on just the historical components that reach this jurisdiction.
        # The parcel vote itself clips to land, so clipping every record to the
        # entire modern coastline here would repeat the most expensive overlay.
        sh.prepare(land)
        pieces = defaultdict(list)
        for j in self.tree.query(land, predicate="intersects"):
            pieces[self.part_keys[j]].append(self.parts[j])
        # Each worker prepares its own container. Preparing a shared evidence
        # polygon in place could race with a neighbouring jurisdiction.
        return {key: sh.multipolygons(group) for key, group in pieces.items()}

    def nearest_candidates(self, land, limit):
        point = land.representative_point()
        nearby = self.tree.query(point, predicate="dwithin", distance=limit)
        pairs = sorted((float(self.parts[i].distance(point)), self.part_keys[i]) for i in nearby)
        return list(dict.fromkeys(key for _, key in pairs))


def fit_jurisdiction(iso, land, timeline, evidence, directory, fields, chunks):
    local = evidence.local(land)
    states = [tuple(sorted((name, row["byteOffset"]) for name, row in rows.items()
                           if row["byteOffset"] in local)) for _, _, rows in timeline]
    level = "land"
    needs_faces = any(len(state) > 1 for state in states)
    parcels = [land]
    if needs_faces and chunks:
        level = "ADM" + str(max(chunk["level"] for chunk in chunks))
        parcels = parcel_faces(land, source_lines(directory, fields, chunks))
        if not parcels:
            raise ValueError(f"Native {iso} linework did not close any land parcels")
        if sum(chunk["count"] for chunk in chunks) > 1_000_000:
            print(f"  {iso}: closed {len(parcels)} native parcels for {len(set(states))} local states", flush=True)
    cache = {}
    stats = dict(parcels=len(parcels), split=0, rounded=0, nearest=0)
    snapshots = []
    nearest = None
    for state, (_, _, rows) in zip(states, timeline):
        if not state and iso != "ATA":
            if nearest is None:
                nearest = evidence.nearest_candidates(land, 4_000_000)
            active = {row["byteOffset"]: name for name, row in rows.items()}
            fallback = next((key for key in nearest if key in active), None)
            if fallback is not None:
                state = ((active[fallback], fallback),)
                stats["nearest"] += 1
        if state not in cache:
            if len(state) == 1:
                result = {state[0][0]: land}
            elif state:
                owners = {name: local[key] for name, key in state}
                owner_order = [name for name, _ in sorted(state, key=lambda item: (evidence.features[item[1]], item[0]))]
                result, counts = allocate_parcels(parcels, owners, None, owner_order)
                for key in ("split", "rounded", "nearest"):
                    stats[key] += counts[key]
            else:
                result = {}
            cache[state] = {name: shape for name, shape in result.items() if not shape.is_empty}
        snapshots.append(cache[state])
    return iso, level, snapshots, stats


def fit_cached(cache, iso, land, timeline, evidence, directory, fields, chunks):
    path = cache / (iso + ".json.z")
    if path.is_file():
        level, stored_states, wkb, stats = json.loads(zlib.decompress(path.read_bytes()))
        shapes = sh.from_wkb([bytes.fromhex(raw) for raw in wkb])
        snapshots = [{name: shapes[i] for name, i in state.items()} for state in stored_states]
        return iso, level, snapshots, stats
    _, level, snapshots, stats = fit_jurisdiction(iso, land, timeline, evidence, directory, fields, chunks)
    wkb, indices, stored_states = [], {}, []
    for state in snapshots:
        stored = {}
        for name, shape in state.items():
            identity = id(shape)
            if identity not in indices:
                indices[identity] = len(wkb)
                wkb.append(shape.wkb_hex)
            stored[name] = indices[identity]
        stored_states.append(stored)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(zlib.compress(json.dumps([level, stored_states, wkb, stats], separators=(",", ":")).encode(), 1))
    tmp.replace(path)
    return iso, level, snapshots, stats


def packed_shape(shapes):
    combined = valid_polygons(sh.union_all(shapes)) if len(shapes) > 1 else shapes[0]
    pieces = []
    for polygon in polygons(combined):
        # NMHR uses Float32. Validate the actual coordinates that will be served.
        stored = sh.transform(polygon, native_float, interleaved=False)
        pieces.extend(polygons(valid_polygons(stored)))
    return pack_parts(pieces) if pieces else None


def native_admin_chunks(fields):
    lines = defaultdict(list)
    for chunk in current_region_chunks(fields):
        if chunk["lod"] == 0 and chunk["level"] in (1, 2) and chunk["count"]:
            lines[chunk["iso"]].append(chunk)
    return lines


def fit_intervals(timeline, footprints, evidence, directory, fields, lines, cache, workers):
    print(f"Assigning {len(footprints)} modern land footprints across {len(timeline)} dated intervals", flush=True)
    intervals = [defaultdict(list) for _ in timeline]
    totals, levels = defaultdict(int), {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        submitted = [pool.submit(fit_cached, cache, iso, land, timeline, evidence,
                                 directory, fields, lines.get(iso, ()))
                     for iso, land in sorted(footprints, key=lambda row: -sum(c["count"] for c in lines.get(row[0], ())))]
        for done, future in enumerate(as_completed(submitted), 1):
            iso, level, snapshots, stats = future.result()
            levels[iso] = level
            for target, snapshot in zip(intervals, snapshots):
                for name, shape in snapshot.items():
                    target[name].append((iso, shape))
            for key, count in stats.items():
                totals[key] += count
            if done % 10 == 0 or stats["parcels"] > 5000:
                print(f"  {done}/{len(footprints)} footprints, {iso}: {stats['parcels']} parcels", flush=True)
    return intervals, dict(totals, levels=dict(sorted(levels.items())), dateIntervals=len(timeline))


def fit_timeline(manifest, evidence_atlas, directory, fields, cache, workers, base, out):
    timeline = list(dated_roster(evidence_atlas))
    polities = manifest["polities"]
    indices = {row["id"]: i for i, row in enumerate(polities)}
    modern = modern_records(manifest["records"], polities, manifest["countryCodes"])
    evidence = None
    if all((cache / (iso + ".json.z")).is_file() for iso in modern):
        print(f"Reusing completed fits for {len(modern)} jurisdictions", flush=True)
        footprints = [(iso, None) for iso in modern]
    else:
        print(f"Reading historical ownership across {len(timeline)} dated intervals", flush=True)
        evidence = Evidence(directory / evidence_atlas["binFile"], timeline, workers)
        footprints = list(modern_footprints(base, manifest["records"], polities, manifest["countryCodes"]))
    if len(footprints) < 180:
        raise ValueError("The global fit requires the compiled native modern country snapshot")
    lines = native_admin_chunks(fields)
    if sum(iso in lines for iso, _ in footprints) < 150:
        raise ValueError("The modern ISO directory does not match the native administrative field")
    intervals, stats = fit_intervals(timeline, footprints, evidence, directory, fields, lines, cache, workers)
    rows = []
    for row in manifest["records"]:
        if row["fromYear"] >= UNTIL.year or row["toYear"] < FIRST.year:
            rows.append(row)
        else:
            start, end = date_range(row)
            if end <= FIRST:
                rows.append(row)
            elif start < FIRST:
                # Preserve the original span used to rank competing records before 1920.
                rows.append(dict(row, untilDate=FIRST.isoformat()))
    memo, active, updated = {}, {}, 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for changes, (start, end, roster) in zip(intervals, timeline):
            for name in active.keys() - changes.keys():
                index, previous_start, _ = active.pop(name)
                rows[index] = for_dates(rows[index], previous_start, start)
            signatures, pending = {}, {}
            for name, origins in sorted(changes.items()):
                shapes = [shape for _, shape in sorted(origins, key=lambda item: item[0])]
                signature = tuple(id(shape) for shape in shapes)
                signatures[name] = signature
                if signature not in memo:
                    pending[signature] = shapes
            for signature, packed in zip(pending, pool.map(packed_shape, pending.values())):
                if packed is None:
                    memo[signature] = None
                    continue
                blob, bounds = packed
                memo[signature] = dict(bounds=bounds, byteOffset=out.tell(), byteLength=len(blob))
                out.write(blob)
            for name, signature in signatures.items():
                geo = memo[signature]
                if geo is None:
                    continue
                prior = active.get(name)
                if prior is not None:
                    index, previous_start, offset = prior
                    if offset == geo["byteOffset"]:
                        continue
                    rows[index] = for_dates(rows[index], previous_start, start)
                row = dict(roster[name], **geo)
                if name in indices:
                    row["polityIndex"] = indices[name]
                rows.append(for_dates(row, start, end))
                active[name] = (len(rows) - 1, start, geo["byteOffset"])
                updated += 1
            if start.month == start.day == 1 and start.year % 10 == 0:
                print(f"  Packed {start}: {len(changes)} historical polities", flush=True)
    for index, start, _ in active.values():
        rows[index] = for_dates(rows[index], start, UNTIL)
    return polities, rows, dict(stats, datedRecords=updated, uniqueShapes=len(memo))


def build(data, workers, *, force=False):
    directory = BuildPath(data) / "政权场"
    if not (directory / "history-regions.json").is_file():
        directory /= "fields"
    index_path = directory / "history-regions.json"
    fields = json.loads((admin_directory(directory) / "region-field.json").read_bytes())
    raw = index_path.read_bytes()
    active = json.loads(raw)
    source = active["source"]
    previous = source.get(SOURCE_KEY)
    reference = fields["segmentSha256"]
    if previous and not force and previous["revision"] == REVISION and previous["referenceSha256"] == reference:
        print("The global county fit is already active", flush=True)
        return
    baseline = checked_index(directory, previous or source[EXPERIMENT]) if previous or EXPERIMENT in source else raw
    base_manifest = json.loads(baseline)
    evidence_source = base_manifest["source"].get(ALIGNMENT)
    evidence = json.loads(checked_index(directory, evidence_source)) if evidence_source else base_manifest
    manifest = active
    manifest["source"].pop(EXPERIMENT, None)
    input_key = digest(json.dumps([REVISION, manifest["binFile"], evidence["binFile"], reference]).encode())
    cache = directory / f".history-global-counties-{input_key[:16]}"
    cache.mkdir(exist_ok=True)
    base_digest = digest(baseline)
    base_name = f"history-regions-global-counties-base-{base_digest[:16]}.json"
    if not (directory / base_name).exists():
        temporary = directory / (base_name + ".tmp")
        temporary.write_bytes(baseline)
        temporary.replace(directory / base_name)

    def compile_regions(base, output):
        result = fit_timeline(manifest, evidence, directory, fields, cache, workers, base, output)
        if index_path.read_bytes() != raw or json.loads((admin_directory(directory) / "region-field.json").read_bytes())["segmentSha256"] != reference:
            raise ValueError("The historical atlas or its administrative lines changed during the build")
        return result

    write_atlas(index_path, manifest, directory / manifest["binFile"], compile_regions, SOURCE_KEY,
                lambda stats: dict(stats, revision=REVISION, yearRange=[FIRST.year, UNTIL.year],
                                   historicalFitUntil=UNTIL.isoformat(), minimumShare=MIN_SHARE,
                                   maximumShare=MAX_SHARE, referenceSha256=reference, referenceLod=0,
                                   evidenceBin=evidence["binFile"], baseIndex=base_name, baseIndexSha256=base_digest),
                "global-counties")
    for path in cache.glob("*.json.z"):
        path.unlink()
    for path in cache.glob("*.json.tmp"):
        path.unlink()
    cache.rmdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "b-Data")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    build(args.data.resolve(), args.workers)
