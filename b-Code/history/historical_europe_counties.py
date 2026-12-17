"""Extend the historical county fit to 1900–1919 within Europe."""

import argparse
from datetime import date
from functools import lru_cache
import json
import math
from pathlib import Path
from storage.region_storage import open_atlas
from storage.field_sources import BuildPath, admin_directory
from uuid import uuid4
import zlib

import shapely as sh
from shapely.geometry import box

from history.historical_county_fit import MIN_SHARE, MAX_SHARE
from history.historical_europe import EUROPE, EUROPEAN_CODES, county_fit_scope
from history.historical_global_counties import (
    Evidence, checked_index, clip_record, dated_roster, digest, exclusive_footprints,
    fit_intervals, modern_records, native_admin_chunks, packed_shape, polygons, valid_polygons,
)
from history.historical_hre import canonical_name, iter_shape_parts, write_atlas
from history.historical_modern_frontiers import date_range, for_dates
from regions.region_index_io import ROOT, RADIUS, mercator_lat, project_lonlat, read_json


SOURCE_KEY = "europeCountyFit"
FIRST, UNTIL = date(1900, 1, 1), date(1920, 1, 1)
REVISION = 1


def europe_footprints(base, atlas):
    modern = modern_records(atlas["records"], atlas["polities"], atlas["countryCodes"])
    # Exclude Cyprus, and cut Spain north of its North African territories.
    allowed = (EUROPEAN_CODES | {"KAZ"}) - {"CYP"}
    by_iso = {}
    for iso in sorted(modern.keys() & allowed):
        scope = (box(*project_lonlat(EUROPE[0], 35.94), *project_lonlat(*EUROPE[2:]))
                 if iso == "ESP" else county_fit_scope(iso))
        shape = clip_record(base, modern[iso])
        land = shape if scope.covers(shape) else valid_polygons(shape.intersection(scope))
        if not land.is_empty:
            by_iso[iso] = land
    return list(exclusive_footprints(by_iso))


def admin_lines(fields, footprints):
    lines = native_admin_chunks(fields)
    result = {}
    for iso, land in footprints:
        left, bottom, right, top = land.bounds
        west, east = math.degrees(left / RADIUS), math.degrees(right / RADIUS)
        south, north = mercator_lat(bottom), mercator_lat(top)
        result[iso] = [chunk for chunk in lines.get(iso, ())
                       if chunk["bounds"][0] <= east and chunk["bounds"][2] >= west
                       and chunk["bounds"][1] <= north and chunk["bounds"][3] >= south]
    return result


def outside_europe(source, roster, domain):
    """Cache the untouched or clipped components for each distinct source record."""
    sh.prepare(domain)
    outside = {}
    seen = set()

    @lru_cache(maxsize=24)
    def domain_window(west, south, east, north):
        return valid_polygons(sh.clip_by_rect(domain, west, south, east, north))

    for _, _, active in roster:
        for row in active.values():
            offset = row["byteOffset"]
            if offset in seen:
                continue
            seen.add(offset)
            if not domain.intersects(box(*row["bounds"])):
                continue
            pieces = []
            touched = False
            for part in iter_shape_parts(source, row):
                part = valid_polygons(part)
                if not domain.intersects(part):
                    pieces.extend(polygons(part))
                    continue
                touched = True
                if not domain.covers(part):
                    west, south, east, north = part.bounds
                    size = 256_000
                    clip = domain_window(math.floor((west - 1) / size) * size, math.floor((south - 1) / size) * size,
                                         math.ceil((east + 1) / size) * size, math.ceil((north + 1) / size) * size)
                    pieces.extend(polygons(valid_polygons(part.difference(clip))))
            if touched:
                outside[offset] = pieces
    return outside


def restore_outside(cache, source, roster, domain):
    path = cache / "outside.json.z"
    if path.is_file():
        saved = json.loads(zlib.decompress(path.read_bytes()))
        return {int(offset): list(sh.from_wkb([bytes.fromhex(wkb) for wkb in parts]))
                for offset, parts in saved.items()}
    print("Retaining historical geometry outside the European fitting domain", flush=True)
    outside = outside_europe(source, roster, domain)
    saved = {offset: sh.to_wkb(parts, hex=True).tolist() for offset, parts in outside.items()}
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(zlib.compress(json.dumps(saved, separators=(",", ":")).encode(), 1))
    temporary.replace(path)
    return outside


def splice(atlas, baseline, source, out, roster, fitted, outside):
    print("Packing the fitted European shapes and dated records", flush=True)
    affected = {name for _, _, active in roster for name, row in active.items() if row["byteOffset"] in outside}
    affected.update(name for owners in fitted for name in owners)
    polities = atlas["polities"]
    ids = {row["id"]: i for i, row in enumerate(polities)}
    rows = []
    for row in atlas["records"]:
        name = canonical_name(polities[row["polityIndex"]]["id"])
        if name not in affected or row["toYear"] < FIRST.year or row["fromYear"] >= UNTIL.year:
            rows.append(row)
            continue
        start, end = date_range(row)
        if end <= FIRST or start >= UNTIL:
            rows.append(row)
            continue
        # Keep the original year span, which participates in record precedence.
        if start < FIRST:
            rows.append(dict(row, untilDate=FIRST.isoformat()))
        if end > UNTIL:
            rows.append(dict(row, fromDate=UNTIL.isoformat()))

    count = 0
    packed, open_rows = {}, {}
    for (start, end, active), owners in zip(roster, fitted):
        next_open = {}
        for name in sorted(affected & active.keys()):
            historical = active[name]
            offset = historical["byteOffset"]
            origins = [shape for _, shape in sorted(owners.get(name, ()))]
            signature = (offset, tuple(map(id, origins)))
            if signature not in packed:
                parts = outside.get(offset)
                if parts is None:
                    parts = [clip_record(source, historical)]
                pieces = parts + origins
                result = packed_shape(pieces) if pieces else None
                if result:
                    blob, bounds = result
                    packed[signature] = dict(bounds=bounds, byteOffset=out.tell(), byteLength=len(blob))
                    out.write(blob)
                else:
                    packed[signature] = None
            geometry = packed[signature]
            if geometry is None:
                continue
            polity = baseline["polities"][historical["polityIndex"]]
            key = (name, polity["id"], historical["area"], signature)
            previous = open_rows.get(key)
            if previous:
                index, first = previous
                rows[index] = for_dates(rows[index], first, end)
                next_open[key] = previous
            else:
                next_open[key] = (len(rows), start)
                rows.append(for_dates(dict(historical, **geometry, polityIndex=ids[polity["id"]]), start, end))
                count += 1
        open_rows = next_open
    return polities, rows, dict(datedRecords=count, polityCount=len(affected))


def build(data, workers):
    directory = BuildPath(data) / "政权场"
    if not (directory / "history-regions.json").is_file():
        directory /= "fields"
    index = directory / "history-regions.json"
    raw = index.read_bytes()
    atlas = json.loads(raw)
    previous = atlas["source"].get(SOURCE_KEY)
    fields = read_json(admin_directory(directory) / "region-field.json")
    reference = fields["segmentSha256"]
    if previous and previous["revision"] == REVISION and previous["referenceSha256"] == reference:
        print("The European county fit is already active", flush=True)
        return
    baseline_raw = checked_index(directory, previous) if previous else raw
    baseline = json.loads(baseline_raw)
    baseline_hash = digest(baseline_raw)
    baseline_name = f"history-regions-europe-counties-base-{baseline_hash[:16]}.json"
    archived = directory / baseline_name
    if archived.exists():
        if archived.read_bytes() != baseline_raw:
            raise ValueError("The European atlas baseline archive failed its checksum")
    else:
        temporary = directory / f".{baseline_name}-{uuid4().hex}.tmp"
        temporary.write_bytes(baseline_raw)
        temporary.replace(archived)
    cache_key = digest(json.dumps([REVISION, baseline_hash, atlas["binFile"], reference]).encode())
    cache = directory / f".history-europe-counties-{cache_key[:16]}"
    cache.mkdir(exist_ok=True)

    with open_atlas(directory / atlas["binFile"]) as base:
        footprints = europe_footprints(base, atlas)
    if len(footprints) < 35:
        raise ValueError("The European fit requires the compiled native administrative atlas")
    domain = valid_polygons(sh.union_all([land for _, land in footprints]))
    roster = list(dated_roster(baseline, FIRST, UNTIL))
    source_path = directory / baseline["binFile"]
    print(f"Loaded {len(footprints)} European footprints across {len(roster)} dated intervals", flush=True)
    evidence = Evidence(source_path, roster, workers)
    intervals, stats = fit_intervals(roster, footprints, evidence, directory, fields,
                                    admin_lines(fields, footprints), cache, workers)

    def compile_regions(_base, output):
        with open_atlas(source_path) as source:
            outside = restore_outside(cache, source, roster, domain)
            result = splice(atlas, baseline, source, output, roster, intervals, outside)
        if index.read_bytes() != raw or read_json(admin_directory(directory) / "region-field.json")["segmentSha256"] != reference:
            raise ValueError("The active atlas or its administrative lines changed during the build")
        return result

    write_atlas(index, atlas, directory / atlas["binFile"], compile_regions, SOURCE_KEY,
                lambda counts: dict(stats, **counts, revision=REVISION, yearRange=[FIRST.year, UNTIL.year - 1],
                                    minimumShare=MIN_SHARE, maximumShare=MAX_SHARE, referenceSha256=reference,
                                    referenceLod=0, jurisdictions=[iso for iso, _ in footprints],
                                    baseIndex=baseline_name, baseIndexSha256=baseline_hash), "europe-counties")
    for pattern in ("*.json.z", "*.json.tmp"):
        for file in cache.glob(pattern):
            file.unlink()
    cache.rmdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "b-Data")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    build(args.data.resolve(), args.workers)
