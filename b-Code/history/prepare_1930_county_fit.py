"""Rebuild experimental 1930 European frontiers from modern county parcels."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import hashlib
import json
from pathlib import Path
from storage.region_storage import open_atlas
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import shapely as sh
from shapely.geometry import Polygon, box, shape

from regions.region_index_io import project_3857 as project
from storage.field_sources import stage_root
from history.historical_county_fit import MIN_SHARE, MAX_SHARE, allocate_parcels
from history.historical_europe import EUROPEAN_CODES, county_fit_scope
from history.historical_global_counties import SOURCE_KEY as GLOBAL_COUNTY_FIT
from history.historical_hre import canonical_name, iter_shape_parts, polygonal, record_priority, write_atlas
from history.historical_modern_frontiers import SOURCE_KEY as ALIGNMENT_KEY, date_range, for_dates, record_digest
from regions.region_index_io import ROOT, pack_parts


SOURCE_KEY = "europeCountyFit1930"
FIRST, UNTIL = date(1930, 1, 1), date(1931, 1, 1)
GRID = 4
REVISION = 1


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_saved_index(directory, source):
    raw = (directory / source["baseIndex"]).read_bytes()
    if digest(raw) != source["baseIndexSha256"]:
        raise ValueError("The 1930 atlas baseline failed its checksum")
    return raw


def annual_records(atlas):
    polities = atlas["polities"]
    found = {}
    for record in sorted(atlas["records"], key=lambda row: record_priority(polities, row)):
        if record["fromYear"] <= FIRST.year <= record["toYear"]:
            start, end = date_range(record)
            if start <= FIRST < end:
                name = canonical_name(polities[record["polityIndex"]]["id"])
                found.setdefault(name, record)
    return found


def on_grid(geometry):
    if not geometry.is_valid:
        geometry = sh.make_valid(geometry, method="structure", keep_collapsed=False)
    return sh.set_precision(polygonal(geometry), GRID)


def union(geometries):
    return polygonal(sh.union_all(geometries, grid_size=GRID))


def parts(geometry):
    return [part for part in sh.get_parts(geometry) if part.geom_type == "Polygon" and not part.is_empty]


def request(host, path):
    with urlopen(host + path, timeout=600) as response:
        raw = response.read()
    return json.loads(raw), digest(raw)


def read_country(host, iso):
    try:
        raw, footprint_digest = request(host, f"/_engine/regions/footprint/{iso}")
    except HTTPError as error:
        if error.code == 404:
            return iso, None, [], {}, "unavailable"
        raise
    rings = raw["rings"]
    land = union([on_grid(Polygon(rings[c["first"]], rings[c["first"] + 1:c["first"] + c["count"]]))
                  for c in raw["components"]])
    land = polygonal(sh.intersection(land, on_grid(county_fit_scope(iso)), grid_size=GRID))
    inputs = {"footprint": footprint_digest}
    for level in (2, 1):
        try:
            raw, checksum = request(host, f"/_engine/regions/polygons/{iso}/{level}")
        except HTTPError as error:
            if error.code == 404:
                continue
            raise
        inputs[f"ADM{level}"] = checksum
        units = []
        for feature in raw["features"]:
            if feature["geometry"]:
                geom = on_grid(sh.transform(shape(feature["geometry"]), project, interleaved=False))
                if not geom.is_empty:
                    units.append(geom)
        if units:
            return iso, land, units, inputs, f"ADM{level}"
    return iso, land, [], inputs, "land"


def disjoint_parcels(geometries):
    ordered = sorted(geometries, key=lambda geom: geom.area)
    if not ordered or sh.coverage_is_valid(ordered):
        yield from ordered
        return
    tree = sh.STRtree(ordered)
    for i, geom in enumerate(ordered):
        earlier = [ordered[j] for j in tree.query(geom, predicate="intersects")
                   if j < i and geom.relate_pattern(ordered[j], "T********")]
        cleaned = polygonal(sh.difference(geom, union(earlier), grid_size=GRID)) if earlier else geom
        if not cleaned.is_empty:
            yield cleaned


def county_partition(host):
    parcels, footprints, inputs, levels, fallback = [], [], {}, {}, defaultdict(int)
    with ThreadPoolExecutor(max_workers=5) as pool:
        countries = pool.map(lambda iso: read_country(host, iso), sorted(EUROPEAN_CODES | {"KAZ"}))
        for iso, land, units, hashes, level in countries:
            inputs[iso], levels[iso] = hashes, level
            if land is None:
                continue
            earlier = [geom for geom in footprints if land.relate_pattern(geom, "T********")]
            if earlier:
                land = polygonal(sh.difference(land, union(earlier), grid_size=GRID))
            footprints.append(land)
            if not units:
                whole = parts(land)
                parcels.extend(whole)
                fallback[iso] += len(whole)
                continue
            clipped = sh.intersection(units, land, grid_size=GRID)
            clipped = [polygonal(geom) for geom in clipped]
            known = list(disjoint_parcels([geom for geom in clipped if not geom.is_empty]))
            remainder = parts(polygonal(sh.difference(land, union(known), grid_size=GRID)))
            fallback[iso] += len(remainder)
            parcels.extend(known + remainder)
    return parcels, union(footprints), inputs, levels, dict(fallback)


def close_county_topology(fitted, land):
    """Node the national edges together so rounding creates one shared partition."""
    names = sorted(fitted)
    shapes = [fitted[name] for name in names]
    tree = sh.STRtree(shapes)
    network = sh.union_all([land.boundary, *(geom.boundary for geom in shapes)], grid_size=GRID)
    faces = sh.get_parts(sh.polygonize(sh.get_parts(network)))
    centers = sh.point_on_surface(faces)
    sh.prepare(land)
    selected = sh.covers(land, centers)
    faces, centers = faces[selected], centers[selected]
    owner_faces = defaultdict(list)
    for face, center in zip(faces, centers):
        covered = tree.query(center, predicate="within")
        if len(covered) == 1:
            owner = covered[0]
        elif len(covered):
            owner = max(sorted(covered), key=lambda index: shapes[index].intersection(face).area)
        else:
            owner = tree.nearest(center)
        owner_faces[names[owner]].append(face)
    result = {name: sh.coverage_union_all(group) for name, group in owner_faces.items()}
    domain = sh.coverage_union_all(faces)
    if not sh.coverage_is_valid(list(result.values())):
        raise ValueError("The reconstructed countries do not share a valid topology")
    drift = domain.symmetric_difference(land).area
    if drift > GRID * land.length:
        raise ValueError(f"The shared county topology changed the land extent by {drift:.0f} projected square metres")
    print(f"Closed shared edges across {len(faces)} land faces", flush=True)
    return result, domain


def ownership_evidence(directory, atlas, land):
    result = {}
    bounds = land.bounds
    with open_atlas(directory / atlas["binFile"]) as stream:
        for name, record in annual_records(atlas).items():
            if not box(*record["bounds"]).intersects(land):
                continue
            pieces = [on_grid(sh.clip_by_rect(poly, *bounds)) for poly in iter_shape_parts(stream, record, bounds)]
            geom = polygonal(sh.intersection(union(pieces), land, grid_size=GRID))
            if not geom.is_empty:
                result[name] = geom
    return result


def replace_year(atlas, base, output, land, fitted):
    polities = atlas["polities"]
    active = annual_records(atlas)
    replacements = {}
    bounds = land.bounds
    sh.prepare(land)
    for name, record in active.items():
        if name not in fitted and not land.intersects(box(*record["bounds"])):
            continue
        outside, adjacent, touched = [], [], False
        for part in iter_shape_parts(base, record):
            if not land.intersects(box(*part.bounds)) or not land.intersects(part):
                outside.append(part)
                continue
            touched = True
            if not land.covers(part):
                outside_piece = polygonal(sh.difference(on_grid(part), land, grid_size=GRID))
                adjacent.extend(parts(outside_piece))
        if name not in fitted and not touched:
            continue
        updates = parts(union([*adjacent, fitted[name]] if name in fitted else adjacent))
        if not outside and not updates:
            replacements[name] = None
            continue
        if any(not poly.is_valid for poly in updates):
            raise ValueError(f"Invalid reconstructed 1930 shape for {name}")
        blob, new_bounds = pack_parts(outside + updates)
        offset = output.tell()
        output.write(blob)
        replacements[name] = for_dates(dict(record, bounds=new_bounds, byteOffset=offset,
                                           byteLength=len(blob)), FIRST, UNTIL)

    missing = fitted.keys() - active.keys()
    if missing:
        raise ValueError("Missing 1930 polity records: " + ", ".join(sorted(missing)))
    result = []
    for record in atlas["records"]:
        name = canonical_name(polities[record["polityIndex"]]["id"])
        if name not in replacements or not record["fromYear"] <= FIRST.year <= record["toYear"]:
            result.append(record)
            continue
        start, end = date_range(record)
        if start < FIRST:
            result.append(dict(record, untilDate=FIRST.isoformat()) if end > FIRST else record)
        if end > UNTIL:
            result.append(dict(record, fromDate=UNTIL.isoformat()) if start < UNTIL else record)
    result.extend(record for record in replacements.values() if record is not None)
    if ALIGNMENT_KEY in atlas["source"]:
        atlas["source"][ALIGNMENT_KEY]["recordsSha256"] = record_digest(
            [record for record in result if record["fromYear"] < 2000])
    return polities, result, len(replacements)


def build(data, host):
    directory = stage_root(data) / "政权场"
    if not (directory / "history-regions.json").is_file():
        directory /= "fields"
    index = directory / "history-regions.json"
    raw = index.read_bytes()
    active = json.loads(raw)
    if GLOBAL_COUNTY_FIT in active["source"]:
        print("The global county fit already covers 1930", flush=True)
        return
    previous = active["source"].get(SOURCE_KEY)
    base_raw = read_saved_index(directory, previous) if previous else raw
    atlas = json.loads(base_raw)
    historical = json.loads(read_saved_index(directory, atlas["source"][ALIGNMENT_KEY]))
    if evidence := historical["source"].get("europeAdministrativeFrontiers"):
        historical = json.loads(read_saved_index(directory, evidence))
    print("Reading modern county faces from the local map service", flush=True)
    parcels, land, inputs, levels, fallback = county_partition(host)
    if not len(parcels) or land.is_empty:
        raise ValueError("No modern European parcels")
    if previous and previous["revision"] == REVISION and previous["inputs"] == inputs:
        print("The 1930 county experiment is already active", flush=True)
        return
    print(f"Fitting {len(parcels)} European parcels", flush=True)
    fitted, summary = allocate_parcels(parcels, ownership_evidence(directory, historical, land), GRID)
    print(f"Fitted {summary['split']} split parcels and rounded {summary['rounded']} parcels", flush=True)
    fitted, land = close_county_topology(fitted, land)
    base_digest = digest(base_raw)
    base_path = directory / f"history-regions-county-fit-base-{base_digest[:16]}.json"
    if not base_path.exists():
        temporary = base_path.with_suffix(".json.tmp")
        temporary.write_bytes(base_raw)
        temporary.replace(base_path)
    if index.read_bytes() != raw:
        raise ValueError("The active atlas changed while preparing the experiment")
    write_atlas(index, atlas, directory / atlas["binFile"],
                lambda base, output: replace_year(atlas, base, output, land, fitted),
                SOURCE_KEY, lambda count: dict(
                    revision=REVISION, yearRange=[1930, 1930], minimumShare=MIN_SHARE,
                    maximumShare=MAX_SHARE, gridProjectedMetres=GRID, countryCount=count,
                    inputs=inputs, levels=levels, fallbackParcels=fallback,
                    evidenceBin=historical["binFile"], baseIndex=base_path.name, baseIndexSha256=base_digest,
                    **summary), "county-fit-1930")
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "b-Data")
    parser.add_argument("--host", default="http://127.0.0.1:8047")
    args = parser.parse_args()
    build(args.data.resolve(), args.host.rstrip("/"))
