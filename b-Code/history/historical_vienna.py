"""Reconcile the Baltic coast and the partition frontiers around Congress Poland."""

from collections import defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path

import shapely
from shapely.geometry import box

from history.historical_hre import canonical_name, decode_shape, dissolve, polygonal, record_priority, write_atlas


ARCHIVE = Path("b-Data/源数据/UWM-CongressPoland/2026-12-05/congress-poland.geojson.gz")
ARCHIVE_SHA256 = "c37eed014e6367c6b084a4f1c0b8417c911dcb1b1b4ff45b8daf60a4c63370f4"
FIRST_YEAR = 1815
LAST_YEAR = 1918
LAST_PARTITION_YEAR = 1914
SCOPE = (11.8, 48.0, 27.3, 56.4)
BALTIC = (12.52, 53.84, 21.75, 55.90)
# The surveyed Nimmersatt crossing is 21.06159 E, 55.89343 N (EPSG:3346 Y316227/X6199361).
MEMEL_COAST = (20.99, 55.57, 21.14, 55.89343)
PRUSSIAN_FRONTIER = (17.15, 50.25, 23.35, 54.65)
GALICIAN_FRONTIER = (19.15, 49.55, 24.20, 50.94)
EAST_GALICIA = (23.8, 49.1, 26.65, 50.68)
KRAKOW_DISTRICT = (18.85, 49.8, 20.5, 50.6)
PRUSSIA = "Kingdom of Prussia"
NORTH_GERMANY = "North German Confederation"
GERMANY = "German Empire"
RUSSIA = "Russian Empire"
AUSTRIA = "Austrian Empire"
AUSTRIA_HUNGARY = "Austria-Hungary"
CONFEDERATION = "German Confederation"
KRAKOW = "Free City of Krakow"
LITHUANIA = "Lithuania"
GERMAN_OWNERS = (PRUSSIA, NORTH_GERMANY, GERMANY)
AUSTRIAN_OWNERS = (AUSTRIA, AUSTRIA_HUNGARY)
UPRISING = "Poles"
UPRISING_YEARS = (1830, 1831)
UPRISING_REPAIR_YEARS = (1830, 1834)
TARGETS = {*GERMAN_OWNERS, *AUSTRIAN_OWNERS, RUSSIA, CONFEDERATION, KRAKOW, LITHUANIA, UPRISING}
SOVEREIGNTY = "viennaFrontiers"
AUSTRIA_BEFORE = "osterreich__1815-06-09_1846-11-16.geojson"
AUSTRIA_AFTER = "osterreich__1846-11-17_1859-10-11.geojson"


def refine(index_path, archive, histogis_dir, merc_box, project, clip_land, pack_parts, parts, area_km2):
    raw_index = index_path.read_bytes()
    manifest = json.loads(raw_index)
    if existing := manifest["source"].get(SOVEREIGNTY):
        raw_index = index_path.with_name(existing["baseIndex"]).read_bytes()
        if hashlib.sha256(raw_index).hexdigest() != existing["baseIndexSha256"]:
            raise ValueError("The original pre-Vienna atlas index failed its checksum")
        manifest = json.loads(raw_index)
    index_sha = hashlib.sha256(raw_index).hexdigest()
    base_index = index_path.with_name(f"history-regions-vienna-base-{index_sha[:16]}.json")
    if not base_index.exists():
        base_index.write_bytes(raw_index)
    archive_bytes = archive.read_bytes()
    if hashlib.sha256(archive_bytes).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Congress Poland source differs from the pinned UWM archive")
    evidence = json.loads(gzip.decompress(archive_bytes))
    land = polygonal(clip_land(box(*merc_box(*SCOPE))))
    if land.is_empty:
        raise ValueError("The Vienna frontier land mask is empty")

    def project_land(geometry):
        return polygonal(project(geometry).intersection(land))

    congress = {feature["properties"]["year"]: project_land(feature["geometry"])
                for feature in evidence["features"]}

    def read_austria(name):
        raw = (histogis_dir / name).read_bytes()
        data = json.loads(raw)
        geometry = data.get("geometry") or data["features"][0]["geometry"]
        return project_land(geometry), hashlib.sha256(raw).hexdigest()

    old_austria, before_sha = read_austria(AUSTRIA_BEFORE)
    new_austria, after_sha = read_austria(AUSTRIA_AFTER)
    krakow = polygonal(new_austria.difference(old_austria).intersection(box(*merc_box(*KRAKOW_DISTRICT))))
    baltic, west, south, east = [box(*merc_box(*bounds))
                                for bounds in (BALTIC, PRUSSIAN_FRONTIER, GALICIAN_FRONTIER, EAST_GALICIA)]
    shore = land.boundary.intersection(baltic.buffer(15_000)).buffer(14_000)
    coast_zone = polygonal(baltic.intersection(shore).intersection(land))
    memel = box(*merc_box(*MEMEL_COAST)).intersection(coast_zone)
    windows = (coast_zone, memel, west, south, east)

    def compile_regions(base, output):
        return apply_frontiers(manifest, base, output, land, congress, krakow, windows, pack_parts, parts, area_km2)

    def source(count):
        return {
            "coastYearRange": [FIRST_YEAR, LAST_YEAR],
            "partitionYearRange": [FIRST_YEAR, LAST_PARTITION_YEAR],
            "baseIndex": base_index.name, "baseIndexSha256": index_sha,
            "archive": ARCHIVE.as_posix(), "sha256": ARCHIVE_SHA256,
            "download": evidence["archiveUrl"], "downloadSha256": evidence["archiveSha256"],
            "reference": evidence["source"],
            "partitionOutlines": [feature["properties"] for feature in evidence["features"]],
            "novemberUprising": {"repairYears": list(UPRISING_REPAIR_YEARS),
                                 "mapYears": list(UPRISING_YEARS), "outlineYear": 1816,
                                 "reference": "https://www.sejm.gov.pl/sejm9.nsf/komunikat.xsp?documentId=F8840725DDB03F98C125862C003CF476&symbol=M_WYDARZENIA_KOMUNIKAT"},
            "krakowAnnexation": {AUSTRIA_BEFORE: before_sha, AUSTRIA_AFTER: after_sha},
            "memelCoastReference": "https://www.archeologijoscentras.lt/sites/default/files/Atvirukai_2023_atvartais.pdf#page=6",
            "updatedIntervals": count,
        }

    write_atlas(index_path, manifest, index_path.parent / manifest["binFile"], compile_regions,
                SOVEREIGNTY, source, "vienna")


def reconcile(shapes, year, land, congress, krakow, windows):
    coast_zone, memel, west, south, east = windows
    german_id, = (name for name in GERMAN_OWNERS if name in shapes)
    scope = box(*land.bounds)
    german = polygonal(shapes[german_id].intersection(scope))
    # The matching land strip includes the islands and spits missed by the simplified state coast.
    coast = polygonal(coast_zone.intersection(german.buffer(14_000)))
    # North of the old Memel frontier the surrounding land remains on its original side.
    russia = polygonal(shapes.get(RUSSIA, shapely.GeometryCollection()).intersection(scope))
    lithuania = polygonal(shapes.get(LITHUANIA, shapely.GeometryCollection()).intersection(scope))
    prior_east = dissolve([russia, lithuania]).difference(german.buffer(2500))
    coast = polygonal(dissolve([coast.difference(prior_east), memel]))
    claims = {german_id: coast}
    if year <= LAST_PARTITION_YEAR:
        austrian_id = AUSTRIA_HUNGARY if AUSTRIA_HUNGARY in shapes else AUSTRIA
        austria = polygonal(shapes[austrian_id].intersection(scope))
        polish = congress[1816 if year < 1867 else 1867]
        border_band = polish.boundary.buffer(35_000)
        free_city = krakow.difference(polish)
        # Dissolved, dated Polish districts define one common boundary for both neighbors.
        west_side = border_band.intersection(west).intersection(german.buffer(32_000)).difference(austria)
        south_side = border_band.intersection(south).intersection(austria.buffer(35_000)).difference(german)
        galician_gap = east.intersection(land).intersection(austria.boundary.buffer(56_000))
        galician_gap = galician_gap.intersection(russia.buffer(65_000)).difference(dissolve([austria, russia]))
        claims = {
            RUSSIA: polygonal(dissolve([polish, galician_gap]).difference(free_city)),
            german_id: polygonal(dissolve([coast, west_side.intersection(land)]).difference(polish).difference(free_city)),
            austrian_id: polygonal(dissolve([south_side.intersection(land), east.intersection(austria)])
                                  .difference(polish).difference(free_city)),
        }
        if year <= 1845:
            claims[KRAKOW] = polygonal(free_city)
        else:
            claims[austrian_id] = polygonal(dissolve([claims[austrian_id], free_city]))

    # Priority also resolves the small area where the western and southern repair bands cross.
    adjusted = {}
    previous = shapely.GeometryCollection()
    for name, claim in claims.items():
        adjusted[name] = polygonal(claim.difference(previous))
        previous = polygonal(dissolve([previous, adjusted[name]]))

    changed = {}
    for name, old in shapes.items():
        addition = adjusted.get(name, shapely.GeometryCollection())
        cuts = polygonal(old.intersection(previous.difference(addition)))
        added = polygonal(addition.difference(old))
        if not cuts.is_empty or not added.is_empty:
            changed[name] = polygonal(dissolve([old.difference(cuts), added]))
    return changed


def repair_uprising(shapes, changes, neighbors, window, polish, uprising):
    # The old uprising footprint cut holes into the neighboring source shapes.
    # Restore their local Vienna frontiers before assigning the atlas outline.
    for name, neighbor in neighbors.items():
        if name not in shapes:
            continue
        current = changes.get(name, shapes[name])
        restored = dissolve([current.difference(window), neighbor.intersection(window)])
        changes[name] = polygonal(restored.difference(polish) if uprising else restored)
    if UPRISING in shapes:
        changes[UPRISING] = polish if uprising else shapely.Polygon()


def apply_frontiers(manifest, base, output, land, congress, krakow, windows, pack_parts, parts, area_km2):
    records = manifest["records"]
    polities = manifest["polities"]
    candidates = defaultdict(list)
    for index, record in enumerate(records):
        name = canonical_name(polities[record["polityIndex"]]["id"])
        if (name in TARGETS and record["fromYear"] <= LAST_YEAR and record["toYear"] >= FIRST_YEAR
                and land.intersects(box(*record["bounds"]))):
            candidates[name].append(index)
    for choices in candidates.values():
        choices.sort(key=lambda i: record_priority(polities, records[i]))

    @lru_cache(maxsize=80)
    def decode(offset, length):
        return decode_shape(base, {"byteOffset": offset, "byteLength": length})

    def active_at(year):
        return {name: index for name, choices in candidates.items()
                if (index := next((i for i in choices
                                  if records[i]["fromYear"] <= year <= records[i]["toYear"]), None)) is not None}

    def keys(active):
        return tuple((name, records[index]["byteOffset"], records[index]["byteLength"])
                     for name, index in active.items())

    def shapes_at(active):
        return {name: decode(offset, length) for name, offset, length in active}

    repair_start, repair_end = UPRISING_REPAIR_YEARS
    legacy_poland = [decode(record["byteOffset"], record["byteLength"])
                     for index in candidates[UPRISING] if (record := records[index])["fromYear"] <= repair_end
                     and record["toYear"] >= repair_start]
    polish = congress[1816]
    if legacy_poland:
        window = dissolve([polish, *legacy_poland]).buffer(35_000)
        neighbors = shapes_at(keys(active_at(repair_start - 1)))
        neighbors.update(reconcile(neighbors, repair_start - 1, land, congress, krakow, windows))

    @lru_cache(maxsize=None)
    def compile_epoch(active, stage, repair):
        patches = {}
        shapes = shapes_at(active)
        changes = reconcile(shapes, stage, land, congress, krakow, windows)
        if repair is not None:
            repair_uprising(shapes, changes, neighbors, window, polish, repair)
        for name, geometry in changes.items():
            blob, bounds = pack_parts(parts(geometry))
            if not blob:
                patches[name] = None
                continue
            patches[name] = {"byteOffset": output.tell(), "byteLength": len(blob), "bounds": bounds,
                             "area": round(area_km2(geometry), 2)}
            output.write(blob)
        return patches

    updates = defaultdict(dict)
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        active = active_at(year)
        stage = 1815 if year <= 1845 else 1846 if year < 1867 else 1867 if year <= LAST_PARTITION_YEAR else 1915
        repair = None
        if legacy_poland and repair_start <= year <= repair_end:
            repair = year in UPRISING_YEARS and UPRISING in active
        for name, updated in compile_epoch(keys(active), stage, repair).items():
            updates[active[name]][year] = updated
        if year in (1815, 1846, 1867, 1871, 1886, 1914, LAST_YEAR):
            print(f"  Reconciled Baltic and Polish frontiers in {year}", flush=True)

    output_records = []
    for index, record in enumerate(records):
        if index not in updates:
            output_records.append(record)
            continue
        first = record["fromYear"]
        interval = updates[index]
        current = interval.get(first, record)
        for year in range(first + 1, record["toYear"] + 2):
            upcoming = interval.get(year, record) if year <= record["toYear"] else None
            if upcoming is current:
                continue
            if current is not None:
                output_records.append({**record, **current, "fromYear": first, "toYear": year - 1})
            first, current = year, upcoming
    return polities, output_records, len(updates)
