"""Continue the Mobile-era atlas through the July 1821 Florida handovers."""
import hashlib
import json
from datetime import date, timedelta
from functools import cache

import shapely
from pyproj import Transformer
from shapely import box
from shapely.geometry import Point

from north_america.historical_early_us import COLONIAL_NEIGHBORS, USA, dated_record
from history.historical_hre import canonical_name, decode_shape, polygonal, write_atlas
from north_america.historical_louisiana import FLORIDA as WEST_FLORIDA, atlas_geometry, record_dates
from north_america.historical_west_florida import END as START, SOURCE_KEY as MOBILE_SOURCE

ARCHIVE = "b-Data/源数据/Newberry-AHCB/2011/FL_AtlasHCB.zip"
ARCHIVE_SHA256 = "aa264dbe8885fa99aecaaf079e0126477d3d39d64e22a91644533af44e513ad1"
ARCHIVE_LAYER = "FL_AtlasHCB/FL_Historical_Counties/FL_Historical_Counties.shp"
SOURCE_KEY = "eastFloridaHandover"
EDITION = 2
EAST_FLORIDA = "Spanish East Florida"
EAST_HANDOVER = date(1821, 7, 10)
WEST_HANDOVER = date(1821, 7, 17)
COUNTY_OUTLINES = date(1821, 7, 21)
END = date(1822, 1, 1)
GRID = 0.5
SPANISH_NEIGHBORS = {"Spanish Empire", "Spanish Colonial Empire", "New Spain", "Spain", "Spanish Louisiana"}
REPLACED = {USA, EAST_FLORIDA, WEST_FLORIDA, "East Florida", "West Florida"}


def florida_districts(archive, clip_land):
    # Jackson's first counties follow the provinces' July handover division.
    # The west handover deed expressly includes St. Marks in West Florida.
    layer = f"{archive.as_posix()}/{ARCHIVE_LAYER}"
    st_johns = atlas_geometry(layer, "fls_stjohns", COUNTY_OUTLINES)
    escambia = atlas_geometry(layer, "fls_escambia", COUNTY_OUTLINES)
    florida = polygonal(clip_land(shapely.union_all([st_johns, escambia], grid_size=GRID)))
    east = polygonal(florida.intersection(st_johns, grid_size=GRID))
    west = polygonal(florida.difference(east, grid_size=GRID))
    project = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True).transform
    for name, lon, lat, expected in [
        ("St. Augustine", -81.312, 29.893, (True, False)),
        ("Fernandina", -81.46, 30.67, (True, False)),
        ("Tampa", -82.46, 27.95, (True, False)),
        ("Key West", -81.779, 24.558, (True, False)),
        ("Pensacola", -87.214, 30.42, (False, True)),
        ("St. Marks", -84.208, 30.162, (False, True)),
        ("Tallahassee", -84.28, 30.44, (False, True)),
        ("Mobile", -88.04, 30.69, (False, False)),
    ]:
        point = Point(*project(lon, lat))
        if (east.covers(point), west.covers(point)) != expected:
            raise ValueError(f"Florida handover boundary failed control point {name}")
    return florida, east, west


def refine(index_path, counties, clip_land, pack_parts, polygon_parts, area_km2):
    with counties.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError(f"Unexpected Newberry Florida atlas checksum for {counties}")
    base_index = index_path.read_bytes()
    manifest = json.loads(base_index)
    existing = manifest["source"].get(SOURCE_KEY)
    if existing:
        if existing.get("edition") == EDITION:
            print("The East Florida handover is already active", flush=True)
            return
        base_index = index_path.with_name(existing["baseIndex"]).read_bytes()
        manifest = json.loads(base_index)
    if not manifest["source"].get(MOBILE_SOURCE):
        raise ValueError("Compile the Mobile handover before the East Florida handover")
    florida, east, west = florida_districts(counties, clip_land)
    mobile_outline = manifest["binSha256"]
    binary = index_path.with_name(manifest["binFile"])
    backup = index_path.with_name(f"history-regions-before-east-florida-{mobile_outline[:20]}.json")
    if not backup.exists():
        backup.write_bytes(base_index)

    def compile_regions(base, output):
        polities = [dict(row) for row in manifest["polities"]]
        ids = {row["id"]: i for i, row in enumerate(polities)}
        if EAST_FLORIDA not in ids:
            ids[EAST_FLORIDA] = len(polities)
            polities.append({"id": EAST_FLORIDA, "name": EAST_FLORIDA, "zhName": "东佛罗里达（西班牙）"})

        @cache
        def read_shape(offset, length):
            return decode_shape(base, {"byteOffset": offset, "byteLength": length})

        def geometry(row):
            return read_shape(row["byteOffset"], row["byteLength"])

        last_day = START - timedelta(days=1)
        candidates = [row for row in manifest["records"] if row["polityIndex"] == ids[USA]
                      and row["fromYear"] <= last_day.year <= row["toYear"]
                      and record_dates(row)[0] <= last_day < record_dates(row)[1]]
        if len(candidates) != 1:
            raise ValueError(f"Expected one Mobile-era United States outline on {last_day}")
        prior = polygonal(geometry(candidates[0]).difference(florida, grid_size=GRID))
        coverage = shapely.union_all([prior, florida], grid_size=GRID)
        project = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True).transform
        # Remove coarse colonial coast fragments around both Floridas. The box
        # stops north of Cuba and west of the Bahamas.
        florida_window = box(*project(-87.85, 24.0), *project(-79.70, 31.2))
        spanish_coverage = shapely.union_all([coverage, florida_window], grid_size=GRID)
        scope = box(*spanish_coverage.bounds)
        records = []

        def append(index, geom, start, until):
            if geom.is_empty:
                return
            blob, bounds = pack_parts(polygon_parts(geom))
            if blob:
                row = {"polityIndex": index, "area": area_km2(geom), "bounds": bounds,
                       "byteOffset": output.tell(), "byteLength": len(blob)}
                output.write(blob)
                records.append(dated_record(row, start, until))

        for row in manifest["records"]:
            index = row["polityIndex"]
            name = canonical_name(polities[index]["id"])
            if (row["toYear"] < START.year or row["fromYear"] >= END.year
                    or (name not in REPLACED and
                        (name not in COLONIAL_NEIGHBORS or not scope.intersects(box(*row["bounds"]))))):
                records.append(row)
                continue
            start, until = record_dates(row)
            if until <= START or start >= END:
                records.append(row)
                continue
            remaining = None
            if name not in REPLACED:
                old = geometry(row)
                cut = spanish_coverage if name in SPANISH_NEIGHBORS else coverage
                if not old.intersects(cut):
                    records.append(row)
                    continue
                remaining = polygonal(old.difference(cut, grid_size=GRID))
            if start < START:
                records.append(dated_record(row, start, START))
            if remaining is not None:
                append(index, remaining, max(start, START), min(until, END))
            if until > END:
                records.append(dated_record(row, END, until))

        append(ids[EAST_FLORIDA], east, START, EAST_HANDOVER)
        append(ids[WEST_FLORIDA], west, START, WEST_HANDOVER)
        append(ids[USA], prior, START, EAST_HANDOVER)
        append(ids[USA], shapely.union_all([prior, east], grid_size=GRID), EAST_HANDOVER, WEST_HANDOVER)
        append(ids[USA], coverage, WEST_HANDOVER, END)
        return polities, records, {}

    write_atlas(index_path, manifest, binary, compile_regions, SOURCE_KEY, lambda _: {
        "name": "Florida handovers: St. Augustine and Pensacola",
        "edition": EDITION, "baseIndex": backup.name, "from": START.isoformat(), "until": END.isoformat(),
        "eastHandover": EAST_HANDOVER.isoformat(), "westHandover": WEST_HANDOVER.isoformat(),
        "signed": "1819-02-22", "ratified": "1821-02-22", "districtBoundary": "Suwannee River",
        "atlases": {"fls_stjohns+fls_escambia": ARCHIVE_SHA256, "mobileOutline": mobile_outline},
        "sources": ["https://staughs.com/act-of-transfer-to-east-florida-july-10-1821/",
                    "https://library.law.fsu.edu/Digital-Collections/FLStatute1941/1941statutoryrevisions.pdf#page=113",
                    "https://tile.loc.gov/storage-services/service/ll/lltreaties/lltreaties-ustbv011/lltreaties-ustbv011.pdf#page=546",
                    "https://publications.newberry.org/ahcb/pages/Florida.html"],
    }, "east-florida")
