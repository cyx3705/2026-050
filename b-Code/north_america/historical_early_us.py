"""Publish the Newberry atlas outline for the first post-Revolutionary phase."""
import hashlib
import json
import shutil
from datetime import date, timedelta
from functools import cache

import shapefile
import shapely
from shapely import box
from shapely.geometry import Point, shape
from shapely.ops import transform
from pyproj import Transformer

from history.historical_hre import canonical_name, decode_shape, polygonal, write_atlas

ARCHIVE = "b-Data/源数据/Newberry-AHCB/2011/US_AtlasHCB_StateTerr_Gen001.zip"
ARCHIVE_SHA256 = "d70a70307bc2dbd30145e35144d1643e5976f8f658b1ae545cbffcf6d9006b4d"
SOURCE_KEY = "earlyUnitedStates"
EDITION = 2
START = date(1783, 9, 3)
VERMONT_ADMISSION = date(1791, 3, 4)
END = date(1803, 10, 21)
USA = "United States of America"
VERMONT = "Vermont Republic"
VERMONT_IDS = {VERMONT, "Republic of Vermont"}
COLONIAL_NEIGHBORS = {
    "British Empire", "British Colonial Empire", "Great Britain", "Kingdom of Great Britain", "Canada",
    "United Kingdom", "Upper Canada", "Lower Canada", "Quebec", "Province of Quebec",
    "Spanish Empire", "Spanish Colonial Empire", "New Spain", "Spain", "Spanish Louisiana",
    "East Florida", "West Florida", "Louisiana", "France", "French Colonial Empire",
}
SOURCE_URL = "https://publications.newberry.org/ahcb/pages/United_States.html"


def dated_record(record, start, end):
    return {**record, "fromYear": start.year, "toYear": (end - timedelta(days=1)).year,
            "fromDate": start.isoformat(), "untilDate": end.isoformat()}


def outline(archive, project, clip_land):
    with shapefile.Reader(archive, encoding_errors="replace") as reader:
        rows = list(reader.iterShapeRecords())
    georgia_after_cession = date(1802, 12, 31)
    georgia = next(entry for entry in rows if entry.record.NAME == "Georgia"
                   and entry.record.START_DATE <= georgia_after_cession <= entry.record.END_DATE)
    georgia = transform(project, polygonal(shapely.make_valid(shape(georgia.shape.__geo_interface__))))
    vermont, federal = [], []
    for entry in rows:
        record = entry.record
        if not record.START_DATE <= START <= record.END_DATE:
            continue
        geom = polygonal(shapely.make_valid(shape(entry.shape.__geo_interface__)))
        if record.NAME == VERMONT:
            vermont.append(geom)
        elif record.TERR_TYPE != "Other":
            federal.append(geom)
    if len(vermont) != 1 or len(federal) != 14:
        raise ValueError("Unexpected Newberry atlas contents at the Treaty of Paris")
    vermont = transform(project, vermont[0])
    federal = transform(project, shapely.union_all(federal, grid_size=0.000001))
    # On land below the 31st parallel, Georgia's post-cession record separates
    # the Chattahoochee bend and Saint Marys boundary from Spanish West Florida.
    southern_band = transform(project, box(-98, 25, -79, 31))
    federal = federal.difference(southern_band).union(federal.intersection(southern_band).intersection(georgia))
    treaty = polygonal(clip_land(federal.difference(vermont)))
    vermont = polygonal(clip_land(vermont))
    joined = polygonal(shapely.union_all([treaty, vermont], grid_size=0.5))
    for geom in (treaty, joined):
        for lon, lat, included in [(-71.10, 42.36, True), (-85.75, 38.20, True),
                                   (-73.56, 45.50, False), (-88.04, 30.69, False),
                                   (-90.24, 38.64, False), (-90.07, 29.95, False)]:
            if geom.covers(Point(*project(lon, lat))) != included:
                raise ValueError(f"Treaty outline failed control point {lon}, {lat}")
    burlington = Point(*project(-73.21, 44.48))
    if treaty.covers(burlington) or not vermont.covers(burlington) or not joined.covers(burlington):
        raise ValueError("The atlas must display Vermont separately before admission")
    return treaty, vermont, joined


def refine(index_path, archive, clip_land, pack_parts, polygon_parts, area_km2):
    with archive.open("rb") as source_file:
        digest = hashlib.file_digest(source_file, "sha256").hexdigest()
    if digest != ARCHIVE_SHA256:
        raise ValueError(f"Unexpected Newberry atlas SHA-256 for {archive}")
    manifest = json.loads(index_path.read_bytes())
    existing = manifest["source"].get(SOURCE_KEY)
    if existing and existing["sha256"] == digest and existing.get("edition") == EDITION:
        print("The Newberry atlas refinement is already active", flush=True)
        return
    if existing:
        manifest = json.loads(index_path.with_name(existing["baseIndex"]).read_bytes())
    binary = index_path.with_name(manifest["binFile"])
    backup = index_path.with_name(f"history-regions-before-us-{manifest['binSha256'][:20]}.json")
    if not backup.exists():
        shutil.copyfile(index_path, backup)

    project = Transformer.from_crs("EPSG:4269", "EPSG:3857", always_xy=True).transform
    treaty, vermont, joined = outline(archive, project, clip_land)
    scope = box(*joined.bounds)

    def compile_regions(base, output):
        polities = [dict(row) for row in manifest["polities"]]
        ids = {row["id"]: i for i, row in enumerate(polities)}
        for name, zh in [(USA, "美国"), (VERMONT, "佛蒙特共和国")]:
            if name not in ids:
                ids[name] = len(polities)
                polities.append({"id": name, "name": name, "zhName": zh})
        records = []

        @cache
        def read_shape(offset, length):
            return decode_shape(base, {"byteOffset": offset, "byteLength": length})

        def append(index, geom, start, until):
            if geom.is_empty:
                return
            blob, bounds = pack_parts(polygon_parts(geom))
            if not blob:
                return
            row = {"polityIndex": index, "area": area_km2(geom), "bounds": bounds,
                   "byteOffset": output.tell(), "byteLength": len(blob)}
            output.write(blob)
            records.append(dated_record(row, start, until))

        def checked_overlap(record, name):
            if name not in COLONIAL_NEIGHBORS or not scope.intersects(box(*record["bounds"])):
                return None
            geom = read_shape(record["byteOffset"], record["byteLength"])
            return geom if geom.intersects(joined) else None

        for record in manifest["records"]:
            index = record["polityIndex"]
            name = canonical_name(polities[index]["id"])
            if record["toYear"] < START.year or record["fromYear"] > END.year:
                records.append(record)
                continue
            start = date.fromisoformat(record.get("fromDate", f"{record['fromYear']:04d}-01-01"))
            until = date.fromisoformat(record.get("untilDate", f"{record['toYear'] + 1:04d}-01-01"))
            replaced = name == USA or name in VERMONT_IDS
            overlap = checked_overlap(record, name) if start < END and until > START else None
            if until <= START or start >= END or (not replaced and overlap is None):
                records.append(record)
                continue
            if start < START:
                records.append(dated_record(record, start, START))
            if overlap is not None:
                append(index, polygonal(overlap.difference(joined)), max(start, START), min(until, END))
            if until > END:
                records.append(dated_record(record, END, until))

        append(ids[USA], treaty, START, VERMONT_ADMISSION)
        append(ids[VERMONT], vermont, START, VERMONT_ADMISSION)
        append(ids[USA], joined, VERMONT_ADMISSION, END)
        return polities, records, {}

    write_atlas(index_path, manifest, binary, compile_regions, SOURCE_KEY, lambda _: {
        "name": "Newberry Library, U.S. Historical States and Territories, 0.001°",
        "url": SOURCE_URL, "rights": "https://www.loc.gov/item/2018487899/",
        "sha256": digest, "edition": EDITION, "baseIndex": backup.name,
        "from": START.isoformat(), "until": END.isoformat(),
        "dates": ["https://www.archives.gov/milestone-documents/treaty-of-paris",
                  "https://www.senate.gov/states/VT/timeline.htm",
                  "https://tile.loc.gov/storage-services/service/ll/lltreaties/lltreaties-ustbv007/lltreaties-ustbv007.pdf#page=826"],
    }, "early-us")
