"""Publish the Louisiana Purchase by date of formal possession."""
import hashlib
import json
import shutil
from datetime import date, timedelta
from functools import cache

import shapefile
import shapely
from pyproj import Transformer
from shapely import box
from shapely.geometry import Point, shape
from shapely.ops import transform

from north_america.historical_early_us import ARCHIVE_SHA256, COLONIAL_NEIGHBORS, SOURCE_KEY as EARLY_US, USA, dated_record
from history.historical_hre import canonical_name, decode_shape, polygonal, write_atlas

COUNTIES_ARCHIVE = "b-Data/源数据/Newberry-AHCB/2011/LA_AtlasHCB.zip"
COUNTIES_SHA256 = "473129371b4e41bfafae605285aabfe48136d3d1635c37ded14c6ec516081698"
SOURCE_KEY = "louisianaPurchase"
EDITION = 1
SIGNED = date(1803, 4, 30)
RATIFIED = date(1803, 10, 21)
LOWER_FRENCH = date(1803, 11, 30)
LOWER_AMERICAN = date(1803, 12, 20)
UPPER_FRENCH = date(1804, 3, 9)
UPPER_AMERICAN = date(1804, 3, 10)
END = date(1805, 1, 1)
SPANISH = "Spanish Louisiana"
FRENCH = "French Louisiana"
FLORIDA = "Spanish West Florida"


def record_dates(record):
    return (date.fromisoformat(record.get("fromDate", f"{record['fromYear']:04d}-01-01")),
            date.fromisoformat(record.get("untilDate", f"{record['toYear'] + 1:04d}-01-01")))


def atlas_geometry(archive, feature_id, on_date):
    with shapefile.Reader(archive, encoding_errors="replace") as reader:
        features = [entry for entry in reader.iterShapeRecords()
                    if entry.record.ID == feature_id and entry.record.START_DATE <= on_date <= entry.record.END_DATE]
    if len(features) != 1:
        raise ValueError(f"Expected one Newberry shape for {feature_id} on {on_date}")
    project = Transformer.from_crs("EPSG:4269", "EPSG:3857", always_xy=True).transform
    return transform(project, polygonal(shapely.make_valid(shape(features[0].shape.__geo_interface__))))


def purchase_shapes(states, counties, pre_purchase_usa, clip_land):
    purchase = atlas_geometry(states, "la_purchase", SIGNED)
    # Newberry maps this separately as an American claim still administered by Spain.
    florida = atlas_geometry(counties, "swf_part", date(1805, 4, 10))
    florida = polygonal(clip_land(florida).difference(pre_purchase_usa))
    purchase = polygonal(clip_land(purchase).difference(florida).difference(pre_purchase_usa))
    project = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True).transform
    # The subsequent Orleans/District line provides a cartographic proxy
    # for showing the two ceremonies. The deeds do not survey this division.
    southern_half = transform(project, box(-120, 25, -85, 33))
    lower = polygonal(purchase.intersection(southern_half))
    upper = polygonal(purchase.difference(southern_half))
    control_points = [
        ("New Orleans", -90.07, 29.95, lower),
        ("Natchitoches", -93.10, 31.76, lower),
        ("St Louis", -90.24, 38.64, upper),
        ("Wichita", -97.33, 37.68, upper),
        ("Baton Rouge", -91.15, 30.45, florida),
        ("Mobile", -88.10, 30.70, florida),
    ]
    for name, lon, lat, expected in control_points:
        point = Point(*project(lon, lat))
        owners = [geom for geom in (lower, upper, florida) if geom.covers(point)]
        if len(owners) != 1 or owners[0] is not expected:
            raise ValueError(f"Louisiana boundary failed control point {name}")
    return lower, upper, florida


def refine(index_path, states, counties, clip_land, pack_parts, polygon_parts, area_km2):
    for archive, sha in [(states, ARCHIVE_SHA256), (counties, COUNTIES_SHA256)]:
        with archive.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                raise ValueError(f"Unexpected Newberry atlas checksum for {archive}")
    manifest = json.loads(index_path.read_bytes())
    existing = manifest["source"].get(SOURCE_KEY)
    if existing and existing.get("edition") == EDITION:
        print("The Louisiana Purchase refinement is already active", flush=True)
        return
    if existing:
        manifest = json.loads(index_path.with_name(existing["baseIndex"]).read_bytes())
    if not manifest["source"].get(EARLY_US):
        raise ValueError("Compile the post-Revolutionary United States before the Louisiana Purchase")
    binary = index_path.with_name(manifest["binFile"])
    backup = index_path.with_name(f"history-regions-before-louisiana-{manifest['binSha256'][:20]}.json")
    if not backup.exists():
        shutil.copyfile(index_path, backup)

    def compile_regions(base, output):
        polities = [dict(row) for row in manifest["polities"]]
        ids = {row["id"]: i for i, row in enumerate(polities)}
        for name, zh in [(SPANISH, "西属路易斯安那"), (FRENCH, "法属路易斯安那"), (FLORIDA, "西佛罗里达（西班牙）")]:
            if name not in ids:
                ids[name] = len(polities)
                polities.append({"id": name, "name": name, "zhName": zh})
        records = []

        @cache
        def read_shape(offset, length):
            return decode_shape(base, {"byteOffset": offset, "byteLength": length})

        early = []
        last_day = SIGNED - timedelta(days=1)
        for record in manifest["records"]:
            if record["polityIndex"] != ids[USA] or not record["fromYear"] <= last_day.year <= record["toYear"]:
                continue
            start, until = record_dates(record)
            if start <= last_day < until:
                early.append(record)
        if len(early) != 1:
            raise ValueError("Expected exactly one refined US outline before the purchase")
        prior = read_shape(early[0]["byteOffset"], early[0]["byteLength"])
        lower, upper, florida = purchase_shapes(states, counties, prior, clip_land)
        purchase = shapely.union_all([lower, upper], grid_size=0.5)
        seam = shapely.union_all([purchase, florida, prior], grid_size=0.5)
        scope = box(*seam.bounds)
        neighbors = COLONIAL_NEIGHBORS | {SPANISH, FRENCH, FLORIDA}

        def append(index, geom, start, until):
            if geom.is_empty:
                return
            blob, bounds = pack_parts(polygon_parts(geom))
            if blob:
                record = {"polityIndex": index, "area": area_km2(geom), "bounds": bounds,
                          "byteOffset": output.tell(), "byteLength": len(blob)}
                output.write(blob)
                records.append(dated_record(record, start, until))

        for record in manifest["records"]:
            index = record["polityIndex"]
            name = canonical_name(polities[index]["id"])
            if (record["toYear"] < SIGNED.year or record["fromYear"] >= END.year or
                    (name != USA and name not in neighbors)):
                records.append(record)
                continue
            start, until = record_dates(record)
            if until <= SIGNED or start >= END:
                records.append(record)
                continue
            overlap = None
            if name != USA and scope.intersects(box(*record["bounds"])):
                candidate = read_shape(record["byteOffset"], record["byteLength"])
                if candidate.intersects(seam):
                    overlap = candidate
            if name != USA and overlap is None:
                records.append(record)
                continue
            if start < SIGNED:
                records.append(dated_record(record, start, SIGNED))
            if overlap is not None:
                append(index, polygonal(overlap.difference(seam)), max(start, SIGNED), min(until, END))
            if until > END:
                records.append(dated_record(record, END, until))

        append(ids[SPANISH], purchase, SIGNED, LOWER_FRENCH)
        append(ids[SPANISH], upper, LOWER_FRENCH, UPPER_FRENCH)
        append(ids[FRENCH], lower, LOWER_FRENCH, LOWER_AMERICAN)
        append(ids[FRENCH], upper, UPPER_FRENCH, UPPER_AMERICAN)
        append(ids[FLORIDA], florida, SIGNED, END)
        records.append(dated_record(early[0], SIGNED, LOWER_AMERICAN))
        append(ids[USA], shapely.union_all([prior, lower], grid_size=0.5), LOWER_AMERICAN, UPPER_AMERICAN)
        append(ids[USA], shapely.union_all([prior, purchase], grid_size=0.5), UPPER_AMERICAN, END)
        return polities, records, {}

    write_atlas(index_path, manifest, binary, compile_regions, SOURCE_KEY, lambda _: {
        "name": "Louisiana Purchase handovers, Newberry Atlas with NPS and Library of Congress dates",
        "edition": EDITION, "baseIndex": backup.name,
        "from": SIGNED.isoformat(), "until": END.isoformat(), "ratified": RATIFIED.isoformat(),
        "lowerHandover": [LOWER_FRENCH.isoformat(), LOWER_AMERICAN.isoformat()],
        "upperHandover": [UPPER_FRENCH.isoformat(), UPPER_AMERICAN.isoformat()],
        "atlases": {"la_purchase": ARCHIVE_SHA256, "swf_part": COUNTIES_SHA256},
        "sources": ["https://www.nps.gov/articles/000/louisiana-territory-officially-transferred.htm",
                    "https://www.nps.gov/articles/u-s-takes-possession-of-louisiana.htm",
                    "https://www.loc.gov/collections/louisiana-european-explorations-and-the-louisiana-purchase/articles-and-essays/a-question-of-boundaries/",
                    "https://publications.newberry.org/ahcb/pages/Louisiana.html"],
    }, "louisiana")
