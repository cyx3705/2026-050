"""Continue the 1804 atlas through the two West Florida handovers."""
import hashlib
import json
import shutil
from datetime import date, timedelta
from functools import cache

import shapely
from pyproj import Transformer
from shapely import box
from shapely.geometry import Point

from north_america.historical_early_us import ARCHIVE_SHA256, COLONIAL_NEIGHBORS, USA, dated_record
from history.historical_hre import canonical_name, decode_shape, polygonal, write_atlas
from north_america.historical_louisiana import END as START, FLORIDA, SOURCE_KEY as LOUISIANA, atlas_geometry, record_dates

SOURCE_KEY = "westFloridaHandovers"
EDITION = 1
REPUBLIC = "Republic of West Florida"
INDEPENDENCE = date(1810, 9, 26)
BATON_ROUGE = date(1810, 12, 10)
MOBILE = date(1813, 4, 15)
END = date(1814, 1, 1)


def west_florida_districts(archive, florida):
    # The Louisiana outline used for admission follows the eastern branch
    # of the Pearl River. Use that single cut for both halves of West Florida.
    pearl_boundary = atlas_geometry(archive, "la_state", date(1812, 4, 30))
    west = polygonal(florida.intersection(pearl_boundary, grid_size=0.5))
    mobile = polygonal(florida.difference(west, grid_size=0.5))
    project = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True).transform
    controls = [
        ("Baton Rouge", -91.15, 30.45, (True, False)),
        ("St. Francisville", -91.38, 30.78, (True, False)),
        ("Covington", -90.10, 30.48, (True, False)),
        ("Bay St. Louis", -89.33, 30.32, (False, True)),
        ("Biloxi", -88.889, 30.399, (False, True)),
        ("Mobile", -88.04, 30.69, (False, True)),
        ("Pensacola", -87.214, 30.42, (False, False)),
        ("St. Augustine", -81.312, 29.893, (False, False)),
    ]
    for name, lon, lat, expected in controls:
        point = Point(*project(lon, lat))
        if (west.covers(point), mobile.covers(point)) != expected:
            raise ValueError(f"West Florida boundary failed control point {name}")
    return west, mobile


def refine(index_path, states, pack_parts, polygon_parts, area_km2):
    with states.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError(f"Unexpected Newberry atlas checksum for {states}")
    manifest = json.loads(index_path.read_bytes())
    existing = manifest["source"].get(SOURCE_KEY)
    if existing and existing.get("edition") == EDITION:
        print("The West Florida handovers are already active", flush=True)
        return
    if existing:
        manifest = json.loads(index_path.with_name(existing["baseIndex"]).read_bytes())
    if not manifest["source"].get(LOUISIANA):
        raise ValueError("Compile the Louisiana Purchase before the West Florida handovers")
    binary = index_path.with_name(manifest["binFile"])
    backup = index_path.with_name(f"history-regions-before-west-florida-{manifest['binSha256'][:20]}.json")
    if not backup.exists():
        shutil.copyfile(index_path, backup)

    def compile_regions(base, output):
        polities = [dict(row) for row in manifest["polities"]]
        ids = {row["id"]: i for i, row in enumerate(polities)}
        if REPUBLIC not in ids:
            ids[REPUBLIC] = len(polities)
            polities.append({"id": REPUBLIC, "name": REPUBLIC, "zhName": "西佛罗里达共和国"})
        records = []

        @cache
        def read_shape(offset, length):
            return decode_shape(base, {"byteOffset": offset, "byteLength": length})

        def geometry(row):
            return read_shape(row["byteOffset"], row["byteLength"])

        def last_outline(name):
            expected_day = START - timedelta(days=1)
            rows = [row for row in manifest["records"] if row["polityIndex"] == ids[name]
                    and row["fromYear"] <= expected_day.year <= row["toYear"]
                    and record_dates(row)[0] <= expected_day < record_dates(row)[1]]
            if len(rows) != 1:
                raise ValueError(f"Expected one dated outline for {name} on {expected_day}")
            return rows[0]

        us_record, florida_record = last_outline(USA), last_outline(FLORIDA)
        prior, florida = geometry(us_record), geometry(florida_record)
        west, mobile = west_florida_districts(states, florida)
        coverage = shapely.union_all([prior, florida], grid_size=0.5)
        scope = box(*coverage.bounds)
        replaced = {USA, REPUBLIC}
        neighbors = COLONIAL_NEIGHBORS - {"East Florida"}
        neighbors.add(FLORIDA)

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
                    or (name not in replaced and (name not in neighbors or not scope.intersects(box(*row["bounds"]))))):
                records.append(row)
                continue
            start, until = record_dates(row)
            if until <= START or start >= END:
                records.append(row)
                continue
            shape_to_keep = None
            if name not in replaced:
                old = geometry(row)
                if not old.intersects(coverage):
                    records.append(row)
                    continue
                shape_to_keep = polygonal(old.difference(coverage))
            if start < START:
                records.append(dated_record(row, start, START))
            if shape_to_keep is not None:
                append(index, shape_to_keep, max(start, START), min(until, END))
            if until > END:
                records.append(dated_record(row, END, until))

        records.append(dated_record(us_record, START, BATON_ROUGE))
        records.append(dated_record(florida_record, START, INDEPENDENCE))
        append(ids[REPUBLIC], west, INDEPENDENCE, BATON_ROUGE)
        append(ids[FLORIDA], mobile, INDEPENDENCE, MOBILE)
        append(ids[USA], shapely.union_all([prior, west], grid_size=0.5), BATON_ROUGE, MOBILE)
        append(ids[USA], coverage, MOBILE, END)
        return polities, records, {}

    write_atlas(index_path, manifest, binary, compile_regions, SOURCE_KEY, lambda _: {
        "name": "West Florida: Baton Rouge district and Mobile district handovers",
        "edition": EDITION, "baseIndex": backup.name, "from": START.isoformat(), "until": END.isoformat(),
        "independence": INDEPENDENCE.isoformat(), "batonRouge": BATON_ROUGE.isoformat(), "mobile": MOBILE.isoformat(),
        "madisonProclamation": "1810-10-27", "mississippiTerritoryAct": "1812-05-14",
        "atlases": {"pearlRiver": ARCHIVE_SHA256, "priorOutline": manifest["binSha256"]},
        "sources": ["https://www.westfelicianamuseum.org/westflorida",
                    "https://repository.library.noaa.gov/view/noaa/36866/noaa_36866_DS1.pdf#page=38",
                    "https://www.govinfo.gov/content/pkg/STATUTE-2/pdf/STATUTE-2-Pg713-2.pdf#page=2",
                    "https://npgallery.nps.gov/NRHP/GetAsset/NRHP/69000033_text#page=3"],
    }, "west-florida")
