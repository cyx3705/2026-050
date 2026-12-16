"""Reconcile dated Balkan territories with the existing global atlas and coastline."""

from bisect import bisect_right
from collections import defaultdict
from datetime import date, timedelta
from functools import cache, lru_cache
import hashlib
import json
import math

import shapely
from shapely.geometry import Point, Polygon, box

from history.historical_hre import canonical_name, dissolve, iter_shape_parts, polygonal, record_priority, write_atlas
from regions.region_index_io import project_lonlat


FIRST_YEAR, LAST_YEAR = 1815, 1939
BOUNDS = (13.0, 34.4, 31.2, 48.65)
SOURCE_KEY = "balkanFrontiers"
EDITION = 3
GRID = 1.0
EMPTY = Polygon()
OTTOMAN = "Ottoman Empire"
AUSTRIA = "Austrian Empire"
DUAL_MONARCHY = "Austria-Hungary"
RUSSIA = "Russian Empire"
WALLACHIA = "Principality of Wallachia"
MOLDAVIA = "Principality of Moldavia"
PRINCIPALITIES = "United Principalities of Moldavia and Wallachia"
SERBIA = "Principality of Serbia"
MONTENEGRO = "Principality of Montenegro"
BULGARIA = "Principality of Bulgaria"
RUMELIA = "Eastern Rumelia"
IONIAN = "United States of the Ionian Islands"
CRETE = "Cretan State"
ITALY = "Kingdom of Italy"
TARGETS = {
    OTTOMAN, AUSTRIA, DUAL_MONARCHY, RUSSIA, WALLACHIA, MOLDAVIA, PRINCIPALITIES,
    "Bessarabia", "Romania", SERBIA, "Serbia", MONTENEGRO, "Montenegro", "Bosnia",
    BULGARIA, "Bulgaria", RUMELIA, "Albania", "Yugoslavia", "Hungary", "Austria",
    "Soviet Russia", "Soviet Union", "Turkey", "Greece", "Kingdom of Greece", "French Third Republic",
    "First Hellenic Republic", "Septinsular Republic", IONIAN, CRETE, "British Empire", ITALY,
}
NEW_NAMES = {
    RUMELIA: "东鲁米利亚",
    IONIAN: "爱奥尼亚群岛合众国",
    CRETE: "克里特国",
}
REFERENCES = {
    "historicalMap": "https://www.loc.gov/item/map46000385/",
    "serbia1815": "https://pod2.stat.gov.rs/ObjavljenePublikacije/G2008/pdf/G20082002.pdf#page=21",
    "belgradePashalikMap": "https://commons.wikimedia.org/wiki/File:Beogradski_pa%C5%A1aluk_u_po%C4%8Detku_XIX_veka.jpg",
    "serbia1833": "https://www.iib.ac.rs/ZR/assets/files/ZR9788677431549.P095.pdf#page=4",
    "paris1856": "https://mjp.univ-perp.fr/traites/1856paris.htm",
    "berlin1878": "https://history.state.gov/historicaldocuments/frus1878/d523",
    "histogis": "https://doi.org/10.5281/zenodo.2615387",
    "thrace1919": "https://history.state.gov/historicaldocuments/frus1919Parisv08/d4",
}

# Southern and eastern boundaries read from the Belgrade Pashalik and 1833 maps.
# The masks extend across the Sava and Danube. The 1878 Serbian outline supplies
# the shared river lines on the north and west.
SERBIA_1815_MASK = (
    (18.80, 45.25), (22.47, 45.25), (22.43, 44.75), (22.385, 44.654),
    (22.324, 44.523), (22.310, 44.390), (22.245, 44.314), (22.249, 44.227),
    (22.207, 44.174), (22.101, 44.175), (21.989, 44.144), (21.923, 44.074),
    (21.827, 44.019), (21.676, 43.975), (21.549, 43.931), (21.443, 43.888),
    (21.392, 43.865), (21.432, 43.837), (21.445, 43.744), (21.498, 43.694),
    (21.449, 43.685), (21.405, 43.598), (21.284, 43.595), (21.166, 43.521),
    (21.100, 43.512), (20.981, 43.557), (20.925, 43.612), (20.817, 43.536),
    (20.736, 43.505), (20.675, 43.516), (20.635, 43.552), (20.562, 43.554),
    (20.473, 43.630), (20.369, 43.653), (20.208, 43.674), (20.054, 43.624),
    (19.966, 43.638), (19.823, 43.654), (19.747, 43.674), (19.606, 43.758),
    (19.623, 43.819), (19.455, 43.900), (19.345, 44.003), (18.80, 44.06),
)
SERBIA_1833_MASK = (
    (18.80, 45.25), (22.90, 45.25), (22.91, 44.40), (22.70, 44.25),
    (22.45, 44.04), (22.34, 43.96), (22.29, 43.84), (22.43, 43.69),
    (22.53, 43.53), (22.51, 43.47), (22.35, 43.44), (22.30, 43.35),
    (22.19, 43.38), (22.08, 43.48), (22.00, 43.56), (21.94, 43.57),
    (21.80, 43.50), (21.78, 43.37), (21.65, 43.34), (21.52, 43.46),
    (21.45, 43.44), (21.34, 43.29), (21.21, 43.26), (21.01, 43.23),
    (20.76, 43.20), (20.66, 43.29), (20.60, 43.29), (20.54, 43.30),
    (20.37, 43.31), (20.25, 43.36), (20.11, 43.35), (20.01, 43.45),
    (19.96, 43.53), (19.74, 43.55), (19.59, 43.63), (19.43, 43.66),
    (19.43, 43.76), (19.28, 43.90), (19.13, 44.02), (18.80, 44.06),
)


TERRITORIAL_CHANGES = tuple(date(year, 1, 1) for year in (
    1815, 1816, 1832, 1833, 1834, 1856, 1859, 1864, 1867, 1877, 1878, 1880, 1881,
    1885, 1886, 1898, 1908, 1912, 1913, 1915, 1918, 1920, 1921,
)) + (date(1939, 4, 16),)


def window(west, south, east, north):
    return box(*project_lonlat(west, south), *project_lonlat(east, north))


def lonlat_polygon(coordinates):
    return Polygon([project_lonlat(lon, lat) for lon, lat in coordinates])


def cut(shape, mask):
    return polygonal(shapely.intersection(shape, mask, grid_size=GRID))


def subtract(shape, mask):
    return polygonal(shapely.difference(shape, mask, grid_size=GRID))


def ionian_islands(greece):
    seats = [(19.85, 39.60), (20.16, 39.20), (20.65, 38.72), (20.69, 38.42),
             (20.54, 38.22), (20.75, 37.80), (22.98, 36.22)]
    points = [Point(*project_lonlat(*seat)) for seat in seats]
    return dissolve([part for part in shapely.get_parts(greece)
                     if part.area < 2e9 and any(part.covers(point) for point in points)])


class Evidence:
    def __init__(self, local, land, histogis, modern):
        self.ottoman_pre_berlin = local(1876, OTTOMAN)
        serbia1878 = histogis("srbija__1882-03-07_1913-08-10.geojson")
        self.serbia1815 = cut(serbia1878, lonlat_polygon(SERBIA_1815_MASK))
        # Poreč returned to the Ottoman administration early in 1816.
        porec = lonlat_polygon(((21.98, 45.25), (22.70, 45.25), (22.70, 44.10),
                                (21.98, 44.10), (22.00, 44.30), (21.96, 44.56)))
        self.serbia1816 = subtract(self.serbia1815, porec)
        self.serbia1833 = cut(serbia1878, lonlat_polygon(SERBIA_1833_MASK))
        self.serbia1878 = serbia1878
        self.romania1878 = histogis("romania__1881-03-27_1913-08-10.geojson")
        # The pre-Bucharest Bulgarian outline follows the Danube to the 1878
        # Dobruja frontier, including the south-bank towns missing in modern Bulgaria.
        self.bulgaria1908 = histogis("balgarija__1908-10-05_1913-08-10.geojson")
        self.wallachia = subtract(cut(local(1815, WALLACHIA), self.romania1878), self.bulgaria1908)
        self.moldavia = cut(local(1815, MOLDAVIA), self.romania1878)
        self.south_bessarabia = cut(subtract(local(1857, MOLDAVIA), self.moldavia),
                                   cut(local(1815, RUSSIA), window(27.80, 45.08, 30.04, 46.75)))
        self.montenegro_early = local(1854, MONTENEGRO)
        self.montenegro_berlin = local(1886, "Montenegro")
        self.bosnia = cut(modern["Bosnia and Herzegovina"], land)
        self.bulgaria_berlin = local(1880, BULGARIA)
        # Eastern Rumelia is the contiguous addition south of the Balkan range.
        united = local(1885, BULGARIA)
        parts = shapely.get_parts(subtract(united, self.bulgaria_berlin))
        self.rumelia = max(parts, key=lambda part: part.area)
        self.bulgaria_united = dissolve([self.bulgaria_berlin, self.rumelia])
        greek_land = cut(modern["Greece"], land)
        self.ionian = ionian_islands(greek_land)
        self.crete = cut(greek_land, window(23.40, 34.75, 26.42, 35.72))
        self.dodecanese = cut(greek_land, window(26.10, 35.1, 28.42, 37.52))
        self.kastellorizo = cut(greek_land, window(29.28, 35.98, 29.68, 36.27))
        self.greece1832 = local(1834, "Kingdom of Greece")
        self.yugoslavia = subtract(local(1920, "Yugoslavia"), local(1919, "Bulgaria"))
        self.romania_interwar = local(1921, "Romania")
        self.bessarabia_interwar = cut(self.romania_interwar, window(26.58, 45.03, 30.47, 48.55))


def reconcile(shapes, when, e):
    """Give each evidenced local footprint a single owner for the selected date."""
    year = when.year
    result = dict(shapes)

    def current(name):
        return result.get(name, EMPTY)

    def claim(name, footprint):
        if footprint.is_empty:
            return
        shapely.prepare(footprint)
        for other, shape in result.items():
            if other != name and footprint.intersects(shape):
                result[other] = subtract(shape, footprint)
        owned = current(name)
        if owned.is_empty:
            result[name] = footprint
        elif not owned.covers(footprint):
            result[name] = polygonal(shapely.union(owned, footprint, grid_size=GRID))

    if 1867 <= year < 1918:
        result.pop(AUSTRIA, None)

    if year <= 1877:
        # Remove the early generalized Serbian polygon before assigning both
        # sides of its southern frontier from the dated Serbian outline.
        if year == 1877:
            claim(OTTOMAN, e.ottoman_pre_berlin)
        claim(OTTOMAN, e.bulgaria1908)
        frontier = e.serbia1815 if year == 1815 else e.serbia1816 if year < 1833 else e.serbia1833
        former = result.pop(SERBIA, EMPTY)
        claim(OTTOMAN, subtract(dissolve([e.serbia1878, former]), frontier))
        claim(SERBIA, frontier)

        # Restore the civil principalities in source years with omitted or
        # occupation-only records. The 1856 settlement adds southern Bessarabia.
        for name in (WALLACHIA, MOLDAVIA, PRINCIPALITIES):
            spill = cut(current(name), window(22.45, 42.95, 28.16, 44.20))
            claim(OTTOMAN, spill)
            result.pop(name, None)
        moldavia = dissolve([e.moldavia, e.south_bessarabia]) if year >= 1856 else e.moldavia
        if year < 1859:
            claim(WALLACHIA, e.wallachia)
            claim(MOLDAVIA, moldavia)
        else:
            claim(PRINCIPALITIES, dissolve([e.wallachia, moldavia]))
    elif year <= 1917:
        result.pop(PRINCIPALITIES, None)
        result.pop(SERBIA, None)
        if year <= 1879:
            result[RUSSIA] = subtract(current(RUSSIA), e.ottoman_pre_berlin)
            claim(RUSSIA, e.south_bessarabia)
            claim(OTTOMAN, e.ottoman_pre_berlin)
            claim("Serbia", e.serbia1878)
            claim("Romania", e.romania1878)
        if year < 1885:
            claim(BULGARIA, e.bulgaria_berlin)
            claim(RUMELIA, e.rumelia)
        elif year < 1908:
            claim(BULGARIA, e.bulgaria_united if year == 1885 else current("Bulgaria"))
        if 1886 <= year < 1908:
            result.pop("Bulgaria", None)

    if year < 1878:
        claim(MONTENEGRO, e.montenegro_early)
    elif year < 1913:
        claim(MONTENEGRO if year < 1886 else "Montenegro", e.montenegro_berlin)
    if 1878 <= year <= 1917:
        claim("Bosnia" if year < 1908 else DUAL_MONARCHY, e.bosnia)
        if year >= 1908:
            result.pop("Bosnia", None)

    if year < 1864:
        claim(IONIAN, e.ionian)
    elif year < 1881:
        claim("Kingdom of Greece", e.ionian)
    if 1832 <= year <= 1833:
        result.pop("First Hellenic Republic", None)
        claim("Kingdom of Greece", e.greece1832)
    if year < 1898:
        claim(OTTOMAN, e.crete)
    elif year < 1913:
        claim(CRETE, e.crete)
    else:
        claim("Greece", e.crete)
    claim(OTTOMAN if year < 1912 else ITALY, e.dodecanese)
    claim(OTTOMAN if year <= 1914 else ITALY if year >= 1921 else "French Third Republic", e.kastellorizo)

    if 1918 <= year <= 1919:
        claim("Yugoslavia", dissolve([e.yugoslavia, current("Serbia"), current("Montenegro")]))
        claim("Romania", e.romania_interwar)
    elif year == 1920:
        claim("Romania", e.bessarabia_interwar)
    if when >= date(1939, 4, 16):
        claim(ITALY, current("Albania"))
    return result


def record_dates(row):
    start = date.fromisoformat(row["fromDate"]) if "fromDate" in row else date(row["fromYear"], 1, 1)
    end = date.fromisoformat(row["untilDate"]) if "untilDate" in row else date(row["toYear"] + 1, 1, 1)
    return start, end


def dated(row, start, end):
    row = {k: v for k, v in row.items() if k not in ("fromDate", "untilDate")}
    row.update(fromYear=start.year, toYear=(end - timedelta(days=1)).year)
    if (start.month, start.day) != (1, 1):
        row["fromDate"] = start.isoformat()
    if (end.month, end.day) != (1, 1):
        row["untilDate"] = end.isoformat()
    return row


def compile_regions(manifest, base, output, land, histogis, modern, pack_parts, parts, area_km2):
    records = manifest["records"]
    polities = list(manifest["polities"])
    ids = {row["id"]: i for i, row in enumerate(polities)}
    for name, zh_name in NEW_NAMES.items():
        if name not in ids:
            ids[name] = len(polities)
            polities.append({"id": name, "name": name, "zhName": zh_name})

    first, until = date(FIRST_YEAR, 1, 1), date(LAST_YEAR + 1, 1, 1)
    scope = window(*BOUNDS)
    candidates = defaultdict(list)
    kept = []
    breaks = {date(year, 1, 1) for year in range(FIRST_YEAR, LAST_YEAR + 2)}
    breaks.add(date(1939, 4, 16))
    for row in records:
        name = canonical_name(polities[row["polityIndex"]]["id"])
        if name not in TARGETS or not scope.intersects(box(*row["bounds"])):
            kept.append(row)
            continue
        start, end = record_dates(row)
        if start >= until or end <= first:
            kept.append(row)
            continue
        candidates[name].append((start, end, row))
        breaks.update((max(start, first), min(end, until)))
        if start < first:
            kept.append(dated(row, start, first))
        if end > until:
            kept.append(dated(row, until, end))
    for choices in candidates.values():
        choices.sort(key=lambda item: record_priority(polities, item[2]))

    def active(name, when):
        return next((row for start, end, row in candidates[name] if start <= when < end), None)

    @cache
    def local_shape(offset, length):
        record = {"byteOffset": offset, "byteLength": length}
        clipped = [shapely.clip_by_rect(part, *scope.bounds) for part in iter_shape_parts(base, record, scope.bounds)]
        return dissolve([polygonal(part if part.is_valid else shapely.make_valid(part))
                         for part in clipped if not part.is_empty])

    @lru_cache(maxsize=64)
    def outside_scope(offset, length):
        adjacent, distant = [], []
        record = {"byteOffset": offset, "byteLength": length}
        for part in iter_shape_parts(base, record):
            if scope.intersects(part):
                valid = part if part.is_valid else polygonal(shapely.make_valid(part))
                adjacent.extend(parts(polygonal(valid.difference(scope))))
            else:
                distant.append(part)
        return adjacent, distant

    def local(year, name):
        row = active(name, date(year, 12, 31))
        return local_shape(row["byteOffset"], row["byteLength"]) if row is not None else EMPTY

    evidence = Evidence(local, land, histogis, modern)
    if any(getattr(evidence, name).is_empty for name in (
        "serbia1815", "serbia1833", "wallachia", "moldavia", "south_bessarabia", "bosnia",
        "bulgaria_berlin", "rumelia", "montenegro_early", "montenegro_berlin", "ionian", "yugoslavia",
    )):
        raise ValueError("Required Balkan frontier evidence is empty")

    previous = {}
    patched = {}
    resolved = {}
    last_frame = None
    boundaries = sorted(breaks)
    for start, end in zip(boundaries, boundaries[1:]):
        active_rows = {name: row for name in candidates if (row := active(name, start)) is not None}
        shapes = {name: local_shape(row["byteOffset"], row["byteLength"]) for name, row in active_rows.items()}
        stage = TERRITORIAL_CHANGES[bisect_right(TERRITORIAL_CHANGES, start) - 1]
        frame = (stage, tuple((name, row["byteOffset"]) for name, row in active_rows.items()))
        if frame != last_frame:
            resolved = reconcile(shapes, stage, evidence)
            last_frame = frame
        current = {}
        for name in sorted(shapes.keys() | resolved.keys()):
            row = active_rows.get(name)
            before = shapes.get(name, EMPTY)
            after = resolved.get(name, EMPTY)
            if row is not None and (after is before or (
                math.isclose(after.area, before.area, rel_tol=1e-12) and after.equals(before)
            )):
                current[name] = row
                continue
            key = (name, row["byteOffset"] if row else -1, hashlib.sha256(shapely.normalize(after).wkb).digest())
            if key not in patched:
                adjacent, distant = [], []
                if row is not None:
                    adjacent, distant = outside_scope(row["byteOffset"], row["byteLength"])
                geometry = dissolve([*adjacent, after], disjoint=True)
                blob, bounds = pack_parts([*distant, *parts(geometry)])
                patched[key] = None
                if blob:
                    patched[key] = {"polityIndex": ids[name], "byteOffset": output.tell(), "byteLength": len(blob),
                                    "bounds": bounds, "area": round(area_km2(geometry) + sum(map(area_km2, distant)), 2)}
                    output.write(blob)
            if patched[key] is not None:
                current[name] = patched[key]
        for name, (row, since) in previous.items():
            if current.get(name) is not row:
                kept.append(dated(row, since, start))
        previous = {name: previous[name] if name in previous and previous[name][0] is row else (row, start)
                    for name, row in current.items()}
        if start.year in (1815, 1833, 1856, 1878, 1886, 1908, 1913, 1918, 1920, 1939):
            print(f"  Reconciled Balkan territories on {start}", flush=True)
    kept.extend(dated(row, since, until) for row, since in previous.values())
    return polities, kept, len(patched)


def refine(index_path, histogis_dir, modern, project, land, pack_parts, parts, area_km2):
    raw = index_path.read_bytes()
    manifest = json.loads(raw)
    if previous := manifest["source"].get(SOURCE_KEY):
        if previous["edition"] == EDITION:
            print("Balkan frontiers are already active", flush=True)
            return
        raw = index_path.with_name(previous["baseIndex"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != previous["baseIndexSha256"]:
            raise ValueError("The pre-Balkan atlas index failed its checksum")
        manifest = json.loads(raw)

    digest = hashlib.sha256(raw).hexdigest()
    backup = index_path.with_name(f"history-regions-balkans-base-{digest[:16]}.json")
    if not backup.exists():
        backup.write_bytes(raw)
    inputs = {}
    base_sha256 = manifest["binSha256"]

    def histogis(filename):
        raw_geometry = (histogis_dir / filename).read_bytes()
        inputs[filename] = hashlib.sha256(raw_geometry).hexdigest()
        data = json.loads(raw_geometry)
        return cut(project(data.get("geometry") or data["features"][0]["geometry"]), land)

    def compile_atlas(base, output):
        return compile_regions(manifest, base, output, land, histogis, modern, pack_parts, parts, area_km2)

    write_atlas(index_path, manifest, index_path.with_name(manifest["binFile"]), compile_atlas,
                SOURCE_KEY, lambda count: {
                    "edition": EDITION, "yearRange": [FIRST_YEAR, LAST_YEAR], "baseIndex": backup.name,
                    "baseIndexSha256": digest, "baseGeometrySha256": base_sha256,
                    "histogisInputs": inputs, "references": REFERENCES, "updatedOutlines": count,
                }, "balkans")
