"""DATA-027. Check the actual NMHR file, not just the source tables."""
import argparse
from datetime import date, timedelta
import hashlib
import json
import struct

import numpy as np
import shapely as sh

from storage.region_storage import materialize, open_atlas, retire_view
from history.historical_hre import iter_shape_parts, canonical_name
from history.historical_modern_frontiers import date_range
from north_america.historical_north_america import INDEX, KEY, FIRST, LAST, USA, PROJECT, CODES, modern_records

from north_america.historical_na_revolution import BRITISH as OCCUPATION

# Longitude, latitude and dated ownership. The previous day is checked as well.
CASES = [
    (-74.16, 40.58, "1776-07-02", "Thirteen Colonies", OCCUPATION[0]),
    (-73.58, 40.72, "1776-08-30", USA, OCCUPATION[0]),
    (-73.97, 40.77, "1776-11-16", USA, OCCUPATION[0]),
    (-71.30, 41.52, "1776-12-08", USA, OCCUPATION[0]),
    (-71.30, 41.52, "1779-10-25", OCCUPATION[0], USA),
    (-71.41, 41.82, "1776-12-08", USA, USA),
    (-74.18, 40.73, "1776-11-16", USA, USA),
    (-73.58, 40.72, "1783-11-25", OCCUPATION[0], USA),
    (-73.97, 40.77, "1783-11-25", OCCUPATION[0], USA),
    (-74.16, 40.58, "1783-12-01", OCCUPATION[0], USA),
    (-82.40, 34.85, "1777-05-20", "Cherokee country", USA),
    (-83.17, 34.77, "1777-05-20", "Cherokee country", "Cherokee country"),
    (-84.39, 33.76, "1783-09-03", "Muscogee country", USA),
    (-79.80, 41.50, "1783-09-03", "Upper Allegheny country", USA),
    (-77.61, 43.16, "1783-09-03", "Haudenosaunee", "Haudenosaunee"),
    (-75.68, 43.09, "1784-10-22", "Haudenosaunee", USA),
    (-75.24, 43.10, "1776-07-04", "Thirteen Colonies", USA),
    (-81.10, 32.08, "1780-01-01", USA, USA),
    (-79.96, 40.44, "1776-07-04", "Thirteen Colonies", USA),
    (-71.06, 42.36, "1776-07-04", "Thirteen Colonies", USA),
    (-73.21, 44.48, "1777-01-15", USA, "Vermont Republic"),
    (-73.21, 44.48, "1791-03-04", "Vermont Republic", USA),
    (-83.05, 42.35, "1783-09-03", "British interior claims", USA),
    (-91.40, 31.56, "1798-03-30", "Spanish West Florida", USA),
    (-90.07, 29.95, "1803-11-30", "Spanish Louisiana", "French Louisiana"),
    (-90.07, 29.95, "1803-12-20", "French Louisiana", USA),
    (-90.24, 38.64, "1804-03-09", "Spanish Louisiana", "French Louisiana"),
    (-90.24, 38.64, "1804-03-10", "French Louisiana", USA),
    (-91.15, 30.45, "1810-09-26", "Spanish West Florida", "Republic of West Florida"),
    (-91.15, 30.45, "1810-12-10", "Republic of West Florida", USA),
    (-88.04, 30.69, "1813-04-15", "Spanish West Florida", USA),
    (-81.312, 29.893, "1784-07-12", "British East Florida", "Spanish East Florida"),
    (-81.312, 29.893, "1821-07-10", "Spanish East Florida", USA),
    (-87.214, 30.42, "1821-07-17", "Spanish West Florida", USA),
    (-97.04, 47.93, "1818-10-20", "Red River basin", USA),
    (-122.33, 47.61, "1818-10-20", "Pacific Northwest", "Oregon Country"),
    (-68.35, 47.6, "1798-10-25", "British North America", USA),
    (-68.35, 47.6, "1842-08-09", USA, "British North America"),
    (-68.3, 46.8, "1842-08-09", USA, USA),
    (-122.33, 47.61, "1824-06-29", "Oregon Country", USA),
    (-118.2, 52.1, "1844-09-20", "Oregon Country", USA),
    (-123.0, 53.0, "1845-03-04", "Oregon Country", USA),
    (-123.0, 53.0, "1845-07-12", USA, USA),
    (-122.33, 47.61, "1846-06-15", USA, USA),
    (-123.11, 49.27, "1846-06-15", USA, "British North America"),
    (-123.07, 48.54, "1872-10-21", USA, USA),
    (-99.13, 19.43, "1821-09-28", "Viceroyalty of New Spain", "Provisional Government of Mexico"),
    (-97.74, 30.27, "1836-03-02", "Centralist Republic of Mexico", "Republic of Texas"),
    (-97.74, 30.27, "1845-12-29", "Republic of Texas", USA),
    (-89.62, 20.97, "1841-10-01", "Centralist Republic of Mexico", "Republic of Yucatan"),
    (-89.62, 20.97, "1848-08-17", "Republic of Yucatan", "Second Federal Republic of Mexico"),
    (-118.24, 34.05, "1848-05-30", "Second Federal Republic of Mexico", USA),
    (-110.97, 32.22, "1854-06-30", "Second Federal Republic of Mexico", USA),
    (-95.37, 29.76, "1861-02-04", "Seceding Southern States", "Confederate States of America"),
    (-81.63, 38.35, "1863-06-20", "Confederate States of America", USA),
    (-84.39, 33.75, "1865-06-02", "Confederate States of America", USA),
    (-60.40, 53.30, "1809-03-30", "British North America", "Newfoundland"),
    (-93.0, 49.20, "1870-07-15", "Rupert's Land", "Canada"),
    (-68.1, 52.4, "1867-07-01", "British North America", "Canada"),
    (-114.37, 62.45, "1870-07-15", "North-Western Territory", "Canada"),
    (-75.70, 45.42, "1867-07-01", "British North America", "Canada"),
    (-96.98, 49.89, "1870-07-15", "Rupert's Land", "Canada"),
    (-123.11, 49.27, "1871-07-20", "British Columbia", "Canada"),
    (-63.13, 46.25, "1873-07-01", "Prince Edward Island", "Canada"),
    (-69.0, 67.0, "1880-09-01", "Arctic Archipelago", "Canada"),
    (-147.72, 64.84, "1867-10-18", "Russian America", USA),
    (-170.37, 63.38, "1867-10-18", "Russian America", USA),  # Saint Lawrence Island
    (173.18, 52.89, "1867-10-18", "Russian America", USA),  # Attu, west of the date line
    (-97.52, 35.47, "1824-05-26", USA, "Indian Territory"),
    (-95.36, 35.75, "1828-05-06", USA, "Indian Territory"),
    (-97.52, 35.47, "1890-05-02", "Indian Territory", USA),
    (-98.62, 36.55, "1893-08-19", "Indian Territory", USA),
    (-72.34, 18.55, "1804-01-01", "French Saint-Domingue", "Republic of Haiti"),
    (-72.34, 18.55, "1849-08-26", "Republic of Haiti", "Empire of Haiti"),
    (-69.93, 18.48, "1822-02-09", "Republic of Spanish Haiti", "Republic of Haiti"),
    (-69.93, 18.48, "1865-07-15", "Spanish Santo Domingo", "Dominican Republic"),
    (-61.40, 10.50, "1797-02-18", "Spanish Trinidad", "British Occupation of Trinidad"),
    (-60.70, 11.20, "1889-01-01", "British Tobago", "British Trinidad and Tobago"),
    (-77.35, 25.05, "1782-05-06", "British Bahamas", "Spanish Bahamas"),
    (-60.97, 13.91, "1803-06-19", "French Saint Lucia", "British Saint Lucia"),
    (-56.18, 46.78, "1816-03-20", "British Saint-Pierre and Miquelon", "Saint-Pierre and Miquelon"),
    (-90.51, 14.63, "1823-07-01", "Central American Provisional Government", "United Provinces of Central America"),
    (-89.19, 13.70, "1841-02-18", "Federal Republic of Central America", "El Salvador"),
    (-86.27, 12.13, "1838-04-30", "Federal Republic of Central America", "Nicaragua"),
    (-90.51, 14.63, "1821-09-15", "Spanish America", "Central American Provisional Government"),
    (-79.52, 9.02, "1821-11-28", "Spanish America", "Gran Colombia"),
    (-69.93, 18.48, "1844-02-27", "Republic of Haiti", "Dominican Republic"),
    (-66.1, 18.4, "1898-10-18", "Spanish Puerto Rico", "United States occupation of Puerto Rico"),
    (-82.37, 23.11, "1899-01-01", "Spanish Cuba", "United States occupation of Cuba"),
]


def validate(index):
    atlas = json.loads(index.read_bytes())
    metadata = atlas["source"][KEY]
    baseline = index.with_name(metadata["baseIndex"]).read_bytes()
    assert hashlib.sha256(baseline).hexdigest() == metadata["baseIndexSha256"]
    prior = json.loads(baseline)
    assert prior["modernSnapshot"]["byteLength"] == atlas["modernSnapshot"]["byteLength"]
    for before, after in zip(prior["polities"], atlas["polities"], strict=False):
        assert before.items() <= after.items() and after.keys() - before.keys() <= {"zhName"}
    assert metadata["outputSha256"] == atlas["binSha256"]
    assert atlas["recordCount"] == len(atlas["records"])
    with open_atlas(index.with_name(atlas["binFile"])) as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == atlas["binSha256"]
        stream.seek(0)
        assert struct.unpack("<4s3I", stream.read(16)) == (b"NMHR", 1, len(atlas["records"]), 0)
        snap = atlas["modernSnapshot"]
        with open_atlas(index.with_name(prior["binFile"])) as source:
            source.seek(prior["modernSnapshot"]["byteOffset"])
            stream.seek(snap["byteOffset"])
            assert source.read(snap["byteLength"]) == stream.read(snap["byteLength"])
        check_junction_migration(index, atlas, stream)
        check_geography(atlas, metadata, stream)


def check_junction_migration(index, atlas, stream):
    """For the edition-4 correction, isolate changes to the documented features."""
    if index == INDEX:
        return
    previous = json.loads(INDEX.read_bytes())
    prior = previous["source"].get(KEY, {})
    current = atlas["source"][KEY]
    if (prior.get("edition") != 4 or prior.get("louisianaJunction")
            or not current.get("louisianaJunction") or current["edition"] != 4):
        return

    def dated_records(data):
        rows = data["records"][data["source"][KEY]["firstRecord"]:]
        return {(data["polities"][row["polityIndex"]]["id"], row["fromDate"], row["untilDate"]): row
                for row in rows}

    def read_shape(file, row):
        file.seek(row["byteOffset"])
        blob = file.read(row["byteLength"])
        assert len(blob) == row["byteLength"]
        return blob

    old, new = dated_records(previous), dated_records(atlas)
    assert old.keys() == new.keys()
    checked = american = adjusted = 0
    with INDEX.with_name(previous["binFile"]).open("rb") as source:
        point = sh.Point(*PROJECT(-89.802408, 30.549535))
        prior_us, = (row for (name, start, end), row in old.items() if name == USA
                     and start <= "1804-01-15" < end)
        pocket, = (part for part in iter_shape_parts(source, prior_us) if part.contains(point))
        assert pocket.area == 47538
        for key, row in new.items():
            if key[0] == "Viceroyalty of New Spain":
                continue
            if read_shape(source, old[key]) == read_shape(stream, row):
                checked += 1
                american += int(key[0] == USA)
                continue
            before = sh.multipolygons(list(iter_shape_parts(source, old[key])))
            after = sh.multipolygons(list(iter_shape_parts(stream, row)))
            changed = before.symmetric_difference(after)
            if changed.is_empty:
                # Cutting the detached part can rotate the start of a ring.
                assert key[0] in ("Republic of West Florida", "Spanish West Florida"), key
                continue
            assert key[0] in (USA, "British interior claims", "British West Florida", "Spanish West Florida"), key
            assert key[1] < "1813-04-15" and changed.equals(pocket), key
            adjusted += 1
    assert american and adjusted
    print(f"Unchanged bytes for {checked} records ({american} US periods), "
          f"{adjusted} geometries differ only by the Pearl River pocket", flush=True)


def check_shared_borders(rows, names, stream):
    """DATA-027. Compare packed geometries, including offshore islands and holes."""
    from north_america.historical_na_union import WEST, window

    def read(name, day):
        row, = (r for n, r in zip(names, rows) if n == name and r["fromDate"] <= day < r["untilDate"])
        return sh.multipolygons(list(iter_shape_parts(stream, row)))

    usa = read(USA, "1804-01-15")
    west = read(WEST[0], "1804-01-15")
    # The 31st-parallel cut makes a junction in the middle of a long segment.
    # Both sides must share the two edges exactly at native precision.
    seam = sh.LineString([(-9911680, 3632886.5), (-9905148, 3632749.25), (-9900647, 3632654.5)])
    for region in (usa, west):
        assert region.boundary.covers(seam), region.boundary.intersection(seam).length
    # At 33°N the date of transfer differs north and south of the junction.
    # Check exact consecutive vertex pairs in the binary, in either direction.
    spain = read("Viceroyalty of New Spain", "1804-01-15")
    louisiana = read("Spanish Louisiana", "1804-01-15")
    junction = (-10468814, 3895304)
    for neighbour, endpoint in [(louisiana, (-10468816, 3897856.25)), (usa, (-10468807, 3879515.5))]:
        for region in (spain, neighbour):
            xy, ring = sh.get_coordinates(region.boundary, return_index=True)
            at = np.all(xy == junction, axis=1)
            end = np.all(xy == endpoint, axis=1)
            same_ring = ring[1:] == ring[:-1]
            assert np.any(same_ring & ((at[1:] & end[:-1]) | (at[:-1] & end[1:]))), endpoint
    # The detached Mobile parcel follows both transfers. Check that it
    # cannot appear as a US enclave before the Mobile handover.
    pearl = sh.Point(*PROJECT(-89.802408, 30.549535))
    for day, owner in [("1780-03-13", "British West Florida"), ("1780-03-14", WEST[0]),
                       ("1804-01-15", WEST[0]), ("1813-04-14", WEST[0]), ("1813-04-15", USA)]:
        assert read(owner, day).contains(pearl), day
    assert usa.disjoint(pearl)
    reference = read(USA, "1859-01-01")
    confederacy = "Confederate States of America"
    # The Chesapeake and Rio Grande closures must stay off neighbouring land.
    union = read(USA, "1861-05-20")
    south = read(confederacy, "1861-05-20")
    for lon, lat, southern in [(-75.5, 38.03, False), (-75.5, 37.98, True),
                               (-106.75, 31.8, False), (-106.4, 31.8, True)]:
        point = sh.Point(*PROJECT(lon, lat))
        assert (union.contains(point), south.contains(point)) == (not southern, southern), (lon, lat)
    for day, owner, bounds in [
            ("1804-01-15", WEST[0], (-89.45, 30.15, -87.7, 30.8)),
            ("1814-08-09", WEST[0], (-87.3, 29, -83.6, 30.65)),
            ("1814-08-09", "Spanish East Florida", (-82.2, 24, -79, 30.25)),
            ("1861-05-20", confederacy, (-101, 24, -74, 31.7)),
            ("1861-05-20", confederacy, (-80, 33.75, -74, 37.7))]:
        box = window(*bounds)
        assert read(USA, day).disjoint(box), (day, bounds)
        coast = read(owner, day).intersection(box)
        assert not coast.is_empty and coast.equals(reference.intersection(box)), (owner, bounds)
    print(f"Verified {seam.length:.1f} projected metres of exact border, the 33°N junction and five coastal windows", flush=True)


def check_geography(atlas, metadata, stream):
    rows = atlas["records"][metadata["firstRecord"]:]
    assert len(rows) == metadata["datedRecords"]
    names = [canonical_name(atlas["polities"][r["polityIndex"]]["id"]) for r in rows]
    dates = sorted({d for r in rows for d in (r["fromDate"], r["untilDate"])})
    assert dates[0] == FIRST and dates[-1] == LAST
    check_shared_borders(rows, names, stream)
    # No automatic January reshuffles of the thirteen states' mainland.
    assert metadata["edition"] >= 6
    assert not any(name == USA and row["fromDate"] in
                   {"1778-01-01", "1780-01-01", "1781-01-01"} for name, row in zip(names, rows))

    claims = metadata["northernClaims"]
    assert [s["claim"] for s in claims] == ["maine", "rush", "calhoun", "polk", "islands"]
    for entry, point in zip(claims, [(-68.35, 47.6), (-122.33, 47.61), (-118.2, 52.1),
                                     (-123.0, 53.0), (-123.07, 48.54)], strict=True):
        g = sh.multipolygons(list(iter_shape_parts(stream, entry)))
        assert g.is_valid and g.contains(sh.Point(*PROJECT(*point))), entry["claim"]
        assert entry["start"] < entry["until"]
    # 1/4-degree inland and coastal samples, supplemented by an interior point
    # on the largest part of every reference footprint so small islands count.
    lon, lat = np.meshgrid(np.r_[np.arange(-179.87, -10, .25), np.arange(169.13, 180, .25)], np.arange(7.13, 84, .25))
    points = [*[(x, y) for x, y, *_ in CASES],
              (-52.75, 47.55), (-51.72, 64.18), (-104.99, 39.74), (-110.20, 47.08)]
    x, y = PROJECT(lon.ravel(), lat.ravel())
    X, Y = PROJECT(*zip(*points))
    modern = modern_records(atlas["records"], atlas["polities"], atlas["countryCodes"])
    reference = [sh.multipolygons(list(iter_shape_parts(stream, modern[iso]))) for iso in CODES]
    anchors = [max(g.geoms, key=lambda p: p.area).representative_point() for g in reference]
    x = np.concatenate([X, [p.x for p in anchors], x])
    y = np.concatenate([Y, [p.y for p in anchors], y])

    def contains(geom):
        result = np.zeros(len(x), dtype=bool)
        w, s, e, n = geom.bounds
        select = (x >= w) & (x <= e) & (y >= s) & (y <= n)
        sh.prepare(geom)
        result[select] = sh.contains_xy(geom, x[select], y[select])
        return result

    land = np.logical_or.reduce([contains(g) for g in reference])
    # Test the surviving global layers independently of the regional rows.
    # A retained part of an overseas empire can otherwise double-fill an island.
    legacy = {}
    checked = set()
    for r in atlas["records"][:metadata["firstRecord"]]:
        if r["toYear"] < 1775 or r["fromYear"] > 1900 or r["byteOffset"] in checked:
            continue
        start, end = date_range(r)
        if end <= date.fromisoformat(FIRST) or start >= date.fromisoformat(LAST):
            continue
        w, s, e, n = r["bounds"]
        if not np.any(land & (x >= w) & (x <= e) & (y >= s) & (y <= n)):
            continue
        checked.add(r["byteOffset"])
        geom = sh.multipolygons(list(iter_shape_parts(stream, r)))
        affected = np.flatnonzero(land & contains(geom))
        if len(affected):
            key = atlas["polities"][r["polityIndex"]]["id"]
            legacy.setdefault(key, set()).update(affected)
    print(f"{len(checked)} legacy geometries checked, {sum(map(len, legacy.values()))} conflicting samples", flush=True)
    hits = {}
    for r in rows:
        key = r["byteOffset"]
        if key not in hits:
            geom = sh.multipolygons(list(iter_shape_parts(stream, r)))
            assert not geom.is_empty and geom.is_valid, (r, sh.is_valid_reason(geom))
            hits[key] = contains(geom)
    count = np.zeros(len(x), dtype=np.int16)
    checks = []
    for j, (_, _, day, before, after) in enumerate(CASES):
        checks.extend([(j, (date.fromisoformat(day) - timedelta(days=1)).isoformat(), before), (j, day, after)])
    for j, owner in enumerate(["Newfoundland", "Danish Greenland", USA, USA], len(CASES)):
        checks.append((j, "1900-12-31", owner))
    failures = []
    gaps, overlaps = set(), set()
    for a, b in zip(dates, dates[1:]):
        active = {}
        for name, row in zip(names, rows):
            if row["fromDate"] <= a < row["untilDate"]:
                assert name not in active, (name, a)
                active[name] = hits[row["byteOffset"]]
            if row["fromDate"] == a:
                count += hits[row["byteOffset"]]
            if row["untilDate"] == a:
                count -= hits[row["byteOffset"]]
        gaps.update(np.flatnonzero(land & (count == 0)))
        overlaps.update(np.flatnonzero(land & (count > 1)))
        for j, day, expected in checks:
            if a <= day < b:
                actual = [k for k, mask in active.items() if mask[j]]
                if actual != [expected]:
                    failures.append((points[j], day, expected, actual))
    print(f"{len(rows)} records, {len(dates)-1} periods, {int(land.sum())} land samples, "
          f"{len(checks)} ownership checks, {len(gaps)} gaps, {len(overlaps)} overlaps", flush=True)
    if gaps or overlaps:
        from pyproj import Transformer
        back = Transformer.from_crs(3857, 4326, always_xy=True).transform
        for problem in [gaps, overlaps]:
            print([back(x[i], y[i]) for i in sorted(problem)[:16]])
    assert not failures, failures
    assert not gaps and not overlaps
    assert not legacy, {k: list(map(int, v))[:20] for k, v in legacy.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", action="store_true")
    parser.add_argument("--activate", action="store_true", help="Use verified candidate as local atlas")
    options = parser.parse_args()
    target = INDEX.with_name("history-regions-north-america-candidate.json") if options.candidate or options.activate else INDEX
    before = target.read_bytes()
    validate(target)
    if options.activate:
        candidate = json.loads(before)
        expected = candidate["source"][KEY]["inputSha256"]
        materialize(INDEX.parent, candidate)
        previous = INDEX.read_bytes()
        if hashlib.sha256(previous).hexdigest() != expected or target.read_bytes() != before:
            raise ValueError("The current atlas or the candidate changed during validation")
        target.replace(INDEX)
        retire_view(INDEX.parent, previous)
        print("Activated verified North America atlas")
