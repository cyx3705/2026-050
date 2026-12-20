"""DATA-027. Compile the dated North America atlas after the global county fit."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from functools import cache
import hashlib
import json
import math
from pathlib import Path
from storage.field_sources import BuildPath

import numpy as np
import shapely as sh
from shapely.geometry import Polygon

from north_america import historical_na_north as north
from north_america.historical_us_claims import native_claims
from north_america import historical_na_south as south
from north_america import historical_na_southwest as southwest
from north_america.historical_na_union import (FIRST, LAST, CONVENTION, PROJECT, USA, SPANISH, FRENCH,
                                 cut, minus, window, state, districts, eastern)
from north_america.historical_early_us import ARCHIVE, ARCHIVE_SHA256
from history.historical_global_counties import (modern_records, clip_record, valid_polygons, native_float,
                                        polygons)
from history.historical_hre import canonical_name, read_shape_rings, write_atlas
from history.historical_modern_frontiers import date_range, for_dates
from storage.region_storage import open_atlas
from regions.region_index_io import ROOT, pack_parts

KEY = "northAmerica1775"
ADMIN_SHA = "efc59726337323058f9446210adc96673179cd344e053666ee3d28cb58ba2b05"
INDEX = BuildPath(ROOT) / "b-Data/政权属性场/history-regions.json"
CODES = sorted({"USA", "MEX", "CAN", "XAK", "GRL", "SPM", *south.CODES} - {"MOS"})
BEGIN, END = map(date.fromisoformat, (FIRST, LAST))


def load_land(atlas, stream):
    records = modern_records(atlas["records"], atlas["polities"], atlas["countryCodes"])
    # Decode the four large shorelines concurrently, using independent file cursors.
    def decode(iso):
        with open_atlas(Path(stream.name)) as reader:
            return clip_record(reader, records[iso])
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip(CODES, pool.map(decode, CODES)))


def original(atlas, stream):
    @cache
    def get(name, when):
        day = date.fromisoformat(when)
        row, = (r for r in atlas["records"] if r["fromYear"] <= day.year <= r["toYear"]
                and atlas["polities"][r["polityIndex"]]["id"] == name
                and date_range(r)[0] <= day < date_range(r)[1])
        return clip_record(stream, row)
    return get


def layouts(atlas, stream):
    """Use shared outer coastlines, reserving each district for exactly one regional builder."""
    land = load_land(atlas, stream)
    old = original(atlas, stream)
    land["MOS"] = old("Mosquito Kingdom", "1855-01-01")
    us = land["USA"]
    sw = southwest.footprint(land)
    other = minus(us, sw)
    # Extend the coastal side to the modern shoreline. Keep the original
    # Continental Divide and use one copy of the Oregon / Mexico seam.
    ore = state("or_uft", "1847-01-01")
    land["ORE"] = cut(other, sh.union_all([ore, window(-130, 42, -122, 50)]))
    core = minus(other, land["ORE"])
    extra = minus(cut(land["CAN"], cut(state("la_purchase", "1803-10-21"), window(-115, 49, -100, 51))), us)
    rows = defaultdict(list)
    labels = {}

    def emit(name, zh, geom, start, until):
        if not FIRST <= start < until <= LAST:
            raise ValueError((name, start, until))
        if geom.is_empty:
            raise ValueError(f"Empty territory: {name} {start}")
        if labels.setdefault(name, zh) != zh:
            raise ValueError(f"Ambiguous label {name}: {labels[name]} / {zh}")
        rows[name].append((start, until, valid_polygons(geom)))

    def northern(name, zh, geom, start, until):
        # Louisiana's northern watershed crossed the future parallel.
        if start < CONVENTION and geom.intersects(extra):
            emit(name, zh, minus(geom, extra), start, min(until, CONVENTION))
            start = CONVENTION
        if start < until:
            emit(name, zh, geom, start, until)

    def atlantic(callback):
        with open_atlas(Path(stream.name)) as reader:
            eastern(core, original(atlas, reader), callback)

    def collect(builder, *args):
        items = []
        builder(*args, lambda *r: items.append(r))
        return items

    print("Partitioning North American coastlines and treaty areas", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = [pool.submit(collect, builder, *args) for builder, args in [
            (north.build, (land,)), (southwest.build, (land,)),
            (south.build, (land,)), (atlantic, ())]]
        for i in [2, 1, 3, 0]:
            for row in tasks[i].result():
                (northern if i == 0 else emit)(*row)
            print("Compiled", ["North", "Southwest", "Caribbean", "Atlantic"][i], flush=True)
    emit(*SPANISH, extra, FIRST, "1804-03-09")
    emit(*FRENCH, extra, "1804-03-09", "1804-03-10")
    emit(USA, "美国", extra, "1804-03-10", CONVENTION)
    claims = regional_changes(rows, labels, land, old, sw)
    return rows, labels, us, claims


def regional_changes(rows, labels, land, old, sw):
    """Apply short-lived regional claims only inside the appropriate parent layer."""
    def transfer(parents, name, zh, mask, start, end):
        labels[name] = zh
        for parent in parents:
            changed = []
            for a, b, geom in rows[parent]:
                if b <= start or a >= end or not geom.intersects(mask):
                    changed.append((a, b, geom))
                    continue
                piece = cut(geom, mask)
                if piece.is_empty:
                    changed.append((a, b, geom))
                    continue
                if a < start:
                    changed.append((a, start, geom))
                remainder = minus(geom, mask)
                if not remainder.is_empty:
                    changed.append((max(a, start), min(b, end), remainder))
                rows[name].append((max(a, start), min(b, end), piece))
                if b > end:
                    changed.append((end, b, geom))
            rows[parent] = changed
        if not rows[name]:
            raise ValueError(f"No territory found for {name}")

    disputed = cut(sw, state("la_purchase", "1803-05-01"))
    transfer([southwest.NEW_SPAIN], "Louisiana and New Spain frontier", "美西争议地带",
             disputed, "1804-03-10", "1821-02-22")
    transfer([southwest.CENTRALIST], "Republic of the Rio Grande", "里奥格兰德共和国（声索）",
             old("Republic of the Rio Grande", "1840-01-01"), "1840-01-17", "1840-11-06")
    transfer([southwest.CENTRALIST], "California Republic", "加利福尼亚共和国",
             old("California Republic", "1846-07-01"), "1846-06-14", "1846-07-09")
    transfer([southwest.SECOND_REPUBLIC], "Republic of Baja California", "下加利福尼亚共和国（声索）",
             old("Republic of Baja California", "1853-12-01"), "1853-11-03", "1854-05-08")
    transfer(["Federal Republic of Central America", "Guatemala"], "Los Altos", "洛斯阿尔托斯",
             cut(land["GTM"], old("Los Altos", "1840-01-01")), "1838-02-02", "1840-02-01")

    import shapefile
    from shapely.geometry import shape
    with shapefile.Reader(str(north.ADMIN1), encoding_errors="replace") as reader:
        provinces = [shape(r.shape.__geo_interface__) for r in reader.iterShapeRecords()
                     if r.record.iso_3166_2 in {"MX-YUC", "MX-CAM", "MX-ROO"}]
    if len(provinces) != 3:
        raise ValueError("Missing Yucatán peninsula provinces")
    yucatan = cut(land["MEX"], sh.transform(sh.union_all(provinces), PROJECT, interleaved=False))
    for a, b in [("1841-10-01", "1843-12-05"), ("1846-01-01", "1848-08-17")]:
        transfer([southwest.CENTRALIST, southwest.SECOND_REPUBLIC], "Republic of Yucatan",
                 "尤卡坦共和国", yucatan, a, b)
    # Central America remained in transition after Iturbide's abdication.
    for a, b, geom in rows.pop("Mexican Empire"):
        rows["Provisional Government of Mexico"].append((a, "1822-05-19", geom))
        rows[southwest.FIRST_EMPIRE].append(("1822-05-19", "1823-03-19", geom))
        rows["Central American Provisional Government"].append(("1823-03-19", b, geom))


    # A claim changes the dated owner, independently of the date at which
    # exclusive control can be shown. Never retain a second overlapping owner.
    (_, _, country), = rows["Oregon Country"]
    claims = list(native_claims(country, land["ORE"]))
    for key, begin, end, geom in claims:
        if key == "islands":
            continue  # already in land["ORE"] after the treaty
        parent = "British North America" if key == "maine" else "Oregon Country"
        transfer([parent], USA, "美国", geom, begin, end)
    return claims


def intervals(parts, extra=()):
    days = sorted({d for a, b, _ in parts for d in (a, b)} | set(extra))
    for start, end in zip(days, days[1:]):
        active = [g for a, b, g in parts if a <= start < b]
        if active:
            yield start, end, active


def federal(rows, labels, mainland):
    # Do not turn each change in the Caribbean into another copy of the US outline.
    masks = districts()
    original = rows.pop(USA)
    days = {d for a, b, _, _ in masks for d in (a, b)} | {"1861-02-04"}
    def assemble(item):
        start, end, parts = item
        # Once the Gadsden transfer is complete the contiguous outline is
        # exactly the reference land mask. Keep islands and overseas components.
        if start >= "1854-06-30":
            extras = [g for g in parts if not sh.box(*g.bounds).within(sh.box(*mainland.bounds).buffer(20))]
            parts = [mainland, *extras]
        usa = parts[0] if len(parts) == 1 else valid_polygons(sh.union_all(parts))
        result = []
        for owner, label in [(True, ("Indian Territory", "印第安领地（美国）")),
                             (False, (("Seceding Southern States", "宣布脱离联邦的南方各州")
                                      if start < "1861-02-04" else
                                      ("Confederate States of America", "美利坚联盟国")))]:
            active = [mask for a, b, mask, kind in masks if a <= start < b and bool(kind) == owner]
            if active:
                mask = sh.union_all(active)
                result.append((*label, cut(usa, mask)))
                usa = minus(usa, mask)
        return start, end, [*result, (USA, "美国", usa)]

    with ThreadPoolExecutor(max_workers=5) as pool:
        for start, end, result in pool.map(assemble, intervals(original, days)):
            for name, zh, geom in result:
                labels[name] = zh
                rows[name].append((start, end, geom))


def region_mask(atlas, stream):
    # Through open water between Chukotka and Alaska, Greenland and Iceland,
    # leaving Saint Lawrence Island on the Alaska side, then around the Caribbean. Follow the land boundary at the Darién.
    outline = [(-180, 49), (-180, 54), (-172.5, 60), (-172.5, 63.95), (-168.97, 65.76), (-164, 72),
               (-155, 85), (-5, 85), (-7, 74), (-27, 67), (-38, 58), (-49, 40),
               (-58, 13), (-59, 9), (-62, 9), (-62, 11.5), (-65, 11.5),
               (-69.1, 11.65), (-70.1, 12.25), (-72, 13.5), (-76, 11),
               (-76, 6), (-85, 6), (-100, 10.8), (-120, 14), (-135, 46)]
    mask = Polygon([PROJECT(x, y) for x, y in outline])
    modern = modern_records(atlas["records"], atlas["polities"], atlas["countryCodes"])
    for code in ["COL", "VEN"]:
        mask = minus(mask, clip_record(stream, modern[code]))
    return sh.union_all([mask, window(169, 49, 180, 56)])


def remnants(stream, row, mask):
    """Keep out-of-scope components intact. Only the isthmus needs a continental cut."""
    meta, rings = read_shape_rings(stream, row)
    x, y, X, Y = np.asarray(meta)[:, :4].T
    removed = sh.contains_xy(mask, (x + X) / 2, (y + Y) / 2)
    # Colombia and the Spanish colonial empire can span both continents.
    lon, lat = PROJECT(-77, 7.8)
    crossing = (x < lon) & (X > PROJECT(-80, 0)[0]) & (y < lat) & (Y > lat)
    if not removed.any() and not crossing.any():
        return None
    kept = []
    for i in np.flatnonzero(~removed | crossing):
        *_, first, n = meta[i]
        poly = Polygon(rings[first], rings[first + 1:first + n])
        if crossing[i]:
            kept.extend(polygons(minus(valid_polygons(poly), mask)))
        else:
            kept.append(poly)
    return kept


def area(parts):
    # The catalog sorts by area. Follow the original Mercator centroid weighting.
    return round(sum(p.area / math.cosh(p.centroid.y / 6378137) ** 2 for p in parts) / 1e6, 2)


def compile_regions(atlas, stream, out):
    rows, labels, mainland, claims = layouts(atlas, stream)
    mask = region_mask(atlas, stream)
    sh.prepare(mask)
    polities = [dict(p) for p in atlas["polities"]]
    ids = {p["id"]: i for i, p in enumerate(polities)}
    records = []
    memo = {}

    def store(parts):
        blob, bounds = pack_parts(parts)
        if not blob:
            raise ValueError("Empty packed region")
        key = hashlib.sha256(blob).digest()
        if key not in memo:
            memo[key] = dict(bounds=bounds, area=area(parts), byteOffset=out.tell(), byteLength=len(blob))
            out.write(blob)
        return memo[key]

    print("Retaining other continents and out-of-period records", flush=True)
    for row in atlas["records"]:
        if row["toYear"] < 1775 or row["fromYear"] > 1900 or not mask.intersects(sh.box(*row["bounds"])):
            records.append(row)
            continue
        start, end = date_range(row)
        if end <= BEGIN or start >= END:
            records.append(row)
            continue
        remaining = remnants(stream, row, mask)
        if remaining is None:
            records.append(row)
            continue
        if start < BEGIN:
            records.append(dict(row, untilDate=FIRST))
        if end > END:
            records.append(dict(row, fromDate=LAST))
        if remaining:
            name = canonical_name(polities[row["polityIndex"]]["id"])
            a, b = max(start, BEGIN), min(end, END)
            if name in rows:
                # In particular retain the historical US record's non-continental components.
                rows[name].append((a.isoformat(), b.isoformat(), valid_polygons(sh.multipolygons(remaining))))
            else:
                records.append(for_dates(dict(row, **store(remaining)), a, b))

    print("Resolving federal changes and validating Float32 geometry", flush=True)
    federal(rows, labels, mainland)
    first = len(records)
    def packed(item):
        name, start, end, group = item
        geom = group[0] if len(group) == 1 else sh.union_all(group)
        # The two Louisiana transfers meet New Spain at 33°N. Intersect the
        # original edge before Float32 rounding, just as eastern() does on
        # the other side. The disputed interval does not touch this cut.
        if name == southwest.NEW_SPAIN:
            parallel = sh.LineString([PROJECT(-94.1, 33), PROJECT(-94, 33)])
            junction = geom.boundary.intersection(parallel)
            if not junction.is_empty:
                if junction.geom_type != "Point":
                    raise ValueError(f"Unexpected Louisiana junction: {junction}")
                geom = sh.snap(geom, junction, 1e-6)
        # Repair after narrowing. A repair can introduce intersections at
        # fractional coordinates, so recheck the actual Float32 rings.
        stored = sh.transform(geom, native_float, interleaved=False)
        for _ in range(2):
            if stored.is_valid:
                break
            stored = sh.transform(valid_polygons(stored), native_float, interleaved=False)
        if not stored.is_valid:
            # Node collapsed intersections on the native Float32 lattice.
            # Integer ranks are reversible even across changes of exponent.
            # An untouched vertex must return bit-for-bit unchanged.
            def ranks(xy):
                bits = np.abs(xy).astype("<f4").view("<u4")
                return np.copysign(bits.astype(float), xy)

            def coordinates(rank):
                values = np.abs(rank).astype("<u4").view("<f4")
                return np.copysign(values, rank)

            ranked = sh.transform(stored, ranks)
            fixed = sh.set_precision(valid_polygons(ranked), 1)
            stored = sh.transform(fixed, coordinates)
            if not stored.is_valid or stored.is_empty:
                raise ValueError((name, start, sh.is_valid_reason(stored)))
        return name, start, end, polygons(stored)

    with ThreadPoolExecutor(max_workers=5) as pool:
        work = [(name, *interval) for name, layers in rows.items() for interval in intervals(layers)]
        for name, start, end, pieces in pool.map(packed, work):
            if name not in ids:
                ids[name] = len(polities)
                polities.append(dict(id=name, name=name, zhName=labels[name]))
            elif not polities[ids[name]].get("zhName"):
                polities[ids[name]]["zhName"] = labels[name]
            shape = store(pieces)
            if (records[-1]["polityIndex"] == ids[name] and records[-1]["byteOffset"] == shape["byteOffset"]
                    and records[-1].get("untilDate") == start):
                records[-1].update(untilDate=end, toYear=int(end[:4]) - int(end.endswith("-01-01")))
            else:
                records.append(dict(shape, polityIndex=ids[name], fromDate=start, untilDate=end,
                                    fromYear=int(start[:4]), toYear=int(end[:4]) - int(end.endswith("-01-01"))))
    # Reuse the exact Float32 outlines in the subdivision build. Metadata
    # references binary shapes only, never extra owners in the record table.
    claim_shapes = [dict(claim=key, start=start, until=end, **store(packed((USA, start, end, [geom]))[3]))
                    for key, start, end, geom in claims]
    return polities, records, dict(firstRecord=first, datedRecords=len(records) - first, regionalPolities=len(rows),
                                   northernClaims=claim_shapes,
                                   sourceFootprints=CODES)


def build():
    active = data = INDEX.read_bytes()
    atlas = json.loads(data)
    existing = atlas["source"].get(KEY)
    if existing:
        if existing.get("outputSha256") != atlas["binSha256"]:
            raise ValueError("Atlas changed after the North America build. Rebase before rebuilding.")
        data = INDEX.with_name(existing["baseIndex"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != existing["baseIndexSha256"]:
            raise ValueError("North America baseline checksum mismatch")
        atlas = json.loads(data)
    if "eastFloridaHandover" not in atlas["source"] or not atlas.get("modernSnapshot"):
        raise ValueError("Requires the Florida refinements and the native modern snapshot")
    with north.ADMIN1.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ADMIN_SHA:
            raise ValueError("Unexpected Natural Earth province archive")
    with Path(ARCHIVE).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Unexpected AHCB archive")
    digest = hashlib.sha256(data).hexdigest()
    baseline = INDEX.with_name(f"history-regions-before-na-{digest[:20]}.json")
    if not baseline.exists():
        baseline.write_bytes(data)
    if baseline.read_bytes() != data:
        raise ValueError("Cannot verify North American baseline")
    candidate = INDEX.with_name("history-regions-north-america-candidate.json")
    write_atlas(candidate, atlas, INDEX.with_name(atlas["binFile"]),
                lambda stream, out: compile_regions(atlas, stream, out), KEY,
                lambda stats: dict(stats, edition=6, louisianaJunction=True, pearlRiverPocket=True,
                                   canada1867Sha256=north.NRCAN_SHA, inputSha256=hashlib.sha256(active).hexdigest(),
                                   naturalEarthSha256=ADMIN_SHA, baseIndex=baseline.name, baseIndexSha256=digest,
                                   start=FIRST, until=LAST, newberrySha256=ARCHIVE_SHA256,
                                   evidence="NomosData b-Office/北美考据*.md"), "north-america")
    print(f"Candidate {candidate.name} is ready for validation. Current index unchanged.")


if __name__ == "__main__":
    build()
