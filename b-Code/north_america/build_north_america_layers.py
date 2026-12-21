"""DATA-028. Independent historical overlays. Never cut a state out of a treaty area."""
from storage.field_sources import BUILD
from collections import Counter, defaultdict
from base64 import b64decode, b64encode
import numpy as np
from datetime import date
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import shapely as sh
from shapely.geometry import mapping, shape

from north_america import historical_na_royce as royce
from north_america import historical_na_canada_treaties as canada
from north_america import historical_na_homelands as homelands
from north_america import historical_na_ontario as ontario
from north_america import historical_na_douglas as douglas
from north_america import historical_na_frontiers as frontiers
from north_america import historical_na_1895 as late
from north_america import historical_na_laramie as laramie
from north_america import historical_na_states as states
from north_america import historical_na_polity as polity

from storage.political_assets import join_atlas, split_atlas
INDEX = BUILD / "政权场/history-regions.json"
FIRST, LAST = "1775-01-01", "1901-01-01"
CANADA_SHA = "a5eec0bee2f13a721578fba96b1bcfc5b1720775179d6dae3d7401cd5c495c5a"

# Retain the original schedule names in full. Only common name variants have
# short Chinese labels. In particular do not merge all Sioux or Apache bands.
LABELS = {
    "Potawatomi":"波塔瓦托米", "Chippewa":"奥吉布瓦", "Ojibwe":"奥吉布瓦",
    "Ottawa":"奥达瓦", "Miami":"迈阿密", "Wyandot":"怀恩多特", "Shawnee":"肖尼",
    "Delaware":"莱纳佩", "Wea":"韦阿", "Kaskaskia":"卡斯卡斯基亚", "Piankishaw":"皮安卡肖",
    "Cherokee":"切罗基", "Seneka":"塞内卡", "Seneca":"塞内卡", "Kickapoo":"基卡普",
    "Sauk and Fox":"索克与福克斯", "Sac and Fox":"索克与福克斯", "Creek":"穆斯科吉",
    "Sioux":"苏族", "Menomini":"梅诺米尼", "Choctaw":"乔克托", "Peoria":"皮奥里亚",
    "Winnebago":"霍成克", "Gros Ventre":"格罗文特", "Omaha":"奥马哈", "Missouri":"密苏里",
    "Oto":"奥托", "Paiute":"派尤特", "Quapaw":"夸保", "Apache":"阿帕奇", "Iowa":"艾奥瓦",
    "Chickasaw":"奇克索", "Crow":"克罗", "Uta":"犹特", "Ute":"犹特", "Pima":"皮马",
    "Arapaho":"阿拉帕霍", "Mandan":"曼丹", "Shoshoni":"肖松尼", "Blackfoot":"黑脚",
    "Comanche":"科曼奇", "Six Nations":"豪德诺索尼六族", "Pawnee":"波尼", "Seminole":"塞米诺尔",
    "Nez Percé":"内兹珀斯", "Kiowa":"基奥瓦", "Cheyenne":"夏延", "Northern Cheyenne":"北夏延",
    "Navajo":"纳瓦霍", "Great and Little Osage":"奥塞奇", "Osage":"奥塞奇", "Caddo":"卡多",
}


def label(name):
    terms = [s.strip().split(" (")[0].split(" of ")[0].split(",")[0] for s in name.split(";")]
    return "、".join(dict.fromkeys(LABELS.get(s, s) for s in terms))


def encode(geom):
    if geom.is_empty:
        raise ValueError("Empty feature")
    if not geom.is_valid:
        geom = sh.make_valid(geom, method="structure", keep_collapsed=False)
    # Retain small islands and holes. The native archives remain full resolution.
    geom = sh.set_precision(sh.simplify(geom, .002, preserve_topology=True), .00001)
    if geom.is_empty or not geom.is_valid:
        raise ValueError("Invalid reduced geometry")
    return mapping(geom)


def compile_layers():
    rows = []
    for record, geom in royce.combine():
        record.update(zh=label(record["name"]), geometry=encode(geom))
        rows.append(record)

    def emit(name, zh, geom, start, until, kind, source):
        if name.startswith("Upper Canada"):
            return
        if name.startswith("Peace and Friendship"):
            kind = "aggregate"
        if name.startswith("Douglas Treaties"):
            kind = "aggregate"
            zh = "1850–1854 汇总 · " + zh
        if name.startswith("Treaty 8"):
            zh += "（含后续加入区）"
        unique = (name + "|" + start + "|" + kind).encode()
        rows.append(dict(id=kind + "-" + hashlib.sha256(unique).hexdigest()[:12],
                         name=name, zh=zh, kind=kind, start=start, until=until,
                         source=source, geometry=encode(geom)))
        if kind == "treaty_extent":
            rows[-1]["evidence"] = royce.SCHEDULE
        if name.startswith("Treaty 5 "):
            rows[-1]["evidence"] = canada.MANITOBA
        if name.startswith("Morris "):
            rows[-1]["evidence"] = ontario.PROVINCE

    if canada.fetch_source()["sha256"] != CANADA_SHA:
        raise ValueError("Review Canadian treaty source before rebuilding")
    canada.build(emit)
    ontario.build(emit)
    homelands.build(emit)
    douglas.build(emit)
    laramie.build(emit)
    late.fetch_sources()
    late.build(emit)
    frontiers.build(emit)
    atlas = dict(version=4, first=FIRST, until=LAST, crosswalk=royce.IOA,
                states=states.state_frames(encode),
                royce=royce.SCHEDULE, canada=canada.SOURCE_PAGE, features=rows)
    atlas["polity"] = polity.bake(atlas)
    return atlas


def validate(atlas):
    assert (atlas["version"], atlas["first"], atlas["until"]) == (4, FIRST, LAST)
    polity.validate(atlas)
    states.validate(atlas["states"])
    records = {row["id"]: row for row in atlas["features"]}
    assert len(records) == len(atlas["features"])
    events = []
    for row in records.values():
        assert row["name"] and row["zh"] and row["source"].startswith(("http://", "https://"))
        g = shape(row["geometry"])
        assert g.geom_type in ("Polygon", "MultiPolygon", "Point", "LineString", "MultiLineString")
        assert not g.is_empty and g.is_valid, row["id"]
        w, s, e, n = g.bounds
        assert -180 <= w <= e <= 180 and -5 <= s <= n <= 90, (row["id"], g.bounds)
        if row["kind"] != "us":
            assert date.fromisoformat(row["start"]) < date.fromisoformat(row["until"])
            continue
        dates = [entry["date"] for entry in row["events"]]
        assert dates == sorted(set(dates)) and dates
        for entry in row["events"]:
            assert date.fromisoformat(entry["date"]).year in range(1784, 1895)
            assert entry["sources"] and entry["kind"] in {"cession","reserve","unratified","record","agreement","taking","statute","opening"}
            events.append(entry)
    assert sum(len(e["slots"]) for e in events) == 1160
    assert sum(r["kind"] == "us" for r in records.values()) == 726
    assert Counter(e["kind"] for e in events) == dict(
        opening=1, record=432, cession=418, reserve=274, unratified=35, statute=1, agreement=2, taking=2)
    assert all(e["date"] < e["until"] for e in events if e.get("until"))
    assert sum(r["kind"] == "treaty_extent" for r in records.values()) == 8
    assert any(r["name"].startswith("Great Sioux Reservation · Article II") and
               sh.contains_xy(shape(r["geometry"]), -103.45, 44) for r in records.values())
    assert sum(r["kind"] == "treaty" for r in records.values()) == 39
    def action(key, day):
        return next((e["kind"] for e in records[key]["events"] if e["date"] == day), None)
    assert action("R699", "1890-02-10") == "opening"
    assert action("R1","1784-10-22") == action("R11","1795-08-03") == "cession"
    assert action("R259","1842-03-17") == action("R261","1842-10-04") == "cession"
    assert action("R273","1851-03-19") == "unratified"
    assert action("R455","1864-05-07") == "cession"  # first date column missing
    assert action("R449","1864-05-05") == "reserve" and action("R449","1878-06-18") == "cession"
    assert action("R597","1868-04-29") != "cession" and action("R597","1876-09-26") == "agreement"
    assert action("R597","1877-02-28") == action("R598","1877-02-28") == "taking"
    assert action("R96a","1818-09-25") == "cession" and action("R544","1873-03-03") == "statute"
    assert action("R274","1851-03-19") == action("R297","1851-08-22") == "unratified"
    assert len(royce.CALIFORNIA) == 35
    assert sum(r["name"].startswith("Treaty ") for r in records.values()) == 8
    assert sum(r["kind"] == "homeland" for r in records.values()) == 583
    assert sum(r["name"].startswith("Morris ") for r in records.values()) == 29
    assert not any(r["name"].startswith("Upper Canada") for r in records.values())
    five = shape(next(r["geometry"] for r in records.values() if r["name"].startswith("Treaty 5 ")))
    assert sh.contains_xy(five, -97.8, 53.95) and not sh.contains_xy(five, -97.8, 58.5)
    assert sum(r["kind"] == "treaty_site" for r in records.values()) == 14
    assert sum(r["kind"] == "agreement" for r in records.values()) == 4
    assert sum(r["kind"] == "ratification" for r in records.values()) == 4
    assert sum(r["kind"] in ("dispute", "boundary") for r in records.values()) >= 3
    print("Layers", Counter(r["kind"] for r in records.values()))
    print("US actions", Counter(e["kind"] for e in events), len({e["date"] for e in events}), "dates")


# DATA-035. Keep the general viewer independent of the full regional atlas.
FIELD = BUILD / "控制等级场/polity-subdivision.json"


def segments(geom):
    for part in sh.get_parts(geom):
        if part.geom_type == "LineString":
            coords = list(part.coords)
            yield from zip(coords, coords[1:])
        elif part.geom_type in ("MultiLineString", "GeometryCollection"):
            yield from segments(part)


def encode_lines(rows):
    xy = np.asarray(rows, dtype="<f4").reshape(-1, 4)
    return b64encode(xy[np.any(xy[:, :2] != xy[:, 2:], axis=1)].tobytes()).decode("ascii")


def frontier_segments(footprint, pending):
    # Assign the width of the *connected* admitted part to the visible
    # interface. A very thin gap between independently digitised tracts
    # should become visible only when the gap itself can be resolved.
    pieces = sh.get_parts(footprint.difference(pending))
    if not len(pieces):
        return
    line = pending.boundary.intersection(footprint).difference(footprint.boundary)
    rows = list(segments(line))
    if not rows:
        return
    midpoints = sh.points(np.mean(rows, axis=1))
    nearest = sh.STRtree(pieces).nearest(midpoints)
    # 2A/P estimates strip width. Convert local Mercator metres to ground
    # metres, then bucket by powers of two to share unchanged line groups.
    widths = 2 * sh.area(pieces) / sh.length(pieces)
    widths /= np.cosh((sh.get_y(sh.centroid(pieces)) + polity.ORIGIN[1]) / 6378137)
    buckets = np.exp2(np.rint(np.log2(np.maximum(1., widths)))).astype(int)
    for (a, b), idx in zip(rows, nearest, strict=True):
        yield int(buckets[idx]), (a, b) if a < b else (b, a)


def temporary_edges(footprint, claims, start, until):
    """DATA-041. Only the interface between an admitted area and pending land."""
    # An acquisition can expose an adjacent parcel or leave a later claim
    # covering the same place. Remove internal seams before cutting by state.
    cuts = sorted({start, until} | {day for a, b, _ in claims for day in (a, b) if start < day < until})
    active = {}
    groups = defaultdict(list)
    for day in cuts:
        pending = [geom for begin, end, geom in claims if begin <= day < end] if day < until else []
        current = set(frontier_segments(footprint, sh.union_all(pending))) if pending else set()
        # Store each unchanged stroke only once, for its actual lifetime.
        for key in active.keys() - current:
            width, edge = key
            groups[active.pop(key), day, width].append(edge)
        for key in current - active.keys():
            active[key] = day
    for (begin, end, width), rows in sorted(groups.items()):
        encoded = encode_lines(sorted(rows))
        if encoded:
            yield dict(start=begin, until=end, widthMetres=width, edges=encoded)


def northern_claims():
    from history.historical_hre import decode_shape
    from shapely.affinity import translate
    index = json.loads(INDEX.read_bytes())
    rows = index["source"]["northAmerica1775"]["northernClaims"]
    with INDEX.with_name(index["binFile"]).open("rb") as stream:
        for r in rows:
            item = {key: r[key] for key in ("start", "until", "claim")}
            geom = decode_shape(stream, r)
            yield item, translate(geom, -polity.ORIGIN[0], -polity.ORIGIN[1])


def pending_tracts(atlas):
    for item, geometry in polity.parts(atlas):
        if "id" in item:
            yield FIRST, item["until"], sh.transform(shape(geometry), polity.project, interleaved=False)
    # The District of Maine belonged to Massachusetts when the claim
    # began. A temporary edge may thus start inside a state interval.
    for item, geom in atlas["northernClaims"]:
        yield item["start"], item["until"], geom


def clipped_provinces(atlas):
    """Release legal strokes by day and close only the admitted side of a claim."""
    tracts = list(pending_tracts(atlas))
    index = sh.STRtree([geom for _, _, geom in tracts])

    for state in atlas["states"]:
        row = {k: state[k] for k in ("code", "start", "until", "label")}
        start, until = row["start"], row["until"]
        xy = np.frombuffer(b64decode(state["edges"]), dtype="<f4").reshape(-1, 2, 2)
        lines = sh.linestrings(xy.astype(float))
        hits = defaultdict(list)
        for edge, tract in index.query(lines, predicate="intersects").T:
            begin, end, _ = tracts[tract]
            if begin < until and end > start:
                # The northern claims affect the interior and international
                # frontier only. A later loss of an interstate edge would
                # require splitting the dated legal boundary record.
                assert begin <= start, (state["code"], begin, start)
                hits[edge].append(tract)
        by_day = defaultdict(list)
        for i, line in enumerate(lines):
            if i not in hits:
                by_day[start].append(xy[i])
                continue
            # Most recent applicable acquisition wins on overlapping claims.
            # A gap lasts to the end of this state interval if it is never acquired.
            for j in sorted(hits[i], key=lambda k: (tracts[k][1], k), reverse=True):
                _, day, polygon = tracts[j]
                if day < until:
                    by_day[day].extend(segments(line.intersection(polygon)))
                line = line.difference(polygon)
                if line.is_empty:
                    break
            if not line.is_empty:
                by_day[start].extend(segments(line))
        row["edges"] = encode_lines(by_day.pop(start, []))
        row["releases"] = [{"start": day, "edges": encode_lines(rows)}
                           for day, rows in sorted(by_day.items()) if rows]
        footprint = sh.transform(shape(state["geometry"]), polity.project, interleaved=False)
        claims = [tracts[j] for j in sorted(index.query(footprint, predicate="intersects"))
                  if tracts[j][0] < until and tracts[j][1] > start]
        if claims:
            row["temporary"] = list(temporary_edges(footprint, claims, start, until))
        yield row


def check_temporary_edges():
    # One claim overlaps another, a third shares an edge, and all extend
    # beyond the state. Only the advancing front should be drawn.
    first, second, third, last = "1800-01-01", "1801-01-01", "1802-01-01", "1803-01-01"
    footprint = sh.box(0, 0, 10, 10)
    claims = [(first, second, sh.box(3, -1, 6, 11)), (first, second, sh.box(6, -1, 8, 11)),
              (first, third, sh.box(7, -1, 12, 11))]
    groups = list(temporary_edges(footprint, claims, first, last))
    assert [(g["start"], g["until"]) for g in groups] == [(first, second), (second, third)]
    for x, group in zip([3, 7], groups, strict=True):
        xy = np.frombuffer(b64decode(group["edges"]), dtype="<f4").reshape(-1, 2, 2)
        assert sh.union_all(sh.linestrings(xy)).equals(sh.LineString([(x, 0), (x, 10)]))
    assert not list(temporary_edges(footprint, [(first, second, footprint)], first, last))
    narrow = [(first, second, sh.box(-1, -1, 2, 11)), (first, second, sh.box(2.1, -1, 5, 11))]
    lines = list(temporary_edges(footprint, narrow, first, last))
    assert len(lines) == 2 and lines[0]["widthMetres"] < lines[1]["widthMetres"]
    # A version change must retire outstanding lines even if its transfer is later.
    group, = temporary_edges(footprint, [(first, last, claims[2][2])], first, second)
    assert group["until"] == second
    delayed, = temporary_edges(footprint, [(second, third, claims[2][2])], first, last)
    assert (delayed["start"], delayed["until"]) == (second, third)


def early_administration(atlas, index_path):
    """DATA-048. Colonial and confederation jurisdictions confer no statehood."""
    from pyproj import Transformer
    from shapely.affinity import translate
    from north_america.historical_na_union import state, PARIS, USA
    from north_america.historical_na_revolution import DECLARATION, VERMONT, DEWITT, COLONIES
    from north_america.historical_north_america import original

    source = json.loads(index_path.read_bytes())
    if source["source"]["northAmerica1775"]["edition"] < 6:
        raise ValueError("Build the Revolution-era political atlas before its subdivisions")
    first = list(states.ADMISSION)[:13]
    names = {r["code"]: r["label"][3] for r in atlas["states"] if r["code"] in first}
    # Use the treaty-date survey. Trim remote charter claims just as for
    # admitted states, without retroactively partitioning Maine or Virginia.
    mainland = {code: state(code+"_state", states.MAINLAND_DATE.get(code, PARIS)) for code in first}
    vt = state("vt_republic", PARIS)
    back = Transformer.from_crs(3857, 4326, always_xy=True).transform
    tracts = list(pending_tracts(atlas))
    # A military handover of an offshore island changes no internal land
    # stroke. Derive labels from the largest connected controlled component.
    dates = [FIRST, DECLARATION, VERMONT, DEWITT, PARIS, "1784-10-22"]
    x, y = polity.ORIGIN
    with index_path.with_name(source["binFile"]).open("rb") as stream:
        read = original(source, stream)
        for day, end in zip(dates, dates[1:]+[max(states.ADMISSION[c] for c in first)]):
            owner = COLONIES[0] if day < DECLARATION else USA
            held = read(owner, day)
            bounds = translate(held.envelope, -x, -y)
            claims = sh.union_all([g for a, b, g in tracts if a <= day < b and bounds.intersects(g)])
            controlled = held.difference(translate(claims, x, y))
            pieces = dict(mainland)
            if day < VERMONT:
                pieces["ny"] = pieces["ny"].union(vt)
            edges = {code: [] for code in first}
            # Assign each shared edge once. The earlier ratifier takes
            # over the same edge in the ordinary state atlas at admission.
            for i, code in enumerate(first):
                for other in first[i+1:]:
                    line = pieces[code].boundary.intersection(pieces[other].boundary)
                    if line.is_empty:
                        continue
                    owner_code = min((code, other), key=states.ADMISSION.get)
                    local = translate(line.intersection(controlled), -x, -y)
                    edges[owner_code].extend(segments(local))
            for code in first:
                land = pieces[code].intersection(controlled)
                ring = max(sh.get_parts(land), key=lambda g: g.area)
                label = states.label_for(code, names[code], sh.transform(ring, back, interleaved=False))
                if day < DECLARATION:
                    label[4] = "特拉华三县" if code == "de" else states.ZH[code]+"殖民地"
                yield dict(code=code, start=day, until=min(end, states.ADMISSION[code]),
                           label=label, edges=encode_lines(edges[code]), releases=[])


def province_field(atlas, check):
    """DATA-040. The regional renderer needs only timed lines and label rings."""
    target = BUILD / "省份归属场/province-history.json"
    records = list(clipped_provinces(atlas))
    administrations = list(early_administration(atlas, INDEX))
    releases = [r for rec in records for r in rec["releases"]]
    assert releases and all(rec["start"] < r["start"] < rec["until"]
                            for rec in records for r in rec["releases"])
    temporary = [g for r in records for g in r.get("temporary", [])]
    assert temporary and all(r["start"] <= g["start"] < g["until"] <= r["until"]
                             for r in records for g in r.get("temporary", []))
    print("Province field", len(administrations), "civil intervals,", len(records), "state intervals,",
          len(releases), "staged edge groups,",
          len(temporary), "temporary edge groups")
    field = dict(countryCode="USA", origin=atlas["polity"]["origin"],
                 first=FIRST, until=LAST, records=records, administrations=administrations,
                 referenceNames=sorted({r["label"][3] for r in records} |
                                       {"Arizona", "New Mexico", "Oklahoma", "Alaska", "Hawaii", "District of Columbia"}))
    assert len({r["code"] for r in records}) == 45
    if check:
        check_temporary_edges()
        assert json.loads(target.read_bytes()) == field, "Rebuild province-history.json"
        # Check decoded Float32 lines independently. Half a metre covers
        # rounding in the common projected grid, including distant states.
        claims = list(pending_tracts(atlas))
        interior = sh.STRtree([g.buffer(-.5, quad_segs=1) for _, _, g in claims])
        # A change in international title at Paris must not promote
        # still-untransferred land to the controlled colour.
        for lon, lat, date, pending in [
            (-82.40, 34.85, "1777-05-20", False),  # Greenville
            (-83.17, 34.77, "1783-09-03", True),   # retained Cherokee lands
            (-84.39, 33.76, "1783-09-03", True),   # Muscogee lands
            (-79.80, 41.50, "1783-09-03", True),   # upper Allegheny
            (-75.17, 39.95, "1783-09-03", False),  # Philadelphia
        ]:
            point = sh.Point(*polity.project(lon, lat))
            assert any(a <= date < b and geom.contains(point) for a, b, geom in claims) == pending, (
                lon, lat, date)
        for day in [FIRST, "1776-07-04", "1777-05-20", "1783-09-03", "1788-01-02", "1790-05-29"]:
            live = [r for r in administrations+records if r["start"] <= day < r["until"]]
            assert len(live) == len({r["code"] for r in live}) == 13, day
            assert all(r["label"][2] > 0 and r["label"][5] for r in live)
        assert all(r["until"] <= states.ADMISSION[r["code"]] for r in administrations)
        assert sum(bool(r["edges"]) for r in administrations if r["start"] == FIRST) >= 7
        for row in records+administrations:
            for group in [row, *row["releases"], *row.get("temporary", [])]:
                xy = np.frombuffer(b64decode(group["edges"]), dtype="<f4").reshape(-1, 2, 2)
                lines = sh.linestrings(xy.astype(float))
                for edge, tract in interior.query(lines, predicate="intersects").T:
                    begin, end, _ = claims[tract]
                    assert end <= group["start"] or begin >= group.get("until", row["until"]), (
                        row["code"], group["start"], edge, tract)
        return
    with NamedTemporaryFile(dir=target.parent, delete=False) as f:
        path = Path(f.name)
        f.write(json.dumps(field, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode())
    try:
        path.replace(target)
    finally:
        path.unlink(missing_ok=True)


def ordinary_field(atlas, check):
    continued = dict(states=atlas["states"] + list(states.later_frames(encode)), features=atlas["features"],
                     northernClaims=atlas["northernClaims"])
    if check:
        field = json.loads(FIELD.read_bytes())
    else:
        field = dict(owner="United States of America", baseInk="controlled", **polity.bake(continued))
        for row in field["spans"]:
            row["ink"], row["priority"] = ("admitted", 0) if "code" in row else ("claimed", 1)
    assert field["baseInk"] == "controlled"
    assert all((row["ink"], row["priority"]) == (("admitted", 0) if "code" in row else ("claimed", 1))
               for row in field["spans"])
    assert field["owner"] == "United States of America"
    polity.validate(dict(**continued, polity=field))
    spans = [s for s in field["spans"] if "code" in s]
    for code in {s["code"] for s in spans}:
        periods = [(s["start"], s["until"]) for s in spans if s["code"] == code]
        assert periods[-1][1] == "2001-01-01" and all(a[1] == b[0] for a, b in zip(periods, periods[1:])), code
    for day, expected in [("1901-01-01",45),("1907-11-16",46),("1916-01-01",48),
                          ("1959-01-03",49),("1959-08-21",50),("2000-12-31",50)]:
        assert len({s["code"] for s in spans if s["start"] <= day < s["until"]}) == expected, day
    if not check:
        with NamedTemporaryFile(dir=FIELD.parent, delete=False) as f:
            path = Path(f.name)
            f.write(json.dumps(field, allow_nan=False, separators=(",", ":")).encode())
        try:
            path.replace(FIELD)
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--field-only", action="store_true")
    args = parser.parse_args()
    if args.check or args.field_only:
        result = join_atlas(lambda k: json.loads((BUILD/k).read_bytes()))
        if not args.field_only:
            validate(result)
    else:
        result = compile_layers()
        validate(result)
    result["northernClaims"] = list(northern_claims())
    ordinary_field(result, args.check)
    province_field(result, args.check)
    if not args.check and not args.field_only:
        del result['northernClaims']
        timeline = json.loads((BUILD / '省份归属场/province-history.json').read_bytes())
        for name, value in split_atlas(result, timeline).items():
            target = BUILD / name
            target.parent.mkdir(parents=True,exist_ok=True)
            with NamedTemporaryFile(dir=target.parent, delete=False) as f:
                path = Path(f.name)
                f.write(json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode())
            path.replace(target)
