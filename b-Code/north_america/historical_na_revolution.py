"""DATA-048. Revolution-era claim limits and documented island occupations."""
from project_paths import PROJECT_ROOT
from bisect import bisect_right
from contextlib import closing
from functools import cache
import json
from storage.field_sources import BuildPath, native_array
import sqlite3

import numpy as np
import shapely as sh
from shapely.ops import substring, transform

from north_america.historical_na_royce import outlines
from north_america.historical_na_union import FIRST, PARIS, PROJECT, FEDERAL, cut, minus, state, window

REJOIN = "1784-10-22"
DECLARATION = "1776-07-04"
DEWITT = "1777-05-20"
VERMONT = "1777-01-15"
COLONIES = ("Thirteen Colonies", "英属十三殖民地")
BRITISH = ("British occupation in the Northeast", "英军占领区（东北沿海）")
# Use a component of the common shoreline, never the bounding box of the city.
# Dates are island-level changes. See 北美考据-独立战争.md for the different
# dates of entry into Manhattan and the loss of the last Continental post.
ISLANDS = (
    ((-74.16, 40.58), "1776-07-02", "1783-12-01"),  # Staten Island
    ((-73.58, 40.72), "1776-08-30", "1783-11-25"),  # Long Island / Brooklyn
    ((-73.97, 40.77), "1776-11-16", "1783-11-25"),  # Manhattan
    ((-71.30, 41.52), "1776-12-08", "1779-10-25"),  # Aquidneck / Newport
)


def river_lines():
    water = BuildPath(PROJECT_ROOT) / "b-Data/水系场"
    catalog = json.loads((water / "water-lines.json").read_bytes())
    info = catalog["waterField"]["riverNames"]
    tiles = sorted(catalog["tiles"], key=lambda t: t["offset"])
    starts = [t["offset"] for t in tiles]
    data = native_array(water / "water-lines.bin", "<f4", "r").reshape(-1, 6)
    lookup = (water.parent / "catalog.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(lookup, uri=True)) as db:
        if dict(db.execute("SELECT key,value FROM metadata"))["linesSha256"] != catalog["sha256"]:
            raise ValueError("Mismatched water line index")
        for relation in (2191462, 2191461, 6659743, 3339284):
            runs = db.execute("""SELECT start,count FROM members JOIN runs USING(way_id)
                               WHERE relation_id=? AND role='main_stream' AND overview=0""", (relation,))
            parts = []
            for start, count in runs:
                tile = tiles[bisect_right(starts, start)-1]
                assert start + count <= tile["offset"] + tile["count"]
                points = data[start:start+count, :4].reshape(-1, 2, 2) + tile["origin"]
                parts.extend(points)
            yield sh.line_merge(sh.multilinestrings(sh.linestrings(parts)))


def six_nations():
    # The 1768 description stops at the Oneida Carry. The Oneida waterway
    # closes the mapped core to the lake, not a treaty line across the lake.
    oswego, oneida, unadilla, susquehanna = river_lines()
    susquehanna = max(sh.get_parts(susquehanna), key=lambda part: part.length)
    if any(p.geom_type != "LineString" for p in (oswego, oneida, unadilla)):
        raise ValueError("Broken river path at the Oneida Carry")

    def toward(line, target):
        coords = list(line.coords)
        return coords if sh.Point(coords[-1]).distance(sh.Point(*PROJECT(*target))) < 2500 else coords[::-1]

    lake = toward(oswego, (-76.28, 43.20)) + toward(oneida, (-76.13, 43.24))[1:]
    unadilla = sh.LineString(toward(unadilla, (-75.41, 42.316)))
    fork = sh.Point(*PROJECT(-75.25, 42.84))
    lower = substring(unadilla, unadilla.project(fork), unadilla.length)
    mouth = sh.Point(lower.coords[-1])
    if susquehanna.distance(mouth) > 200:
        raise ValueError("Check the Unadilla confluence")
    reach = substring(susquehanna, susquehanna.project(mouth),
                      susquehanna.project(sh.Point(*PROJECT(-76.27, 42.1))))
    # Oswego River, Oneida Lake, Wood Creek and the Oneida Carry. South
    # through the west branch to the Susquehanna and Owego. Rivers that
    # cross the 42nd parallel are clipped by the Newberry New York outline.
    carry = [(-75.9, 43.21), (-75.73, 43.16), (-75.58, 43.19),
             (-75.48, 43.22), (-75.30, 42.95)]
    path = lake + [PROJECT(*p) for p in carry] + list(lower.coords) + list(reach.coords)
    mask = sh.Polygon(path + [PROJECT(-76.5, 41.91), PROJECT(-80.2, 41.9),
                              PROJECT(-80.2, 43.8), PROJECT(-76.55, 43.8)])
    if not mask.is_valid:
        raise ValueError(sh.is_valid_reason(mask))
    return cut(mask, state("ny_state", PARIS))


def pickens():
    # Tie the 1766/67 line to the surviving Abbeville–Anderson,
    # Greenville–Laurens and Greenville–Spartanburg survey. The open
    # ends fall beyond the Savannah and the NC boundary respectively.
    path = [(-83.14, 33.90), (-82.746, 34.211), (-82.389, 34.477),
            (-82.311, 34.531), (-82.236, 34.582), (-82.146, 34.685),
            (-82.226, 34.874), (-82.217, 35.05), (-82.22, 35.3),
            (-84, 35.3), (-84, 33.9)]
    return cut(sh.Polygon([PROJECT(*p) for p in path]), state("sc_state", PARIS))


@cache
def native_land():
    # Retrospective evidence for the extent of retained lands only. Never
    # assign a later cession date to the Revolution, or treat language
    # areas as political jurisdictions.
    rows = dict(outlines())

    def tract(keys):
        return transform(PROJECT, sh.union_all([rows[k] for k in keys.split()]))

    sc = state("sc_state", PARIS)
    retained = tract("76 103")
    upcountry = minus(pickens(), retained)
    cherokee = sh.union_all([retained, tract("8 42 52 57 83 84 101 102 203")])
    creek = minus(tract("7 44 60 75 92 93 116 127 131 141 172"), sc)
    return six_nations(), tract("1"), upcountry, cherokee, creek


def partition(land, original, emit):
    """Cut every contested piece once. Transfer exactly that piece on its date."""
    def take(mask):
        nonlocal land
        item = cut(land, mask)
        land = minus(land, mask)
        return item

    def atlantic(area, start, until):
        if start < DECLARATION:
            emit(*COLONIES, area, start, min(until, DECLARATION))
        if until > DECLARATION:
            emit(*FEDERAL, area, max(start, DECLARATION), until)

    for (x, y), start, until in ISLANDS:
        island, = (p for p in sh.get_parts(land) if p.contains(sh.Point(*PROJECT(x, y))))
        assert 5e7 < island.area < 7e9
        land = minus(land, island)
        atlantic(island, FIRST, start)
        emit(*BRITISH, island, start, until)
        emit(*FEDERAL, island, until, REJOIN)

    six, purchase, upcountry, cherokee, creek = native_land()
    home = take(six)
    emit("Haudenosaunee", "豪德诺索尼联盟", home, FIRST, REJOIN)
    # Paris changes the interstate claim layer only. The subdivision
    # stencil keeps unceded tracts in the claimed class after that date.
    after_paris = land
    grant = take(upcountry)
    emit("Cherokee country", "切罗基人地区（约）", grant, FIRST, DEWITT)
    emit(*FEDERAL, grant, DEWITT, PARIS)
    emit("Cherokee country", "切罗基人地区（约）", take(cherokee), FIRST, PARIS)
    emit("Muscogee country", "穆斯科吉人地区（约）", take(creek), FIRST, PARIS)
    emit("Upper Allegheny country", "阿勒格尼上游原住民地区", take(purchase), FIRST, PARIS)
    # Use the same coast throughout the war. Preserve the 1776 estimate
    # only on unsurveyed margins. Anchor the Ohio bank to the Virginia
    # outline before West Virginia separated, and PA to the last purchase.
    settled = sh.union_all([original(FEDERAL[0], "1776-01-01"), state("pa_state", PARIS),
                            state("va_state", "1792-06-01"), window(-75, 37.7, -65, 49)])
    atlantic(take(settled), FIRST, PARIS)
    emit("British interior claims", "内陆原住民地区（英国声索）", land, FIRST, PARIS)
    emit(*FEDERAL, after_paris, PARIS, REJOIN)
