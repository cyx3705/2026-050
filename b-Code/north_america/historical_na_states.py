"""DATA-030. Dated state footprints for the westward-expansion colour scale."""
from base64 import b64encode, b64decode
import numpy as np
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path

import shapefile
import shapely as sh
from shapely.geometry import shape

from north_america.historical_early_us import ARCHIVE, ARCHIVE_SHA256

# Constitutional ratifications for the original thirteen, then dates of
# admission. Newberry starts all thirteen at the Treaty of Paris instead.
ADMISSION = dict(zip(
    "de pa nj ga ct ma md sc nh va ny nc ri vt ky tn oh la in ms il al me mo ar mi fl tx ia wi ca mn or ks wv nv ne co nd sd mt wa id wy ut".split(),
    """1787-12-07 1787-12-12 1787-12-18 1788-01-02 1788-01-09 1788-02-06 1788-04-28
       1788-05-23 1788-06-21 1788-06-25 1788-07-26 1789-11-21 1790-05-29 1791-03-04
       1792-06-01 1796-06-01 1803-03-01 1812-04-30 1816-12-11 1817-12-10 1818-12-03
       1819-12-14 1820-03-15 1821-08-10 1836-06-15 1837-01-26 1845-03-03 1845-12-29
       1846-12-28 1848-05-29 1850-09-09 1858-05-11 1859-02-14 1861-01-29 1863-06-20
       1864-10-31 1867-03-01 1876-08-01 1889-11-02 1889-11-02 1889-11-08 1889-11-11
       1890-07-03 1890-07-10 1896-01-04""".split(), strict=True))
END = "1901-01-01"
# Exclude outlying charter claims (Western Reserve, Yazoo lands, trans-
# Appalachian claims and the disputed New Mexico extension of Texas).
# Keep Massachusetts' District of Maine and Virginia's later West Virginia.
LIMIT = {"ct": "1800-04-28", "ga": "1802-04-24", "nc": "1790-04-02",
         "va": "1792-06-01", "tx": "1850-12-13"}

# The 1792 outline excludes both Kentucky and Alexandria. Use the first
# post-retrocession outline for the western limit only. Intersecting it with
# each dated Virginia record preserves the actual 1791 federal district cut.
MAINLAND_DATE = {**LIMIT, "va": "1846-09-07"}


# DATA-032. Names follow the actual state, including before a later partition.
ZH = dict(zip(ADMISSION, (
    "特拉华 宾夕法尼亚 新泽西 佐治亚 康涅狄格 马萨诸塞 马里兰 南卡罗来纳 新罕布什尔 弗吉尼亚 纽约 北卡罗来纳 罗得岛 "
    "佛蒙特 肯塔基 田纳西 俄亥俄 路易斯安那 印第安纳 密西西比 伊利诺伊 阿拉巴马 缅因 密苏里 阿肯色 密歇根 "
    "佛罗里达 得克萨斯 艾奥瓦 威斯康星 加利福尼亚 明尼苏达 俄勒冈 堪萨斯 西弗吉尼亚 内华达 内布拉斯加 科罗拉多 "
    "北达科他 南达科他 蒙大拿 华盛顿 爱达荷 怀俄明 犹他"
).split(), strict=True))


def label_for(code, name, geom):
    from north_america.historical_na_polity import project, ORIGIN
    # Encode the largest connected footprint in the engine's local byte grid.
    land = sh.transform(max(sh.get_parts(geom), key=lambda g: g.area), project, interleaved=False)
    w, s, e, n = land.bounds
    center = np.array([(w+e)/2, (s+n)/2])
    span = max(e-w, n-s)
    encoded = []
    for ring in sh.get_rings(land.simplify(span/140)):
        local = (sh.get_coordinates(ring)[:-1] - center)/span + .5
        points = np.clip(np.rint(local*255), 0, 255).astype("u1")
        if len(np.unique(points, axis=0)) >= 3:
            encoded.append(b64encode(points.tobytes()).decode("ascii"))
    x, y = center + ORIGIN
    return [round(x), round(y), round(span), name, ZH[code]+"州", ".".join(encoded)]


def province(code, name, geom, perimeter):
    from north_america.historical_na_polity import project
    # Remove the continental perimeter before simplifying. Preserve internal
    # boundaries facing unorganized land, other states and territories alike.
    # Snap both inputs before the overlay. Rounding only during difference
    # leaves hundreds of isolated shoreline fragments in the Great Lakes.
    line = sh.line_merge(sh.difference(sh.set_precision(geom, .00001).boundary, perimeter))
    paths = sh.get_parts(line.simplify(.002))
    xy, index = sh.get_coordinates(paths, return_index=True)
    xy = np.column_stack(project(xy[:, 0], xy[:, 1]))
    edges = np.column_stack((xy[:-1], xy[1:]))[index[1:] == index[:-1]]
    return dict(label=label_for(code, name, geom),
                edges=b64encode(edges.astype("<f4").tobytes()).decode("ascii"))


def state_frames(encode):
    if sha256(Path(ARCHIVE).read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Unexpected Newberry state archive")
    records, names, mainland = [], {}, []
    with shapefile.Reader(ARCHIVE, encoding_errors="replace") as atlas:
        for feature in atlas.iterShapeRecords():
            r = feature.record
            if r.START_DATE.year <= 1900 <= r.END_DATE.year and (r.ID.endswith("_state") or
                    r.ID in ("az_terr", "dc", "it_indianterr", "nm_terr", "ok_terr")):
                mainland.append(sh.make_valid(shape(feature.shape.__geo_interface__), method="structure", keep_collapsed=False))
            if not r.ID.endswith("_state") or r.START_DATE.year > 1900:
                continue
            code = r.ID[:-6]
            names[code] = r.NAME
            start = max(ADMISSION[code], r.START_DATE.isoformat())
            end = min(END, (r.END_DATE + timedelta(days=1)).isoformat())
            if start >= end:
                continue
            g = sh.make_valid(shape(feature.shape.__geo_interface__), method="structure", keep_collapsed=False)
            records.append((code, start, end, g))
    perimeter = sh.union_all(sh.set_precision(mainland, .00001)).boundary
    result = []
    for code, start, end, geometry in records:
        if code in LIMIT and start < LIMIT[code]:
            mask, = (g for key, a, b, g in records if key == code and a <= MAINLAND_DATE[code] < b)
            geometry = sh.intersection(geometry, mask, grid_size=.00001)
            geometry = sh.union_all([p for p in sh.get_parts(geometry) if p.geom_type == "Polygon"])
        result.append(dict(code=code, start=start, until=end, geometry=encode(geometry),
                           **province(code, names[code], geometry, perimeter)))
    validate(result)
    return result


def validate(states):
    assert len(ADMISSION) == len({s["code"] for s in states}) == 45
    for code, day in ADMISSION.items():
        periods = sorted((s["start"], s["until"]) for s in states if s["code"] == code)
        assert periods[0][0] == day and periods[-1][1] == END
        assert all(a[1] == b[0] for a, b in zip(periods, periods[1:]))
    for s in states:
        _, _, span, en, zh, rings = s["label"]
        assert span > 0 and en and zh == ZH[s["code"]]+"州" and rings
        assert all(len(b64decode(r, validate=True)) >= 6 for r in rings.split("."))
        lines = np.frombuffer(b64decode(s["edges"], validate=True), dtype="<f4").reshape(-1, 4)
        assert len(lines) and np.isfinite(lines).all() and np.max(np.abs(lines)) < 5500000
        if s["code"] in ("me","fl","mi","ny","tx") and s["until"] == END:
            _, counts = np.unique(lines.reshape(-1, 2), axis=0, return_counts=True)
            assert (counts == 1).sum() < 40, s["code"]
        g = shape(s["geometry"])
        assert g.is_valid and not g.is_empty and g.geom_type in ("Polygon", "MultiPolygon")
        assert date.fromisoformat(s["start"]) < date.fromisoformat(s["until"])
    def inside(day, x, y):
        return {s["code"] for s in states if s["start"] <= day < s["until"]
                and sh.contains_xy(shape(s["geometry"]), x, y)}
    assert inside("1788-01-02", -81.10, 32.08) == {"ga"}
    assert not inside("1788-01-01", -81.10, 32.08)
    assert not inside("1790-01-01", -86.8, 33.5)
    # DATA-050. A federal district is not an admitted state. Test both banks.
    for point, code in [((-77.0365, 38.8977), "md"), ((-77.046, 38.805), "va"),
                        ((-77.085, 38.89), "va")]:
        assert inside(ADMISSION[code], *point) == {code}
        assert inside("1791-03-29", *point) == {code}
        for day in ("1791-03-30", "1792-06-01", "1846-09-06"):
            assert not inside(day, *point)
        assert inside("1846-09-07", *point) == ({"va"} if code == "va" else set())
    assert not inside("1791-03-29", -84.50, 38.05)  # Lexington, Kentucky
    assert not inside("1803-02-28", -82.99, 39.96)
    assert inside("1803-03-01", -82.99, 39.96) == {"oh"}
    assert inside("1819-12-01", -69.78, 44.32) == {"ma"}
    assert inside("1820-03-15", -69.78, 44.32) == {"me"}
    assert not inside("1849-01-01", -105.94, 35.69)
    assert inside("1850-09-09", -121.49, 38.58) == {"ca"}
    assert inside("1863-06-20", -81.63, 38.35) == {"wv"}
    assert inside("1900-12-31", -111.89, 40.76) == {"ut"}
    assert not inside("1900-12-31", -112.07, 33.45)


def later_frames(encode):
    """DATA-035. Continue state boundaries after the regional show's last day."""
    if sha256(Path(ARCHIVE).read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Unexpected Newberry state archive")
    with shapefile.Reader(ARCHIVE, encoding_errors="replace") as atlas:
        for feature in atlas.iterShapeRecords():
            r = feature.record
            if not r.ID.endswith("_state") or r.END_DATE.year < 1901:
                continue
            yield dict(code=r.ID[:-6], start=max(END, r.START_DATE.isoformat()),
                       until=(r.END_DATE + timedelta(days=1)).isoformat(),
                       geometry=encode(shape(feature.shape.__geo_interface__)))
