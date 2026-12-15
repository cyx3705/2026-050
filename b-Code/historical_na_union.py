"""DATA-027. Dated eastern, Mississippi basin and federal layers for the atlas."""
from datetime import date
from functools import cache

import numpy as np
import shapefile
import shapely as sh
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform

from historical_early_us import ARCHIVE, USA
from historical_hre import polygonal

FIRST, LAST = "1775-01-01", "1901-01-01"
PARIS, CONVENTION = "1783-09-03", "1818-10-20"
PROJECT = Transformer.from_crs(4269, 3857, always_xy=True).transform
FEDERAL = (USA, "美国")
WEST = ("Spanish West Florida", "西佛罗里达（西班牙）")
BRITISH = ("British West Florida", "英属西佛罗里达")
SPANISH = ("Spanish Louisiana", "西属路易斯安那")
FRENCH = ("French Louisiana", "法属路易斯安那")


def window(w, s, e, n):
    return sh.box(*PROJECT(w, s), *PROJECT(e, n))


def cut(a, b):
    return polygonal(a.intersection(b))


def minus(a, b):
    return polygonal(a.difference(b))


@cache
def state(feature, when):
    day = date.fromisoformat(when)
    with shapefile.Reader(ARCHIVE, encoding_errors="replace") as src:
        row, = (e for e in src.iterShapeRecords() if e.record.ID == feature
                and e.record.START_DATE <= day <= e.record.END_DATE)
        return transform(PROJECT, polygonal(sh.make_valid(shape(row.shape.__geo_interface__))))


def chain(geom, start, stop):
    # Control points identify vertices in the checked archives, never replace them.
    mainland = max(sh.get_parts(geom), key=lambda g: g.area)
    coords = sh.get_coordinates(sh.orient_polygons(mainland, exterior_cw=True).exterior)[:-1]
    def index(point):
        distances = np.linalg.norm(coords - PROJECT(*point), axis=1)
        i = int(np.argmin(distances))
        if distances[i] > 1:
            raise ValueError(f"Missing Newberry boundary vertex {point}")
        return i
    i, j = index(start), index(stop)
    return coords[np.arange(i, j + 1 if j >= i else j + 1 + len(coords)) % len(coords)].tolist()


def florida_masks(old):
    """Keep the inland Newberry chains. Close the masks offshore before cutting land."""
    import hashlib
    from pathlib import Path
    import historical_east_florida as fl
    import historical_louisiana as la

    for archive, digest in [(fl.ARCHIVE, fl.ARCHIVE_SHA256), (la.COUNTIES_ARCHIVE, la.COUNTIES_SHA256)]:
        if hashlib.sha256(Path(archive).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected Newberry county archive {archive}")

    layer = f"{fl.ARCHIVE}/{fl.ARCHIVE_LAYER}"
    johns = la.atlas_geometry(layer, "fls_stjohns", fl.COUNTY_OUTLINES)
    escambia = la.atlas_geometry(layer, "fls_escambia", fl.COUNTY_OUTLINES)
    west = la.atlas_geometry(la.COUNTIES_ARCHIVE, "swf_part", date(1805, 4, 10))
    suwannee = (-83.117853, 29.317201)
    georgia = (-82.689271, 30.597718)
    perdido = (-87.598929, 30.997458)
    st_marys = (-81.426805, 30.699511)
    pearl = (-89.579865, 30.186975)
    division = chain(johns, suwannee, georgia)
    river = chain(west, perdido, (-87.515275, 30.302485))
    historic_mobile = old(WEST[0], "1811-01-01")
    mobile = chain(historic_mobile, pearl, perdido)
    # Retain the treaty-adjusted northern edge and the 1812 Pearl River cut.
    # Extend across barrier islands at the Newberry Perdido boundary.
    south = PROJECT(-87.518325, 30.280436)
    gulf = PROJECT(-83.6, 28)
    east = sh.Polygon(division[:-1] + chain(johns, georgia, st_marys) +
                      [PROJECT(-79, 30.70), PROJECT(-79, 24), PROJECT(-83.6, 24), gulf])
    pensacola = sh.Polygon(river[:0:-1] + chain(escambia, perdido, georgia) +
                           division[-2::-1] + [gulf, PROJECT(-87.518325, 28), south])
    mobile = sh.Polygon(mobile[:-1] + river + [south, PROJECT(-87.518325, 30.10),
                                               PROJECT(-89.35, 30.10), PROJECT(-89.55, 30.16)])
    # The Pearl River loops around a detached part of Mobile. A mainland
    # chain alone leaves it inside a Baton Rouge hole. Restore only complete
    # holes confirmed by both the district record and the Newberry claim.
    baton = old("Republic of West Florida", "1810-10-01")
    pockets = [sh.Polygon(ring) for part in sh.get_parts(baton) for ring in part.interiors]
    mobile = sh.union_all([mobile, *(p for p in pockets if historic_mobile.covers(p) and west.covers(p))])
    for mask in [east, pensacola, mobile]:
        if not mask.is_valid:
            raise ValueError(sh.is_valid_reason(mask))
    return east, pensacola, mobile


def eastern(core, old, emit):
    """Partition once, then replay transfers of the same land without year-boundary jumps."""
    def sequence(geom, *steps):
        for (start, owner), (until, _) in zip(steps, (*steps[1:], (LAST, None))):
            emit(*owner, geom, start, until)

    rest = core

    def take(mask):
        nonlocal rest
        part = cut(rest, mask)
        rest = minus(rest, mask)
        return part

    # Natchez introduces junctions even after its transfer to the US.
    # Node the opposite edges too, before rounding either side to Float32.
    natchez_mask = cut(state("ms_state", "1861-01-01"), window(-92, 31, -88, 32 + 28 / 60))

    def noded(mask):
        if not mask.intersects(natchez_mask):
            return mask
        return sh.union_all([cut(mask, natchez_mask), minus(mask, natchez_mask)])

    east, pensacola, mobile = (take(noded(mask)) for mask in florida_masks(old))
    baton = take(noded(old("Republic of West Florida", "1810-10-01")))
    sequence(east, (FIRST, ("British East Florida", "英属东佛罗里达")),
             ("1784-07-12", ("Spanish East Florida", "东佛罗里达（西班牙）")), ("1821-07-10", FEDERAL))
    sequence(pensacola, (FIRST, BRITISH), ("1781-05-09", WEST), ("1821-07-17", FEDERAL))
    sequence(mobile, (FIRST, BRITISH), ("1780-03-14", WEST), ("1813-04-15", FEDERAL))
    sequence(baton, (FIRST, BRITISH), ("1779-09-21", WEST),
             ("1810-09-26", ("Republic of West Florida", "西佛罗里达共和国")), ("1810-12-10", FEDERAL))

    # The atlas' unsettled drainage divide is distinct from the Louisiana sale.
    red = take(state("ub_area", "1810-01-01"))
    sequence(red, (FIRST, ("Red River basin", "红河流域（界线未定）")), (CONVENTION, FEDERAL))
    # Use the Mississippi and the 1783 treaty outline to divide the remaining
    # area. The Atlantic seaboard outside the atlas coastline belongs with the east.
    treaty = old(USA, "1792-01-01")
    purchase = take(minus(window(-130, 20, -88.7, 52), treaty).intersection(
        sh.union_all([state("la_purchase", "1803-10-21"), window(-130, 20, -94, 52), window(-94, 28, -89, 30.15)])))
    lower = cut(purchase, window(-130, 20, -80, 33))
    sequence(lower, (FIRST, SPANISH), ("1803-11-30", FRENCH), ("1803-12-20", FEDERAL))
    sequence(minus(purchase, lower), (FIRST, SPANISH), ("1804-03-09", FRENCH), ("1804-03-10", FEDERAL))

    # Natchez is represented by the Mississippi portion of the disputed
    # 31°–32°28′ strip. The 1795 treaty and withdrawal were separate events.
    natchez = take(natchez_mask)
    sequence(natchez, (FIRST, BRITISH), ("1779-09-21", WEST), ("1798-03-30", FEDERAL))
    colonies = ("Thirteen Colonies", "英属十三殖民地")
    vermont = take(old("Vermont Republic", "1785-01-01"))
    sequence(vermont, (FIRST, colonies), ("1776-07-04", FEDERAL),
             ("1777-01-15", ("Vermont Republic", "佛蒙特共和国")), ("1791-03-04", FEDERAL))
    six = take(old("Haudenosaunee", "1775-01-01"))
    sequence(six, (FIRST, ("Haudenosaunee", "豪德诺索尼联盟")), ("1784-10-22", FEDERAL))
    # Reuse the Revolution-era evidence, including changes in 1778, 1780 and
    # 1781. Its western fringe is an estimate, not a surveyed military front.
    transitions = {}
    for start, until, year in [(FIRST, "1776-07-04", 1776), ("1776-07-04", "1778-01-01", 1776),
                               ("1778-01-01", "1780-01-01", 1778), ("1780-01-01", "1781-01-01", 1780),
                               ("1781-01-01", PARIS, 1781)]:
        if year not in transitions:
            edge = old(USA, f"{year}-01-01")
            transitions[year] = cut(rest, edge), minus(rest, edge)
        coast, interior = transitions[year]
        emit(*(colonies if start == FIRST else FEDERAL), coast, start, until)
        emit("British interior claims", "内陆原住民地区（英国声索）", interior, start, until)
    emit(*FEDERAL, rest, PARIS, LAST)


# Secession votes (not the day on which federal forces left each locality).
SECESSION = {"sc": "1860-12-20", "ms": "1861-01-09", "fl": "1861-01-10",
             "al": "1861-01-11", "ga": "1861-01-19", "la": "1861-01-26",
             "tx": "1861-02-01", "va": "1861-04-17", "ar": "1861-05-06",
             "nc": "1861-05-20", "tn": "1861-06-08"}


# Shared mainland endpoints between neighbouring Newberry state outlines.
# Each chain runs clockwise from the Gulf or Atlantic to the next estuary.
SEABOARD = ("tx", "la", "ms", "al", "fl", "ga", "sc", "nc", "va")
OUTLETS = [
    ((-106.528554, 31.783913), (-106.528654, 31.781813), (-107, 23)),
    ((-93.837977, 29.690625), (-93.84, 28)),
    ((-89.581360, 30.186903), (-89.55, 30.16), (-89.35, 30.10), (-89.1, 30.05)),
    ((-88.395954, 30.386580), (-88.39, 30.05)),
    ((-87.429843, 30.488290), (-87.40, 30.445), (-87.45, 30.39), (-87.52, 30.30), (-87.518325, 29)),
    ((-81.499819, 30.724469), (-81.46, 30.695), (-81.4268, 30.70), (-79, 30.70)),
    ((-80.909452, 32.047050), (-80.5, 31.8)),
    ((-78.559373, 33.866943), (-78, 33.4)),
    ((-76.034753, 36.550661), (-74, 36.55)),
    # Follow the open channel beyond the shared Maryland / Virginia bank.
    ((-77.016345, 38.340700), (-76.998, 38.343), (-76.91, 38.268), (-76.88, 38.233),
     (-76.79, 38.205), (-76.62, 38.20), (-76.51, 38.055), (-76.43, 38.01),
     (-76.20, 37.97), (-76.1, 37.89)),
]


def coastal_state(code, geometry):
    if code not in SEABOARD:
        return geometry
    i = SEABOARD.index(code)
    left, right = OUTLETS[i:i + 2]
    inland = chain(geometry, left[0], right[0])
    offshore = {"tx": [(-93.84, 23)], "la": [(-88.7, 30.05), (-88.7, 28)],
                "fl": [(-79, 23), (-87.52, 23)], "nc": [(-74, 33.4)],
                "va": [(-76.1, 37.0), (-74, 37.0)]}
    path = [*right[1:], *offshore.get(code, []), *left[:0:-1]]
    mask = sh.Polygon(inland + [PROJECT(*point) for point in path])
    if not mask.is_valid:
        raise ValueError((code, sh.is_valid_reason(mask)))
    if code == "va":
        # Chesapeake separates the Delmarva peninsula from the Potomac.
        # Keep its surveyed northern limit with Maryland.
        shore = sorted(sh.get_parts(geometry), key=lambda g: -g.area)
        creek = chain(shore[1], (-75.645660, 37.964518), (-75.377687, 38.015185))
        barrier = chain(shore[2], (-75.250645, 38.026637), (-75.242268, 38.027217))
        bay = [(-74, 38.027217), (-74, 37), (-76.1, 37), (-76.1, 37.89), (-75.85, 37.91),
               (-75.76, 37.946), (-75.708, 37.955), (-75.68, 37.951), (-75.653, 37.955)]
        peninsula = sh.Polygon(creek + barrier + [PROJECT(*point) for point in bay])
        mask = sh.union_all([mask, peninsula])
    return mask


def districts():
    """Return exclusions to apply only to the federal geometry."""
    masks = []
    for day, end in zip(["1824-05-26", "1828-05-06", "1890-05-02", "1893-08-19"],
                        ["1828-05-06", "1890-05-02", "1893-08-19", LAST]):
        masks.append((day, end, state("it_indianterr", day), ("Indian Territory", "印第安领地（美国）")))
    for code, day in SECESSION.items():
        changes = [day]
        if code == "va":
            changes.extend(["1863-06-20", "1863-08-05", "1863-11-02"])
        for start, stop in zip(changes, [*changes[1:], "1865-06-02"]):
            masks.append((start, stop, coastal_state(code, state(code + "_state", start)), None))
    # Once both states have joined, cover the obsolete offshore division
    # through Currituck Sound. Its intersection must not split a coastal edge.
    masks.append((SECESSION["nc"], "1865-06-02", window(-76.05, 36.54, -75.7, 36.56), None))
    return masks
