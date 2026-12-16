"""DATA-031. Bake projected subdivisions for the polity stencil, preserving holes."""
from base64 import b64encode, b64decode
from hashlib import sha256

import numpy as np
import shapely as sh
from shapely.geometry import shape
from history.historical_land_readings import DATES

ORIGIN = (-10800000, 4800000)

# DATA-031 includes only dated changes in effective U.S. control. These
# features instead document boundaries, uncertain/older tracts, rights,
# allotment/reservation administration, or unratified proposals. Keep every
# source feature and parcel record for research; do not turn it into a new
# U.S.-control span.
NON_TRANSFER = {
    "R3", "R164", "R292", "R317", "R397", "R402", "R412", "R413",
    "R414", "R432", "R435", "R439", "R444", "R447", "R458", "R473",
    "R512", "R513", "R527", "R528", "R529", "R540a", "R553", "R638",
    *(f"R{i}" for i in range(682, 690)),
}


def project(x, y):
    return (6378137 * np.radians(x) - ORIGIN[0],
            6378137 * np.arcsinh(np.tan(np.radians(y))) - ORIGIN[1])


def parts(atlas):
    for s in sorted(atlas["states"], key=lambda s: (s["start"], s["code"])):
        yield dict(code=s["code"], start=s["start"], until=s["until"]), s["geometry"]
    transfers = []
    for feature in atlas["features"]:
        if feature["kind"] != "us" or feature["id"] in NON_TRANSFER:
            continue
        candidates = [event for event in feature["events"]
                      if event["kind"] in ("cession", "taking")]
        if feature["id"] in DATES:
            # R2's 1784 treaty confirms land retained by the United States;
            # R143/R144 use the treaty's effective date rather than the atlas
            # index date. Preserve the event source and parcel unchanged.
            transfers.append((DATES[feature["id"]], feature["id"], feature["geometry"]))
        else:
            transfers.extend((event["date"], feature["id"], feature["geometry"])
                             for event in candidates)
    transfers.sort()
    for day, key, geometry in transfers:
        yield dict(id=key, until=day), geometry


def projected_parts(atlas):
    for item, geometry in parts(atlas):
        yield item, sh.transform(shape(geometry), project, interleaved=False)
    # DATA-045 shares the native coastline and date boundaries with NMHR.
    # A claim has no deed ID: its expiry must not create a parcel transfer.
    for item, geom in atlas.get("northernClaims", ()):
        yield item, geom


def bake(atlas):
    buf = bytearray()
    spans = []
    for item, g in projected_parts(atlas):
        triangles = sh.constrained_delaunay_triangles(g)
        xy = sh.get_coordinates(triangles).reshape(-1, 4, 2)[:, :3]
        spans.append(dict(**item, first=len(buf)//8, count=len(xy)*3))
        buf.extend(xy.astype("<f4").tobytes())
    return dict(origin=ORIGIN, spans=spans, vertices=b64encode(buf).decode("ascii"),
                sha256=sha256(buf).hexdigest())


def validate(atlas):
    field = atlas["polity"]
    buf = b64decode(field["vertices"], validate=True)
    assert sha256(buf).hexdigest() == field["sha256"]
    assert tuple(field["origin"]) == ORIGIN
    points = np.frombuffer(buf, dtype="<f4").reshape(-1, 2).astype(float)
    assert np.isfinite(points).all()
    offset = 0
    for span, (item, g) in zip(field["spans"], projected_parts(atlas), strict=True):
        assert all(span[k] == v for k, v in item.items())
        assert span["first"] == offset and span["count"] > 0 and span["count"] % 3 == 0
        end = offset + span["count"]
        a, b, c = points[offset:end].reshape(-1, 3, 2).transpose(1, 0, 2)
        u, v = b-a, c-a
        area = abs(u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]).sum() / 2
        # Float32 positions relative to the common origin, within 0.25 m per axis.
        assert abs(area-g.area) <= g.length * .4, (item, area, g.area)
        offset = end
    assert offset == len(points)
    parcel_spans = {span["id"]: span for span in field["spans"] if "id" in span}
    assert not (NON_TRANSFER & parcel_spans.keys())
    for key, day in DATES.items():
        assert parcel_spans[key]["until"] == day
    assert len(parcel_spans) == 388
    print("Polity field", len(field["spans"]), "spans,", len(points)//3, "triangles")
