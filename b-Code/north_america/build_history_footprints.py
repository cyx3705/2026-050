"""Build camera outlines and exact acquisition/loss meshes for DATA-037."""

from project_paths import PROJECT_ROOT
import argparse
from base64 import b64decode, b64encode
from datetime import date
from concurrent.futures import ThreadPoolExecutor
import json
from storage.field_sources import BuildPath

import numpy as np
import shapely
from shapely.geometry import box
from pyproj import Geod, Transformer

ROOT = PROJECT_ROOT
from history.historical_hre import iter_shape_parts, polygonal
from history.historical_modern_frontiers import date_range

INDEX = BuildPath(ROOT) / "b-Data" / "政权场" / "history-regions.json"
OUTPUT = BuildPath(ROOT) / "b-Data" / "政权属性场" / "history-footprints.json"
NORTH_AMERICA = BuildPath(ROOT) / "b-Data" / "政权属性场" / "north-america-history.json"
FIRST = date(1775, 1, 1)
UNTIL = date(1901, 1, 1)
# The lower 48 mainland, DC, and nearby coastal islands; excludes Alaska and
# offshore US possessions. Historical claims inside these bounds are retained.
# Additional countries can keep several mainland/island groups. Distant
# territories are never inferred from the largest polygon of an archipelago.
HOMES = {
    "USA": ("United States of America", [(-126.0, 23.0, -66.0, 50.0), (-134.0, 42.0, -108.0, 54.7)]),
}
TO_MERC = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True).transform
FROM_MERC = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True).transform
GEOD = Geod(ellps="WGS84")


def points(geometry):
    if geometry.is_empty:
        return []
    hull = geometry.convex_hull
    if hull.geom_type == "Point":
        coords = [hull.coords[0]]
    elif hull.geom_type == "LineString":
        coords = list(hull.coords)
    else:
        coords = list(hull.exterior.coords)[:-1]
    result = []
    for lon, lat in shapely.transform(
        hull if hull.geom_type == "Point" else shapely.LineString(coords), FROM_MERC, interleaved=False
    ).coords:
        pair = [round(float(lon), 4), round(float(lat), 4)]
        if not result or pair != result[-1]:
            result.append(pair)
    return result


def acquisition_points(gain):
    """Keep DATA-036's filtered convex-hull camera hint; meshes stay exact."""
    parts = [part for part in shapely.get_parts(gain)
             if part.geom_type == "Polygon" and part.area >= 400_000_000]
    if not parts:
        return []
    largest = max(part.area for part in parts)
    parts = [part for part in parts if part.area >= max(400_000_000, largest * 0.01)]
    return points(shapely.union_all(parts))


def mesh(geometry, origin):
    """Triangulate every polygon component without dropping small components."""
    triangles = []
    for part in shapely.get_parts(geometry):
        if part.geom_type != "Polygon" or part.is_empty or part.area <= 0:
            continue
        result = shapely.constrained_delaunay_triangles(part)
        coords = shapely.get_coordinates(result).reshape(-1, 4, 2)[:, :3]
        if len(coords):
            coords -= np.asarray(origin, dtype=np.float64)
            triangles.append(coords.astype("<f4", copy=False).reshape(-1, 2))
    if not triangles:
        return ""
    return b64encode(np.concatenate(triangles).tobytes()).decode("ascii")


def area_km2(geometry):
    """Return ellipsoidal area, avoiding Web Mercator's latitude distortion."""
    if geometry.is_empty:
        return 0.0
    geographic = shapely.transform(geometry, FROM_MERC, interleaved=False)
    area = 0.0
    for part in shapely.get_parts(geographic):
        if part.geom_type == "Polygon":
            area += abs(GEOD.geometry_area_perimeter(part)[0])
    return round(area / 1_000_000, 3)


def clip_mainland_record(stream, record, clip):
    """Read only polygon parts whose stored bounds reach the mainland window."""
    parts = list(iter_shape_parts(stream, record, bounds=clip.bounds))
    if not parts:
        return shapely.GeometryCollection()
    # Keep source vertices exact: simplifying snapshots before differencing
    # creates false coastal gains/losses that render as white fringe flashes.
    clipped = [part.intersection(clip) for part in parts if not part.is_empty]
    if not clipped:
        return shapely.GeometryCollection()
    return polygonal(shapely.union_all(clipped))


def build():
    manifest = json.loads(INDEX.read_bytes())
    return {iso: country_periods(manifest, name, windows)
            for iso, (name, windows) in HOMES.items()}


def country_periods(manifest, name, windows):
    # DATA-027 may be attached after an older overlay's baseIndex. Read the
    # current active index so later North America overlays remain authoritative.
    rectangles = [shapely.transform(box(*window), TO_MERC, interleaved=False)
                  for window in windows]
    clip = rectangles[0] if len(rectangles) == 1 else shapely.union_all(rectangles)
    # The Oregon window reaches islands of Alaska. Use it only while
    # the US polity includes an unresolved Oregon claim.
    oregon = []
    if name == HOMES["USA"][0]:
        oregon = [(date.fromisoformat(c["start"]), date.fromisoformat(c["until"]))
                  for c in manifest["source"]["northAmerica1775"]["northernClaims"]
                  if c["claim"] in ("rush", "calhoun", "polk")]
    polities = manifest["polities"]
    indices = {i for i, polity in enumerate(polities)
                   if polity["id"] == name}
    records = [r for r in manifest["records"]
               if r["polityIndex"] in indices and r["toYear"] >= FIRST.year
               and r["fromYear"] < UNTIL.year]
    boundaries = {FIRST, UNTIL}
    dated = []
    for row in records:
        start, end = date_range(row)
        start, end = max(FIRST, start), min(UNTIL, end)
        if start < end:
            dated.append((start, end, row))
            boundaries.update((start, end))

    with NORTH_AMERICA.open("rb") as stream:
        origin = json.load(stream)["polity"]["origin"]
    def snapshot(period):
        start, end = period
        active = [row for first, last, row in dated if first <= start < last]
        window = clip if not oregon or any(a <= start < b for a, b in oregon) else rectangles[0]
        with (INDEX.parent / manifest["binFile"]).open("rb") as stream:
            shapes = [clip_mainland_record(stream, row, window) for row in active]
        current = shapely.union_all(shapes)
        if not current.is_valid:
            current = shapely.make_valid(current)
        return start, end, current

    def changes(pair):
        previous, (start, end, current) = pair
        gain = current if previous is None else current.difference(previous)
        loss = shapely.GeometryCollection() if previous is None else previous.difference(current)
        return {
            "start": start.isoformat(),
            "until": end.isoformat(),
            "outline": points(current),
            "gain": acquisition_points(gain),
            "gainKm2": area_km2(gain),
            "mesh": mesh(gain, origin),
            "lossMesh": mesh(loss, origin),
        }

    # Each reader has its own file position. Keep the timeline ordered
    # when comparing successive, differently clipped polity snapshots.
    days = sorted(boundaries)
    with ThreadPoolExecutor(max_workers=4) as pool:
        previous = None
        pairs = []
        for period in pool.map(snapshot, zip(days, days[1:])):
            if not period[2].is_empty:
                pairs.append((previous, period))
            previous = period[2]
        return list(pool.map(changes, pairs))


def validate(value):
    if set(value) != set(HOMES):
        raise ValueError("Missing country footprint")
    for iso, records in value.items():
        if not isinstance(records, list) or not records:
            raise ValueError("Expected a dated footprint for " + iso)
        validate_periods(records, HOMES[iso][1])
        if iso == "USA":
            alaska = next(r for r in records if r["start"] == "1867-10-18")
            if alaska["mesh"] or alaska["lossMesh"]:
                raise ValueError("The Alaska transfer cannot change the mainland footprint")


def validate_periods(records, windows):
    prior_end = None
    for item in records:
        if set(item) != {"start", "until", "outline", "gain", "gainKm2", "mesh", "lossMesh"}:
            raise ValueError("Unexpected footprint fields")
        if not isinstance(item["gainKm2"], (int, float)) or item["gainKm2"] < 0:
            raise ValueError("Invalid gain area")
        for key in ("mesh", "lossMesh"):
            encoded = item[key]
            if not isinstance(encoded, str):
                raise ValueError(f"Invalid {key} value")
            if encoded:
                try:
                    raw = b64decode(encoded, validate=True)
                except Exception as exc:
                    raise ValueError(f"Invalid {key} base64") from exc
                if len(raw) == 0 or len(raw) % 24:
                    raise ValueError(f"Invalid {key} triangle byte length")
                coords = np.frombuffer(raw, dtype="<f4")
                if not np.isfinite(coords).all():
                    raise ValueError(f"Non-finite {key} coordinates")
                # Float32 quantization can collapse sub-metre slivers at this
                # continental coordinate scale; retain their listed vertices
                # rather than silently filtering any small source component.
        start, end = date.fromisoformat(item["start"]), date.fromisoformat(item["until"])
        if start >= end or end > UNTIL or (prior_end and start != prior_end):
            raise ValueError(f"Invalid or overlapping date interval: {item['start']}")
        prior_end = end
        for key in ("outline", "gain"):
            coords = item[key]
            if not isinstance(coords, list) or any(
                not isinstance(p, list) or len(p) != 2
                or not all(isinstance(n, (int, float)) for n in p)
                or not any(w <= p[0] <= e and s <= p[1] <= n for w, s, e, n in windows)
                for p in coords
            ):
                raise ValueError(f"Invalid {key} point array")
        if not item["outline"]:
            raise ValueError("Empty mainland outline")
    if prior_end != UNTIL:
        raise ValueError("Timeline does not reach 1901-01-01")
    first = records[0]
    if first["start"] != "1776-07-04" or not first["mesh"] or first["gainKm2"] <= 0:
        raise ValueError("Initial 1776 U.S. footprint must have a non-empty gain mesh")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="validate output against DATA-027")
    args = parser.parse_args()
    generated = build()
    validate(generated)
    raw = json.dumps(generated, ensure_ascii=False, separators=(",", ":")) + "\n"
    if args.check:
        if not OUTPUT.is_file() or OUTPUT.read_text(encoding="utf-8") != raw:
            raise SystemExit("history-footprints.json is missing or stale; run without --check")
        print(f"OK: {sum(map(len, generated.values()))} periods, {OUTPUT.stat().st_size:,} bytes")
    else:
        OUTPUT.write_text(raw, encoding="utf-8", newline="\n")
        print(f"Wrote {sum(map(len, generated.values()))} periods to {OUTPUT}")


if __name__ == "__main__":
    main()
