"""DATA-039. Build white-flash meshes for actual U.S. state-boundary changes."""
import argparse
from base64 import b64decode, b64encode
import json
from pathlib import Path
from storage.field_sources import BUILD
from tempfile import NamedTemporaryFile

import numpy as np
import shapely as sh
from shapely.geometry import shape
from north_america import historical_na_polity as polity_field

from storage.political_assets import PARTITIONS, join_atlas
DESTINATION = BUILD / "省份归属场/cache/history-state-changes.json"
END_OF_STATE_HISTORY = "1901-01-01"


def state_geometries(polity):
    """Rebuild each state-period from the source's projected triangle vertices."""
    vertices = np.frombuffer(b64decode(polity["vertices"], validate=True), dtype="<f4")
    if vertices.size % 2:
        raise ValueError("Polity vertex buffer has an incomplete xy pair")
    vertices = vertices.reshape(-1, 2)
    result = {}
    for span in polity["spans"]:
        if "code" not in span or span["start"] >= END_OF_STATE_HISTORY:
            continue
        first, count = span["first"], span["count"]
        if count <= 0 or count % 3 or first < 0 or first + count > len(vertices):
            raise ValueError(f"Invalid triangle span: {span}")
        triangles = vertices[first:first + count].reshape(-1, 3, 2)
        # Each source primitive is already a triangle. Unioning these recovers
        # the full state polygon, including holes and small islands.
        geometry = sh.union_all(sh.polygons(triangles))
        result.setdefault(span["code"], []).append((span["start"], span["until"], geometry))
    for code, spans in result.items():
        spans.sort(key=lambda item: item[0])
        for previous, current in zip(spans, spans[1:]):
            if previous[1] != current[0]:
                raise ValueError(f"Non-contiguous state spans for {code}: {previous[:2]} {current[:2]}")
    return result


def active_geometry(spans, day, before=False):
    for start, until, geometry in spans:
        if (start < day if before else start <= day) and day <= until if before else start <= day < until:
            return geometry
    return None


def encode_change(geometry):
    if geometry.is_empty:
        return ""
    if not geometry.is_valid:
        geometry = sh.make_valid(geometry, method="structure", keep_collapsed=False)
    triangles = sh.constrained_delaunay_triangles(geometry)
    coords = sh.get_coordinates(triangles)
    if len(coords) % 4:
        raise ValueError("Triangulated change has malformed triangle coordinates")
    xy = coords.reshape(-1, 4, 2)[:, :3]
    xy = xy.astype("<f4")
    ab, ac = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
    area2 = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    xy = xy[np.abs(area2) >= 1e-3]
    encoded = xy.tobytes()
    if not encoded or len(encoded) % 24:
        raise ValueError("Triangulated change is empty or not a sequence of float32 triangles")
    return b64encode(encoded).decode("ascii")


def build(atlas, partitions):
    by_state = state_geometries(partitions)
    claims = [(item["until"], sh.transform(shape(geo), polity_field.project, interleaved=False))
              for item, geo in polity_field.parts(atlas) if "id" in item]
    index = sh.STRtree([g for _, g in claims])
    changes_by_day = {}
    dates = sorted({start for spans in by_state.values() for start, _, _ in spans
                    if start < END_OF_STATE_HISTORY})
    for day in dates:
        day_changes = []
        for code, spans in by_state.items():
            current = active_geometry(spans, day)
            if current is None:
                continue
            previous = active_geometry(spans, day, before=True)
            delta = current if previous is None else sh.symmetric_difference(previous, current)
            if not delta.is_empty and delta.area > 0:
                day_changes.append(delta)
        if day_changes:
            # Per-state symmetric differences retain same-day transfers even
            # where the nationwide union does not change.
            change = sh.union_all(day_changes)
            # A legal state boundary crossing a pending parcel does not
            # change its displayed status. The parcel has its own later flash.
            pending = [claims[i][1] for i in sorted(index.query(change, predicate="intersects"))
                       if claims[i][0] > day]
            if pending:
                change = change.difference(sh.union_all(pending))
            if not change.is_empty and change.area > 0:
                changes_by_day[day] = encode_change(change)
    return changes_by_day


def validate(output):
    if not output or END_OF_STATE_HISTORY in output:
        raise ValueError("No state-change meshes or the 1901 terminal date was included")
    for day, encoded in output.items():
        if len(day) != 10 or not encoded:
            raise ValueError(f"Invalid date or empty mesh for {day}")
        raw = b64decode(encoded, validate=True)
        if len(raw) == 0 or len(raw) % 24:
            raise ValueError(f"Invalid Float32 triangle buffer for {day}")
        points = np.frombuffer(raw, dtype="<f4").reshape(-1, 2)
        if not np.isfinite(points).all():
            raise ValueError(f"Non-finite projected coordinate on {day}")
        triangles = points.reshape(-1, 3, 2)
        ab = triangles[:, 1] - triangles[:, 0]
        ac = triangles[:, 2] - triangles[:, 0]
        area2 = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        if np.any(np.abs(area2) < 1e-3):
            raise ValueError(f"Degenerate triangle on {day}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="rebuild and compare with the generated field")
    args = parser.parse_args()
    atlas = join_atlas(lambda k: json.loads((BUILD/k).read_bytes()))
    output = build(atlas, json.loads((BUILD / PARTITIONS).read_bytes()))
    validate(output)
    if args.check:
        existing = json.loads(DESTINATION.read_bytes())
        if output != existing:
            raise SystemExit("Generated state-change field differs from the stored output")
    else:
        DESTINATION.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=DESTINATION.parent, delete=False) as file:
            path = Path(file.name)
            file.write(json.dumps(output, allow_nan=False, separators=(",", ":")).encode("ascii"))
        try:
            path.replace(DESTINATION)
        finally:
            path.unlink(missing_ok=True)
    triangles = sum(len(b64decode(value)) // 24 for value in output.values())
    print(f"State-change dates: {len(output)}; triangles: {triangles}")


if __name__ == "__main__":
    main()
