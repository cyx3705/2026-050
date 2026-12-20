"""Projected ADM footprints shared by the scene and country compilers."""
from project_paths import PROJECT_ROOT
from storage.field_sources import BUILD
import json
import math

from shapely import force_2d, make_valid, union_all
from shapely.geometry import MultiPolygon, shape
from shapely.ops import transform

ROOT = PROJECT_ROOT
CACHE = BUILD / "ModernBorders/generated/region-original/9469f09"
RADIUS = 6378137


def polygons(geometry):
    if geometry.geom_type == "Polygon":
        if not geometry.is_empty:
            yield geometry
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from polygons(part)


def project(lon, lat, z=None):
    return RADIUS * math.radians(lon), RADIUS * math.asinh(math.tan(
        math.radians(max(-85.05112878, min(85.05112878, lat)))))


def country_face(codes):
    inputs, faces = [], []
    for code in codes:
        for level in (1, 2):
            path = CACHE / f"geoBoundaries-{code}-ADM{level}.geojson"
            if not path.is_file():
                continue
            features = json.loads(path.read_bytes())["features"]
            parts = []
            for feature in features:
                if feature["geometry"]:
                    geometry = force_2d(shape(feature["geometry"]))
                    parts.extend(polygons(geometry if geometry.is_valid else make_valid(geometry)))
            if parts:
                inputs.append(path)
                faces.extend(polygons(union_all(parts)))
                break
    if not faces:
        return None, []
    projected = transform(project, union_all(faces))
    if not projected.is_valid:
        projected = make_valid(projected)
    return MultiPolygon(list(polygons(projected))), inputs
