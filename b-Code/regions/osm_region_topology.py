"""Build shared administrative edges from noded polygon faces."""
from collections import Counter, defaultdict

from shapely import STRtree, node, orient_polygons, polygonize_full, union_all
from shapely.geometry import LineString
from regions.region_faces import polygons


def compile_topology(units, land=None):
    """Units are (country code, display level, source relation ID, polygon)."""
    coast = land.boundary if land is not None else None
    if land is not None:
        units = [(code, level, identifier, geometry.intersection(land))
                 for code, level, identifier, geometry in units]
    units = [(code, level, identifier, polygon)
             for code, level, identifier, geometry in units for polygon in polygons(geometry)]
    geometries = [unit[3] for unit in units]
    index = STRtree(geometries)
    network = node(union_all([geometry.boundary for geometry in geometries]))
    faces, cuts, dangles, invalid = polygonize_full([network])
    audit = Counter(cuts=len(cuts.geoms), dangles=len(dangles.geoms), invalid=len(invalid.geoms))
    unpaired = []
    ownership = defaultdict(list)
    adjacent = defaultdict(list)
    for face in orient_polygons(faces).geoms:
        point = face.representative_point()
        matches = [units[i] for i in index.query(point, predicate="within")]
        countries = sorted({code for code, level, _, _ in matches if level == 0})
        if len(countries) != 1:
            if matches:
                audit["overlappingCountries" if countries else "outsideCountry"] += 1
            continue
        code, = countries
        hierarchy = [code]
        for level in (1, 2):
            ids = sorted({identifier for owner, rank, identifier, _ in matches
                          if owner == code and rank == level})
            if len(ids) > 1:
                audit[f"overlappingLevel{level}"] += 1
            hierarchy.append(ids[0] if len(ids) == 1 else None)
        if hierarchy[2] is not None and hierarchy[1] is None:
            audit["countiesWithoutProvince"] += 1
        key = tuple(hierarchy)
        ownership[key].append(face)
        for ring in [face.exterior, *face.interiors]:
            coords = list(ring.coords)
            for a, b in zip(coords, coords[1:]):
                if a != b:
                    endpoints = tuple(sorted((a, b)))
                    adjacent[endpoints].append((a == endpoints[0], key))
    edges = []
    for endpoints, sides in sorted(adjacent.items()):
        if len(sides) > 2 or (len(sides) == 2 and sides[0][0] == sides[1][0]):
            audit["nonManifoldEdges"] += 1
            continue
        if len(sides) == 1:
            line = LineString(endpoints)
            if coast is not None and coast.covers(line):
                audit["coastalEdges"] += 1
            else:
                audit["unpairedLandEdges"] += 1
                unpaired.append((endpoints, sides[0][1]))
            continue
        (_, left), (_, right) = sorted(sides, reverse=True)
        tier = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), None)
        if tier is not None:
            edges.append((endpoints, tier, left, right))
    return edges, {key: union_all(group) for key, group in ownership.items()}, dict(audit), unpaired
