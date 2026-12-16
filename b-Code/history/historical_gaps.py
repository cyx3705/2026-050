"""Find unassigned land in the same dated NMHR records the map displays."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from functools import cache
import json
import math

import numpy as np
import shapely
from shapely.geometry import Point, box

from history.historical_balkans import cut, lonlat_polygon, record_dates, subtract, window
from history.historical_hre import canonical_name, dissolve, iter_shape_parts, polygonal, record_priority
from regions.region_index_io import project_lonlat


# Includes the lower Danube and the Aegean islands. The western and eastern
# edges run in the Adriatic and around European Turkey.
BALKANS = (
    (13.1, 46.55), (12.85, 45.60), (13.35, 45.22), (15.10, 43.85),
    (17.20, 41.95), (18.55, 40.30), (19.1, 38.25), (20.8, 34.5),
    (27.5, 34.4), (30.0, 35.85), (30.0, 36.22), (28.68, 36.9), (27.05, 37.64),
    (26.66, 38.52), (26.05, 39.93), (26.12, 40.31), (27.72, 40.55),
    (29.00, 40.88), (29.12, 41.23), (31.2, 42.10), (31.2, 48.62),
    (25, 48.65), (21, 47.6), (17, 47.05),
)
FIRST = date(1816, 1, 1)
UNTIL = date(1939, 9, 1)
COAST_TOLERANCE = 80.0
RADIUS = 6378137.0


def lonlat(x, y):
    return math.degrees(x / RADIUS), math.degrees(math.atan(math.sinh(y / RADIUS)))


def load_inland_water(water_root, scope):
    catalog = json.loads((water_root / "water-lines.json").read_bytes())
    x0, y0, x1, y1 = scope.bounds

    def merge_tile(raw, origin):
        triangles = np.frombuffer(raw, dtype="<f4").reshape(-1, 3, 2).astype("float64") + origin
        low, high = triangles.min(axis=1), triangles.max(axis=1)
        selected = triangles[(low[:, 0] <= x1) & (low[:, 1] <= y1)
                             & (high[:, 0] >= x0) & (high[:, 1] >= y0)]
        faces = shapely.polygons(np.rint(selected))
        faces = faces[shapely.area(faces) > 0]
        try:
            water = shapely.coverage_union_all(faces)
            if water.is_valid:
                return water
        except shapely.errors.GEOSException:
            pass
        return shapely.disjoint_subset_union_all(faces)

    jobs = []
    with (water_root / "water-lakes.bin").open("rb") as stream, ThreadPoolExecutor(max_workers=4) as pool:
        for tile in catalog["lakeTiles"]:
            if not scope.intersects(box(*tile["mercatorBounds"])):
                continue
            stream.seek(tile["offset"] * 24)
            raw = stream.read(tile["count"] * 24)
            if len(raw) != tile["count"] * 24:
                raise ValueError("Truncated water lake tile")
            jobs.append(pool.submit(merge_tile, raw, tile["origin"]))
        groups = [job.result() for job in jobs]
    return cut(shapely.disjoint_subset_union_all(groups), scope), catalog["lakeSha256"]


def prepare_land(scope, load_coast, clip_land, water_root, *, balkan=False):
    coast = load_coast(coast_simplify_m=COAST_TOLERANCE, clip_bounds=scope.bounds)
    land = polygonal(clip_land(scope, coast))
    if balkan:
        # The Aegean scan includes islands on both shores. Exclude mainland
        # Anatolia using the connected land shape before clipping to the study area.
        area = polygonal(clip_land(box(*scope.bounds), coast))
        anchor = Point(*project_lonlat(30.3, 38.1))
        mainland = next((part for part in shapely.get_parts(area) if part.covers(anchor)), None)
        if mainland is None:
            raise ValueError("The Anatolian reference land component is missing")
        land = subtract(land, mainland)
    water, water_sha = load_inland_water(water_root, scope)
    return subtract(land, water), water_sha


class AtlasWindow:
    def __init__(self, manifest, stream, scope):
        self.manifest, self.stream, self.scope = manifest, stream, scope
        choices = defaultdict(list)
        for index, row in enumerate(manifest["records"]):
            if not scope.intersects(box(*row["bounds"])):
                continue
            if row["fromYear"] == 0 and not row.get("fromDate"):
                # datetime starts at year 1. Year 0 is outside this scan's contract.
                row = {**row, "fromYear": 1}
            if row["toYear"] == 0:
                continue
            polity = manifest["polities"][row["polityIndex"]]["id"]
            choices[canonical_name(polity)].append((index, *record_dates(row), row))
        self.choices = {name: sorted(items, key=lambda item: record_priority(manifest["polities"], item[3]))
                        for name, items in choices.items()}
        self.geometry = cache(self.geometry)

    def geometry(self, offset, length):
        row = {"byteOffset": offset, "byteLength": length}
        bounds = self.scope.bounds
        parts = [shapely.clip_by_rect(part, *bounds) for part in iter_shape_parts(self.stream, row, bounds)]
        valid = [polygonal(part if part.is_valid else shapely.make_valid(part))
                 for part in parts if not part.is_empty]
        # Only the land mask needs the study polygon. Keeping the original
        # country edges across it avoids intersecting the same artificial edge
        # twice on different precision grids.
        return polygonal(dissolve(valid))

    def shapes(self, records):
        return {name: self.geometry(row["byteOffset"], row["byteLength"])
                for name, (_, row) in records.items()}

    def active(self, day):
        return {name: (entry[0], entry[3]) for name, choices in self.choices.items()
                if (entry := next((item for item in choices if item[1] <= day < item[2]), None)) is not None}

    def frames(self, first, until, milestones=()):
        changes = {first, until, *(day for day in milestones if first < day < until)}
        for choices in self.choices.values():
            for _, start, end, _ in choices:
                if first < start < until:
                    changes.add(start)
                if first < end < until:
                    changes.add(end)
        ordered = sorted(changes)
        for start, end in zip(ordered, ordered[1:]):
            yield start, end, self.active(start)


def uncovered(land, shapes):
    return subtract(land, shapely.union_all(list(shapes.values()), grid_size=1))


class LandTiles:
    """Reuse land tiles and skip interiors already covered by a single polity."""

    def __init__(self, land, step=160_000):
        self.tiles = []
        self.previous = {}
        if land.is_empty:
            return
        x0, y0, x1, y1 = land.bounds
        for x in range(math.floor(x0 / step) * step, math.ceil(x1 / step) * step, step):
            for y in range(math.floor(y0 / step) * step, math.ceil(y1 / step) * step, step):
                tile = box(x, y, x + step, y + step)
                clipped = self.clip(land, tile)
                if not clipped.is_empty:
                    self.tiles.append((tile, clipped))

    @staticmethod
    def clip(shape, tile):
        clipped = shapely.clip_by_rect(shape, *tile.bounds)
        return polygonal(clipped) if clipped.is_valid else cut(shape, tile)

    def uncovered(self, shapes):
        countries = [shape for shape in shapes.values() if not shape.is_empty]
        shapely.prepare(countries)
        tree = shapely.STRtree(countries)
        gaps = []
        for index, (tile, land) in enumerate(self.tiles):
            neighbors = sorted((countries[i] for i in tree.query(tile)), key=id)
            before, gap = self.previous.get(index, (None, None))
            if before is None or len(before) != len(neighbors) or any(a is not b for a, b in zip(before, neighbors)):
                if any(shape.covers(tile) for shape in neighbors):
                    gap = None
                else:
                    clipped = [self.clip(shape, tile) for shape in neighbors]
                    gap = subtract(land, shapely.union_all(clipped, grid_size=1))
                self.previous[index] = (neighbors, gap)
            if gap is not None and not gap.is_empty:
                gaps.append(gap)
        return polygonal(shapely.union_all(gaps, grid_size=1))


def ground_km2(geom):
    lat = math.atan(math.sinh(geom.centroid.y / RADIUS))
    return geom.area * math.cos(lat) ** 2 / 1e6


def describe_gap(part, shapes, start, end):
    center = part.representative_point()
    neighbors = sorted((round(shape.distance(part), 1), name) for name, shape in shapes.items() if not shape.is_empty)
    return {
        "from": start.isoformat(), "until": end.isoformat(),
        "km2": round(ground_km2(part), 4), "point": [round(v, 6) for v in lonlat(center.x, center.y)],
        "neighbors": [name for _, name in neighbors[:3]],
    }


def scan(atlas, land, first, until, min_area, limit):
    frames = 0
    annual = {}
    findings = []
    tiles = LandTiles(land)
    for start, end, records in atlas.frames(first, until):
        frames += 1
        shapes = atlas.shapes(records)
        gaps = [part for part in shapely.get_parts(tiles.uncovered(shapes))
                if part.geom_type == "Polygon" and not part.is_empty and ground_km2(part) >= min_area]
        stats = {"count": len(gaps), "km2": round(sum(map(ground_km2, gaps)), 4)}
        for year in range(start.year, (end - timedelta(days=1)).year + 1):
            if stats["km2"] >= annual.get(year, {"km2": -1})["km2"]:
                annual[year] = stats
        findings.extend((ground_km2(part), part, shapes, start, end) for part in gaps)
        findings.sort(key=lambda row: row[0], reverse=True)
        del findings[limit:]
    return {
        "from": first.isoformat(), "until": until.isoformat(), "frameCount": frames,
        "yearCount": len(annual), "minimumKm2": min_area, "years": annual,
        "largest": [describe_gap(part, shapes, start, end) for _, part, shapes, start, end in findings],
    }
