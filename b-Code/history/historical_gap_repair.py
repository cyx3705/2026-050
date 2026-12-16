"""Close unassigned land in the dated Balkan atlas without transferring existing territory."""

from collections import defaultdict
from datetime import date
import hashlib
import json

import numpy as np
import shapely
from shapely.geometry import Point, Polygon

from history.historical_balkans import MONTENEGRO, OTTOMAN, RUSSIA, cut, dated, lonlat_polygon, record_dates, subtract, window
from history.historical_gaps import AtlasWindow, FIRST, UNTIL, ground_km2, uncovered
from history.historical_hre import dissolve, iter_shape_parts, polygonal, write_atlas
from regions.region_index_io import project_lonlat


SOURCE_KEY = "balkanGapRepair"
REVISION = 2
MIN_KM2 = 0.005
SAMOS = "Principality of Samos"
CHANGES = tuple(date(year, 1, 1) for year in (1829, 1830, 1832, 1834, 1859, 1878, 1912, 1913, 1915, 1920))
REFERENCES = {
    "danubeDelta": "https://icj-web.leman.un-icc.cloud/sites/default/files/case-related/132/14697.pdf#page=23",
    "noviPazar": "https://history.state.gov/historicaldocuments/frus1878/d523",
    "aegean": "https://www.loc.gov/item/map46000385/",
    "greekIndependence": "https://200years.mfa.gr/en/international-treaties-en/",
    "samos": "https://www.naegean-modernhistory.gr/en/timeline/samos/",
    "maritsa": "https://history.state.gov/historicaldocuments/frus1915Supp/d111",
    "montenegro": "https://leks.canu.ac.me/web/ldcg.php?OID=2492",
}


def island_parts(land, seats):
    points = [Point(*project_lonlat(*seat)) for seat in seats]
    return dissolve([part for part in shapely.get_parts(land)
                     if part.area < 9e9 and any(part.covers(point) for point in points)])


class HistoricalFootprints:
    def __init__(self, atlas, land):
        def shapes(year):
            return atlas.shapes(atlas.active(date(year, 12, 31)))

        self.delta_area = window(28.66, 44.65, 30.22, 45.47)
        self.russian_delta = lonlat_polygon((
            (28.65, 45.52), (30.22, 45.52), (30.22, 44.894), (29.62, 44.894),
            (29.48, 44.95), (29.34, 45.02), (29.24, 45.065), (29.12, 45.10),
            (29.00, 45.153), (28.86, 45.18), (28.65, 45.23),
        ))
        self.grahovo = cut(shapes(1886)["Montenegro"], window(18.5, 42.55, 18.78, 42.80))
        self.novi_pazar = cut(shapes(1877)[OTTOMAN], window(19.12, 42.86, 20.83, 43.73))
        epirus = shapes(1884)
        epirus_window = window(20.30, 38.98, 21.37, 39.88)
        self.epirus1884 = [(name, cut(epirus[name], epirus_window)) for name in ("Greece", OTTOMAN)]
        self.euboea = island_parts(land, [(23.66, 38.61), (24.35, 38.13)])
        self.old_greek_islands = subtract(dissolve([
            window(23.89, 36.26, 26.11, 38.02), window(23.39, 38.95, 24.57, 39.32),
            window(24.43, 38.72, 24.70, 39.02),
        ]), self.euboea)
        self.north_aegean = island_parts(land, [
            (24.64, 40.70), (25.59, 40.46), (25.19, 39.90), (26.26, 39.19),
            (26.02, 38.39), (26.18, 37.59),
        ])
        self.samos = cut(land, window(26.54, 37.57, 27.08, 37.85))
        self.chalkidiki = window(23.13, 39.89, 24.40, 40.52)
        thrace_holes = cut(uncovered(land, shapes(1914)), window(26.08, 40.80, 26.77, 41.82))
        self.maritsa = max(shapely.get_parts(thrace_holes), key=lambda part: part.area, default=Polygon())

    def claims(self, year, active):
        greece = next((name for name in ("Greece", "Kingdom of Greece", "First Hellenic Republic")
                       if name in active), OTTOMAN)
        yield (SAMOS if 1834 <= year < 1912 else greece if year >= 1912 else OTTOMAN), self.samos
        if 1829 <= year <= 1855:
            yield RUSSIA, self.russian_delta.intersection(self.delta_area)
        yield ("Romania" if year >= 1878 else OTTOMAN), self.delta_area
        if 1878 <= year <= 1912:
            yield OTTOMAN, self.novi_pazar
        if 1859 <= year <= 1877:
            yield MONTENEGRO, self.grahovo
        if year == 1885:
            yield from self.epirus1884
        if 1913 <= year <= 1919:
            yield (OTTOMAN if year < 1915 else "Bulgaria"), self.maritsa
        yield (greece if year >= 1830 else OTTOMAN), self.euboea
        yield (greece if year >= 1830 else OTTOMAN), self.old_greek_islands
        yield (greece if year >= 1912 else OTTOMAN), self.north_aegean
        yield (greece if year >= 1912 else OTTOMAN), self.chalkidiki


def border_shares(gap, names, boundaries, tree):
    nearby = tree.query(gap, predicate="dwithin", distance=2.0)
    if not len(nearby):
        return [(names[int(tree.nearest(gap))], gap)]
    rim = gap.buffer(2)
    edges = [(names[i], boundaries[i].intersection(rim)) for i in nearby]
    edges.sort(key=lambda item: (-item[1].length, item[0]))
    dominant = edges[0][0]
    if len(edges) == 1 or ground_km2(gap) < 1:
        return [(dominant, gap)]

    # Split a wider seam among the countries touching it. Sample only the
    # contact lines, so a distant interior vertex cannot pull the seam over.
    points = {}
    for owner, edge in edges:
        for line in shapely.get_parts(edge):
            if line.geom_type == "LineString" and line.length > 30:
                for d in np.linspace(0, line.length, min(64, max(2, int(line.length / 900) + 1))):
                    pt = line.interpolate(d)
                    points.setdefault((pt.x, pt.y), owner)
    if len(set(points.values())) <= 1:
        return [(dominant, gap)]
    sites = shapely.MultiPoint(list(points))
    cells = shapely.get_parts(shapely.voronoi_polygons(sites, extend_to=gap, ordered=True))
    remaining = gap
    result = []
    for cell, owner in zip(cells, points.values()):
        if not remaining.intersects(cell):
            continue
        piece = polygonal(remaining.intersection(cell))
        if not piece.is_empty:
            result.append((owner, piece))
            remaining = polygonal(remaining.difference(piece))
    if not remaining.is_empty:
        result.append((dominant, remaining))
    return result


def distribute(gaps, shapes, claims):
    entries = [(name, shape) for name, shape in shapes.items() if not shape.is_empty]
    names, geometries = zip(*entries)
    tree = shapely.STRtree(geometries)
    boundaries = [geometry.boundary for geometry in geometries]
    missing = dissolve(gaps, disjoint=True)
    owners = defaultdict(list)
    for name, footprint in claims:
        if (name not in shapes and name != SAMOS) or not missing.intersects(footprint):
            continue
        piece = cut(missing, footprint)
        if not piece.is_empty:
            owners[name].append(piece)
            missing = subtract(missing, piece)
    for gap in shapely.get_parts(missing):
        if gap.geom_type == "Polygon":
            for owner, piece in border_shares(gap, names, boundaries, tree):
                owners[owner].append(piece)
    return owners


def append_land(base, row, added, polygon_parts):
    if row is None:
        return polygon_parts(added)
    nearby, unchanged = [], []
    additions = shapely.STRtree(shapely.get_parts(added))
    for part in iter_shape_parts(base, row):
        if len(additions.query(part, predicate="dwithin", distance=2)):
            valid = part if part.is_valid else polygonal(shapely.make_valid(part))
            nearby.append(valid)
        else:
            unchanged.append(part)
    merged = dissolve([*nearby, added], disjoint=True)
    return [*unchanged, *polygon_parts(merged)]


def compile_repair(manifest, base, output, scope, land, pack_parts, polygon_parts, area_km2):
    atlas = AtlasWindow(manifest, base, scope)
    footprints = HistoricalFootprints(atlas, land)
    polities = list(manifest["polities"])
    ids = {row["id"]: i for i, row in enumerate(polities)}
    if SAMOS not in ids:
        ids[SAMOS] = len(polities)
        polities.append({"id": SAMOS, "name": SAMOS, "zhName": "萨摩斯公国"})
    updates, packed = defaultdict(list), {}
    peak_km2, largest_km2, patched_frames, peak_count, frames = 0, 0, 0, 0, 0
    last_year = 0
    for start, end, active in atlas.frames(FIRST, UNTIL, CHANGES):
        frames += 1
        shapes = atlas.shapes(active)
        gaps = [part for part in shapely.get_parts(uncovered(land, shapes))
                if part.geom_type == "Polygon" and not part.is_empty and ground_km2(part) >= MIN_KM2]
        if not gaps:
            continue
        areas = list(map(ground_km2, gaps))
        peak_km2, largest_km2 = max(peak_km2, sum(areas)), max(largest_km2, max(areas))
        peak_count = max(peak_count, len(gaps))
        patched_frames += 1
        for name, pieces in sorted(distribute(gaps, shapes, footprints.claims(start.year, shapes)).items()):
            index, row = active.get(name, (None, None))
            addition = polygonal(shapely.union_all(pieces, grid_size=1))
            key = (name, row["byteOffset"] if row else None, hashlib.sha256(shapely.normalize(addition).wkb).digest())
            if key not in packed:
                parts = append_land(base, row, addition, polygon_parts)
                blob, bounds = pack_parts(parts)
                if not blob:
                    raise ValueError(f"Lost the repaired outline of {name} on {start}")
                packed[key] = {
                    "byteOffset": output.tell(), "byteLength": len(blob), "bounds": bounds,
                    "polityIndex": row["polityIndex"] if row else ids[name],
                    "area": round((row["area"] if row else 0) + area_km2(addition), 2),
                }
                output.write(blob)
            interval = updates[index]
            patch = packed[key]
            if interval and interval[-1][1] == start and interval[-1][2] is patch:
                interval[-1] = (interval[-1][0], end, patch)
            else:
                interval.append((start, end, patch))
        if start.year // 20 != last_year // 20:
            print(f"  Closed Balkan land gaps through {start}", flush=True)
            last_year = start.year

    records = []
    for index, row in enumerate(manifest["records"]):
        if index not in updates:
            records.append(row)
            continue
        cursor, end = record_dates(row)
        for start, until, patch in updates[index]:
            if cursor < start:
                records.append(dated(row, cursor, start))
            records.append(dated({**row, **patch}, start, until))
            cursor = until
        if cursor < end:
            records.append(dated(row, cursor, end))
    records.extend(dated(patch, start, end) for start, end, patch in updates[None])
    return polities, records, {"frames": frames, "patchedFrames": patched_frames, "patchedOutlines": len(packed),
                              "peakGapCount": peak_count, "peakGapKm2": round(peak_km2, 3),
                              "largestGapKm2": round(largest_km2, 3)}


def repair(index, scope, load_land, pack_parts, polygon_parts, area_km2):
    raw = index.read_bytes()
    manifest = json.loads(raw)
    if previous := manifest["source"].get(SOURCE_KEY):
        if previous["revision"] == REVISION:
            print("Balkan land gap repairs are already active", flush=True)
            return
        raw = index.with_name(previous["baseIndex"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != previous["baseIndexSha256"]:
            raise ValueError("The pre-repair atlas index failed its checksum")
        manifest = json.loads(raw)
    if not manifest["source"].get("balkanFrontiers"):
        raise ValueError("Compile the Balkan frontiers before repairing regional gaps")
    land, water_sha = load_land()
    digest = hashlib.sha256(raw).hexdigest()
    backup = index.with_name(f"history-regions-balkan-gap-base-{digest[:16]}.json")
    if not backup.exists():
        backup.write_bytes(raw)
    geometry_sha = manifest["binSha256"]

    def compile_atlas(base, output):
        return compile_repair(manifest, base, output, scope, land, pack_parts, polygon_parts, area_km2)

    write_atlas(index, manifest, index.with_name(manifest["binFile"]), compile_atlas, SOURCE_KEY,
                lambda stats: {"revision": REVISION, "from": FIRST.isoformat(), "until": UNTIL.isoformat(),
                               "baseIndex": backup.name, "baseIndexSha256": digest, "baseGeometrySha256": geometry_sha,
                               "inlandWaterSha256": water_sha, "repairMinimumKm2": MIN_KM2,
                               "references": REFERENCES, **stats}, "balkan-gaps")
