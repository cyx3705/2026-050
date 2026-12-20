"""Build the global region field from pinned, full-resolution gbOpen sources."""
from project_paths import CODE_ROOT, PROJECT_ROOT
from storage.field_sources import BUILD
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from http.client import HTTPException
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import time
from urllib.request import Request, urlopen

import numpy as np
from pyproj import Geod
from shapely import (
    STRtree, area, boundary, force_2d, intersection, line_merge,
    make_valid, orient_polygons, union_all,
)
from shapely.geometry import shape

ROOT = PROJECT_ROOT
OUT = BUILD / "ModernBorders/generated"
CACHE = OUT / "region-original"
GEOD = Geod(ellps="WGS84")
RADIUS = 6378137
WORLD = math.tau * RADIUS
CELL = 2
LEVELS = (0, 80, 320)
COMMIT = "9469f09"


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    temporary.replace(path)


def fetch(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".download.tmp")
        attempt = 0
        while True:
            try:
                offset = temporary.stat().st_size if temporary.exists() else 0
                headers = {"User-Agent": "Nomos-region-preparation/1"}
                if url.startswith("https://media.githubusercontent.com/"):
                    headers["Range"] = f"bytes={offset}-{offset + 8 * 1024 * 1024 - 1}"
                with urlopen(Request(url, headers=headers), timeout=45) as response:
                    resumed = response.status == 206
                    start = offset if resumed else 0
                    if resumed and not response.headers["Content-Range"].startswith(f"bytes {start}-"):
                        raise OSError("Unexpected source byte range")
                    length = response.headers.get("Content-Length")
                    with temporary.open("ab" if resumed else "wb") as stream:
                        while chunk := response.read(64 * 1024):
                            stream.write(chunk)
                    if length and temporary.stat().st_size != start + int(length):
                        raise OSError("Incomplete source file")
                    if resumed and response.headers["Content-Range"].split("/")[-1] != str(temporary.stat().st_size):
                        attempt = 0
                        continue
                    expected = response.headers.get("ETag", "").strip('"')
                    if url.startswith("https://media.githubusercontent.com/") and re.fullmatch(r"[0-9a-f]{64}", expected):
                        with temporary.open("rb") as stream:
                            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                                temporary.unlink()
                                raise OSError("Source SHA-256 does not match Git LFS")
                temporary.replace(path)
                break
            except (OSError, HTTPException):
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
                attempt += 1
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def catalog(level, refresh):
    url = f"https://www.geoboundaries.org/api/current/gbOpen/ALL/ADM{level}/"
    path = CACHE / f"ADM{level}{'-current' if refresh else '-' + COMMIT}.json"
    if not path.exists():
        if refresh:
            fetch(url, path)
        else:
            pinned = f"https://raw.githubusercontent.com/wmgeolab/geoBoundaries/{COMMIT}/releaseData/geoBoundariesOpen-meta.csv"
            metadata = CACHE / f"{COMMIT}.csv"
            fetch(pinned, metadata)
            with metadata.open(encoding="utf-8-sig", newline="") as stream:
                rows = [row for row in csv.DictReader(stream) if row["boundaryType"] == f"ADM{level}"]
            if not rows:
                raise ValueError(f"No ADM{level} sources in {pinned}")
            write_json(path, rows)
    return {row["boundaryISO"]: row for row in read_json(path)}


def parts(geometry, kind):
    if geometry.geom_type == kind:
        if not geometry.is_empty:
            yield geometry
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from parts(part, kind)


def geodesic_area(geometry):
    return sum(abs(GEOD.geometry_area_perimeter(orient_polygons(polygon))[0])
               for polygon in parts(geometry, "Polygon"))


def load(row, level, refresh, available_only):
    if row is None:
        return None, []
    iso = row["boundaryISO"]
    name = f"geoBoundaries-{iso}-ADM{level}.geojson"
    commit = COMMIT
    if refresh:
        commit = re.search(r"/raw/([0-9a-f]+)/", row["gjDownloadURL"])[1]
    url = f"https://media.githubusercontent.com/media/wmgeolab/geoBoundaries/{commit}/releaseData/gbOpen/{iso}/ADM{level}/{name}"
    path = CACHE / commit / name
    digest = fetch(url, path)
    try:
        features = read_json(path)["features"]
    except (ValueError, KeyError):
        damaged = path.with_suffix(".invalid.tmp")
        path.replace(damaged)
        if available_only:
            raise
        digest = fetch(url, path)
        features = read_json(path)["features"]
    polygons = []
    for feature in features:
        geometry = feature["geometry"]
        if geometry:
            value = force_2d(shape(geometry))
            if not value.is_valid:
                value = make_valid(value)
            polygons.append(union_all(list(parts(value, "Polygon"))))
    source = {key: row.get(key) for key in (
        "boundaryID", "boundaryYearRepresented", "boundaryCanonical", "boundarySource",
        "boundarySource-1", "boundarySource-2", "boundarySourceURL", "boundaryLicense",
        "licenseDetail", "licenseSource",
    )}
    source.update(url=url, commit=commit, sha256=digest, units=len(polygons))
    return source, polygons


def parents(districts, provinces):
    result = np.full(len(districts), -1)
    if provinces and districts:
        first, second = STRtree(provinces).query(districts, predicate="intersects")
        overlaps = area(intersection(np.asarray(districts)[first], np.asarray(provinces)[second]))
        best = np.zeros(len(districts))
        for child, parent, overlap in zip(first, second, overlaps):
            if overlap > best[child]:
                result[child], best[child] = parent, overlap
    return result


def shared_edges(polygons, parent=None):
    if not polygons:
        return [], {"neighborPairsWithoutSharedLine": 0, "unassignedUnits": 0}
    rings = boundary(polygons)
    left, right = STRtree(polygons).query(polygons, predicate="intersects")
    keep = left < right
    left, right = left[keep], right[keep]
    common = intersection(rings[left], rings[right])
    missing = unassigned = 0
    edges = []
    for a, b, geometry in zip(left, right, common):
        for line in parts(geometry, "LineString"):
            if parent is not None and parent[a] >= 0 and parent[b] >= 0 and parent[a] != parent[b]:
                continue
            edges.append(line)
        if geometry.is_empty:
            missing += 1
    if parent is not None:
        unassigned = int(np.count_nonzero(parent < 0))
    return list(parts(line_merge(union_all(edges)), "LineString")), {
        "neighborPairsWithoutSharedLine": missing, "unassignedUnits": unassigned,
    }


def mercator(lat):
    return RADIUS * math.asinh(math.tan(math.radians(max(-85.05112878, min(85.05112878, lat)))))


def latitude(y):
    return math.degrees(math.atan(math.sinh(y / RADIUS)))


def segments(lines, level, early, lod):
    from shapely.geometry import LineString
    projected_lines = []
    for line in lines:
        points = []
        for lon, lat in line.coords:
            x = RADIUS * math.radians(lon)
            if points:
                x += WORLD * round((points[-1][0] - x) / WORLD)
            points.append((x, mercator(lat)))
        projected_lines.append(LineString(points))
    return projected_segments(projected_lines, level, early, lod, LEVELS[lod])


def projected_segments(lines, level, early, lod, tolerance):
    cells = {}
    for projected in lines:
        if tolerance:
            projected = projected.simplify(tolerance, preserve_topology=level == 0)
        coordinates = list(projected.coords)
        for a, b in zip(coordinates, coordinates[1:]):
            if a == b:
                continue
            if level == 0 and abs(a[0] - b[0]) < .001 and abs(abs(a[0]) - WORLD / 2) < .01:
                continue
            bx_unwrapped = b[0] + WORLD * round((a[0] - b[0]) / WORLD)
            world = math.floor(((a[0] + bx_unwrapped) / 2 + WORLD / 2) / WORLD)
            ax, bx = a[0] - world * WORLD, bx_unwrapped - world * WORLD
            x = math.floor((math.degrees((ax + bx) / (2 * RADIUS)) + 180) / CELL)
            y = math.floor((latitude((a[1] + b[1]) / 2) + 90) / CELL)
            cells.setdefault((level, early, lod, x, y), []).append((ax, a[1], bx, b[1]))
    return cells


def build_perimeters():
    from shapely.geometry import LineString
    files = sorted((OUT / "administrative-footprints").glob("*.json"))
    if not files:
        raise ValueError("Run prepareAdministrativeFootprints first")
    levels = (0, 80, 320, 1600, 6400)
    chunks = []
    sources = {}
    with tempfile.TemporaryDirectory(dir=OUT) as temporary:
        path = Path(temporary) / "region-perimeters.bin"
        with path.open("wb") as binary:
            for file in files:
                data = read_json(file)
                sources[file.stem] = data["sources"]
                rings = [LineString(ring) for ring in data["rings"] if len(ring) >= 4]
                for lod, tolerance in enumerate(levels):
                    groups = projected_segments(rings, 0, False, lod, tolerance)
                    for (_, _, _, x, y), rows in sorted(groups.items()):
                        rows = np.asarray(rows, dtype="<f8")
                        bounds = [math.degrees(float(rows[:, ::2].min()) / RADIUS),
                                  latitude(float(rows[:, 1::2].min())),
                                  math.degrees(float(rows[:, ::2].max()) / RADIUS),
                                  latitude(float(rows[:, 1::2].max()))]
                        chunks.append(dict(iso=file.stem, level=0, early=False, lod=lod, cell=[x, y],
                                           bounds=bounds, offset=binary.tell(), count=len(rows)))
                        binary.write(rows.tobytes())
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        name = f"region-perimeters-{digest[:24]}.bin"
        path.replace(OUT / name)
        write_json(OUT / "region-perimeters.json", dict(schemaVersion=1, crs="EPSG:3857",
                   segments=name, segmentSha256=digest, simplificationMeters=levels, chunks=chunks, sources=sources))
    print(f"Administrative perimeters: {len(files)} sources, {len(chunks)} indexed chunks", flush=True)


def index_topology(stage):
    from shapely.geometry import LineString

    audit = read_json(stage / "topology-audit.json")
    edges = read_json(stage / "topology-edges.json")
    if len(edges) != audit["edges"]:
        raise ValueError("Topology edge count does not match audit")
    groups = {}
    for endpoints, level, left, right in edges:
        lines = segments([LineString(endpoints)], level, False, 0)
        for (_, _, _, x, y), rows in lines.items():
            groups.setdefault((level, left[0], right[0], x, y), []).extend(rows)
    chunks = []
    with tempfile.TemporaryDirectory(dir=stage) as temporary:
        path = Path(temporary) / "region-topology.bin"
        with path.open("wb") as binary:
            for (level, left, right, x, y), rows in sorted(groups.items()):
                rows = np.asarray(rows, dtype="<f8")
                bounds = [math.degrees(float(rows[:, ::2].min()) / RADIUS), latitude(float(rows[:, 1::2].min())),
                          math.degrees(float(rows[:, ::2].max()) / RADIUS), latitude(float(rows[:, 1::2].max()))]
                chunks.append(dict(iso=left, rightIso=right, level=level, early=False, lod=0,
                                   cell=[x, y], bounds=bounds, offset=binary.tell(), count=len(rows)))
                binary.write(rows.tobytes())
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        name = f"region-topology-{digest[:24]}.bin"
        path.replace(stage / name)
    write_json(stage / "region-topology.json", dict(schemaVersion=1, crs="EPSG:3857", segments=name,
               segmentSha256=digest, chunks=chunks, source=audit["source"]))
    print(f"Staged {len(chunks)} shared topology chunks", flush=True)


def country(iso, catalogs, refresh, available_only=False):
    sources, layers, failures = {}, {}, {}
    pending = []
    for level in (1, 2):
        row = catalogs[level].get(iso)
        if available_only and row and not (CACHE / COMMIT / f"geoBoundaries-{iso}-ADM{level}.geojson").exists():
            pending.append(level)
            layers[level] = []
            continue
        try:
            source, layers[level] = load(row, level, refresh, available_only)
            if source:
                sources[level] = source
        except (OSError, HTTPException, ValueError, KeyError) as error:
            layers[level] = []
            failures[level] = str(error)
    provinces, districts = layers[1], layers[2]
    province_area = [geodesic_area(poly) for poly in provinces if not poly.is_empty]
    median = float(np.median(province_area)) / 1e6 if province_area else None
    coverage = None
    if median is not None and median < 2500 and districts:
        province_union = union_all(provinces)
        total = geodesic_area(province_union)
        if total:
            coverage = geodesic_area(province_union.intersection(union_all(districts))) / total
    province_lines, province_report = shared_edges(provinces)
    skip = coverage is not None and coverage >= .95
    county_lines, county_report = shared_edges(districts, None if skip or not provinces else parents(districts, provinces))
    skip = skip and bool(county_lines)
    report = dict(iso=iso, sources=sources, missing=[level for level in (1, 2) if iso not in catalogs[level]],
                  pending=pending, failures=failures, medianAdm1Km2=median, adm2Coverage=coverage, skipAdm1=skip,
                  topology={1: province_report, 2: county_report})
    groups = {}
    for level, lines, early in [(1, [] if skip else province_lines, False), (2, county_lines, skip)]:
        for lod in range(len(LEVELS)):
            if lod == 2 and level == 2 and not early:
                continue
            groups.update(segments(lines, level, early, lod))
    report["segments"] = {level: sum(len(rows) for key, rows in groups.items() if key[:3] == (level, level == 2 and skip, 0))
                          for level in (1, 2)}
    return report, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--perimeters", action="store_true", help="Index the compiled administrative footprints")
    parser.add_argument("--index-topology", type=Path, metavar="STAGE", help="Index staged native topology edges")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--refresh-catalog", action="store_true", help="Use the current gbOpen catalog instead of the pinned snapshot")
    parser.add_argument("--available-only", action="store_true",
                        help="Publish cached source layers and list downloads still pending")
    args = parser.parse_args()
    if args.index_topology:
        index_topology(args.index_topology)
        return
    if args.perimeters:
        build_perimeters()
        return
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.available_only and args.refresh_catalog:
        parser.error("--available-only requires the pinned catalog")
    OUT.mkdir(parents=True, exist_ok=True)
    from subprocess import run
    border = OUT / "global-border-field.json"
    if not border.exists():
        run([sys.executable, "-B", str(CODE_ROOT), "regions.import_borders", "--global-field"], check=True)
    catalogs = {level: catalog(level, args.refresh_catalog) for level in (1, 2)}
    countries = sorted(catalogs[1].keys() | catalogs[2].keys())
    records = []
    chunks = []
    with tempfile.TemporaryDirectory(dir=OUT) as temporary, ThreadPoolExecutor(max_workers=args.workers) as pool:
        path = Path(temporary) / "region-segments.bin"
        with path.open("wb") as binary:
            pending = {}
            for index, iso in enumerate(countries):
                while len(pending) < args.workers and index + len(pending) < len(countries):
                    queued = countries[index + len(pending)]
                    pending[queued] = pool.submit(country, queued, catalogs, args.refresh_catalog, args.available_only)
                task = pending.pop(iso)
                record, groups = task.result()
                records.append(record)
                for (level, early, lod, x, y), rows in sorted(groups.items()):
                    rows = np.asarray(rows, dtype="<f8")
                    bounds = [float(rows[:, ::2].min()), latitude(float(rows[:, 1::2].min())),
                              float(rows[:, ::2].max()), latitude(float(rows[:, 1::2].max()))]
                    bounds[0], bounds[2] = (math.degrees(bounds[i] / RADIUS) for i in (0, 2))
                    chunks.append(dict(iso=iso, level=level, early=early, lod=lod, cell=[x, y], bounds=bounds,
                                       offset=binary.tell(), count=len(rows)))
                    binary.write(rows.tobytes())
                print(iso, record["segments"], "ADM2 early" if record["skipAdm1"] else "", record["failures"], flush=True)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        name = f"region-segments-{digest[:24]}.bin"
        path.replace(OUT / name)
        national = read_json(border)
        national.pop("lines")
        write_json(OUT / "region-field.json", dict(schemaVersion=1, crs="EPSG:3857",
                   segments=name, segmentSha256=digest, national=national, simplificationMeters=LEVELS,
                   chunks=chunks, countries=records, pendingCountries=[r["iso"] for r in records if r["pending"] or r["failures"]]))
    missing_downloads = sum(len(record["failures"]) for record in records)
    print(f"Region field: {len(records)} countries/territories, {len(chunks)} indexed chunks, {missing_downloads} failed downloads")
    if missing_downloads:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
