"""Compile the fixed OSM Planet snapshot into the Nomos transport field."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from storage.field_sources import BuildPath, cache_path, BUILD, require_staging
import shutil
import subprocess
import tempfile
from uuid import uuid4

import numpy as np
import osmium
import shapely

from regions.region_index_io import MAX_LAT, RADIUS, ROOT, WORLD, project_3857_coords
from water.water_vector_tiles import midpoint_cells

PLANET = BuildPath(ROOT) / "b-Data/源数据/90g数据暂存/planet-261116.osm.pbf"
OUTPUT = BUILD / "交通场"
ROAD_CLASSES = ("motorway", "trunk", "primary", "secondary", "tertiary")
HALF_WIDTHS = dict(zip(ROAD_CLASSES, (14, 11, 8, 6, 4)))


def digest_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(value: dict) -> bytes:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def extract_roads(source: Path, target: Path) -> None:
    if target.is_file():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_suffix(f".{uuid4().hex}.partial.osm.pbf")
    command = ["osmium"]
    paths = [str(source), str(pending)]
    if not shutil.which("osmium") and shutil.which("wsl.exe"):
        command = ["wsl.exe", "-e", "osmium"]
        paths = [subprocess.check_output(["wsl.exe", "-e", "wslpath", "-a", path], encoding="utf-8").strip()
                 for path in paths]
    highways = ",".join([*ROAD_CLASSES, *(name + "_link" for name in ROAD_CLASSES)])
    print(f"Filtering roads from {source.name}", flush=True)
    try:
        subprocess.run([*command, "tags-filter", paths[0], "w/highway=" + highways, "-t", "-o", paths[1]], check=True)
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)
    print(f"Road extract: {target.stat().st_size:,} bytes", flush=True)


def road_segments(a: np.ndarray, b: np.ndarray, widths: np.ndarray) -> np.ndarray:
    east = np.flatnonzero(b[:, 0] - a[:, 0] < -WORLD / 2)
    west = np.flatnonzero(b[:, 0] - a[:, 0] > WORLD / 2)
    rows = np.empty((len(a) + len(east) + len(west), 6), dtype=np.float64)
    rows[:len(a), :2], rows[:len(a), 2:4] = a, b
    rows[:len(a), 4] = widths
    end = len(a)
    for crossings, edge in ((east, WORLD / 2), (west, -WORLD / 2)):
        if not len(crossings):
            continue
        start, stop = a[crossings], b[crossings]
        span = stop[:, 0] + 2 * edge - start[:, 0]
        t = np.divide(edge - start[:, 0], span, out=np.zeros_like(span), where=np.abs(span) > 1e-6)
        y = start[:, 1] + t * (stop[:, 1] - start[:, 1])
        rows[crossings, 2:4] = np.column_stack((np.full(len(y), edge), y))
        rows[end:end + len(y), :2] = np.column_stack((np.full(len(y), -edge), y))
        rows[end:end + len(y), 2:4] = stop
        rows[end:end + len(y), 4] = widths[crossings]
        end += len(y)
    rows[:, 4] *= np.cosh((rows[:, 1] + rows[:, 3]) / (2 * RADIUS))
    rows[:, 5] = rows[:, 4]
    return rows[np.any(rows[:, :2] != rows[:, 2:4], axis=1)]


class TileSpool:
    def __init__(self, folder: Path, step: int):
        self.folder, self.step = folder, step
        self.pending: list[np.ndarray] = []
        self.segments = 0
        self.tiles: dict[int, dict] = {}

    def add(self, rows: np.ndarray) -> None:
        if len(rows):
            self.pending.append(rows)
            self.segments += len(rows)
        if self.segments >= 1_000_000:
            self.flush()

    def flush(self) -> None:
        if not self.pending:
            return
        rows = np.concatenate(self.pending)
        self.pending.clear()
        self.segments = 0
        tile_y, tile_x = midpoint_cells(rows[:, :2], rows[:, 2:4], self.step)
        stride = 360 // self.step
        keys = tile_y * stride + tile_x
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        starts = np.r_[0, np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1, len(order)]
        for lo, hi in zip(starts[:-1], starts[1:]):
            key = int(sorted_keys[lo])
            cell_y, cell_x = divmod(key, stride)
            west, south = cell_x * self.step - 180, cell_y * self.step - 90
            block = rows[order[lo:hi]]
            bounds = [float(block[:, [0, 2]].min()), float(block[:, [1, 3]].min()),
                      float(block[:, [0, 2]].max()), float(block[:, [1, 3]].max())]
            if key not in self.tiles:
                lon = west + self.step / 2
                lat = np.clip(south + self.step / 2, -MAX_LAT, MAX_LAT)
                self.tiles[key] = {"bounds": [west, south, west + self.step, south + self.step],
                                   "origin": [RADIUS * math.radians(lon), RADIUS * math.asinh(math.tan(math.radians(lat)))],
                                   "mercatorBounds": bounds, "count": 0}
            tile = self.tiles[key]
            previous = tile["mercatorBounds"]
            tile["mercatorBounds"] = [min(previous[0], bounds[0]), min(previous[1], bounds[1]),
                                      max(previous[2], bounds[2]), max(previous[3], bounds[3])]
            tile["count"] += len(block)
            block[:, [0, 2]] -= tile["origin"][0]
            block[:, [1, 3]] -= tile["origin"][1]
            with self.path(key).open("ab") as stream:
                stream.write(block.astype("<f4").tobytes())

    def path(self, key: int) -> Path:
        return self.folder / f"{self.step}-{key}.bin"

    def pack(self, output) -> list[dict]:
        self.flush()
        for key, tile in sorted(self.tiles.items()):
            tile["offset"] = output.tell() // 24
            with self.path(key).open("rb") as stream:
                shutil.copyfileobj(stream, output, 1 << 20)
        return [tile for _, tile in sorted(self.tiles.items())]


def pack_batch(geometries: list[bytes], widths: list[int], detail: TileSpool, overview: TileSpool) -> None:
    if not geometries:
        return
    points, group = shapely.get_coordinates(shapely.from_wkb(geometries), return_index=True)
    xy = project_3857_coords(points)
    half_widths = np.asarray(widths)
    connected = group[:-1] == group[1:]
    a, b, ids = xy[:-1][connected], xy[1:][connected], group[:-1][connected]
    detail.add(road_segments(a, b, half_widths[ids]))

    major = half_widths >= HALF_WIDTHS["primary"]
    seam = np.zeros(len(geometries), dtype=bool)
    seam[ids[np.abs(a[:, 0] - b[:, 0]) > WORLD / 2]] = True
    exact = (major & seam)[ids]
    overview.add(road_segments(a[exact], b[exact], half_widths[ids[exact]]))
    simple = major & ~seam
    if simple.any():
        kept = simple[group]
        local_ids = np.cumsum(simple)[group[kept]] - 1
        lines = shapely.linestrings(xy[kept], indices=local_ids)
        reduced = shapely.simplify(lines, 800, preserve_topology=False)
        coords, owners = shapely.get_coordinates(reduced, return_index=True)
        connected = owners[:-1] == owners[1:]
        overview.add(road_segments(coords[:-1][connected], coords[1:][connected], half_widths[simple][owners[:-1][connected]]))


def collect_ways(extract: Path, detail: TileSpool, overview: TileSpool) -> Counter:
    ways = Counter()
    geometries, widths = [], []
    total = points = 0
    factory = osmium.geom.WKBFactory()
    features = osmium.FileProcessor(extract).with_locations("sparse_file_array")
    features.with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
    for way in features:
        kind = way.tags.get("highway", "").removesuffix("_link")
        if kind not in HALF_WIDTHS or way.tags.get("access") in ("no", "private") or way.tags.get("area") == "yes":
            continue
        count = len(way.nodes)
        if count < 2:
            continue
        try:
            linestring = factory.create_linestring(way, osmium.geom.use_nodes.ALL)
        except osmium.InvalidLocationError:
            continue
        geometries.append(bytes.fromhex(linestring))
        points += count
        widths.append(HALF_WIDTHS[kind])
        ways[kind] += 1
        total += 1
        if points >= 400_000:
            pack_batch(geometries, widths, detail, overview)
            geometries.clear()
            widths.clear()
            points = 0
        if total % 1_000_000 == 0:
            print(f"Packed {total:,} ways", flush=True)
    pack_batch(geometries, widths, detail, overview)
    return ways


def compile_roads(source: Path, extract: Path, output: Path) -> None:
    print(f"Packing roads from {extract.name}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pack-", dir=output) as work:
        work = Path(work)
        detail = TileSpool(work, 1)
        overview = TileSpool(work, 5)
        ways = collect_ways(extract, detail, overview)
        pending = work / "transport.bin"
        with pending.open("wb") as stream:
            tiles, overview_tiles = detail.pack(stream), overview.pack(stream)
        if not tiles:
            raise RuntimeError("No transport segments in source")
        metadata = {
            "version": 3, "sha256": digest_file(pending), "recordBytes": 24, "crs": "EPSG:3857",
            "source": {"file": source.name, "bytes": source.stat().st_size, "sha256": digest_file(source),
                       "attribution": "© OpenStreetMap contributors", "license": "ODbL 1.0"},
            "ways": dict(ways), "tiles": tiles, "overviewTiles": overview_tiles,
        }
        revision = hashlib.sha256(json_bytes(metadata)).hexdigest()
        filename = f"transport-{revision}.bin"
        if not (output / filename).exists():
            pending.replace(output / filename)
        metadata.update(revision=revision, file=filename)
        pending_json = work / "transport.json"
        pending_json.write_bytes(json_bytes(metadata) + b"\n")
        pending_json.replace(output / f"transport-{revision}.json")
        pending_json.write_bytes(json_bytes({"revision": revision}) + b"\n")
        pending_json.replace(output / "latest.json")
        print(f"Transport field ready: {sum(ways.values()):,} ways; revision {revision}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=PLANET)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--extract-only", action="store_true")
    args = parser.parse_args()
    args.output = require_staging(args.output)
    source = args.source.resolve(strict=True)
    # An optional filtered extract may be reused only for exactly the same source.
    target = cache_path('roads-v1', digest_file(source), source.stem + ".roads.pbf")
    extract_roads(source, target)
    if not args.extract_only:
        compile_roads(source, target, args.output.resolve())


if __name__ == "__main__":
    main()
