"""Close short gaps between already aligned sections of the same ADM0 line."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, box

from history.historical_europe import replacement_strip
from history.historical_hre import polygonal, read_shape_rings
from history.historical_modern_frontiers import AREA_EPSILON, apply_timeline
from regions.region_index_io import pack_parts


MAX_GAP_VERTICES = 20
EDGE = np.dtype([("a", "<u8"), ("b", "<u8")])


def coordinate_keys(points):
    # Both the atlas and its runtime use Float32 coordinates. Treat signed
    # zeros alike when recognising vertices on a modern edge.
    bits = np.ascontiguousarray(points, dtype="<f4").view("<u4").copy()
    bits[bits == 0x80000000] = 0
    return bits.view("<u8").ravel()


def edge_keys(a, b):
    result = np.empty(len(a), dtype=EDGE)
    result["a"] = np.minimum(a, b)
    result["b"] = np.maximum(a, b)
    return result


@dataclass(frozen=True, eq=False)
class Gap:
    part: int
    ring: int
    start: int
    stop: int
    old: np.ndarray
    reverse: bool


class ModernEdges:
    def __init__(self, lines):
        self.paths = []
        edges, path_ids, positions, directions = [], [], [], []
        for line in lines:
            points = np.asarray(line.coords, dtype="<f4")
            keys = coordinate_keys(points)
            keep = np.r_[True, keys[:-1] != keys[1:]]
            points, keys = points[keep], keys[keep]
            if len(points) < 2:
                continue
            edges.append(edge_keys(keys[:-1], keys[1:]))
            path_ids.append(np.full(len(keys) - 1, len(self.paths), dtype=np.int32))
            positions.append(np.arange(len(keys) - 1, dtype=np.int32))
            directions.append(keys[:-1] < keys[1:])
            self.paths.append((points, keys[0] == keys[-1]))
        edge = np.concatenate(edges) if edges else np.empty(0, dtype=EDGE)
        order = edge.argsort(kind="stable")
        self.edges = edge[order]
        self.path_ids = np.concatenate(path_ids)[order] if edges else order
        self.positions = np.concatenate(positions)[order] if edges else order
        self.directions = np.concatenate(directions)[order] if edges else order
        equal = self.edges[1:] == self.edges[:-1]
        self.unique_edge = ~(np.r_[False, equal] | np.r_[equal, False]) if edges else order.astype(bool)

    def ring_gaps(self, points, part, ring):
        if not len(self.edges) or len(points) < 3:
            return
        keys = coordinate_keys(points)
        next_keys = np.roll(keys, -1)
        edges = edge_keys(keys, next_keys)
        where = np.minimum(self.edges.searchsorted(edges), len(self.edges) - 1)
        matched = np.flatnonzero((self.edges[where] == edges) & self.unique_edge[where])
        if len(matched) < 2:
            return

        following = np.roll(matched, -1)
        steps = (following - matched) % len(points)
        candidates = (steps >= 2) & (steps <= MAX_GAP_VERTICES + 2)
        for left, right, step in zip(matched[candidates], following[candidates], steps[candidates]):
            a, b = where[left], where[right]
            path = self.path_ids[a]
            forward = (keys[left] < next_keys[left]) == self.directions[a]
            if (path != self.path_ids[b]
                    or forward != ((keys[right] < next_keys[right]) == self.directions[b])):
                continue
            start, stop = int(self.positions[a]) + int(forward), int(self.positions[b]) + int(not forward)
            if not forward:
                start, stop = stop, start
            coords, closed = self.paths[path]
            if closed:
                start %= len(coords) - 1
                stop %= len(coords) - 1
            elif start > stop:
                continue
            old = points[np.arange(left + 1, left + step + 1) % len(points)]
            yield (int(path), start, stop), Gap(part, ring, int((left + 1) % len(points)),
                                               int(right), old, not forward)

    def bridge(self, key):
        path, start, stop = key
        coords, _ = self.paths[path]
        return (coords[start:stop + 1] if start <= stop
                else np.concatenate((coords[start:-1], coords[:stop + 1])))


def replace_ring(points, edits):
    origin = min(gap.start for gap, _ in edits)
    points = np.concatenate((points[origin:], points[:origin]))
    spans = sorted((((gap.start - origin) % len(points), gap, modern) for gap, modern in edits),
                   key=lambda edit: edit[0])
    result, cursor = [], 0
    for start, gap, modern in spans:
        if start < cursor:
            return None
        result.extend((points[cursor:start], np.asarray(modern.coords)[:-1]))
        cursor = start + (gap.stop - gap.start) % len(points)
    result.append(points[cursor:])
    return np.concatenate(result)


def part_polygon(parts, rings, part, edits=()):
    first, count = parts[part][4:6]
    contours = list(rings[first:first + count])
    by_ring = defaultdict(list)
    for edit in edits:
        by_ring[edit[0].ring].append(edit)
    for ring, changes in by_ring.items():
        contour = replace_ring(contours[ring - first], changes)
        if contour is None or len(contour) < 3:
            return None
        contours[ring - first] = contour
    return Polygon(contours[0], contours[1:])


def repair_regions(base, output, records, polities, modern_lines):
    modern = ModernEdges(modern_lines)
    bounds = {(row["byteOffset"], row["byteLength"]): box(*row["bounds"]) for row in records}

    @lru_cache(maxsize=96)
    def read_parts(shape):
        offset, length = shape
        return read_shape_rings(base, {"byteOffset": offset, "byteLength": length})

    @lru_cache(maxsize=None)
    def gaps(shape):
        parts, rings = read_parts(shape)
        return tuple(entry for j, (_, _, _, _, first, count) in enumerate(parts)
                     for ring in range(first, first + count)
                     for entry in modern.ring_gaps(rings[ring], j, ring))

    def footprint(shape, window):
        parts, rings = read_parts(shape)
        x0, y0, x1, y1 = window
        cuts = []
        for j, (a, b, c, d, _, _) in enumerate(parts):
            if a <= x1 and b <= y1 and c >= x0 and d >= y0:
                cut = shapely.clip_by_rect(part_polygon(parts, rings, j), *window)
                if not cut.is_valid:
                    cut = shapely.make_valid(cut, method="structure", keep_collapsed=False)
                cuts.append(polygonal(cut))
        return shapely.union_all(cuts)

    @lru_cache(maxsize=None)
    def sweep(a, b, reference, old):
        path = LineString(old)
        strip = replacement_strip(path, reference)
        if strip.is_empty:
            return strip, None
        x0, y0, x1, y1 = strip.bounds
        window = (x0 - 2, y0 - 2, x1 + 2, y1 + 2)
        left, right = footprint(a, window), footprint(b, window)
        if (not strip.is_valid or strip.difference(left.union(right)).area > AREA_EPSILON
                or strip.intersection(left).intersection(right).area > AREA_EPSILON):
            return None, None
        return strip, window

    @lru_cache(maxsize=1000)
    def candidate_polygon(shape, part, edits):
        return part_polygon(*read_parts(shape), part, edits)

    @lru_cache(maxsize=None)
    def pack(shape, edits):
        parts, rings = read_parts(shape)
        changed = dict(edits)
        polygons = [candidate_polygon(shape, part, changed[part]) if part in changed
                    else part_polygon(parts, rings, part) for part in range(len(parts))]
        blob, new_bounds = pack_parts(polygons)
        patch = dict(byteOffset=output.tell(), byteLength=len(blob), bounds=new_bounds)
        output.write(blob)
        return patch

    repaired = set()

    @lru_cache(maxsize=None)
    def evaluate(keys):
        candidates = defaultdict(list)
        for country, shape in enumerate(keys):
            for reference, gap in gaps(shape):
                candidates[reference].append((country, gap))
        tree = shapely.STRtree([bounds[shape] for shape in keys])
        changes = defaultdict(dict)
        strips = defaultdict(list)
        matched = {}
        for reference, owners in sorted(candidates.items()):
            if len(owners) < 2:
                continue
            coords = modern.bridge(reference)
            line = LineString(coords if len(coords) > 1 else (coords[0], coords[0]))
            for (i, left), (j, right) in combinations(owners, 2):
                if i == j or not LineString(left.old).equals(LineString(right.old)):
                    continue
                # Sharing the same two anchors is insufficient by itself.
                # Both territories must have the same old frontier in between.
                a, b = keys[i], keys[j]
                strip, window = sweep(a, b, line, tuple(map(tuple, left.old)))
                if strip is None:
                    continue
                if window is not None and any(
                    k not in (i, j) and not strip.relate_pattern(footprint(keys[k], window), "FF*F*****")
                    for k in tree.query(strip, predicate="intersects")
                ):
                    continue
                if any(strip.intersection(previous).area > AREA_EPSILON
                       for k in (i, j) for previous in strips[k]):
                    continue
                patches = []
                for k, gap in ((i, left), (j, right)):
                    # Use the shared, hashable line in the packing cache.
                    new_line = line.reverse() if gap.reverse else line
                    edits = (*changes[k].get(gap.part, ()), (gap, new_line))
                    candidate = candidate_polygon(keys[k], gap.part, edits)
                    if candidate is None or not candidate.is_valid or candidate.is_empty:
                        break
                    patches.append((k, gap.part, edits))
                else:
                    for k, part, edits in patches:
                        changes[k][part] = edits
                        strips[k].append(strip)
                    old = tuple(map(tuple, left.old))
                    repaired.add((reference, min(old, old[::-1])))
                    count, length = matched.get((i, j), (0, 0))
                    matched[i, j] = count + 1, length + round(line.length)
        patches = {i: pack(keys[i], tuple(sorted(parts.items()))) for i, parts in changes.items() if parts}
        return patches, matched

    updated, summary = apply_timeline(records, polities, evaluate, "frontiers with repaired gaps")
    return updated, len(repaired), len(summary)
