"""Area-share and in-county cut rules shared by the historical atlas compilers."""

from collections import defaultdict
from functools import lru_cache
import math

import numpy as np
from pyproj import Transformer
import shapely as sh
from shapely.geometry import Polygon

from history.historical_hre import dissolve, polygonal


MIN_SHARE, MAX_SHARE = 0.30, 0.70
SHARE_EPSILON = 1e-9
EQUAL_AREA = Transformer.from_crs(3857, 6933, always_xy=True)


def area(geometry):
    return sh.transform(geometry, EQUAL_AREA.transform, interleaved=False).area


def half_plane(bounds, normal, offset):
    normal = np.asarray(normal)
    tangent = np.array([-normal[1], normal[0]])
    x0, y0, x1, y1 = bounds
    magnitude = 4 * max(abs(x0), abs(x1), abs(y0), abs(y1), 1) + 1
    a, b = offset * normal - magnitude * tangent, offset * normal + magnitude * tangent
    return Polygon([a, b, b + magnitude * normal, a + magnitude * normal])


def split_area(parcel, normal, fraction, grid_size):
    x0, y0, x1, y1 = parcel.bounds
    corners = np.array([(x0, y0), (x0, y1), (x1, y0), (x1, y1)]) @ normal
    lo, hi = min(corners), max(corners)
    target = area(parcel) * fraction
    for _ in range(24):
        mid = (lo + hi) / 2
        cut = polygonal(sh.intersection(parcel, half_plane(parcel.bounds, normal, mid), grid_size=grid_size))
        if area(cut) > target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= (grid_size or 0.125):
            break
    return cut, polygonal(sh.difference(parcel, cut, grid_size=grid_size))


def fit_parcel(parcel, weights, grid_size):
    """Fit local cuts to the area shares of eligible owners, using only county geometry."""
    remaining = parcel
    for i, (name, weight, center) in enumerate(weights[:-1]):
        others = weights[i + 1:]
        rest = sum(w for _, w, _ in others)
        opposing = sum(w * p for _, w, p in others) / rest
        vector = center - opposing
        norm = np.linalg.norm(vector)
        normal = vector / norm if norm > (grid_size or 0.125) else np.array([1.0, 0.0])
        assigned, remaining = split_area(remaining, normal, weight / (weight + rest), grid_size)
        if not assigned.is_empty:
            yield name, assigned
        if remaining.is_empty:
            return
    yield weights[-1][0], remaining


def allocate_parcels(parcels, ownership, grid_size, owner_order=None):
    # Small historical polities keep their land at overlaps in the reference.
    ordered = owner_order or sorted(ownership, key=lambda name: (ownership[name].area, name))
    shapes = [ownership[name] for name in ordered]
    sh.prepare(shapes)
    owners = sh.STRtree(shapes)
    parcel_tree = sh.STRtree(parcels)
    candidates_by_parcel = [[] for _ in parcels]
    # Prepare each large historical shape once rather than using every parcel
    # as the query geometry against the full coastline of an empire.
    for rank, geom in enumerate(shapes):
        for index in parcel_tree.query(geom, predicate="intersects"):
            candidates_by_parcel[index].append(rank)

    @lru_cache(maxsize=192)
    def evidence_window(index, west, south, east, north):
        geom = sh.clip_by_rect(shapes[index], west - 1, south - 1, east + 1, north + 1)
        if not geom.is_valid:
            geom = sh.make_valid(geom, method="structure", keep_collapsed=False)
        geom = polygonal(geom)
        sh.prepare(geom)
        return geom

    allocation = defaultdict(list)
    cuts = defaultdict(list)
    counts = {"parcels": len(parcels), "split": 0, "rounded": 0, "nearest": 0}
    for parcel, candidates in zip(parcels, candidates_by_parcel):
        if len(candidates) == 1 and shapes[candidates[0]].covers(parcel):
            allocation[ordered[candidates[0]]].append(parcel)
            continue
        remaining = parcel
        overlaps = []
        if candidates and grid_size is None:
            x0, y0, x1, y1 = parcel.bounds
            span = 256_000
            window = (math.floor(x0 / span) * span, math.floor(y0 / span) * span,
                      math.ceil(x1 / span) * span, math.ceil(y1 / span) * span)
        for position, i in enumerate(candidates):
            evidence = evidence_window(i, *window) if grid_size is None else shapes[i]
            covered_all = sh.covers(evidence, remaining)
            covered = remaining if covered_all else polygonal(sh.intersection(remaining, evidence, grid_size=grid_size))
            if not covered.is_empty:
                overlaps.append((ordered[i], area(covered), np.asarray(covered.centroid.coords[0])))
                if covered_all:
                    break
                if position + 1 < len(candidates):
                    subtract = evidence if grid_size is None else covered
                    remaining = polygonal(sh.difference(remaining, subtract, grid_size=grid_size))
                    if remaining.is_empty:
                        break
        if not overlaps:
            allocation[ordered[owners.nearest(parcel.representative_point())]].append(parcel)
            counts["nearest"] += 1
            continue
        overlaps.sort(key=lambda entry: (-entry[1], entry[0]))
        total = area(parcel)
        name, weight, center = overlaps[0]
        overlaps[0] = (name, weight + max(0.0, total - sum(row[1] for row in overlaps)), center)
        selected = [row for row in overlaps
                    if MIN_SHARE - SHARE_EPSILON <= row[1] / total <= MAX_SHARE + SHARE_EPSILON]
        if len(selected) >= 2:
            counts["split"] += 1
            for name, piece in fit_parcel(parcel, selected, grid_size):
                cuts[name].append(piece)
        else:
            counts["rounded"] += len(overlaps) > 1
            allocation[overlaps[0][0]].append(parcel)
    fitted = {}
    for name in sorted(allocation.keys() | cuts.keys()):
        if grid_size is not None:
            fitted[name] = polygonal(sh.union_all(allocation[name] + cuts[name], grid_size=grid_size))
            continue
        whole = dissolve(allocation[name], disjoint=True)
        fitted[name] = polygonal(sh.union_all([whole, *cuts[name]])) if cuts[name] else whole
    return fitted, counts
