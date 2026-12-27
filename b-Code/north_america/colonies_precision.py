"""DATA-ATLANTIC-002. Reuse dated integer vertices on shared province lines.

Rounding intersections with the inherited English footprint to the one metre
selection lattice put three T-junctions slightly across adjacent straight
segments. Keep every source vertex and insert the opposite side's exact
node into the matching segment, irrespective of ring direction. No tolerance
search or shoreline replacement. Coordinates are EPSG:3857 metres.
"""
import numpy as np
import shapely as sh


# Receiving province, period, segment ends, node from the opposite bank.
NODES = (
    # NH receives the MA junction near the Merrimack.
    ('nh', '1727-01-01', '1763-01-01', (-7969491, 5266999), (-7946764, 5266239), (-7969490, 5266999)),
    # VA receives the MD junctions along the Potomac.
    ('va', '1653-01-01', '1775-01-01', (-8574280, 4633965), (-8576369, 4636134), (-8574284, 4633969)),
    ('va', '1653-01-01', '1775-01-01', (-8599120, 4663231), (-8599059, 4663482), (-8599064, 4663463)),
)


def correct(code, day, g):
    """Node only segments present on this date. Applying twice is a no-op."""
    edits = [(a, b, p) for who, start, end, a, b, p in NODES
             if code == who and start <= day < end]
    if not edits:
        return g
    parts = sh.get_parts(g)
    west, south, east, north = sh.bounds(parts).T
    changed = False
    for a, b, point in edits:
        x, y = a
        for i in np.flatnonzero((west <= x) & (x <= east) & (south <= y) & (y <= north)):
            rings = sh.get_rings(parts[i])
            for j, ring in enumerate(rings):
                xy = sh.get_coordinates(ring)
                at = (xy[:, 0] == x) & (xy[:, 1] == y)
                if not at.any():
                    continue
                to = (xy[:, 0] == b[0]) & (xy[:, 1] == b[1])
                hits = np.flatnonzero((at[:-1] & to[1:]) | (to[:-1] & at[1:]))
                if hits.size:
                    k, = hits
                    rings[j] = sh.LinearRing(np.insert(xy, k + 1, point, axis=0))
                    parts[i] = sh.Polygon(rings[0], rings[1:])
                    changed = True
    if not changed:
        return g
    result = parts[0] if g.geom_type == 'Polygon' else sh.MultiPolygon(parts)
    if not result.is_valid:
        raise ValueError((code, day, sh.is_valid_reason(result)))
    return result
