"""DATA-ATLANTIC-004. Splice British parity walks at restored homelands."""
import numpy as np
import shapely as sh
from storage import boundary_projection as bp


def _edges(path):
    pts = np.ascontiguousarray(path, '<f4').view('<u8').ravel()
    return np.stack((pts[:-1], pts[1:]), axis=1).view('V16').ravel()


def _runs(path, drop):
    if not drop.any():
        yield path
        return
    if drop.all():
        return
    pivot = np.flatnonzero(drop)[0]
    p = np.roll(path[:-1], -pivot, axis=0)
    mask = np.roll(drop, -pivot)
    starts = np.flatnonzero(~mask & np.roll(mask, 1))
    ends = np.flatnonzero(~mask & np.roll(mask, -1))
    for x, y in zip(starts, ends, strict=True):
        yield np.vstack((p[x:y+1], p[(y+1) % len(p)]))


def _cycles(runs):
    pool = {}
    for path in runs:
        key = path[0].tobytes()
        if key in pool:
            raise ValueError('Ambiguous dated junction')
        pool[key] = path
    while pool:
        origin, path = pool.popitem()
        links = [path[:-1]]
        while (node := path[-1].tobytes()) != origin:
            path = pool.pop(node)
            links.append(path[:-1])
        yield np.concatenate(links)


def _blocks(path, probes):
    starts = np.arange(0, len(path)-1, 256)
    low = np.minimum(np.minimum.reduceat(path[:-1], starts), np.minimum.reduceat(path[1:], starts))
    high = np.maximum(np.maximum.reduceat(path[:-1], starts), np.maximum.reduceat(path[1:], starts))
    blocks = sh.STRtree(sh.box(*low.T, *high.T))
    _, groups = blocks.query(probes)
    at = (starts[np.unique(groups), None] + np.arange(256)).ravel()
    return at[at < len(path)-1]


def _node(path, lost):
    # Find the few original edges on which an administrative intersection
    # falls between vertices. Read-only blocks avoid indexing the entire coast.
    # The Mi'kmaq coast contains one half-metre backtrack across the next
    # segment. Remove its tip only when the incoming coast uses the same
    # resolved two-endpoint link. The unedited epochs retain the original.
    start = (-7228005., 5896510.5)
    tip = (-7228005.5, 5896510.5)
    end = (-7227998.5, 5896508.5)
    if lost.boundary.covers(sh.LineString([start, end])):
        j, = np.flatnonzero((path == tip).all(axis=1))
        if not np.array_equal(path[j-1:j+2], [start, tip, end]):
            raise ValueError('Unexpected Mi’kmaq shoreline junction')
        path = np.delete(path, j, axis=0)
    vertices = sh.get_coordinates(lost)
    cloud = sh.STRtree(sh.points(vertices))
    at = _blocks(path, cloud.geometries)
    lines = sh.linestrings(np.stack([path[at], path[at+1]], axis=1))
    i, j = cloud.query(lines, predicate='dwithin', distance=1e-6)
    i = at[i]
    z = vertices[j].astype('<f4')
    keep = (z != path[i]).any(axis=1) & (z != path[i+1]).any(axis=1)
    i, z = i[keep], z[keep]
    order = np.lexsort((((z-path[i]) * (path[i+1]-path[i])).sum(axis=1), i))
    p = np.insert(path, i[order]+1, z[order], axis=0)
    return p, np.sort(np.r_[at+np.searchsorted(i[order], at), i[order]+1+np.arange(len(i))])


def _contacts(shell, cancel, additions):
    # The inherited walk can touch itself. Check new sides only, including
    # all places where they could contact a retained side on the packed grid.
    xy = np.concatenate([np.stack((r[:-1], r[1:]), axis=1) for r in additions])
    fresh = sh.linestrings(xy)
    ids = _blocks(shell, fresh)
    ids = ids[~cancel[ids]]
    kept = sh.linestrings(np.stack([shell[ids], shell[ids+1]], axis=1))
    a, b = sh.STRtree(fresh).query(kept, predicate='intersects')
    conflicts = sh.relate_pattern(kept[a], fresh[b], 'T********')
    if conflicts.any():
        k = np.flatnonzero(conflicts)[0]
        raise ValueError(('British edge crosses restored district', kept[a[k]], fresh[b[k]]))


def _splice(shell, lost):
    p, ids = _node(shell, lost)
    rings = sh.get_rings(sh.get_parts(sh.orient_polygons(lost, exterior_cw=True)))
    cuts = [sh.get_coordinates(r).astype('<f4') for r in rings]
    cuts = [r[np.r_[True, (r[1:] != r[:-1]).any(axis=1)]] for r in cuts]
    sides = np.concatenate([_edges(r) for r in cuts])
    opposite = np.column_stack([p[ids+1], p[ids]]).view('V16').ravel()
    common, i, j = np.intersect1d(opposite, sides, return_indices=True)
    # Each common edge is consumed once, in opposite directions. All other
    # segments enter exactly one directed closed walk.
    cancel = np.zeros(len(p)-1, bool)
    cancel[ids[i]] = True
    used = np.zeros(len(sides), bool)
    used[j] = True
    masks = np.split(used, np.cumsum([len(r)-1 for r in cuts[:-1]]))
    additions = [path for r, mask in zip(cuts, masks, strict=True) for path in _runs(r, mask)]
    _contacts(p, cancel, additions)
    cycles = list(_cycles([*_runs(p, cancel), *additions]))
    if sum(map(len, cycles)) != len(p)-1 + len(sides) - 2*len(common):
        raise ValueError('Incomplete British edge partition')
    return cycles


def _components(main, lost):
    if not lost.is_valid or not sh.is_ccw(main.exterior):
        raise ValueError('Unexpected source orientation or invalid homeland')
    rounded = sh.transform(lost, lambda xy: xy.astype('<f4').astype('f8'))
    if not rounded.is_valid:
        raise ValueError(('Invalid rounded district', sh.is_valid_reason(rounded)))
    shell = sh.get_coordinates(main.exterior).astype('<f4')
    loops = _splice(shell, lost)
    land, holes = [], list(main.interiors)
    for loop in loops:
        if len(loop) < 3:
            raise ValueError('Collapsed residual')
        g = sh.Polygon(loop)
        if not g.area:
            raise ValueError(('Invalid British residual', g.bounds, sh.is_valid_reason(g)))
        if sh.is_ccw(g.exterior):
            land.append(g)
        else:
            holes.append(g.exterior)
    land.sort(key=lambda g: -g.area)
    for hole in holes:
        inside = sh.point_on_surface(sh.Polygon(hole))
        parent = next(j for j in reversed(range(len(land))) if land[j].contains(inside))
        p = land[parent]
        land[parent] = sh.Polygon(p.exterior, [*p.interiors, hole])
    error = sum(p.area for p in land) + lost.area - main.area
    if abs(error) > lost.length:
        raise ValueError(('Area mismatch on the one-metre storage grid', error))
    return land


def subtract(raw, lost):
    """Replace the British mainland; all other components retain their rings."""
    if lost.is_empty:
        return raw
    main, *others = bp.gl.polygons(raw)
    land = _components(main, lost)
    return bp.payload(sh.GeometryCollection([*land, *others]))
