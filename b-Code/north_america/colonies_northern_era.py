"""DATA-ATLANTIC-005. Keep the unassigned Labrador interior out of BNA.

The later boundary of the provisional district of Ungava is not an
18th-century British occupation line. Use the inherited western divide
and the active administrative side. Keep Nain through the 1809 coastal
transfer, then leave Newfoundland and the Canadian admission unchanged.
https://www.heritage.nf.ca/articles/politics/pdf/labrador-boundary-dispute-documents.pdf
https://www.justice.gc.ca/eng/rp-pr/csj-sjc/constitution/lawreg-loireg/p1t31.html
"""
from collections import defaultdict, deque
from functools import lru_cache

import numpy as np
import shapely as sh

from north_america import colonies_control as cc, colonies_nodes as nodes
from north_america.colonies_labrador import RETAIN
from storage import boundary_field as bf, boundary_edit as ed, boundary_projection as bp

DATES = ['1775-01-01', '1809-03-30', '1867-07-01']
FIRST, TRANSFER, LAST = map(bf.day, DATES)
OWNER = 485
NAIN = RETAIN[-1]
WEST = (-8714806., 8181361.5)
NORTH = (-7953087., 6771751.)
SOUTH = (-7954924., 6769536.)
HEADS = ((-6362502.5, 6699182.), (-6360784.5, 6787620.))


def _position(path, point):
    i, = np.flatnonzero((path == point).all(axis=1))
    return int(i)


@lru_cache(1)
def _source():
    # Trace exact doubles on the last day of the pre-revolution network.
    # The old selection outlines contain extra rounded junctions; do not
    # copy these into the boundary field.
    draft = ed.active()
    area = (-8800000., 6700000., -7700000., 8230000.)
    prev = draft.query(FIRST-1, FIRST, area, 1)
    graph = defaultdict(set)
    for x, y, u, v in prev['xy']:
        graph[x, y].add((u, v))
        graph[u, v].add((x, y))
    root = (-7959977.5, 6769495.5)
    target, = [p for p in graph if tuple(np.float32(p)) == WEST]
    path = {root: None}
    queue = deque([root])
    while queue and target not in path:
        parent = queue.popleft()
        for pt in sorted(graph[parent]):
            if pt not in path:
                path[pt] = parent
                queue.append(pt)
    west = [target]
    while west[-1] != root:
        west.append(path[west[-1]])
    current = draft.query(FIRST, FIRST+1, area, 1)
    if not np.any((current['xy'] == (*SOUTH, *NORTH)).all(axis=1)):
        raise ValueError('Missing northern Quebec junction')
    old, = [v for v in graph[root] if v == (-7952797., 6770956.5)]
    join = sh.LineString([root, old]).intersection(sh.LineString([SOUTH, NORTH]))
    west = np.array([join.coords[0], *reversed(west)])
    if len(west) != 520 or not sh.LineString(west).is_simple:
        raise ValueError('Changed western divide')
    previous = draft.query(FIRST-1, FIRST, (-6979205., 7561109., -6817480., 7758401.), 1)
    line, = [p for p in ed.chains(previous['xy']) if len(p.coords) == 16]
    nain = sh.get_coordinates(line)
    if nain[0, 1] > nain[-1, 1]:
        nain = nain[::-1]
    return west, nain


def retime_boundaries(draft):
    west, nain = _source()
    groups = {(DATES[0], DATES[2]): np.column_stack((west[:-1], west[1:])),
              (DATES[0], DATES[1]): np.column_stack((nain[:-1], nain[1:]))}
    # These terminal nodes already coincide with the exact ocean edges.
    # Only the southern junction needs splitting, on its inherited edge.
    jobs, _ = nodes.insert(draft, groups, coastal=False)
    return jobs


@lru_cache(2)
def _link(transferred):
    # The active grade-7 outline is the southern side of the unallocated
    # interior. It already contains the same grid nodes as the province.
    day = TRANSFER if transferred else FIRST
    windows = ed.mg.read(bp.LEVEL)['windows']
    w, = [v for v in windows if v['owner'] == 'British North America'
          and v['start'] <= day < v['end']]
    counts, labels, packed = cc.original(w)[2]
    paths = np.split(packed.view('<f4').reshape(-1, 2), counts.cumsum(dtype=int)[:-1])
    ring, = [p for p, label in zip(paths, labels, strict=True)
             if label == 7 and np.any((p == NORTH).all(axis=1))]
    at = _position(ring, NORTH)
    path = np.roll(ring, -at, axis=0)
    start = _position(path, HEADS[transferred])
    link = np.vstack([path[start::-1], _source()[0].astype('<f4')])
    if not sh.LineString(link).is_simple:
        raise ValueError('Northern divide self-intersection')
    return link


def _post(shell):
    inland = _source()[1].astype('<f4')
    left, right = (_position(shell, pt) for pt in inland[[0, -1]])
    poly = sh.Polygon(np.vstack([shell[left:right+1], inland[-2:0:-1]]))
    if not poly.is_valid or not sh.contains_xy(poly, *NAIN):
        raise ValueError('Nain no longer closes on the dated mainland')
    return poly


def _active(raw, day):
    parts = bp.gl.polygons(raw)
    main = parts[0]
    shell = sh.get_coordinates(main.exterior)
    link = _link(day >= TRANSFER)
    left, right = (_position(shell, pt) for pt in link[[0, -1]])
    return parts, shell, link, left, right


def revise(raw, ownerId, day):
    if ownerId != OWNER or not FIRST <= day < LAST:
        return raw
    parts, shell, link, left, right = _active(raw, day)
    remaining = sh.LineString(np.vstack([shell[right:], shell[1:left+1]]))
    ends = sh.MultiPoint(link[[0, -1]])
    if not remaining.intersection(sh.LineString(link)).equals(ends):
        raise ValueError('Northern junction crosses the inherited coast')
    parts[0] = sh.Polygon(np.vstack([shell[:left], link, shell[right+1:]]),
                          list(parts[0].interiors))
    if day < TRANSFER:
        parts.append(_post(shell))
    return bp.payload(sh.GeometryCollection(parts))


@lru_cache(2)
def _closed_loss(coast, transferred):
    # The old coast contains self-intersections. Only node the discarded
    # walk and select by its original even-odd membership.
    path = np.frombuffer(coast, '<f4').reshape(-1, 2)
    if not transferred:
        arc = _source()[1].astype('<f4')
        a, b = (_position(path, p) for p in arc[[0, -1]])
        path = np.vstack([path[:a], arc, path[b+1:]])
    ring = sh.Polygon(np.vstack([path, _link(transferred)[-2:0:-1]]))
    parts = sh.get_parts(sh.polygonize(sh.get_parts(sh.node(ring.boundary))))
    sh.prepare(ring)
    lost = sh.coverage_union_all(parts[sh.contains(ring, sh.point_on_surface(parts))])
    if not lost.is_valid or abs(lost.area - ring.area) > 200 or sh.contains_xy(lost, *NAIN):
        raise ValueError('Invalid northern loss mask')
    return lost


def loss(raw, ownerId, day):
    if ownerId != OWNER or not FIRST <= day < LAST:
        return sh.Polygon()
    _, shell, _, left, right = _active(raw, day)
    return _closed_loss(shell[left:right+1].astype('<f4').tobytes(), day >= TRANSFER)


def retime_points(base):
    prior = base[(base['id'] == 477) & (base['end'] == FIRST)
                 & (base['xy'] == NAIN).all(axis=1)]
    if len(prior) != 1:
        raise ValueError('Missing original Nain witness')
    prior['start'], prior['end'], prior['id'] = FIRST, TRANSFER, OWNER
    return np.concatenate((base, prior))


def retime_units(rows, append):
    record, = [r for r in ed.mg.read(bp.PLAN)['history']['records']
               if r['polityIndex'] == 506 and r['fromDate'] == DATES[0]]
    raw = cc.packed(bp.SHAPES, record['byteOffset'], record['byteLength'])
    poly = _post(sh.get_coordinates(bp.gl.polygons(raw)[0].exterior))
    data = bp.payload(poly)
    offset = append(data)
    return [*rows, *((FIRST, TRANSFER, tier, OWNER, *NAIN, *NAIN,
                      *poly.bounds, offset, len(data)) for tier in (1, 2))]
