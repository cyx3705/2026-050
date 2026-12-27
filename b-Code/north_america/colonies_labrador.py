"""DATA-ATLANTIC-004. Retire the Hamilton Inlet witness over the northern interior.

The 1763 proclamation assigns a coastal fishery. York Fort (Chateau Bay)
does not establish a measured mainland district at Hamilton Inlet.
https://www.cirnac-rcaanc.gc.ca/eng/1370355181092/1607905122267
https://journals.lib.unb.ca/index.php/NFLDS/article/download/23071/26793?inline=1
"""
from functools import lru_cache
import numpy as np
import shapely as sh

from north_america.colonies_control import area, packed
from storage import boundary_field as bf, boundary_projection as bp, ownership_faces as of
from storage.field_sources import DATA

DATES = ['1763-01-01', '1772-01-01', '1775-01-01']
START, NAIN, END = map(bf.day, DATES)
OWNER = 477
HAMILTON = (-6601467.262760443, 7169791.983849884)
RETAIN = (
    (-8636973.262760444, 7365023.205114782),  # Hudson Bay enclave
    (-6540830.747049077, 7143047.573024338),  # South side of the inlet
    (-6595458.421133308, 7218337.706435048),  # North side of the inlet
    (-6899422.849216757, 7585404.495105915),  # Nain, from 1772
)


def retime_points(base):
    hit = ((base['id'] == OWNER) & (base['start'] == START) & (base['end'] == END)
           & (base['xy'] == HAMILTON).all(axis=1))
    if hit.sum() != 1:
        raise ValueError('Expected one Hamilton Inlet base witness')
    return base[~hit]


def retime_units(rows):
    keep, retired = [], []
    for r in rows:
        if r[3] == OWNER and r[4:6] == HAMILTON and r[0] < END and START < r[1]:
            retired.append(r[:3])
        else:
            keep.append(r)
    if sorted(retired) != [(a, b, level) for a, b in ((START, NAIN), (NAIN, END))
                           for level in (1, 2)]:
        raise ValueError('Unexpected northern unit intervals')
    return keep


def retime_boundaries(draft):
    # The interior and the surviving witnesses are already separate cells.
    # Do not promote the superseded French bay limit to a British frontier.
    return []


@lru_cache(2)
def _cells(start):
    points = (HAMILTON, *RETAIN[:3]) if start == START else (HAMILTON, *RETAIN)
    cells = {}
    for r in bp.pu.ROW.iter_unpack((DATA / bp.ROWS).read_bytes()):
        if r[2:4] != (2, OWNER) or not r[0] <= start < r[1] or r[4:6] not in points:
            continue
        cell, = area(*r[-2:]).geoms
        if r[4:6] in cells or not cell.is_valid or not sh.contains_xy(cell, *r[4:6]):
            raise ValueError('Invalid northern selection cell')
        cells[r[4:6]] = cell
    return tuple(cells[pt] for pt in points)


def patches(day):
    """The dated loss for grade/area checks. Apply the outline edit only once."""
    if not START <= day < END:
        return []
    return [(OWNER, sh.Polygon(), _cells(START if day < NAIN else NAIN)[0])]


def _verify_parity(parts):
    # Every original, retained and removed segment must cancel exactly in
    # even-odd space. Ignore only zero-length visits on the selection grid.
    rings = sh.get_rings(parts)
    sizes = sh.get_num_coordinates(rings)
    coords = sh.get_coordinates(rings).astype('<f4').view('<u8').ravel()
    _, index = np.unique(coords, return_inverse=True)
    edges = of.parity_edges(index.astype('<u8'), sizes)
    edges = np.sort(edges[(edges >> 32) != (edges & 0xffffffff)])
    if not np.array_equal(edges[::2], edges[1::2]):
        raise ValueError('Change outside the Hamilton Inlet cell')


@lru_cache(1)
def _original():
    record, = [r for r in bp.mg.read(bp.PLAN)['history']['records']
               if r['polityIndex'] == 38 and r['fromDate'] == DATES[0]]
    raw = packed(bp.SHAPES, record['byteOffset'], record['byteLength'])
    # The first component is an even-odd walk shared across all seven windows.
    # Its western part self-touches. Keep the walk and all five holes verbatim.
    sizes, _, vertices = of.shape_rings(raw)
    count = int(np.frombuffer(raw, '<u4', 6, 36)[5])
    ends = sizes[:count].cumsum(dtype=np.int64)
    rings = np.split(vertices[:ends[-1]].view('<f4').reshape(-1, 2), ends[:-1])
    return sh.Polygon(rings[0], rings[1:])


def _index(xy, point):
    i, = np.flatnonzero((xy == point).all(axis=1))
    return int(i)


@lru_cache(2)
def _replacement(start):
    prior = _original()
    lost, *islands = _cells(start)
    # Reopen the former shared side on the exact selection grid. These two
    # source junctions also occur on the common sovereign traversal.
    south = (-8702746., 6945037.)
    north = (-8714806., 8181361.5)
    old = sh.get_coordinates(prior.exterior)
    outline = sh.get_coordinates(lost.exterior)
    seam = outline[_index(outline, south):_index(outline, north) + 1]
    shell = np.vstack((old[:_index(old, south)], seam, old[_index(old, north) + 1:]))
    western = sh.Polygon(shell, list(prior.interiors))
    retained = [western, *sh.orient_polygons(islands)]
    _verify_parity([prior, lost, *retained])
    return prior, sh.MultiPolygon(retained)


def replacements(day, point_id):
    if point_id != OWNER or not START <= day < END:
        return []
    return [_replacement(START if day < NAIN else NAIN)]
