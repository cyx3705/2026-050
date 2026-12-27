"""DATA-ATLANTIC-002. Read-only review of packed, dated colony candidates.

Reference dates follow the AHCB chronologies and documented settlement
estimates in colonies_{south,middle,new_england}. Keep this reference
independent of the generator. Dates are exclusive at the right. City probes
are fixed representative sites, not new control points. Report unrepresented
sites separately: the candidate excludes other sovereigns and existing units.
Areas are projected square metres (EPSG:3857), not geodetic land statistics.
"""
from collections import OrderedDict, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import shapely as sh
from pyproj import Transformer
from storage.great_lakes import polygons

# The 1607 foundation is a site, with no English territory until 1609.
FIRST, END = '1609-01-01', '1775-01-01'
TERMS = {
    'va': [(FIRST, END)],
    'md': [('1634-03-25', END)],
    'carolina': [('1664-12-01', '1712-05-09')],
    'nc': [('1712-05-09', END)],
    'sc': [('1712-05-09', END)],
    'ga': [('1733-02-12', END)],
    'plymouth': [('1620-12-25', '1691-10-07')],
    'ma': [('1629-03-04', END)],
    'me': [('1639-04-03', '1652-11-20'), ('1664-11-30', '1668-05-27')],
    'nh': [('1629-11-07', '1641-06-14'), ('1679-09-18', '1690-03-19'),
           ('1692-03-01', END)],
    'ct': [('1636-03-03', END)],
    'ri': [('1636-01-01', END)],
    'newhaven': [('1638-07-01', '1665-01-01')],
    'kings': [('1686-05-28', '1689-05-01')],
    'ny': [('1664-09-08', END)],
    'nj': [('1665-08-01', '1676-07-01'), ('1702-04-17', END)],
    'enj': [('1676-07-01', '1702-04-17')],
    'wnj': [('1676-07-01', '1702-04-17')],
    'pa': [('1681-06-30', END)],
    'de': [('1682-08-24', '1682-12-07'), ('1704-11-29', END)],
}

# Transitions at the same site check both sides of a transfer. A dash
# represents a Dutch occupation at that specific site.
SITES = {
    # https://www.nps.gov/planyourvisit/event-details.htm?id=3E356093-B0BF-AFFA-AE7AC789FAB3C849
    'Jamestown': (-76.777360, 37.211390, [(FIRST, 'va')]),
    'Williamsburg': (-76.71, 37.27, [('1699-01-01', 'va')]),
    # https://tile.loc.gov/storage-services/master/pnp/habshaer/md/md2000/md2009/data/md2009data.pdf
    'St Marys City': (-76.434491, 38.186834, [('1634-03-27', 'md')]),
    'Baltimore': (-76.61, 39.29, [('1729-01-01', 'md')]),
    'Edenton': (-76.605, 36.059, [('1700-01-01', 'carolina'), ('1712-05-09', 'nc')]),
    'Charles Town': (-79.94, 32.78, [('1680-01-01', 'carolina'), ('1712-05-09', 'sc')]),
    'Savannah': (-81.09, 32.08, [('1733-02-12', 'ga')]),
    'Plymouth': (-70.67, 41.96, [('1620-12-25', 'plymouth'), ('1691-10-07', 'ma')]),
    'Boston': (-71.06, 42.36, [('1630-09-01', 'ma')]),
    'Providence': (-71.41, 41.82, [('1636-07-01', 'ri')]),
    'Hartford': (-72.675, 41.766, [('1636-07-01', 'ct')]),
    'New Haven': (-72.926, 41.308, [('1638-07-01', 'newhaven'), ('1665-01-01', 'ct')]),
    'Portsmouth NH': (-70.761, 43.075, [('1631-01-01', 'nh'), ('1641-06-14', 'ma'),
                                        ('1679-09-18', 'nh'), ('1690-03-19', 'ma'),
                                        ('1692-03-01', 'nh')]),
    'New York': (-74.01, 40.71, [('1664-09-08', 'ny'), ('1673-08-09', '-'),
                                 ('1674-11-10', 'ny')]),
    'Elizabethtown': (-74.212, 40.664, [('1665-08-01', 'nj'), ('1673-08-18', '-'),
                                       ('1674-11-10', 'nj'), ('1676-07-01', 'enj'),
                                       ('1702-04-17', 'nj')]),
    'Burlington': (-74.861, 40.077, [('1678-01-01', 'wnj'), ('1702-04-17', 'nj')]),
    'Philadelphia': (-75.17, 39.95, [('1682-12-07', 'pa')]),
    'New Castle': (-75.565, 39.661, [('1674-11-10', 'ny'), ('1682-08-24', 'de'),
                                     ('1682-12-07', 'pa'), ('1704-11-29', 'de')]),
    # https://www.pa.gov/agencies/dcnr/recreation/where-to-go/state-parks/find-a-park/point-state-park
    'Fort Pitt': (-80.00719, 40.4417, [('1773-10-11', 'pa'), ('1774-04-05', 'va')]),
    'Hannastown': (-79.494, 40.34, [('1773-10-11', 'pa')]),
    'Wilkes-Barre': (-75.88, 41.246, [('1774-01-12', 'ct')]),
}


def _overlap(a, b):
    x, y, u, v = a.bounds
    w, s, e, n = b.bounds
    x, y, u, v = max(x, w), max(y, s), min(u, e), min(v, n)
    if x >= u or y >= v:
        return 0.
    # Clip two metres beyond the common box so no intersection lies on
    # an artificial edge. Use exact intersection, without snapping a second
    # time: even a sub-grid crossing of the packed edges is significant.
    window = sh.box(x - 2, y - 2, u + 2, v + 2)
    left = a.intersection(window)
    if not left.area:
        return 0.
    right = b.intersection(window)
    if not right.area or not left.relate_pattern(right, '2********'):
        return 0.
    return left.intersection(right).area


def review(root: Path, rows):
    """Return a JSON report and print a compact summary. Never mutate a candidate."""
    forward = Transformer.from_crs(4326, 3857, always_xy=True).transform
    probes = {city: sh.Point(*forward(lon, lat)) for city, (lon, lat, _) in SITES.items()}
    shapes = OrderedDict()
    hits, areas = {}, {}
    vertices = 0
    resident = 0

    def load(key):
        nonlocal resident, vertices
        if key in shapes:
            shapes.move_to_end(key)
            return shapes[key][0]
        raw = (root / key).read_bytes()
        if sha256(raw).hexdigest() != key:
            raise ValueError(f'Candidate digest mismatch {key}')
        # GEOS uses double precision coordinates. Limit resident packed
        # bytes to 32 MiB and leave space for validation and overlays.
        while shapes and resident + len(raw) > 32 << 20:
            resident -= shapes.popitem(last=False)[1][1]
        g = sh.MultiPolygon(polygons(raw))
        if key not in hits:
            if not g.area or not g.is_valid:
                raise ValueError((key, sh.is_valid_reason(g)))
            vertices += int(sh.get_num_coordinates(g))
            x, y, u, v = g.bounds
            hits[key] = [name for name, p in probes.items()
                         if x <= p.x <= u and y <= p.y <= v and g.covers(p)]
        shapes[key] = g, len(raw)
        resident += len(raw)
        return g

    issues = defaultdict(list)
    terms = defaultdict(list)

    def span(intervals, start, until):
        if intervals and intervals[-1][1] == start:
            intervals[-1][1] = until
        else:
            intervals.append([start, until])

    breaks = {t for windows in TERMS.values() for window in windows for t in window}
    breaks.update(t for _, _, changes in SITES.values() for t, _ in changes)
    cursor = FIRST
    city_checks = pair_checks = 0
    for start, until, owner, cells in rows:
        if not FIRST <= start < until <= END or start < cursor:
            raise ValueError(('Invalid calendar', cursor, start, until))
        if cursor != start:
            span(issues['calendar gap'], cursor, start)
        cursor = until
        # Keys are the formal English and British historical ownership
        # intervals, not an assumption that the Act of Union changed every
        # map record on its legal date.
        if (start < '1709-01-01' and owner != 419) or (until > '1709-01-01' and owner != 477):
            span(issues[f'wrong owner {owner}'], start, until)
        coverage = defaultdict(list)
        for code, (digest, names) in cells.items():
            span(terms[code], start, until)
            if len(names) != 2 or not all(names):
                span(issues[f'unnamed {code}'], start, until)
            if digest not in hits:
                load(digest)
            for city in hits[digest]:
                coverage[city].append(code)
        for a, b in combinations(sorted(cells), 2):
            pair_checks += 1
            key = tuple(sorted((cells[a][0], cells[b][0])))
            if key not in areas:
                areas[key] = _overlap(load(key[0]), load(key[1]))
            if areas[key] > 0:
                span(issues[f'overlap {a} {b}'], start, until)
        events = [start, *sorted(t for t in breaks if start < t < until), until]
        for lo, hi in zip(events, events[1:]):
            expected = {k for k, windows in TERMS.items() if any(a <= lo < b for a, b in windows)}
            for code in expected - cells.keys():
                span(issues[f'missing {code}'], lo, hi)
            for code in cells.keys() - expected:
                span(issues[f'unexpected {code}'], lo, hi)
            for name, (_, _, changes) in SITES.items():
                wanted = next((code for t, code in reversed(changes) if t <= lo), None)
                if wanted is None:
                    continue
                city_checks += 1
                found = ','.join(sorted(coverage[name])) or '-'
                if wanted != found:
                    kind = 'absent' if found == '-' else 'wrong'
                    span(issues[f'{kind} {name} {wanted} -> {found}'], lo, hi)
    if cursor < END:
        span(issues['calendar gap'], cursor, END)
    summary = dict(rows=len(rows), provinces=len(terms), shapes=len(hits), vertices=vertices,
                   cityChecks=city_checks, pairChecks=pair_checks, uniquePairs=len(areas),
                   positivePairs=sum(area > 0 for area in areas.values()),
                   maxOverlapM2=max(areas.values(), default=0.),
                   issueIntervals=sum(map(len, issues.values())))
    print(json.dumps(summary), flush=True)
    return dict(summary=summary, terms=dict(terms), issues=dict(sorted(issues.items())))
