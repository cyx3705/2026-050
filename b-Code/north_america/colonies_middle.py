"""Thirteen Colonies, Middle Colonies. Geographic coordinates, [start, until).

Primary chronologies and dated county geometry (Newberry AHCB, Gen01).
https://publications.newberry.org/ahcb/documents/NY_Consolidated_Chronology.htm
https://publications.newberry.org/ahcb/documents/NJ_Consolidated_Chronology.htm
https://publications.newberry.org/ahcb/documents/PA_Consolidated_Chronology.htm
https://publications.newberry.org/ahcb/documents/DE_Consolidated_Chronology.htm
https://nj.gov/state/archives/pdf/proprietors.pdf

These polygons are administrative assignment envelopes, to be intersected
with the *dated English/British* source. They never establish sovereignty.
The 1664 English takeover, 1673 Dutch return and November 1674 handback
occurred in stages. Use the world ownership calendar at each settlement,
including New Castle and Long Island, rather than treaty/signature dates.

The 1664 Duke's grant includes today's New Jersey and the southern islands
off New England. Before county organization use the earliest territorial
outlines known on those same grants. In 1664 the east of Long Island stays
with Connecticut until the autumn settlement, here dated 1 December.
New Jersey was conveyed in June 1664 but governed from New York until
Carteret took office in August 1665 (month resolution). The July 1676
partition, January 1687 Keith settlement and September 1688 compromise
use the atlas' contemporary reconstruction including its estimated reaches.
The 1688 Dominion was superimposed on existing subdivisions. April 1702
ends the provincial split. The 1743 Lawrence survey concerned property.

The Delaware settlements were dependencies of New York. Pennsylvania's
4 March 1681 charter predated the June takeover of Upland. Use 30 June,
the atlas' last day + 1, for civil administration north of the New Castle
arc. The Lower Counties passed to Penn on 24 August 1682, were annexed
7 December and became a distinct colony by 29 November 1704. The latter
date is the separate assembly, not a break in the shared governorship.
Mason-Dixon survey stages do not justify retroactive modern state outlines.
In 1774, distinguish Connecticut's Wyoming Valley town from the unrelated
Pennsylvania county in the west. Pittsburgh changed hands in April while
the Pennsylvania court at Hannastown continued to sit.
"""

DATES = ['1664-09-08', '1664-12-01', '1665-08-01', '1673-10-07',
         '1674-11-10', '1681-06-30', '1682-12-07', '1702-04-17',
         '1774-04-05']

EAST = frozenset(('njs_ncaeast', 'njs_bergen', 'njs_essex', 'njs_middlesex',
                  'njs_monmouth', 'njs_somerset'))
WEST = frozenset(('njs_ncawest', 'njs_ica', 'njs_capemay'))


def names(day):
    out = {}
    if day < '1664-09-08':
        return out
    out['ny'] = ('Province of New York', '纽约省')
    if '1676-07-01' <= day < '1702-04-17':
        out['enj'] = ('East New Jersey', '东新泽西')
        out['wnj'] = ('West New Jersey', '西新泽西')
    elif day >= '1665-08-01':
        out['nj'] = ('Province of New Jersey', '新泽西省')
    if day >= '1681-06-30':
        out['pa'] = ('Province of Pennsylvania', '宾夕法尼亚省')
    if day >= '1704-11-29':
        out['de'] = ('Lower Counties on Delaware', '特拉华下三县')
    elif '1682-08-24' <= day < '1682-12-07':
        out['de'] = ('Delaware Territories', '特拉华属地')
    return out


def districts(day, records, take):
    """Keep boundaries internal. The caller clips to the world field."""
    if day < '1664-09-08':
        return {}
    out = {}
    # The only pre-November 1683 New York record is offshore from the
    # main Hudson settlements (Cornwall, now in Maine), not New York proper.
    early = day < '1683-11-01'
    ny = take(lambda r: r.STATE_TERR == 'New York Colony' and r.ID != 'nys_cornwall',
              '1683-11-01' if early else None)
    if day < '1664-12-01':
        ny = ny.difference(take(lambda r: r.ID == 'nys_suffolk', '1683-11-01'))
    if any(r.ID == 'nys_cornwall' for r in records):
        ma = take(lambda r: r.STATE_TERR == 'Massachusetts Colony')
        ny = ny.union(take(lambda r: r.ID == 'nys_cornwall').difference(ma))

    if '1676-07-01' <= day < '1702-04-17':
        out['enj'] = take(lambda r: r.ID in EAST)
        out['wnj'] = take(lambda r: r.ID in WEST)
    else:
        jersey = take(lambda r: r.STATE_TERR == 'New Jersey Colony',
                      '1676-07-01' if day < '1676-07-01' else None)
        if day < '1665-08-01':
            ny = ny.union(jersey)
        else:
            out['nj'] = jersey

    lower = take(lambda r: r.STATE_TERR == 'Delaware Colony',
                 '1673-09-12' if day < '1673-09-12' else None)
    if day < '1681-06-30':
        # The atlas only depicts part of Upland, with no specified inland
        # limit. Estimate the west-bank settlements upriver using the first
        # Philadelphia and Bucks districts, excluding Penn's western grant.
        upriver = take(lambda r: r.ID in ('pas_philadelphia', 'pas_bucks'), '1685-04-01')
        ny = ny.union(lower).union(upriver)
    else:
        pa = take(lambda r: r.STATE_TERR == 'Pennsylvania Colony')
        lower = lower.difference(pa)
        if day < '1682-08-24':
            ny = ny.union(lower)
        elif '1682-12-07' <= day < '1704-11-29':
            pa = pa.union(lower)
        else:
            out['de'] = lower
        if day >= '1774-01-12':
            from north_america.colonies_new_england import westmoreland
            pa = pa.difference(westmoreland(day, take))
        if day >= '1774-04-05':
            from north_america.colonies_south import pitt
            pa = pa.difference(pitt(day, take))
        out['pa'] = pa
    out['ny'] = ny
    return out
