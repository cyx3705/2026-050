"""DATA-ATLANTIC New England provincial districts, before independence.

Coordinates are WGS84 selectors. The calling editor intersects these with the
dated English/British footprint and retains the existing exterior and frontiers.
Newberry national historical counties, Gen01, inclusive END_N. The parent
STATE_TERR descriptor groups New Plymouth under Massachusetts throughout.
Read separately from the historical states series, which starts in 1783.
https://publications.newberry.org/ahcb/pages/United_States.html
https://publications.newberry.org/ahcb/documents/MA_Consolidated_Chronology.htm
https://publications.newberry.org/ahcb/documents/ME_Consolidated_Chronology.htm
https://publications.newberry.org/ahcb/documents/NH_Consolidated_Chronology.htm
https://publications.newberry.org/ahcb/documents/RI_Consolidated_Chronology.htm
https://publications.newberry.org/ahcb/documents/CT_Consolidated_Chronology.htm
https://www.mass.gov/info-details/massachusetts-acts-and-resolves
https://www.cga.ct.gov/hco/his-timeline.asp
https://connecticuthistory.org/a-separate-place-the-new-haven-colony-1638-1665/
https://www.sos.ri.gov/divisions/civics-and-education/for-educators/themed-collections/rhode-island-charter
https://www.wilkes.edu/about-wilkes/history/naming-wilkes-barre.aspx

Use atlas legal dates for MA's provincial charter (1691-10-07), the 1747
Bristol transfer and 1749 border towns. The Dominion of New England is an
overarching government, so retain its local districts. Early polygons reuse
the first documented colonial districts. Estimates of settlement cores,
year-only events (January), summer 1638 (July) and the late 1664 Long Island
handoff (December) must not be interpreted as exact surveyed lines or days.
"""

import shapely as sh

DATES = [
    '1620-12-25', '1629-11-07', '1636-01-01', '1636-03-03', '1638-07-01',
    '1639-04-03', '1640-01-01', '1641-06-14', '1643-01-01', '1650-09-19',
    '1664-12-01', '1665-01-01', '1686-05-28', '1689-05-01', '1690-03-19',
    '1692-03-01', '1703-05-12', '1740-08-05', '1764-07-20', '1774-01-12',
]


def names(day):
    return {
        'ma': ('Massachusetts Bay Colony', '马萨诸塞湾殖民地') if day < '1691-10-07'
              else ('Province of Massachusetts Bay', '马萨诸塞湾省'),
        'plymouth': ('Plymouth Colony', '普利茅斯殖民地'),
        'me': ('Province of Maine', '缅因省'),
        'nh': ('Province of New Hampshire', '新罕布什尔省'),
        'ct': ('Connecticut Colony', '康涅狄格殖民地'),
        'newhaven': ('New Haven Colony', '纽黑文殖民地'),
        'ri': (('Providence', '普罗维登斯') if day < '1644-03-14' else
               ('Providence Plantations', '普罗维登斯种植地') if day < '1663-07-08' else
               ('Colony of Rhode Island and Providence Plantations', '罗得岛与普罗维登斯种植地殖民地')),
        'kings': ("King's Province", '国王省'),
    }


def westmoreland(day, take):
    """Wyoming Valley only. The larger Litchfield annex overlaps both PA and NY.

    Generalized five-town settlement core on the Susquehanna. Wilkes-Barre,
    Hanover, Plymouth, Kingston, Pittston. No charter tail into western PA.
    """
    if day < '1774-01-12':
        return sh.Polygon()
    core = sh.Polygon([(-76.06,41.24), (-75.98,41.29), (-75.81,41.37),
                       (-75.73,41.33), (-75.79,41.25), (-75.94,41.16), (-76.03,41.17)])
    return take(lambda r: r.ID == 'cts_litchfield').intersection(core)


def _area(g):
    if g.geom_type in ('Polygon','MultiPolygon'):
        return g
    return sh.union_all([p for p in sh.get_parts(g) if p.area]) if g.area else sh.Polygon()


def districts(day, records, take):
    out = {}

    def unit(key, at=None):
        return take(lambda r: r.ID == key, at)

    def assign(code, geom):
        if geom.area:
            out[code] = _area(geom)

    if day < '1620-12-25':
        return out
    if day < '1691-10-07':
        if day < '1685-06-02':
            plymouth = unit('mac_newplymouth', max(day, '1630-01-13'))
        else:
            plymouth = take(lambda r: r.ID in ('mas_plymouth','mas_bristol','mas_barnstable'))
        assign('plymouth', plymouth)

    # 1641 application of Bay jurisdiction, royal province in 1679, temporary
    # return to Massachusetts after the Dominion, separate commission in 1692.
    # Before the first county use only the initial coastal belt. No grants
    # west of the Connecticut River are added to NH as an effective district.
    bay = take(lambda r: r.STATE_TERR == 'Massachusetts Colony')
    if '1629-11-07' <= day < '1641-06-14':
        assign('nh', unit('nhc','1679-09-18').intersection(unit('mas_norfolk01','1643-05-10')))
    elif '1641-06-14' <= day < '1643-05-10':
        bay = bay.union(unit('mas_norfolk01','1643-05-10'))
    elif day >= '1679-09-18':
        nh = take(lambda r: r.STATE_TERR == 'New Hampshire Colony')
        if '1690-03-19' <= day < '1692-03-01':
            bay = bay.union(nh)
        else:
            assign('nh', nh)

    # York joined MA in 1652, briefly reverted in 1664-68. The non-county
    # area is grouped under Massachusetts in the national file even then.
    if '1639-04-03' <= day < '1652-11-20':
        assign('me', unit('mes_nca','1665-06-23'))
    elif '1664-11-30' <= day < '1668-05-27':
        assign('me', unit('mes_nca'))

    ct = sh.Polygon()
    if day >= '1636-03-03':
        ct = take(lambda r: r.STATE_TERR == 'Connecticut Colony', max(day,'1662-04-23'))
        if day < '1662-04-23':
            ct = ct.difference(unit('ric_kingsprovince','1665-04-08'))
        # https://www.ryehistory.org/brief-history documents a 1660 land deed,
        # then the 1665 merger of Hastings and Rye. Use the merged town as
        # a year-resolution proxy for local government until Fairfield County.
        # A land purchase alone does not establish Connecticut jurisdiction.
        if '1665-01-01' <= day < '1666-05-10':
            ct = ct.union(unit('cts_fairfield','1666-05-10'))
        if day >= '1774-01-12':
            ct = ct.difference(unit('cts_litchfield')).union(unit('cts_litchfield','1774-01-11'))
            ct = ct.union(westmoreland(day,take))

    # The 1662 charter did not bring immediate local union. Use the first
    # New Haven County as an envelope for the shoreline settlements and add
    # the Stamford enclave when the plantations federated in 1643.
    haven = sh.Polygon()
    if '1638-07-01' <= day < '1665-01-01':
        haven = unit('cts_newhaven','1666-05-10')
        if day < '1643-01-01':
            haven = haven.intersection(sh.box(-73,41.20,-72.78,41.44))
        else:
            stamford = sh.Polygon([(-73.64,40.98),(-73.63,41.13),
                                   (-73.50,41.19),(-73.43,41.09),(-73.44,40.98)])
            haven = haven.union(unit('cts_fairfield','1666-05-10').intersection(stamford))
        ct = ct.difference(haven)
    if '1640-01-01' <= day < '1664-12-01':
        east = unit('nys_suffolk','1683-11-01')
        southold = east.intersection(sh.box(-72.64,40.93,-71.98,41.25))
        haven = haven.union(southold)
        if day >= '1650-09-19':
            ct = ct.union(east.difference(southold))
    assign('newhaven', haven)
    assign('ct', ct)

    if day >= '1636-01-01':
        ri = take(lambda r: r.STATE_TERR == 'Rhode Island Colony', max(day,'1644-03-14'))
        if day < '1644-03-14':
            # Pawtuxet's temporary allegiance and Narragansett disputes.
            ri = ri.union(unit('mac_pawtuxet','1643-05-10')).difference(unit('mac_pawtuxet'))
            ri = ri.difference(unit('ric_kingsprovince','1665-04-08'))
        if '1686-05-28' <= day < '1689-05-01':
            kings = unit('ric_kingsprovince')
            assign('kings', kings)
            ri = ri.difference(kings)
        # Royal commissioners delegated administration to RI in April 1665.
        # CT relinquished its remaining claim in 1703.
        assign('ri', ri.difference(ct))

    if day >= '1629-03-04':
        assign('ma', bay.difference(sh.union_all(list(out.values()))))
    return out
