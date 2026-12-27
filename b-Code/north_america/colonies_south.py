"""DATA-ATLANTIC. Southern colony assignment masks on the dated English footprint.

Gen01 records are inclusive. Only internal divisions are taken from the atlas.
VA, MD, NC, SC, GA chronologies and the GIS source:
https://publications.newberry.org/ahcb/documents/VA_Consolidated_Chronology.htm
https://publications.newberry.org/ahcb/documents/MD_Consolidated_Chronology.htm
https://publications.newberry.org/ahcb/documents/NC_Consolidated_Chronology.htm
https://publications.newberry.org/ahcb/documents/SC_Consolidated_Chronology.htm
https://publications.newberry.org/ahcb/documents/GA_Consolidated_Chronology.htm
https://publications.newberry.org/ahcb/pages/United_States.html

A first county or parish footprint is an estimate of jurisdiction for the
preceding settlement interval. Do not use charter extensions across the
continent to assign sovereignty. The caller retains existing national lines,
settlement grades, native lands and shores. Month-only dates use day 1.

Virginia starts with the Jamestown site. Maryland begins at the March
landing, not the earlier grant. The Potomac and the 1668 Delmarva agreement
are approximated by their historical counties, as are the disputed northern
limits until royal confirmation of the 1760 agreement on 1769-01-11.
https://www.nps.gov/jame/learn/historyculture/a-short-history-of-jamestown.htm
https://msa.maryland.gov/msa/mdmanual/01glance/chron/html/chron16.html

Albemarle was under Virginia's southern commander from 1662. A Carolina
governor was commissioned December 1664. The separate Ashley settlement
begins April 1670. Show one province until separate governors on 1712-05-09.
The 1729 surrender to the Crown did not establish the two provinces.
https://www.ncpedia.org/stephens-samuel
https://www.ncpedia.org/biography/drummond-william
https://nationalregister.sc.gov/charleston/S10817710011/index.htm
https://www.ncpedia.org/carolinas-separation

Georgia begins at the Savannah landing. The 1758 parishes estimate the early
Savannah to Altamaha sector. The 1765 southern parishes estimate the late
1763 extension to the St Marys River. No postwar Tugaloo survey is applied.
https://www.georgiahistory.com/ghmi_marker_updated/landing-of-oglethorpe-and-the-colonists/
https://www.georgiaencyclopedia.org/articles/history-archaeology/boundaries-of-georgia/
https://avalon.law.yale.edu/18th_century/proc1763.asp
"""
import shapely as sh

DATES = ['1607-05-13', '1634-03-25', '1662-10-09', '1664-12-01',
         '1670-04-01', '1712-05-09', '1733-02-12', '1735-01-01', '1763-10-07',
         '1774-04-05']


def names(day):
    out = {}
    if day >= '1607-05-13':
        out['va'] = ('Colony of Virginia', '弗吉尼亚殖民地')
    if day >= '1634-03-25':
        out['md'] = ('Province of Maryland', '马里兰省')
    if day >= '1712-05-09':
        out['nc'] = ('Province of North Carolina', '北卡罗来纳省')
        out['sc'] = ('Province of South Carolina', '南卡罗来纳省')
    elif day >= '1664-12-01':
        out['carolina'] = ('Province of Carolina', '卡罗来纳省')
    if day >= '1733-02-12':
        out['ga'] = ('Province of Georgia', '佐治亚省')
    return out


def pitt(day, take):
    """Estimate the Virginia-controlled Forks, retaining Hannastown for PA.

    The November 1776 description retrospectively mapped to West Augusta by
    AHCB covers all of PA Westmoreland. The January proclamation alone did
    not end Pennsylvania's jurisdiction. Use the first day of the surviving
    garrison roll during the April takeover documented in VA chronology.
    https://www.virginia1776.com/p/virginia-militia-at-fort-pitt-1774
    https://www.lva.virginia.gov/collections/virginia-print/imprints/1774.002
    """
    if day < '1774-04-05':
        return sh.Polygon()
    overlap = take(lambda r: r.ID == 'vas_westaugustadistrict').intersection(
        take(lambda r: r.ID == 'pas_westmoreland'))
    # The original Washington county around Pittsburgh is a proxy for the
    # disputed western core only. Its 1781 creation date is not backdated.
    return overlap.intersection(take(lambda r: r.ID == 'pas_washington', '1781-03-28'))


def districts(day, records, take):
    if day < '1607-05-13':
        return {}
    va = take(lambda r: r.STATE_TERR == 'Virginia Colony',
              '1634-12-31' if day < '1634-12-31' else None)
    if day >= '1773-10-11':
        va = va.difference(take(lambda r: r.ID == 'pas_westmoreland')).union(pitt(day, take))
    out = {'va': va}
    if day >= '1634-03-25':
        # MD non-county areas 1 and 2 are residual present-day territory,
        # not evidence of early jurisdiction. Area 3, Durham and the
        # original Worcester refer to counties that never operated. The later
        # Worcester created in 1742 was a separate, functioning county.
        md = take(lambda r: r.STATE_TERR == 'Maryland Colony' and
                  r.ID not in ('mds_durham', 'mds_worcester01') and 'nca' not in r.ID,
                  '1638-01-24' if day < '1638-01-24' else None)
        if day >= '1664-09-08':
            md = md.difference(take(lambda r: r.STATE_TERR == 'Delaware Colony',
                                    '1673-09-12' if day < '1673-09-12' else None))
        out['md'] = md

    if day < '1662-10-09':
        return out
    # NC's 1754 and 1756 repeals temporarily removed counties only. Retain
    # ncs_nca1 and ncs_nca2 under NC at the provincial level throughout.
    north = take(lambda r: r.STATE_TERR == 'North Carolina Colony',
                 '1665-01-07' if day < '1665-01-07' else None)
    if day < '1664-12-01':
        out['va'] = va.union(north)
        return out
    south = sh.Polygon()
    if day >= '1670-04-01':
        south = take(lambda r: r.STATE_TERR == 'South Carolina Colony',
                     '1682-05-10' if day < '1682-05-10' else None)
    if day < '1712-05-09':
        out['carolina'] = north.union(south)
        return out
    # No SC control over the Cape Fear. Use the subsequent common boundary
    # to cap the overreaching Winyaw parish even before NC had New Hanover.
    if '1722-03-10' <= day < '1735-01-01':
        south = south.difference(take(lambda r: r.STATE_TERR == 'North Carolina Colony',
                                      '1735-01-01'))
    out['nc'] = north
    out['sc'] = south.difference(north)
    if day >= '1733-02-12':
        at = ('1758-03-17' if day < '1758-03-17' else
              '1765-03-25' if '1763-10-07' <= day < '1765-03-25' else None)
        ga = take(lambda r: r.STATE_TERR == 'Georgia Colony', at)
        out['ga'] = ga
        out['sc'] = out['sc'].difference(ga)
    return out
