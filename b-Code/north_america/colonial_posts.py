"""DATA-074. Dated settlement and garrison footprints for the interior.

Place records supply location and earliest display date. The size and bearing
are cartographic estimates of the local corridor, not fort walls or title.
"""
from functools import cache
from math import cos, radians, sin

import numpy as np
import shapely as sh

from north_america.historical_na_union import PROJECT
from north_america.new_france import END, FALL, REFS

SOURCES = dict(
    mines='https://www.oldmines.org/history.html',
    ignace='https://www.govinfo.gov/content/pkg/GOVPUB-SI-PURL-gpo38907/pdf/GOVPUB-SI-PURL-gpo38907.pdf#page=17',
    sault='https://saultstemarie.com/welcome-to-sault-ste-marie-a-city-rich-in-history-and-brimming-with-adventure/',
    cavagnial='https://www.kansashistory.gov/kansapedia/fort-de-cavagnial/12056',
    pepin='https://www.nps.gov/miss/learn/historyculture/river-of-history-chapter-3.htm',
    portage='https://www.nps.gov/parkhistory/online_books/grpo1/fur_trade.pdf#page=43',
    west='https://www.mhs.mb.ca/docs/transactions/3/verendryes.shtml',
    rouge='https://gov.mb.ca/chc/hrb/plaques/plaq0645.html',
    reine='https://mhs.mb.ca/docs/sites/fortlareinemonument.shtml',
    chartres='https://dnrhistoric.illinois.gov/experience/sites/site.fort-de-chartres.html',
    villages='https://mythicmississippi.illinois.edu/lesson-plans/french-colonial-il/',
    rock='https://dnr.illinois.gov/parks/about/park.starvedrock.html',
    peoria='https://dnrhistoric.illinois.gov/content/dam/soi/en/web/dnrhistoric/preserve/recordation/il-habs-p-2003-1.pdf#page=4',
    massac='https://www.nps.gov/places/fort-massac-illinois.htm',
    frontenac=REFS['frontenac'],
    niagara='https://www.oldfortniagara.org/old-fort-niagara-s-long-history',
    rouille='https://www.toronto.ca/legdocs/mmis/2020/ep/bgrd/backgroundfile-148017.pdf#page=64',
    joseph='https://scholarworks.wmich.edu/archaeological_reports/23/',
    mackinac='https://www.mackinacparks.com/explore/history/colonial-michilimackinac-history/',
    bay='https://legacy.wisconsinhistory.org/Records/Article/CS1809',
    ohio='https://www.nps.gov/articles/prelude-to-war.htm',
    temiscamingue='https://www.parks.canada.ca/lhn-nhs/qc/obadjiwan-temiscamingue/gestion-management/plan-2026',
    natchitoches='https://www.nps.gov/places/fort-st-jean-baptiste-state-historic-site.htm',
    arkansas='https://www.nps.gov/parkhistory/online_books/arpo1/clr.pdf#page=70',
)
SITES = [
    ('Vieilles Mines','老矿镇',-90.742,37.936,'1723','1775','mines'),
    ('Saint-Ignace','圣伊尼亚斯',-84.73,45.87,'1683','1701','ignace'),
    ('Sault Sainte-Marie','苏圣玛丽',-84.34,46.50,'1668','1775','sault'),
    ('Fort de Cavagnial','卡瓦尼亚尔堡',-94.93,39.38,'1744','1764','cavagnial'),
    ('Fort Beauharnois','博阿努瓦堡',-92.35,44.52,'1727','1737','pepin'),
    ('Fort Kaministiquia','卡米尼斯蒂基亚堡',-89.23,48.38,'1717','1760','portage'),
    ('Fort Saint-Pierre','圣皮埃尔堡',-93.39,48.61,'1731','1752','west'),
    ('Fort Saint-Charles','圣夏尔堡',-94.944,49.36,'1732','1752','west'),
    ('Fort Maurepas','莫尔帕堡',-96.32,50.57,'1734','1760','west'),
    ('Fort Rouge','红堡',-97.13,49.885,'1738','1740','rouge'),
    ('Fort La Reine','王后堡',-98.27,49.96,'1738','1749','reine'),
    ('Fort La Reine','王后堡',-98.27,49.96,'1751','1752','reine'),
    ('Fort Saint-Louis du Rocher','岩上圣路易堡',-88.99,41.32,'1683','1691','rock'),
    ('Pimiteoui','皮米特维',-89.59,40.70,'1691','1775','peoria'),
    ('Fort de Chartres','沙特尔堡',-90.158,38.085,'1720','1772','chartres'),
    ('Prairie du Rocher','岩原村',-90.095,38.083,'1722','1775','villages'),
    ('Fort Massac','马萨克堡',-88.71,37.146,'1757','1763','massac'),
    ('Fort Frontenac','弗龙特纳克堡',-76.48,44.235,'1673','1689','frontenac'),
    ('Fort Frontenac','弗龙特纳克堡',-76.48,44.235,'1695','1758-08-27','frontenac'),
    ('Fort Niagara','尼亚加拉堡',-79.06,43.26,'1726','1775','niagara'),
    ('Fort Rouillé','鲁耶堡',-79.425,43.631,'1751','1759','rouille'),
    ('Fort Saint-Joseph','圣约瑟夫堡',-86.25,41.81,'1691','1775','joseph'),
    ('Michilimackinac','米希利麦基诺堡',-84.738,45.787,'1715','1775','mackinac'),
    ('La Baye','拉贝堡',-88.02,44.52,'1717','1760','bay'),
    ('La Pointe','拉普安特',-90.79,46.78,'1718','1762','bay'),
    ('Fort Presque Isle','普雷斯克岛堡',-80.08,42.137,'1753','1759','ohio'),
    ('Fort Le Bœuf','勒伯夫堡',-79.984,41.94,'1753','1759','ohio'),
    ('Fort Témiscamingue','泰米斯卡明格堡',-79.335,47.287,'1720','1775','temiscamingue'),
    ('Natchitoches','纳基托什',-93.09,31.76,'1714','1775','natchitoches'),
    ('Arkansas Post','阿肯色哨站',-91.38,34.00,'1686','1699','arkansas'),
    ('Arkansas Post','阿肯色哨站',-91.38,34.00,'1721','1756','arkansas'),
    ('Arkansas Post','阿肯色哨站',-91.20,33.91,'1756','1775','arkansas'),
]

# True bearing of the local valley/portage, approximate half-length and
# half-width (ground km), bend (km), and exclusive end of French control.
AXES = {
    'Vieilles Mines':(56,10,5,2,END),
    'Saint-Ignace':(25,10,5,-2,FALL),
    'Sault Sainte-Marie':(93,12,6,2,FALL),
    'Fort de Cavagnial':(163,10,5,2,END),
    'Fort Beauharnois':(128,11,5,-1,FALL),
    'Fort Kaministiquia':(76,10,5,2,FALL),
    'Fort Saint-Pierre':(97,9,5,-2,FALL),
    'Fort Saint-Charles':(60,9,5,1,FALL),
    'Fort Maurepas':(112,10,5,-2,FALL),
    'Fort Rouge':(48,10,5,2,FALL),
    'Fort La Reine':(84,11,5,2,FALL),
    'Cahokia':(165,15,8,3,END),
    'Kaskaskia':(145,16,9,-3,END),
    'Fort de Chartres':(147,13,7,2,END),
    'Prairie du Rocher':(136,11,6,1,END),
    'Pimiteoui':(28,13,6,2,END),
    'Fort Saint-Louis du Rocher':(79,11,6,2,END),
    'Fort Massac':(110,11,6,-2,END),
    'Fort Ouiatenon':(65,12,6,2,'1761-01-01'),
    'Fort Miami':(68,13,7,-3,'1760-12-01'),
    'Vincennes':(35,14,7,3,END),
    'Fort Toulouse':(115,11,6,2,END),
    'Fort Tombecbe':(166,11,6,-2,END),
    'Détroit':(51,17,8,3,FALL),
    'Fort Saint-Joseph':(25,11,6,-2,'1761-01-01'),
    'Michilimackinac':(108,12,6,2,'1761-09-01'),
    'La Baye':(31,12,7,-2,FALL),
    'La Pointe':(25,10,6,2,FALL),
    'Fort Frontenac':(62,11,6,-2,'1758-08-27'),
    'Fort Niagara':(172,10,6,1,'1759-07-25'),
    'Fort Rouillé':(68,10,5,-1,'1759-01-01'),
    'Fort Presque Isle':(64,11,6,2,'1759-01-01'),
    'Fort Le Bœuf':(159,10,5,-2,'1759-01-01'),
    'Fort Duquesne':(76,12,7,-3,'1758-11-25'),
    'Fort Témiscamingue':(161,10,5,1,FALL),
    'Natchitoches':(154,12,6,2,END),
    'Arkansas Post':(106,10,6,2,END),
}
VILLAGES={'Cahokia','Kaskaskia','Prairie du Rocher','Natchitoches','Pimiteoui','Vincennes'}


def corridor(x,y,bearing,length,width,bend):
    # A tapered strip along the approach to each site, in the local tangent
    # plane. Keep the centre fixed. Alternate bends follow the local reach.
    t=np.array([-1,-.76,-.38,0,.32,.73,1])
    offsets=np.array([.7,1,.43,0,-.55,-.3,.28])*bend
    widths=np.array([.29,.68,.95,1,.86,.65,.24])*width
    a=radians(bearing)
    axis=np.array([sin(a),cos(a)])
    across=np.array([cos(a),-sin(a)])
    centre=np.array(PROJECT(x,y))
    scale=1000/cos(radians(y))
    spine=centre+scale*(np.outer(t*length,axis)+np.outer(offsets,across))
    side=scale*np.outer(widths,across)
    poly=sh.Polygon(np.vstack([spine+side,(spine-side)[::-1]]))
    smooth=poly.buffer(-scale).buffer(scale,quad_segs=3)
    g=sh.transform(smooth,lambda xy:xy.astype('<f4').astype(float))
    assert g.is_valid and g.contains(sh.Point(centre))
    return g


@cache
def stations():
    from north_america.colonial_america import SITES as towns, POST_NAMES
    from north_america.canada_colonial import calendar
    result=[]
    for name,_,x,y,a,b,_ in towns+POST_NAMES+SITES:
        if name not in AXES:
            continue
        *axis,stop=AXES[name]
        start,end=calendar(a),min(calendar(b),stop)
        assert start<end
        result.append((name,start,end,corridor(x,y,*axis),x,y))
    assert {n for n,*_ in result}==set(AXES)
    return result


# Illinois and western Louisiana.
def illinois_handover():
    """Use the same occupied districts after the cession, through 1774."""
    east={'Fort de Chartres','Prairie du Rocher','Cahokia','Kaskaskia'}
    west={'Vieilles Mines','Natchitoches','Arkansas Post'}
    french='First French colonial empire'
    british='British Colonial Empire'
    spanish='Spanish Empire'
    end='1775-01-01'
    posts={n:g for n,a,b,g,_,_ in stations() if b==END}
    # St Louis's existing population series has a 1764 name gate. Use its
    # locality, never the centroid of the earlier Illinois atlas component.
    louis=corridor(-90.198,38.627,168,10,6,-2)
    # The two urban approaches overlap. Use a single generalized reach of
    # the Mississippi at this scale, preserving both centres and the union.
    channel=[(-90.15,38.82),(-90.17,38.68),(-90.18,38.64),(-90.187,38.617),
             (-90.195,38.601),(-90.212,38.573),(-90.238,38.548),(-90.26,38.48),
             (-90.29,38.35)]
    right=sh.Polygon([PROJECT(x,y) for x,y in channel+[(-91,38.35),(-91,38.82)]])
    metro=louis.union(posts['Cahokia'])
    louis=metro.intersection(right)
    cahokia=metro.difference(right)
    assert louis.contains(sh.Point(PROJECT(-90.198,38.627)))
    assert cahokia.contains(sh.Point(PROJECT(-90.19,38.57)))
    western=sh.union_all([posts[n] for n in sorted(west)])
    for a,b,holder,include in [(END,'1764-01-01',french,False),
                              ('1764-01-01','1769-01-01',french,True),
                              ('1769-01-01',end,spanish,True)]:
        if include:
            yield holder,a,b,western.union(louis)
        else:
            yield holder,a,b,western
    # Cession and occupation were several years apart. Use the first year
    # of British occupation, then retire the fort separately from the village.
    for a,b,holder in [(END,'1764-01-01',french),('1764-01-01','1765-01-01',french),
                       ('1765-01-01','1772-01-01',british),('1772-01-01',end,british)]:
        if a=='1772-01-01':
            east.remove('Fort de Chartres')
        if a>END:
            posts['Cahokia']=cahokia
        district=sh.union_all([posts[n] for n in sorted(east)])
        yield holder,a,b,district


def validate_cities(manifest,data):
    """A site footprint and its displayed place must share a dated centre."""
    import struct
    presence={r['city']:r for r in manifest['presencePeriods']}
    places=set()
    pos=16
    for i in range(manifest['windowOnlyFrom']):
        x,y,_,_,n,z,eras,caps,samples=struct.unpack_from('<ffhhBBBBH',data,pos)
        if i in presence:
            name=data[pos+18:pos+18+n].decode('utf8')
            gate=presence[i]
            places.add((name,round(x,4),round(y,4),gate['start'],gate['until']))
        pos+=18+n+z
        for _ in range(eras):
            pos+=6+data[pos+4]+data[pos+5]
        pos+=caps*5+samples*6
    for name,a,b,_,x,y in stations():
        assert any(n==name and lon==x and lat==y and start==a and b<=end
                   for n,lon,lat,start,end in places),(name,x,y,a,b)


def validate_stations(atlas,stream,meta):
    from history.historical_hre import iter_shape_parts
    from north_america.historical_na_union import window
    focus=window(-103,28,-72,54)
    assert meta['stationIntervals']==len(stations())
    # Test stored dated polygons, not the inputs that generated them.
    index=[]
    for r in atlas['records']:
        if r['fromYear']>=1775 or r['toYear']<1660 or not focus.intersects(sh.box(*r['bounds'])):
            continue
        name=atlas['polities'][r['polityIndex']]['id']
        if name not in ('New France','First French colonial empire','British Colonial Empire','Spanish Empire','Illinois Confederation'):
            continue
        a=r.get('fromDate',str(r['fromYear'])+'-01-01')
        b=r.get('untilDate',str(r['toYear']+1)+'-01-01')
        index.append((name,a,b,r,sh.box(*r['bounds'])))
    def at(date,x,y):
        q=sh.Point(PROJECT(x,y))
        return [name for name,a,b,r,box in index if a<=date<b and box.covers(q)
                and any(p.covers(q) for p in iter_shape_parts(stream,r,q.bounds))]
    for name,a,b,p,x,y in stations():
        owners=at(a,x,y)
        assert owners==['New France'],(name,a,owners)
        assert p.area*cos(radians(y))**2>90e6,name
    for date,x,y,expected in [
        ('1698-01-01',-90.19,38.57,'Illinois Confederation'),
        ('1702-01-01',-89.91,37.93,'Illinois Confederation'),
        ('1724-01-01',-90.49,38.63,'Illinois Confederation'),
        ('1724-01-01',-90.53,38.13,'Illinois Confederation'),
        ('1724-01-01',-90.19,38.57,'New France'),
        ('1724-01-01',-89.91,37.93,'New France'),
        ('1764-01-01',-90.19,38.57,'First French colonial empire'),
        ('1770-01-01',-90.19,38.57,'British Colonial Empire'),
        ('1770-01-01',-90.198,38.627,'Spanish Empire')]:
        got=at(date,x,y)
        assert got==[expected],(date,x,y,got,expected)
    print('Verified',len(stations()),'site intervals and Illinois transfers',flush=True)
