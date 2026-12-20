"""DATA-069. Atlantic colonies, Florida and the Mississippi valley before 1775."""
import argparse
from base64 import b64decode, b64encode
from functools import cache
from hashlib import sha256
from io import BytesIO
import json
import struct
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import shapefile
import shapely as sh
from shapely.geometry import shape
from shapely.affinity import translate

from north_america import new_france as nf
from north_america.new_france import area, belt, day, project, ORIGIN
from north_america.canada_colonial import (ACTIVE, WORLD, CITIES, CITY_BIN, city_package,
                                          encode, INDEX, open_atlas)
from storage.field_sources import FieldPath

LAST = '1775-01-01'
PARIS = nf.END
NPS = 'https://www.nps.gov/'
REF = dict(
    ahcb='https://publications.newberry.org/ahcb/pages/United_States.html',
    towns='https://dsl.richmond.edu/historicalatlas/61/d/',
    frontier='https://dsl.richmond.edu/historicalatlas/60/c/',
    mitchell='https://www.loc.gov/item/74693173/',
    jamestown=NPS+'jame/learn/historyculture/a-short-history-of-jamestown.htm',
    plymouth=NPS+'jame/learn/historyculture/jamestown-and-plymouth-compare-and-contrast.htm',
    delaware=NPS+'places/fort-christina.htm',
    georgia='https://www.georgiaencyclopedia.org/articles/counties-cities-neighborhoods/savannah/',
    louisiana=NPS+'jela/learn/historyculture/early-europeans-in-louisiana.htm',
    illinois=NPS+'stge/learn/management/foundation-document.htm',
    ohio=NPS+'articles/ftnecessity.htm',
    louis=NPS+'jeff/learn/historyculture/a-brief-history-of-african-americans-in-st-louis.htm',
    florida=NPS+'places/st-augustine-town-plan-historic-district-st-augustine-florida.htm',
    pensacola='https://npgallery.nps.gov/GetAsset/0392f2d8-2d11-44d7-ae17-e544ba6cb0ff#page=14',
    natchez=NPS+'articles/natchez.htm',
    paris='https://history.state.gov/milestones/1750-1775/treaty-of-paris',
    expansion=nf.REFS['expansion'],
)
# Tie 1709 to the existing global atlas owner alias, not a second political event.
EN = 'English Colonial Empire'
GB = 'British Colonial Empire'
ES = 'Spanish Empire'
NL = 'New Netherland'
SE = 'New Sweden'
SPLIT = '1709-01-01'
AHCB = 'US_AtlasHCB_Counties_Gen01.zip'
AHCB_SHA = 'ce6d19a47daa542904640a99bafb4e360c5d1391e6a45e3bff9c2ddb6ac2ba19'
INKS = ('claimed','controlled','settled')
BRITISH_RED = [208,20,70]
BRITISH = [BRITISH_RED,BRITISH_RED,[255,178,18]]
SPANISH = [[253,225,134],[211,104,17],[145,27,14]]


def web(g):
    return sh.transform(g,project,interleaved=False)


@cache
def land():
    return nf.land_mask((-127,23,-65,52),local=True)


@cache
def waterways():
    return tuple(web(nf.watershed(main)) for main in (7060047060,7060046590))


class DatedMesh:
    def __init__(self,owner,first,end,rgb=None,label='',base=None):
        self.data = base or dict(owner=owner,first=first,until=end,underlay=True,contact=True,origin=list(ORIGIN),
            palette={key:dict(rgb=color,alpha=.73 if i==0 else 1) for i,(key,color) in enumerate(zip(INKS,rgb))},
            legend=dict(zip(INKS,[label+'主张',label+'实际控制',label+'定居区'])),spans=[],sources={})
        self.buf = bytearray(b64decode(self.data.get('vertices','')))

    def add(self,code,level,start,end,g,src):
        a,b = max(day(start),self.data['first']),min(day(end),self.data['until'])
        if a>=b:
            return
        g = nf.clip_control(area(g),land())
        if g.is_empty:
            raise ValueError('No land for '+code)
        mesh = sh.constrained_delaunay_triangles(sh.set_precision(g,1))
        xy = sh.get_coordinates(mesh).reshape(-1,4,2)[:,:3]
        assert len(xy) and np.isfinite(xy).all(),code
        if src not in self.data['sources']:
            self.data['sources'][src]=REF[src]
        self.data['spans'].append(dict(code=code,start=a,until=b,ink=INKS[level],
            priority=10*(level+1),evidence=src,first=len(self.buf)//8,count=len(xy)*3))
        self.buf.extend(xy.astype('<f4').tobytes())

    def strip(self,code,level,start,end,src,*stations):
        self.add(code,level,start,end,belt(*stations),src)

    def port(self,code,start,end,src,x,y,dx,dy,width):
        # Local landing/fort district and inhabited frontage share an axis.
        self.strip(code,1,start,end,src,(x-dx,y-dy,width*.45),(x,y,width),(x+dx,y+dy,width*.55))
        self.strip(code+'-town',2,start,end,src,(x-dx*.45,y-dy*.45,width*.13),
                   (x,y,width*.38),(x+dx*.4,y+dy*.4,width*.15))

    def finish(self):
        self.data.update(coastSha256=nf.continental_land()[1],vertices=b64encode(self.buf).decode(),sha256=sha256(self.buf).hexdigest())
        return self.data


def lower_valley(m,start,end):
    m.strip('lower-mississippi',1,start,end,'louisiana',(-89.65,29.48,8),(-90.07,29.96,23),
            (-90.8,30.07,14),(-91.16,30.45,14),(-91.45,31.4,6))
    m.strip('german-coast',2,max(day(start),day(1721)),end,'louisiana',
            (-89.96,29.89,5),(-90.14,29.98,10),(-90.49,29.98,8),(-90.86,30.1,3))
    m.port('new-orleans',start,end,'louisiana',-90.07,29.95,.21,.06,14)
    m.port('natchitoches',max(day(start),day(1714)),end,'louisiana',-93.09,31.76,.06,.16,11)


def french(north):
    m = DatedMesh('New France',north['first'],PARIS,base=north)
    miss,mobile = waterways()
    m.add('mississippi-basin',0,'1682-04-09',PARIS,miss,'expansion')
    m.add('mobile-basin',0,1702,PARIS,mobile,'louisiana')
    m.strip('gulf-coast',0,1699,PARIS,'louisiana',(-90.25,30.18,36),(-89.0,30.44,36),(-88,30.61,31))
    m.port('biloxi',1699,PARIS,'louisiana',-88.89,30.41,.19,.015,12)
    m.port('mobile',1702,PARIS,'louisiana',-88.06,30.70,.04,.24,13)
    m.port('fort-rosalie',1716,1729,'natchez',-91.40,31.56,.035,.12,7)
    m.port('natchez',1731,PARIS,'natchez',-91.40,31.56,.035,.12,9)
    lower_valley(m,1718,PARIS)
    from north_america.colonial_posts import stations, VILLAGES, SITES as inland, SOURCES
    evidence={n:REF[src] for n,_,_,_,_,_,src in SITES}
    evidence.update({n:POST_SOURCES[src] for n,_,_,_,_,_,src in POST_NAMES})
    evidence.update({n:SOURCES[src] for n,_,_,_,_,_,src in inland})
    evidence.update({'Cahokia':SOURCES['villages'],'Kaskaskia':SOURCES['villages'],
                     'Détroit':'https://www.detroithistorical.org/learn/online-research/encyclopedia-of-detroit/founding-detroit'})
    for i,(name,a,b,g,x,y) in enumerate(stations()):
        site=translate(g,-ORIGIN[0],-ORIGIN[1])
        src='site-'+str(i)
        m.data['sources'][src]=evidence[name]
        m.add('inland-'+str(i),1,a,b,site,src)
        if name in VILLAGES:
            from shapely.affinity import scale
            centre=np.array(project(x,y))
            m.add('village-'+str(i),2,a,b,scale(site,.43,.43,origin=tuple(centre)),src)
    return m.finish()


def counties():
    path = nf.CACHE/AHCB
    if not path.exists():
        with urlopen('https://publications.newberry.org/ahcb/downloads/gis/'+AHCB,timeout=90) as response:
            raw=response.read()
    else:
        raw=path.read_bytes()
    # Some mirrors repeat the last transfer block after the ZIP directory.
    if raw[-19428:]==raw[-38856:-19428]:
        raw=raw[:-19428]
    if sha256(raw).hexdigest()!=AHCB_SHA:
        raise ValueError('Unrecognized Newberry counties archive')
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(raw)
    with ZipFile(BytesIO(raw)) as z:
        base=next(p[:-4] for p in z.namelist() if p.endswith('.shp'))
        with shapefile.Reader(encoding='latin-1',**{k:BytesIO(z.read(base+'.'+k)) for k in ('dbf','shx','shp')}) as src:
            for r in src.iterRecords():
                if r.START_N>=17750101 or not r.STATE_TERR.endswith(' Colony'):
                    continue
                g=area(shape(src.shape(r.oid).__geo_interface__))
                yield r.START_N,r.END_N,'nca' not in r.ID.lower(),g


def eastern_areas():
    # Use dated administrative polygons inside the contemporary frontier only.
    # Western charter tails, unorganized NCA tracts and the Mississippi basin
    # never become effective control solely because a paper county covers them.
    rows=list(counties())
    miss,_ = waterways()
    fields=[]
    for y,until,line in [
        (1635,1660,[(-77.75,36),(-77.3,39),(-72.3,41),(-71.6,43),(-70,44)]),
        (1660,1685,[(-77.9,35),(-77.9,38),(-76.7,39.8),(-74.4,40),(-73.8,42.8),(-70.7,44)]),
        (1685,1700,[(-81.2,31),(-80.3,33),(-77.7,35),(-78.0,38),(-76.8,40.25),(-74.45,41.5),(-74.15,43),(-70.7,44.4)]),
        (1700,1725,[(-81.5,31),(-80.6,33.5),(-78.2,35.5),(-78.2,38.5),(-77.1,40.45),(-74.6,41.6),(-74.4,43.2),(-70.2,44.6)]),
        (1725,1750,[(-81.8,31),(-81.3,33.6),(-79.1,35.5),(-78.6,38.5),(-77.7,40.5),(-75.1,41.6),(-74.6,43.3),(-69.4,44.8)]),
        (1750,1763,[(-82.4,31),(-82.5,34),(-80.9,36),(-79.8,38.3),(-78.35,40.4),(-75.9,41.3),(-75,43.35),(-69.4,44.9)]),
        (1763,1775,[(-82.7,31),(-82.95,34.4),(-81.4,36.5),(-80,38.6),(-78.85,40.5),(-76.2,41.4),(-75.3,43.6),(-68,45.1)])]:
        sample=y*10000+101
        active=[(ok,g) for a,b,ok,g in rows if a<=sample<=b]
        east=web(sh.Polygon(line+[(-65,line[-1][1]),(-65,line[0][1])]))
        for i in (0,1):
            parts=[g for ok,g in active if ok or not i]
            merged=web(area(sh.union_all(parts,grid_size=.00001))).difference(miss)
            g=merged.intersection(east) if i else merged.intersection(web(sh.box(-85,30,-65,47.45)))
            fields.append(('counties-'+str(y)+'-'+str(i),i,y,until,area(g).simplify(450),'ahcb'))
    return fields


@cache
def congress_outline(owner):
    """Back-reference for the post-Paris display until the 1775 atlas takes over."""
    from history.historical_hre import iter_shape_parts
    atlas=json.loads((ACTIVE/WORLD).read_bytes())
    r=next(r for r in atlas['records'] if r.get('fromDate')==LAST and
           atlas['polities'][r['polityIndex']]['id']==owner)
    with open_atlas(INDEX.with_name(atlas['binFile'])) as stream:
        parts=list(iter_shape_parts(stream,r))
    return translate(area(sh.union_all(parts,grid_size=1).simplify(500)),-ORIGIN[0],-ORIGIN[1])


def atlantic(m,fields):
    for entry in fields:
        m.add(*entry)
    # Frontier between the drainage divide and coastal county administration.
    # No sea-to-sea patent is interpreted as occupation of the interior.
    m.add('piedmont',0,1665,PARIS,web(sh.Polygon([(-81.5,32),(-83.3,34.9),(-82,36.4),
          (-79,40.45),(-77.6,41.2),(-75.1,41.8),(-73.2,42.3),(-70,43.0),
          (-73.9,40.1),(-75.5,38.8),(-76.1,35.1),(-79.7,32.4)] )).difference(waterways()[0]),'mitchell')
    m.port('jamestown','1607-05-13',1699,'jamestown',-76.78,37.21,.19,.07,13)
    m.port('plymouth',1620,LAST,'plymouth',-70.67,41.96,.08,.10,12)
    m.port('boston',1630,LAST,'towns',-71.06,42.36,.09,.1,14)
    m.port('maryland',1634,LAST,'towns',-76.43,38.19,.14,.11,11)
    m.port('providence',1636,LAST,'towns',-71.41,41.82,.07,.09,10)
    m.port('charleston',1670,LAST,'towns',-79.95,32.79,.16,.13,18)
    m.port('philadelphia',1682,LAST,'towns',-75.17,39.95,.12,.1,17)
    m.port('savannah',1733,LAST,'georgia',-81.09,32.08,.16,-.07,16)
    m.strip('georgia-charter',0,1732,PARIS,'georgia',(-81.15,31.37,45),(-82.09,32.61,84),(-83.46,34.06,65))
    m.strip('savannah-river',1,1736,LAST,'georgia',(-81.06,32,25),(-81.44,32.56,19),(-81.98,33.47,11))
    m.strip('james',2,1619,LAST,'frontier',(-76.33,36.98,5),(-76.82,37.23,10),(-77.41,37.52,5))
    m.strip('connecticut',2,1636,LAST,'towns',(-72.4,41.31,6),(-72.66,41.76,11),(-72.59,42.12,7))
    m.strip('massachusetts-bay',2,1650,LAST,'frontier',(-70.63,41.95,8),(-71.06,42.36,25),(-70.78,42.8,14))
    m.strip('chesapeake',2,1660,LAST,'frontier',(-76.35,36.83,12),(-76.82,37.32,26),
            (-76.70,37.9,19),(-76.51,38.35,15),(-76.55,39.19,10))
    m.strip('hudson',2,1664,LAST,'towns',(-74.03,40.64,11),(-73.96,41.45,13),(-73.93,42.05,10),(-73.76,42.66,8))
    m.strip('long-island',2,1664,LAST,'towns',(-74.08,40.69,10),(-73.47,40.8,15),(-72.47,40.94,5))
    m.strip('delaware-valley',2,1682,LAST,'frontier',(-75.6,39.57,9),(-75.2,39.94,21),(-74.77,40.23,13))
    m.strip('new-england',2,1700,LAST,'frontier',(-73.54,41.08,12),(-72.4,41.53,28),
            (-71.65,41.74,32),(-71.25,42.4,42),(-70.76,43.07,15),(-70.25,43.68,7))
    m.strip('jersey',2,1700,LAST,'frontier',(-75.23,39.84,16),(-74.75,40.29,25),(-74.11,40.79,17))
    m.strip('virginia',2,1700,LAST,'frontier',(-77,36.76,28),(-77.34,37.50,42),
            (-77.04,38.39,34),(-76.87,39.1,16))
    m.strip('eastern-shore',2,1700,LAST,'frontier',(-75.95,37.28,6),(-75.70,38.17,19),(-75.92,39.26,17))
    m.strip('albemarle',2,1700,LAST,'frontier',(-76.01,36.23,8),(-76.66,36.16,16),(-77.0,36.44,9))
    m.strip('lowcountry',2,1700,LAST,'frontier',(-80.76,32.35,10),(-80.03,32.91,26),(-79.3,33.38,13))
    m.strip('mass-interior',2,1725,LAST,'frontier',(-72.66,41.82,22),(-72.2,42.27,26),(-71.28,42.45,29))
    m.strip('susquehanna',2,1725,LAST,'frontier',(-76.75,39.28,18),(-76.36,40.0,25),(-75.37,40.19,19))
    m.strip('tidewater',2,1725,LAST,'frontier',(-77.92,34.21,10),(-77.34,35.25,23),(-77.55,36.24,22),
            (-77.52,37.41,34),(-77.31,38.81,28))
    m.strip('shenandoah',2,1750,LAST,'frontier',(-80.05,37.25,7),(-79.13,38.15,15),(-78.23,39.2,19),(-77.69,40.0,12))
    m.strip('pa-interior',2,1750,LAST,'frontier',(-77.73,39.94,14),(-76.93,40.25,27),(-75.45,40.46,22),(-74.85,40.7,11))
    m.strip('carolina-piedmont',2,1750,LAST,'frontier',(-80.82,35.21,9),(-79.83,36.0,19),(-78.35,36.6,23),(-77.94,37.5,12))
    m.strip('fort-pitt',1,'1758-11-25',LAST,'ohio',(-80.17,40.49,5),(-80.01,40.44,11),(-79.9,40.48,4))
    if m.data['owner']==GB:
        for owner in ('British interior claims','Thirteen Colonies','British East Florida','British West Florida'):
            m.add(owner,0,PARIS,LAST,congress_outline(owner),'paris')
        m.port('british-augustine',PARIS,LAST,'paris',-81.31,29.89,.06,.17,14)
        m.port('british-mobile',PARIS,LAST,'paris',-88.06,30.7,.04,.2,13)
        m.port('british-pensacola',PARIS,LAST,'paris',-87.22,30.43,.15,.03,10)
        m.strip('backcountry',2,1763,LAST,'frontier',(-81.94,33.48,8),(-81.26,34.62,17),
                (-80.66,35.38,20),(-80.32,36.22,12))


def florida(m):
    m.add('florida-claim',0,1590,PARIS,web(sh.Polygon([(-87.62,30.98),(-84.6,31.05),
          (-81.44,30.75),(-79.9,26.1),(-81.7,24.42),(-84.9,28.32),(-87.62,30.1)])),'florida')
    m.port('augustine',1590,PARIS,'florida',-81.31,29.89,.06,.17,14)
    m.strip('missions',1,1656,1704,'florida',(-81.36,29.95,9),(-82.30,29.99,13),
            (-83.3,30.46,9),(-84.32,30.46,13))
    m.port('san-luis',1656,1704,'florida',-84.32,30.46,.09,.03,10)
    for first,end in [(1698,1719),(1722,PARIS)]:
        m.port('pensacola',first,end,'pensacola',-87.22,30.43,.15,.03,10)
    m.add('louisiana-cession',0,PARIS,LAST,congress_outline('Spanish Louisiana'),'paris')
    lower_valley(m,1769,LAST)
    m.port('st-louis',1769,LAST,'louis',-90.2,38.63,.03,.13,11)


def low_countries(dutch,swede):
    dutch.strip('netherland-claim',0,1624,1664,'delaware',(-74.65,39.3,39),(-74.09,40.72,63),
                (-73.92,41.62,42),(-73.76,42.69,19))
    dutch.strip('hudson',1,1624,1664,'towns',(-74,40.70,16),(-73.96,41.5,10),(-73.76,42.67,10))
    dutch.port('new-amsterdam',1625,1664,'towns',-74.01,40.71,.13,.04,15)
    dutch.port('orange',1624,1664,'towns',-73.75,42.65,.03,.1,10)
    dutch.port('casimir',1655,1664,'delaware',-75.56,39.66,.06,.08,10)
    swede.strip('sweden-claim',0,1638,1655,'delaware',(-75.56,39.34,21),(-75.53,39.76,25),(-75.0,40.08,17))
    swede.port('christina',1638,1655,'delaware',-75.54,39.74,.14,.11,15)


SITES = [
    ('St. Augustine','圣奥古斯丁',-81.31,29.89,'1590','1775','florida'),
    ('Jamestown','詹姆斯敦',-76.78,37.21,'1607-05-13','1699','jamestown'),
    ('Plymouth','普利茅斯',-70.67,41.96,'1620','1775','plymouth'),
    ('Boston','波士顿',-71.06,42.36,'1630','1639','towns'),
    ('New Amsterdam','新阿姆斯特丹',-74.01,40.71,'1625','1664','towns'),
    ('New York','纽约',-74.01,40.71,'1664','1673','towns'),
    ('New Orange','新奥兰治',-74.01,40.71,'1673','1674','towns'),
    ('New York','纽约',-74.01,40.71,'1674','1703','towns'),
    ('Fort Christina','克里斯蒂娜堡',-75.54,39.74,'1638','1655','delaware'),
    ('Philadelphia','费城',-75.17,39.95,'1682','1700','towns'),
    ('Charles Town','查尔斯镇',-79.94,32.78,'1670','1775','towns'),
    ('Savannah','萨凡纳',-81.09,32.08,'1733','1775','georgia'),
    ('Williamsburg','威廉斯堡',-76.71,37.27,'1699','1775','towns'),
    ('Baltimore','巴尔的摩',-76.61,39.29,'1729','1775','towns'),
    ('Pensacola','彭萨科拉',-87.22,30.43,'1698','1775','pensacola'),
    ('Cahokia','卡霍基亚',-90.19,38.57,'1699','1775','illinois'),
    ('Kaskaskia','卡斯卡斯基亚',-89.91,37.93,'1703','1775','illinois'),
    ('Biloxi','比洛克西',-88.89,30.41,'1699','1775','louisiana'),
    ('Mobile','莫比尔',-88.06,30.70,'1702','1775','louisiana'),
    ('New Orleans','新奥尔良',-90.07,29.95,'1718','1750','louisiana'),
    ('Fort Duquesne','迪凯讷堡',-80.01,40.44,'1754-04-17','1758-11-25','ohio'),
    ('Fort Pitt','皮特堡',-80.01,40.44,'1759','1775','ohio'),
    ('Détroit','底特律',-83.05,42.33,'1701','1775','expansion'),
]


# Presence of named places. These are not population observations or the
# lifespan of a single uninterrupted garrison. Month-only changes use day 1.
POST_SOURCES = {
    'ouiatenon':'https://tippecanoehistory.org/place/fort-ouiatenon/',
    'miami':'https://www.in.gov/history/state-historical-markers/find-a-marker/fort-miamis/',
    'vincennes':'https://www.nps.gov/parkhistory/online_books/gero/gero_clr.pdf#page=23',
    'toulouse':'https://encyclopediaofalabama.org/article/fort-toulouse-fort-jackson-national-historic-park/',
    'tombecbe':'https://encyclopediaofalabama.org/article/fort-tombecbe/',
}
POST_NAMES = [
    ('Fort Ouiatenon','威亚特农堡',-86.963,40.406,'1717','1775','ouiatenon'),
    ('Fort Miami','迈阿密堡',-85.15,41.08,'1722','1763-05','miami'),
    ('Vincennes','万塞讷',-87.53,38.68,'1732','1775','vincennes'),
    ('Fort Toulouse','图卢兹堡',-86.25,32.51,'1717','1763','toulouse'),
    ('Fort Tombecbe','汤贝克比堡',-88.12,32.69,'1736','1763-11','tombecbe'),
    ('Fort York','约克堡',-88.12,32.69,'1766','1768','tombecbe'),
]


def post_names(manifest,raw):
    from north_america import colonial_posts
    m,data=city_package(manifest,raw,sites=POST_NAMES,sources=POST_SOURCES,key_name='interiorPosts')
    m,data=city_package(m,data,sites=colonial_posts.SITES,sources=colonial_posts.SOURCES,key_name='inlandStations')
    colonial_posts.validate_cities(m,data)
    return m,data


def colonial_cities(manifest,raw):
    m,data = city_package(manifest,raw,sites=SITES,sources=REF,key_name='colonialAmerica')
    # Preserve the original annual series. Exclude pre-foundation observations
    # associated with the same modern location instead of calling them St Louis.
    pos=16
    found=[]
    for i in range(m['windowOnlyFrom']):
        x,y,a,b,n,z,eras,caps,samples=struct.unpack_from('<ffhhBBBBH',data,pos)
        if abs(x+90.2)<.06 and abs(y-38.63)<.06 and data[pos+18:pos+18+n] in (b'St Louis',b'St. Louis') and a<1764:
            found.append(i)
        pos+=18+n+z
        for _ in range(eras):
            pos+=6+data[pos+4]+data[pos+5]
        pos+=caps*5+samples*6
    assert len(found)<=1
    for i in found:
        row=dict(city=i,start='1764-01-01',until='2001-01-01',source=REF['louis'])
        if row not in m['presencePeriods']:
            assert not any(p['city']==i for p in m['presencePeriods'])
            m['presencePeriods'].append(row)
    return post_names(m,data)


def contact_land(atlas=None):
    # Retained for older snapshot readers. Current renderers discard this
    # transparent mesh entirely. It never establishes a political boundary.
    from north_america.indigenous import FIRST
    if atlas is None:
        atlas=json.loads((ACTIVE/WORLD).read_bytes())
    meta=atlas['source']['canada1590']['indigenous']
    coast=nf.land_mask((-122,23,-50,66),local=True)
    tri=sh.constrained_delaunay_triangles(sh.set_precision(coast,1))
    xy=sh.get_coordinates(tri).reshape(-1,4,2)[:,:3]
    buf=xy.astype('<f4').tobytes()
    return dict(owner='North America contact mask',origin=list(ORIGIN),first=FIRST,until=LAST,
        palette={'land':dict(rgb=[0,0,0],alpha=0)},underlay=True,contact=True,
        contactLand=sorted(meta['records']),sources=dict(coast=nf.COAST_FILE),coastSha256=nf.continental_land()[1],
        vertices=b64encode(buf).decode(),sha256=sha256(buf).hexdigest(),
        spans=[dict(code='land',first=0,count=len(xy)*3,start=FIRST,until=LAST,
                    ink='land',evidence='coast',priority=0)])


def build(atlas=None):
    packages = {}
    def save(code,mesh):
        packages['控制等级场/polity-subdivision-'+code+'.json']=mesh.finish()
    areas=eastern_areas()
    for code,owner,first,until in [('ENG',EN,'1607-05-13',SPLIT),('GBR',GB,SPLIT,LAST)]:
        m=DatedMesh(owner,first,until,BRITISH,'英方')
        # One wash across the atlas and both British layers. Keep dated claims distinct.
        m.data['baseInk']='controlled'
        m.data['palette']['claimed']=dict(m.data['palette']['controlled'])
        atlantic(m,areas)
        save(code,m)
    m=DatedMesh(ES,'1590-01-01',LAST,SPANISH,'西班牙')
    florida(m)
    save('ESP',m)
    interim=DatedMesh('First French colonial empire',PARIS,'1769-01-01',label='法国',
                      rgb=[nf.PALETTE[k]['rgb'] for k in INKS])
    lower_valley(interim,PARIS,1769)
    save('FRA',interim)
    dutch=DatedMesh(NL,'1624-01-01','1664-01-01',[[107,222,180],[7,125,116],[255,155,12]],'荷兰')
    swede=DatedMesh(SE,'1638-01-01','1655-01-01',[[202,176,243],[99,48,184],[255,186,40]],'瑞典')
    low_countries(dutch,swede)
    save('NLD',dutch)
    save('SWE',swede)
    packages[nf.NAME]=nf.build(atlas)
    packages['控制等级场/polity-subdivision-NA-LAND.json']=contact_land(atlas)
    return packages


def sample(f,x,y,when):
    buf=b64decode(f['vertices'])
    tri=np.frombuffer(buf,dtype='<f4').reshape(-1,3,2)
    a,b,c=(tri-project(x,y)).transpose(1,0,2)
    def cross(u,v):
        return u[:,0]*v[:,1]-u[:,1]*v[:,0]
    s=np.array([cross(a,b),cross(b,c),cross(c,a)])
    hits=np.nonzero((s.min(0)>=0)|(s.max(0)<=0))[0]*3
    rows=[r for r in f['spans'] if r['start']<=day(when)<r['until'] and
          ((hits>=r['first'])&(hits<r['first']+r['count'])).any()]
    return max(rows,key=lambda r:r['priority'])['ink'] if rows else None


def validate(pack):
    nf.validate(pack[nf.NAME])
    from north_america.colonial_posts import stations
    for name,a,b,g,x,y in stations():
        assert sample(pack[nf.NAME],x,y,a) in ('controlled','settled'),(name,a)
    by_owner={f['owner']:f for f in pack.values()}
    assert len(by_owner)==len(pack)==8
    assert all(f['coastSha256']==nf.continental_land()[1] for f in pack.values())
    mask=by_owner['North America contact mask']
    assert 'Haudenosaunee' in mask['contactLand'] and mask['palette']['land']['alpha']==0
    assert sample(mask,-76.8,41.9,1750)=='land'
    for x,y in [(-66.29,50.14),(-66.365,50.163),(-76.78,37.21),(-78.9,43.6)]:
        assert sample(mask,x,y,1750)=='land',(x,y)
    for x,y in [(-66.32,50.14),(-66.26,50.11),(-66.391,50.204)]:
        assert sample(mask,x,y,1750) is None,(x,y)
    for f in by_owner.values():
        assert f['underlay'] and f['contact']
        buf=b64decode(f['vertices'],validate=True)
        assert sha256(buf).hexdigest()==f['sha256']
        offset=0
        for r in f['spans']:
            assert f['first']<=r['start']<r['until']<=f['until']
            assert r['evidence'] in f['sources'] and r['ink'] in f['palette']
            assert r['first']==offset and r['count']>0 and r['count']%3==0
            offset+=r['count']
        assert len(buf)==8*offset
        print(f['owner'],len(f['spans']),'intervals',offset//3,'triangles',flush=True)
    c,m,t=INKS
    for owner in (EN,GB):
        f=by_owner[owner]
        assert f['baseInk']==m
        assert f['palette'][c]==f['palette'][m]==dict(rgb=BRITISH_RED,alpha=1)
        assert f['palette'][t]['rgb']==[255,178,18]
    for owner,x,y,expected in [
        ('New France',-90.07,29.95,[(1681,None),('1682-04-09',c),(1750,t),(PARIS,None)]),
        ('New France',-90.6,29.7,[(1681,None),(1750,c),(PARIS,None)]),
        ('New France',-80.01,40.44,[(1750,c),('1754-04-17',m),('1758-11-25',c)]),
        ('New France',-89.91,37.93,[(1702,c),(1750,t)]),
        ('New France',-86.5,39.8,[(1750,c)]),
        (EN,-76.78,37.21,[('1607-05-12',None),('1607-05-13',t)]),
        (EN,-71.06,42.36,[(1630,t),(1708,t),(1709,None)]),
        (GB,-71.06,42.36,[(1708,None),(1709,t),(1750,t),(1775,None)]),
        (GB,-75.17,39.95,[(1750,t)]),
        (GB,-81.09,32.08,[(1733,t)]),
        (GB,-80.01,40.44,[('1758-11-25',m)]),
        (ES,-81.31,29.89,[(1590,t),(1750,t),(PARIS,None)]),
        (NL,-74.01,40.71,[(1635,t),(1665,None)]),
        (SE,-75.54,39.74,[(1645,t),(1656,None)])]:
        for when,want in expected:
            actual=sample(by_owner[owner],x,y,when)
            assert actual==want,(owner,x,y,when,actual,want)
    for owner in by_owner:
        assert sample(by_owner[owner],-87,47.5,1750)=={'New France':c,mask['owner']:'land'}.get(owner)
        assert sample(by_owner[owner],-75,33,1750) is None


def main():
    p=argparse.ArgumentParser()
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--activate',action='store_true')
    mode.add_argument('--check',action='store_true')
    args=p.parse_args()
    pack=build()
    validate(pack)
    m,data=colonial_cities(json.loads((ACTIVE/CITIES).read_bytes()),(ACTIVE/CITY_BIN).read_bytes())
    files={name:encode(field) for name,field in pack.items()}
    files.update({CITIES:encode(m),CITY_BIN:data})
    if args.activate:
        nf.activate_fields(files)
    if args.activate or args.check:
        for name,data in files.items():
            assert (FieldPath(nf.ROOT)/name).read_bytes()==data,name
        print('Verified active colonial fields and settlement gates')


if __name__=='__main__':
    main()
