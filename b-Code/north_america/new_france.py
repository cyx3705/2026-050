"""DATA-068. New France in Canada: dated, non-sovereign cartographic evidence."""
import argparse
from base64 import b64encode, b64decode
from datetime import date
from functools import cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import shapefile
import shapely as sh
from shapely.geometry import shape

from north_america.build_canada import ROOT, ORIGIN, project, snapshot
from storage.field_sources import FieldPath, BUILD
from storage.field_store import sync

NAME = '控制等级场/polity-subdivision-NFR.json'
CACHE = ROOT / '源数据' / 'NA-New-France'
SOURCES = {
    'divides': ('https://f000.backblazeb2.com/file/hydrobasins/standard/hybas_na_lev10_v1c.zip',
                'ce582c386f23f91d258dd71fd22cc86fe40a1b9301ad47609ec56015687b59c1'),
    'basins': ('https://f000.backblazeb2.com/file/hydrobasins/standard/hybas_na_lev06_v1c.zip',
               '6d8e7d8820f5db7c42b4bae5af832265f757b224bce0f705212887b1c12e6d5f'),
}
PARKS = 'https://parks.canada.ca/lhn-nhs/'
MUSEUM = 'https://www.historymuseum.ca/virtual-museum-of-new-france/'
REFS = {
    'atlas': 'https://atlas.cieq.ca/historical-atlas/interactif/the-formation-of-the-laurentian-base.html',
    'expansion': MUSEUM+'colonies-and-empires/colonial-expansion-and-alliances/',
    'upper': MUSEUM+'population/pays-den-haut-and-louisiana/',
    'domaine': 'https://cdn-contenu.quebec.ca/cdn-contenu/parcs/documents/rapport-etat-connaissances-Dunes-de-Tadoussac.pdf#page=75',
    'niagara': 'https://parks.ny.gov/visit/historic-sites/old-fort-niagara-state-historic-site',
    'frontenac': 'https://www.canada.ca/content/dam/dnd-mdn/migration/assets/FORCES_Internet/docs/en/training-establishments/ff-history-cacsc-eng.pdf',
    'chambly': PARKS+'qc/fortchambly/culture/architecture/batiments-buildings/quatre-forts-four-forts',
    'royal': PARKS+'ns/portroyal/culture/histoire-history',
    'acadia': PARKS+'nb/beausejour/culture/histoire-history/colonie-settlement',
    'islands': PARKS+'ns/louisbourg/decouvrir-discover/histoire-history',
    'joye': PARKS+'pe/skmaqn/management/planning/plan-2023',
    'siege': PARKS+'qc/ristigouche/culture/histoire-history/contexte',
    'conquest': PARKS+'qc/fortchambly/culture/histoire-history/site/conquete-conquest',
}
PALETTE = dict(claimed=dict(rgb=[89,201,248],alpha=.72),
               controlled=dict(rgb=[27,36,246],alpha=1),
               settled=dict(rgb=[255,108,0],alpha=1))
END = '1763-02-10'
FALL = '1760-09-08'
QC = '1759-09-18'
ISLES = '1758-07-26'


def reader(key):
    url, expected = SOURCES[key]
    path = CACHE / url.split('/')[-1]
    if not path.exists():
        CACHE.mkdir(exist_ok=True, parents=True)
        with urlopen(url, timeout=120) as response:
            data = response.read()
        if sha256(data).hexdigest() != expected:
            raise ValueError('Unexpected archive '+url)
        path.write_bytes(data)
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError('Archive changed '+path.name)
    with ZipFile(BytesIO(raw)) as z:
        base = next(p[:-4] for p in z.namelist() if p.endswith('.shp'))
        return shapefile.Reader(**{k:BytesIO(z.read(base+'.'+k)) for k in ('dbf','shx','shp')})


def area(g):
    if g.is_empty:
        return sh.Polygon()
    if g.geom_type in ('MultiPolygon','Polygon') and g.is_valid:
        return g
    return sh.union_all([p for p in sh.get_parts(sh.get_parts(sh.make_valid(g))) if p.geom_type=='Polygon'])


COAST_FILE = '边界场/exterior.bin'


@cache
def continental_land():
    """Polygonize the active map's ocean rings in native EPSG:3857 metres.

    Node the edges before testing odd/even parity. An estuary may touch
    another ring or the cut frame. No lake, river or terrain samples enter.
    """
    from struct import unpack_from
    from north_america.historical_na_union import window
    raw = (FieldPath(ROOT) / COAST_FILE).read_bytes()
    bounds = window(-127,23,-50,66).bounds
    west,south,east,north = bounds
    rings = []
    offset = 4
    for _ in range(unpack_from('<I',raw)[0]):
        count, = unpack_from('<I',raw,offset)
        xy = np.frombuffer(raw,'<f8',2*count,offset+4).reshape(-1,2)
        offset += 4+16*count
        if (count<3 or xy[:,0].max()<west or xy[:,0].min()>east or
                xy[:,1].max()<south or xy[:,1].min()>north):
            continue
        clipped = sh.clip_by_rect(sh.Polygon(xy),*bounds)
        if not clipped.is_empty:
            rings.extend(sh.get_parts(area(clipped)))
    if offset!=len(raw) or not rings:
        raise ValueError('Invalid map coast rings')
    rings = np.asarray(rings)
    lines = sh.node(sh.geometrycollections(sh.boundary(rings)))
    faces = sh.get_parts(sh.polygonize(sh.get_parts(lines)))
    samples = sh.point_on_surface(faces)
    row,col = sh.STRtree(rings).query(samples)
    sh.prepare(rings)
    inside = sh.contains(rings[col],samples[row])
    odd = np.bincount(row[inside],minlength=len(faces)) % 2 == 1
    land = sh.coverage_union_all(faces[odd])
    if land.is_empty or not land.is_valid:
        raise ValueError('Invalid map coast topology')
    return land,sha256(raw).hexdigest()


@cache
def land_mask(bounds, *, local=False):
    """Atlas coordinates by default, relative to ORIGIN for the control meshes."""
    from north_america.historical_na_union import window
    from shapely.affinity import translate
    if not (-127<=bounds[0]<bounds[2]<=-50 and 23<=bounds[1]<bounds[3]<=66):
        raise ValueError('Outside North American coastline window')
    land = area(sh.clip_by_rect(continental_land()[0],*window(*bounds).bounds))
    return translate(land,-ORIGIN[0],-ORIGIN[1]) if local else land


def clip_control(g,land):
    """Cut before triangulation in the control mesh's local coordinate system."""
    sh.prepare(land)
    if land.covers(g):
        return g
    x,y,e,n = g.bounds
    local = area(sh.clip_by_rect(land,x-1,y-1,e+1,n+1))
    return area(sh.intersection(g,local,grid_size=.01))


@cache
def drainage():
    """One set of shared vertices for territories using the same divides."""
    keys=(7060034520,7060047060,7060046590,7060034330,7060038320)
    cells={}
    with reader('basins') as src:
        for r in src.iterRecords():
            if r.MAIN_BAS in keys:
                g=area(shape(src.shape(r.oid).__geo_interface__))
                cells[r.PFAF_ID]=(r.MAIN_BAS,g)
    # Resolve sub-metre differences before simplifying a shared edge, never
    # after separately generalizing the Mississippi and Great Lakes outlines.
    raw=sh.set_precision([g for _,g in cells.values()],.00001)
    assert sh.coverage_is_valid(raw)
    cuts=sh.coverage_simplify(raw,.003)
    assert sh.coverage_is_valid(cuts)
    return {key:(cells[key][0],g) for key,g in zip(cells,cuts)}


def watershed(*ids):
    return area(sh.coverage_union_all([g for i,(main,g) in drainage().items()
                if i in ids or main in ids or (main==7060034520 and i//100 in ids)]))


def belt(*stations):
    """Cartographic bank envelopes. Stations = lon, lat and transverse half-width in km.
    No implied population, legal parcel boundary or circular catchment around a post.
    """
    xy = np.array([project(x,y) for x,y,_ in stations])
    axis = np.gradient(xy,axis=0)
    lateral = np.column_stack([-axis[:,1],axis[:,0]]) / np.linalg.norm(axis,axis=1)[:,None]
    delta = lateral*np.array([w*1000/np.cos(np.radians(y)) for _,y,w in stations])[:,None]
    return area(sh.Polygon(np.concatenate([xy+delta,(xy-delta)[::-1]])))


def day(s):
    return str(s)+'-01-01' if isinstance(s,int) else s


def build_atlas_and_north(atlas=None):
    shore=land_mask((-95,39,-58,54),local=True)
    basin=watershed
    def web(g):
        return sh.transform(g,project,interleaved=False)
    # Include the historic town in the claim before clipping it to the map.
    maritime = snapshot(1867)
    cape = maritime['Quebec'].intersection(sh.box(-71.4,46.72,-71.03,46.94))
    sh.prepare(shore)
    spans,buf = [],bytearray()

    def add(code,kind,start,until,g,source,*,atlas_land=False):
        start,until = day(start),day(until)
        assert source in REFS and start<until<=END
        if not atlas_land:
            g = clip_control(g,shore)
        # Meshes are constructed offline. The host only selects dated spans.
        mesh = sh.constrained_delaunay_triangles(sh.set_precision(g,1))
        xy = sh.get_coordinates(mesh).reshape(-1,4,2)[:,:3]
        assert len(xy) and np.isfinite(xy).all(),code
        spans.append(dict(code=code,ink=kind,priority={'claimed':10,'controlled':20,'settled':30}[kind],
                          start=start,until=until,first=len(buf)//8,count=len(xy)*3,evidence=source))
        buf.extend(xy.astype('<f4').tobytes())

    def claim(code,start,end,g,source='expansion'):
        add(code,'claimed',start,end,web(g),source)

    def control(code,start,end,source,*stations):
        add(code,'controlled',start,end,belt(*stations),source)

    def settle(code,start,end,source,*stations):
        add(code,'settled',start,end,belt(*stations),source)

    # Conservative charter footprint around the Laurentian corridor. The
    # Saguenay trade monopoly and western proclamation have separate dates.
    claim('laurentian',1632,END,basin(7251,7252,7253).union(cape))
    claim('saguenay',1652,END,basin(7060034330),'domaine')
    claim('ottawa',1671,END,basin(7254),'upper')
    claim('great-lakes',1671,END,basin(7255,7256,7257,7258,7259),'upper')
    claim('acadia',1632,'1713-04-11',maritime['Nova Scotia'].union(maritime['New Brunswick']),'acadia')
    claim('saint-john', '1713-04-11','1755-06-17',basin(7060038320),'acadia')
    # Use actual land components rather than a rectangular ocean wash.
    islands = [p for p in sh.get_parts(shore) if any(p.covers(sh.Point(project(*q)))
               for q in [(-60.6,46.0),(-63.3,46.3)])]
    assert len(islands)==2,[(p.bounds,p.area) for p in islands]
    add('royale-saint-jean','claimed','1713-04-11',ISLES,sh.union_all(islands),'islands')

    # Some older world-atlas tracts are disconnected from the principal
    # drainages. Keep them in the lightest class. Apply the distinct Canadian and
    # Louisiana cutoffs, excluding the Caribbean and overseas possessions.
    from north_america.canada_colonial import WORLD, NEW, ACTIVE, INDEX, window, open_atlas
    from history.historical_hre import iter_shape_parts
    from shapely.affinity import translate
    if atlas is None:
        atlas = json.loads((ACTIVE/WORLD).read_bytes())
    theatres = [(window(-95,40,-58,54),FALL,shore),
                (window(-96,28,-86,40),END,land_mask((-96,28,-86,40),local=True))]
    extents = {}
    with open_atlas(INDEX.with_name(atlas['binFile'])) as stream:
        for r in sorted(atlas['records'],key=lambda r:r.get('fromDate',day(r['fromYear']))):
            if atlas['polities'][r['polityIndex']]['id']!=NEW or r['fromYear']>1763:
                continue
            start = r.get('fromDate',day(r['fromYear']))
            for zone,(clip,cutoff,_) in enumerate(theatres):
                until = min(cutoff,r.get('untilDate',day(r['toYear']+1)))
                if start>=until:
                    continue
                for part in iter_shape_parts(stream,r,clip.bounds):
                    part = translate(area(part.intersection(clip)),-ORIGIN[0],-ORIGIN[1])
                    if part.area<500000:
                        continue
                    key = sh.normalize(part).wkb
                    groups = extents.setdefault((key,zone),[])
                    if groups and groups[-1][1]==start:
                        groups[-1][1]=until
                    else:
                        groups.append([start,until])
    for i,((key,zone),periods) in enumerate(extents.items()):
        g = clip_control(sh.from_wkb(key),theatres[zone][2])
        if g.area<10000:
            continue
        for start,until in periods:
            add('atlas-'+str(i),'claimed',start,until,g,'expansion',atlas_land=True)

    # Saint Lawrence. The occupation strips on both banks expand at
    # documented census horizons. Do not bridge sparsely settled Lake St Pierre.
    for start,end in [('1608-07-03',1629),(1632,1663)]:
        control('quebec-post',start,end,'atlas',(-71.38,46.735,4),(-71.21,46.816,9),(-71.04,46.90,4))
        settle('quebec-town',start,end,'atlas',(-71.26,46.79,1.4),(-71.21,46.814,2.8),(-71.165,46.84,1.3))
    control('trois-post','1634-07-04',1663,'atlas',(-72.69,46.27,4),(-72.55,46.34,8),(-72.44,46.40,3))
    settle('trois-town','1634-07-04',1667,'atlas',(-72.60,46.315,1),(-72.55,46.345,2.5),(-72.51,46.36,1))
    control('montreal-post',1642,1663,'atlas',(-73.77,45.43,6),(-73.56,45.51,10),(-73.45,45.63,4))
    settle('ville-marie',1642,1667,'atlas',(-73.62,45.47,1),(-73.56,45.505,3),(-73.52,45.54,1.5))
    control('quebec-district',1663,QC,'atlas',(-72.1,46.58,13),(-71.68,46.68,19),
            (-71.2,46.83,26),(-70.78,47.025,23),(-70.37,47.22,11))
    settle('beaupre',1663,QC,'atlas',(-71.34,46.76,3),(-71.21,46.82,6),
           (-71.04,46.90,5),(-70.76,47.04,3))
    control('trois-district',1663,FALL,'atlas',(-72.99,46.18,10),(-72.55,46.32,19),
            (-72.28,46.48,15),(-72.07,46.59,13))
    control('montreal-district',1663,FALL,'atlas',(-74.18,45.32,8),(-73.77,45.46,20),
            (-73.51,45.56,24),(-73.30,45.82,19),(-73.10,46.05,11))
    control('richelieu-forts',1665,FALL,'chambly',(-73.36,45.04,4),(-73.26,45.45,10),
            (-73.19,45.70,6),(-73.14,46.045,5))
    control('tadoussac',1652,QC,'domaine',(-69.84,48.13,3),(-69.72,48.15,7),(-69.64,48.2,3))
    settle('trois-banks',1667,FALL,'atlas',(-72.73,46.26,2),(-72.55,46.34,4),(-72.40,46.385,2))
    settle('montreal-island',1667,FALL,'atlas',(-73.94,45.425,1.5),(-73.65,45.49,5),
           (-73.53,45.56,4),(-73.47,45.68,1.4))
    settle('orleans',1667,QC,'atlas',(-71.13,46.855,2),(-70.98,46.92,5),(-70.81,47.0,2))
    settle('levis',1667,QC,'atlas',(-71.38,46.70,2),(-71.15,46.79,4),(-70.98,46.84,2))
    settle('lachine-longueuil',1692,FALL,'atlas',(-73.78,45.39,3),(-73.51,45.5,8),(-73.41,45.68,4),
           (-73.26,45.84,2))
    settle('portneuf',1692,QC,'atlas',(-72.10,46.575,2),(-71.79,46.64,4),(-71.36,46.74,4))
    settle('cote-sud',1692,QC,'atlas',(-71.015,46.855,2),(-70.62,46.99,4),(-70.34,47.12,2))
    control('lower-estuary',1692,QC,'atlas',(-70.66,47.01,10),(-70.26,47.20,14),
            (-69.87,47.46,10),(-69.54,47.78,4))
    control('upper-richelieu',1692,FALL,'atlas',(-73.54,45.49,12),(-73.25,45.50,10),(-73.16,45.92,8))
    settle('trois-east',1725,FALL,'atlas',(-72.49,46.36,3),(-72.32,46.455,4),(-72.08,46.58,3))
    settle('quebec-banks',1725,QC,'atlas',(-71.92,46.63,4),(-71.55,46.70,8),(-71.24,46.81,11),
           (-70.96,46.90,8),(-70.72,47.01,5))
    settle('kamouraska',1725,QC,'atlas',(-70.39,47.12,3),(-70.16,47.25,4),(-69.86,47.48,3),(-69.74,47.57,1))
    settle('plaine-montreal',1725,FALL,'atlas',(-74.11,45.38,2),(-73.78,45.5,9),(-73.54,45.55,12),
           (-73.41,45.74,7),(-73.18,46.035,3))
    settle('richelieu',1725,FALL,'atlas',(-73.29,45.42,2),(-73.26,45.52,4),(-73.2,45.78,2),(-73.13,46.03,2))

    # Acadia. Nearby farmsteads and military districts have different extents.
    for start,end in [(1605,'1607-10-01'),(1610,1614),(1636,1654),(1670,1690),(1691,'1710-10-01')]:
        control('port-royal',start,end,'royal',(-65.76,44.68,3),(-65.59,44.72,10),(-65.36,44.80,5))
        settle('habitation',start,end,'royal',(-65.66,44.697,1.5),(-65.61,44.712,3),(-65.55,44.73,1))
    for start,end in [(1670,1690),(1691,'1710-10-01')]:
        settle('annapolis-farms',start,end,'acadia',(-65.55,44.73,2),(-65.47,44.765,4),(-65.25,44.86,2))
    control('chignecto',1674,'1713-04-11','acadia',(-64.39,45.79,5),(-64.25,45.85,12),(-64.11,45.96,5))
    settle('beaubassin',1674,'1713-04-11','acadia',(-64.34,45.80,2),(-64.25,45.84,4),(-64.16,45.90,2))
    control('minas',1680,'1710-10-01','acadia',(-64.65,45.1,6),(-64.31,45.10,12),(-64.13,44.99,4))
    settle('grand-pre',1680,'1710-10-01','acadia',(-64.47,45.08,2),(-64.31,45.10,5),(-64.22,45.08,2))
    control('beausejour',1751,'1755-06-17','siege',(-64.355,45.83,2),(-64.29,45.865,6),(-64.19,45.94,2))
    for start,end in [('1713-04-11','1745-06-01'),(1749,ISLES)]:
        control('louisbourg',start,end,'islands',(-60.25,45.79,4),(-60.015,45.90,12),(-59.83,46.03,4))
        settle('louisbourg-town',start,end,'islands',(-60.10,45.86,2),(-59.99,45.895,4),(-59.94,45.93,2))
    for start,end in [(1720,1745),(1749,ISLES)]:
        control('port-la-joye',start,end,'joye',(-63.43,46.17,4),(-63.16,46.2,12),(-62.99,46.28,6))
        settle('joye-farms',start,end,'joye',(-63.29,46.185,2),(-63.16,46.195,4),(-63.08,46.23,2))

    # The corresponding military districts are generated from the same sites as the atlas.
    settle('detroit-farms',1749,FALL,'upper',(-83.116,42.28,1),(-83.05,42.33,4),(-82.92,42.345,2))

    return dict(owner='New France',origin=list(ORIGIN),first='1605-01-01',until=END,
                underlay=True,contact=True,palette=PALETTE,legend={'claimed':'法国主张','controlled':'实际控制','settled':'定居区'},
                sources=REFS,coastSha256=continental_land()[1],spans=spans,vertices=b64encode(buf).decode(),sha256=sha256(buf).hexdigest())


def build(atlas=None):
    from north_america.colonial_america import french
    return french(build_atlas_and_north(atlas))


def validate(f):
    data = b64decode(f['vertices'],validate=True)
    assert sha256(data).hexdigest()==f['sha256']
    tri = np.frombuffer(data,dtype='<f4').reshape(-1,3,2)
    assert np.isfinite(tri).all() and f['underlay'] and f['owner']=='New France'
    assert set(f['legend'])==set(f['palette'])=={'claimed','controlled','settled'}
    total = 0
    for s in f['spans']:
        assert s['first']==total and s['count']>0 and s['count']%3==0
        assert s['evidence'] in f['sources']
        assert f['first']<=s['start']<s['until']<=END
        date.fromisoformat(s['start'])
        date.fromisoformat(s['until'])
        total += s['count']
    assert total==3*len(tri)
    # Check the encoded meshes along the Ohio divide, including narrow gaps
    # that point tests on either side of the divide would miss.
    ohio = sh.box(*project(-84.95,40.1),*project(-83.3,41.1))
    pieces = []
    for s in f['spans']:
        if s['code'] in {'great-lakes','mississippi-basin'}:
            mesh = sh.polygons(tri[s['first']//3:(s['first']+s['count'])//3])
            pieces.extend(mesh[sh.intersects(mesh,ohio)])
    gap = ohio.difference(sh.union_all(pieces))
    assert gap.area<1,('Ohio divide',gap.area)

    def check(x,y,expected):
        a,b,c = (tri-project(x,y)).transpose(1,0,2)
        def cross(u,v):
            return u[:,0]*v[:,1]-u[:,1]*v[:,0]
        signs = np.array([cross(a,b),cross(b,c),cross(c,a)])
        idx = np.nonzero((signs.min(0)>=0)|(signs.max(0)<=0))[0]*3
        spans = [s for s in f['spans'] if ((idx>=s['first'])&(idx<s['first']+s['count'])).any()]
        for when,want in expected:
            eligible = [s for s in spans if s['start']<=day(when)<s['until']]
            found = max(eligible,key=lambda s:s['priority'])['ink'] if eligible else None
            assert found==want,(x,y,when,want,found,[s['code'] for s in eligible])

    c,m,t = 'claimed','controlled','settled'
    check(-71.21,46.813,[(1590,None),('1608-07-02',None),('1608-07-03',t),(1630,None),
                         (1632,t),('1759-09-17',t),('1759-09-18',c),('1608-07-03',t)])
    check(-65.61,44.712,[(1605,t),(1608,None),(1709,t)])
    check(-72.55,46.345,[('1634-07-03',c),('1634-07-04',t),(1759,t)])
    check(-73.56,45.51,[(1641,c),(1642,t),('1760-09-07',t),(FALL,c),(END,None)])
    check(-73.34,45.46,[(1650,c),(1750,m)])
    check(-80.5,44.1,[(1670,None),(1671,c),(1755,c),(1762,c),(END,None)])
    check(-76.46,44.26,[(1672,c),(1673,m),(1690,c),(1695,m),('1758-08-27',c)])
    check(-79.06,43.24,[(1725,c),(1726,m),('1759-07-25',c)])
    check(-60,45.9,[(1744,t),(1746,c),(1749,t),(ISLES,None)])
    check(-83.07,42.34,[(1700,c),(1701,m),(1750,t)])
    for x,y in [(-87,47.5),(-87,43),(-82,45),(-81,42),(-77.8,43.7)]:
        check(x,y,[(1670,None),(1750,c),(END,None)])
    for x,y in [(-61.6,16.3),(-63.75,48.75)]:
        check(x,y,[(1750,None)])
    check(-90.07,29.95,[(1681,None),(1690,c),(1750,t),(END,None)])
    print(len(f['spans']),'dated meshes,',len(tri),'triangles. New France control checks passed.',flush=True)


def activate_fields(files):
    # DATA-067 may have left a matching offline build of the previous
    # package. Keep it aligned for subsequent full syncs. Refuse local edits.
    mirrors={}
    for name in files:
        dest=Path(BUILD)/name
        if dest.exists():
            mirrors[name]=dest.read_bytes()
            if mirrors[name]!=(FieldPath(ROOT)/name).read_bytes():
                raise ValueError('Review pending changes before activation: '+name)
    with TemporaryDirectory(dir=BUILD) as folder:
        stage=Path(folder)
        for name,output in files.items():
            dest=stage/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(output)
        sync(ROOT,historical=stage)
    for name,old in mirrors.items():
        dest=Path(BUILD)/name
        if dest.read_bytes()!=old:
            raise ValueError('Concurrent changes in '+name)
        with TemporaryDirectory(dir=dest.parent) as folder:
            tmp=Path(folder)/dest.name
            tmp.write_bytes(files[name])
            tmp.replace(dest)


def main():
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group()
    group.add_argument('--activate',action='store_true')
    group.add_argument('--check',action='store_true')
    args = p.parse_args()
    field = build()
    validate(field)
    if args.activate:
        activate_fields({NAME:json.dumps(field,ensure_ascii=False,separators=(',',':')).encode()})
    if args.check or args.activate:
        assert json.loads((FieldPath(ROOT)/NAME).read_bytes())==field
        print('Verified active New France field')


if __name__=='__main__':
    main()
