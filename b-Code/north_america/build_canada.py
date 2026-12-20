"""Build Canada historical administrative and treaty fields from federal public GIS."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from urllib.request import urlopen, Request
from project_paths import PROJECT_ROOT
from north_america import historical_na_canada_treaties as treaties

from base64 import b64encode
from datetime import date
from tempfile import TemporaryDirectory
from pathlib import Path
import argparse
import numpy as np
import shapely as sh
from shapely.geometry import shape, mapping
from north_america.historical_na_polity import ORIGIN, project
from storage.field_sources import FieldPath
from storage.field_store import sync

ROOT = PROJECT_ROOT / 'b-Data'
CACHE = ROOT / '源数据' / 'NA-Canada-TE'
SERVICE = 'https://geoappext.nrcan.gc.ca/arcgis/rest/services/FGP/TE/MapServer'
LAYERS = dict(zip(
    [1867,1870,1871,1873,1874,1876,1880,1881,1882,1886,1889,1895,1897,1898,1901,1905,1912,1920,1927,1949,1999,2001,2003],
    [8,18,203,213,223,233,243,253,263,273,283,294,305,316,327,338,349,360,371,382,391,400,409], strict=True))


def fetch(year):
    if not year:
        return treaties.fetch_source()
    url = (f'{SERVICE}/{LAYERS[year]}/query?where=1%3D1&outFields=*&returnGeometry=true'
           '&outSR=4326&maxAllowableOffset=0.001&f=geojson')
    path = CACHE / f'{year}.geojson'
    lock = path.with_suffix('.json')
    if path.exists() and lock.exists():
        meta = json.loads(lock.read_bytes())
        if meta['source'] != url or meta['sha256'] != sha256(path.read_bytes()).hexdigest():
            raise ValueError(year)
        return meta
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={'User-Agent':'NomosData/1.0'}), timeout=120) as res:
                raw = res.read()
            break
        except OSError:
            if attempt == 2:
                raise
    data = json.loads(raw)
    if not data.get('features') or data.get('exceededTransferLimit'):
        raise ValueError(str(data)[:300])
    meta = dict(source=url, sha256=sha256(raw).hexdigest(), features=len(data['features']))
    path.write_bytes(raw)
    lock.write_text(json.dumps(meta), encoding='utf-8')
    return meta


def download():
    CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, [0, *ADMIN_YEARS, 1905]))


# Unresolved dates are year snapshots. These keys never assert a January law.
DAYS = {1867:'07-01',1870:'07-15',1871:'07-20',1873:'07-01',1880:'09-01',
        1898:'06-13',1905:'09-01',1912:'05-15',1949:'03-31',1999:'04-01',
        2001:'12-06',2003:'04-01'}
# DATA-082. The 1905 survey is used only to document the separate treaty
# timeline. Modern administrative lines come from the OSM boundary field.
UNTIL = '1900-01-01'
ADMIN_YEARS = tuple(year for year in LAYERS if year < 1900)
PROVINCES = {
    'Ontario':('ON','安大略省',1867), 'Quebec':('QC','魁北克省',1867),
    'New Brunswick':('NB','新不伦瑞克省',1867), 'Nova Scotia':('NS','新斯科舍省',1867),
    'Manitoba':('MB','曼尼托巴省',1870), 'British Columbia':('BC','不列颠哥伦比亚省',1871),
    'Prince Edward Island':('PE','爱德华王子岛省',1873),
    'Alberta':('AB','艾伯塔省',1905), 'Saskatchewan':('SK','萨斯喀彻温省',1905),
    'Newfoundland':('NL','纽芬兰省',1949),
}
UNITS = {**PROVINCES,'Yukon Territory':('YT','育空地区',1898),
         'Northwest Territories':('NT','西北地区',1870),'Nunavut':('NU','努纳武特地区',1999),
         'Disputed area':('DIS','曼尼托巴与安大略争议区',1881)}
for district,zh in zip('Assiniboia Saskatchewan Alberta Athabaska Keewatin Mackenzie Yukon Franklin Ungava'.split(),
                       '阿西尼博亚 萨斯喀彻温 艾伯塔 阿萨巴斯卡 基瓦廷 麦肯齐 育空 富兰克林 翁加瓦'.split(), strict=True):
    UNITS['District of '+district]=('D-'+district,zh+'区',1876)
PALETTE = dict(territory=dict(rgb=[255,192,164],alpha=.97), numbered=dict(rgb=[255,102,45],alpha=1),
               province=dict(rgb=[174,8,52],alpha=1))
EXTRA = {
    'Treaty 9 (1905-1906)':('James Bay Treaty 9','九号条约（詹姆斯湾，1905–1906）','1905-07-12',
                             'https://www.cirnac.gc.ca/eng/1100100028863/1581293189896'),
    'Treaty 10 (1906)':('Treaty 10','十号条约（1906–1907）','1906-08-28',
                         'https://www.rcaanc-cirnac.gc.ca/eng/1100100028874/1581292941464'),
    'Treaty 11 (1921)':('Treaty 11','十一号条约（1921–1922）','1921-06-27',
                         'https://www.cirnac.gc.ca/eng/1100100028916/1581294101357'),
    'Williams Treaties (1923)':('Williams Treaties','威廉斯条约（10 月 31 日、11 月 15 日）','1923-10-31',
                                'https://www.ontario.ca/page/map-ontario-treaties-and-reserves'),
}


def day(year):
    return f"{year}-{DAYS.get(year,'01-01')}"


def valid(g):
    if not g.is_valid:
        g = sh.make_valid(g, method='structure', keep_collapsed=False)
    if g.geom_type == 'GeometryCollection':
        g = sh.union_all([p for p in sh.get_parts(g) if p.area])
    if g.is_empty or g.area <= 0:
        raise ValueError('Empty area')
    return g


def snapshot(year):
    areas = {}
    for feature in json.loads((CACHE/f'{year}.geojson').read_bytes())['features']:
        name = feature['properties']['PROV_NAME']
        if name in ("Rupert's Land",'Arctic Islands') or year < UNITS[name][2]:
            continue
        assert name not in areas
        areas[name] = valid(shape(feature['geometry']))
    return areas


def label(g, name, zh):
    land = sh.transform(max(sh.get_parts(g), key=lambda p:p.area),project,interleaved=False)
    w,s,e,n = land.bounds
    center = np.array([(w+e)/2,(n+s)/2])
    span = max(e-w,n-s)
    rings = []
    for ring in sh.get_rings(land.simplify(span/140)):
        xy = (sh.get_coordinates(ring)[:-1]-center)/span+.5
        points = np.clip(np.rint(xy*255),0,255).astype('u1')
        if len(np.unique(points,axis=0))>=3:
            rings.append(b64encode(points.tobytes()).decode())
    x,y = center + ORIGIN
    return [round(x),round(y),round(span),name,zh,'.'.join(rings)]


def edges(lines):
    if not lines:
        return ''
    parts = sh.get_parts(sh.line_merge(sh.union_all(lines)).simplify(.001))
    xy,idx = sh.get_coordinates(parts,return_index=True)
    xy = np.column_stack(project(*xy.T))
    pairs = np.column_stack((xy[:-1],xy[1:]))[idx[:-1]==idx[1:]]
    return b64encode(pairs.astype('<f4').tobytes()).decode()


def treaty_parts():
    catalog = {**treaties.SPECS, **EXTRA}
    features = json.loads(treaties.SOURCE_FILE.read_bytes())['features']
    assert {f['properties']['ENAME'] for f in features} == set(catalog)
    for f in features:
        key = f['properties']['ENAME']
        name,zh,start,source = catalog[key]
        g = valid(shape(f['geometry']))
        num = int(key.split()[1]) if key.startswith('Treaty ') else None
        if num in (5,9):
            # Ontario's pre-1912 northern limit followed the Albany River.
            south = valid(treaties.original_five(g) if num==5 else g.intersection(snapshot(1905)['Ontario']))
            north = valid(g.difference(south))
            assert north.area>1 and south.area>1 and abs(north.area+south.area-g.area)<1e-4
            later,title = ('1908-07-30','五号条约北段加入（1908–1910）') if num==5 else (
                           '1929-07-05','九号条约北段加入（1929–1930）')
            yield num,name+' — northern adhesions',title+'，界线近似',later,source,north
            g,zh = south,zh+'（南段，界线近似）'
        yield num,name,zh,start,source,g


def build():
    buf,spans,records,features = bytearray(),[],[],[]
    def paint(g,ink,code,start,end=UNTIL):
        projected = sh.transform(g,project,interleaved=False)
        triangles = sh.constrained_delaunay_triangles(sh.set_precision(valid(projected),1))
        xy = sh.get_coordinates(triangles).reshape(-1,4,2)[:,:3]
        assert len(xy) and np.isfinite(xy).all()
        spans.append(dict(code=code,ink=ink,priority=20 if ink=='province' else 10,
                          start=start,until=end,first=len(buf)//8,count=len(xy)*3))
        buf.extend(xy.astype('<f4').tobytes())

    for num,name,zh,start,source,g in treaty_parts():
        if num and start < UNTIL:
            paint(g,'numbered','T'+str(num),start)
        if start>='1901-01-01':
            features.append(dict(id='can-'+('t'+str(num) if num else 'williams')+'-'+start,
                                 name=name,zh=zh,kind='treaty',start=start,source=source,
                                 evidence='联邦示意范围，按首签日期分期，不推定全部社群在同一天加入。',
                                 geometry=mapping(g.simplify(.0005))))
    periods,prior,shared = [],{},{}
    for year in ADMIN_YEARS:
        areas = snapshot(year)
        start = day(year)
        periods.append(dict(start=start,precision='day' if year in DAYS else 'year',layer=LAYERS[year]))
        parts = {key:[] for key in areas}
        # Each shared border is emitted once. No exterior shores or boundaries
        # with provinces that have yet to join. Cache repeated surveys by WKB.
        keys = sorted(areas,key=lambda key: -areas[key].area)
        hashes = {k:sha256(v.wkb).digest() for k,v in areas.items()}
        for i,a in enumerate(keys):
            for b in keys[i+1:]:
                ga,gb = areas[a],areas[b]
                if not sh.intersects(sh.envelope(ga),sh.envelope(gb)):
                    continue
                pair = hashes[a],hashes[b]
                if pair not in shared:
                    shared[pair] = ga.boundary.intersection(gb.boundary)
                if shared[pair].length>0:
                    parts[a].append(shared[pair])
        for name,old in list(prior.items()):
            if name not in areas or hashes[name]!=old[0]:
                if old[1] is not None:
                    old[1]['until']=start
                del prior[name]
        for name,g in areas.items():
            code,zh,_ = UNITS[name]
            en = name
            if code=='NL' and year>=2001:
                en,zh = 'Newfoundland and Labrador','纽芬兰与拉布拉多省'
            if code=='YT' and year>=2003:
                en,zh = 'Yukon','育空'
            if name not in prior:
                if name in PROVINCES:
                    paint(g,'province',code,start)
                prior[name] = hashes[name],spans[-1] if name in PROVINCES else None
            records.append(dict(code=code,label=label(g,en,zh),edges=edges(parts[name]),start=start,until=UNTIL))
        for r in records:
            if r['start']<start and r['until']==UNTIL:
                r['until']=start
    references = sorted(set(UNITS)|{'Newfoundland and Labrador','Québec','Yukon','Newfoundland & Labrador'})
    return {
        '省份归属场/province-history-CAN.json':dict(countryCode='CAN',first=day(1867),until=UNTIL,origin=ORIGIN,
                            source=SERVICE,periods=periods,referenceNames=references,records=records),
        '控制等级场/polity-subdivision-CAN.json':dict(owner='Canada',origin=ORIGIN,first=day(1867),until=UNTIL,
                            baseInk='territory',palette=PALETTE,spans=spans,vertices=b64encode(buf).decode(),
                            sha256=sha256(buf).hexdigest(),legend={'territory':'联邦辖地','numbered':'编号条约覆盖辖地','province':'已建省'}),
        '事件场/treaty-history-CAN.json':dict(version=1,source=treaties.SOURCE_PAGE,features=features)
    }


def validate(pack):
    from base64 import b64decode
    atlas,field,extra = pack.values()
    assert atlas['until']==field['until']==UNTIL
    assert all(r['start']<r['until']<=UNTIL for r in atlas['records']+field['spans'])
    assert len(atlas['periods']) == len(ADMIN_YEARS) and len(extra['features'])==6
    assert {r['code'] for r in field['spans'] if r['ink']=='numbered'}=={f'T{i}' for i in range(1,9)}
    data = b64decode(field['vertices'])
    assert sha256(data).hexdigest()==field['sha256']
    triangles = np.frombuffer(data,dtype='<f4').reshape(-1,3,2)
    for span in field['spans']:
        assert span['first']%3==span['count']%3==0 and span['count']>0
        assert span['start']<span['until'] and (span['first']+span['count'])*8<=len(data)
        date.fromisoformat(span['start'])
    for year in ADMIN_YEARS:
        rows = [r for r in atlas['records'] if r['start']<=day(year)<r['until']]
        assert len(rows)==len(set(r['code'] for r in rows))==len(snapshot(year))
        assert all(len(b64decode(r['edges']))%16==0 and r['label'][5] for r in rows)
        assert sum(len(r['edges']) for r in rows)>1000
        provinces = [r['code'] for r in field['spans'] if r['ink']=='province' and r['start']<=day(year)<r['until']]
        assert sorted(provinces)==sorted(c for c,_,y in PROVINCES.values() if year>=y)

    def sample(lon,lat,when):
        point = project(lon,lat)
        ink = field['baseInk']
        for span in field['spans']:
            if not span['start']<=when<span['until']:
                continue
            i = span['first']//3
            a,b,c = (triangles[i:i+span['count']//3]-point).transpose(1,0,2)
            def cross(u,v):
                return u[:,0]*v[:,1]-u[:,1]*v[:,0]
            signs = np.array([cross(a,b),cross(b,c),cross(c,a)])
            if ((signs.min(axis=0)>=0)|(signs.max(axis=0)<=0)).any():
                ink = span['ink']
        return ink
    for when,ink in [('1877-09-21','territory'),('1877-09-22','numbered'),
                     ('1899-12-31','numbered')]:
        assert sample(-114,51,when)==ink, (when,sample(-114,51,when))
    assert sample(-97.15,49.9,'1870-07-15')=='province'
    print(len(atlas['records']),'dated units,',len(field['spans']),'color ranges,',len(triangles),'triangles',flush=True)


def main():
    parser = argparse.ArgumentParser()
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--activate',action='store_true')
    actions.add_argument('--check',action='store_true')
    args = parser.parse_args()
    download()
    pack = build()
    validate(pack)
    if args.activate:
        with TemporaryDirectory() as folder:
            staging = Path(folder)
            for name,content in pack.items():
                path = staging/name
                path.parent.mkdir(exist_ok=True,parents=True)
                path.write_text(json.dumps(content,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
            sync(ROOT,historical=staging)
    if args.activate or args.check:
        for name,content in pack.items():
            assert json.loads((FieldPath(ROOT)/name).read_bytes())==json.loads(json.dumps(content)),name
        print('Active Canada field packages verified')


if __name__ == '__main__':
    main()
