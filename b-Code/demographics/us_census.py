"""DATA-024. Census Bureau DDMV, 2020 tract distribution (not settlement boundaries)."""
import struct
from collections import defaultdict
from PIL import Image, ImageDraw
from shapely.geometry import shape
from storage.field_sources import ARCHIVE
import json, gzip, requests, concurrent.futures, hashlib
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
URL="https://mtgis-server.geo.census.gov/arcgis/rest/services/PL_Press_Release_2020/NHL_Race_A_Theme/MapServer/15/query"
FIELDS="OBJECTID,GEOID,POP2020,NHL_WHITE_TOT,NHL_BLACK_TOT,NHL_AIAN_TOT,NHL_ASIAN_TOT,NHL_NHPI_TOT,NHL_SORACE_TOT,NHL_TWORACE_TOT"
def batches(folder):
    folder.mkdir(parents=True,exist_ok=True)
    def fetch(offset):
        path=folder/f"{offset}.geojson.gz"
        if path.is_file():return
        with requests.Session() as s:
            s.mount("https://",HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1, status_forcelist=[429,500,502,503,504])))
            resp=s.get(URL,params=dict(where="1=1",orderByFields="OBJECTID",resultOffset=offset,resultRecordCount=1000,outFields=FIELDS,outSR=4326,returnGeometry="true",maxAllowableOffset="0.0004",geometryPrecision=5,f="geojson"),timeout=80)
            resp.raise_for_status()
            items=resp.json()['features']
            if len(items)!=min(1000,85395-offset):raise ValueError((offset,len(items)))
            if offset%10000==0:print(offset,items[0]['properties']['GEOID'],len(resp.content),flush=True)
            path.with_suffix('.tmp').write_bytes(gzip.compress(resp.content,compresslevel=3,mtime=0))
            path.with_suffix('.tmp').replace(path)
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch,range(0,85395,1000)))

GROUPS = ['白人','非洲裔或黑人','美洲原住民','亚裔','太平洋岛裔','其他单一种族','多种族','西语裔或拉丁裔']
COLORS = ['#4c8f83','#8865aa','#a55041','#357abd','#cc6597','#817963','#9ca854','#e59937']
# [west, north, east, south, atlas x/y, pixels per degree]. Alaska spans the date line.
BOXES = {'USA':[-126,50.5,-66,24,0,0,128], 'XAK':[169,72,231,50,0,3392,32],
         'XHI':[-161,23,-154,18,2048,3392,128], 'PRI':[-68,19,-65,17,3072,3392,256]}
SCOPE = {'USA':'美国相连48州及华盛顿特区','XAK':'阿拉斯加州','XHI':'夏威夷州','PRI':'波多黎各'}


def build_us(stage):
    folder=ARCHIVE/'Ethnicity'/'Census2020-DDMV'
    batches(folder)
    digest=hashlib.sha256()
    seen=set()
    totals=defaultdict(lambda:[0]*8)
    stats=defaultdict(int)
    atlas=Image.new('RGBA',(8192,4096))
    draw=ImageDraw.Draw(atlas)
    places={}
    # Binary records: length in int32s, two numeric GEOID components, eight counts,
    # bbox, then length-prefixed closed rings in 1e-5 degrees. Holes use odd parity.
    with gzip.open(stage/'us-tracts.bin.gz','wb',compresslevel=4) as out:
        for offset in range(0,85395,1000):
            records=json.loads(gzip.decompress((folder/f'{offset}.geojson.gz').read_bytes()))['features']
            for item in records:
                p=item['properties']
                code=p['GEOID']
                if len(code)!=11 or code in seen: raise ValueError(code)
                seen.add(code)
                key={'02':'XAK','15':'XHI','72':'PRI'}.get(code[:2],'USA')
                count=p['POP2020']
                nums=[p[k] for k in FIELDS.split(',')[3:]]
                nums.append(count-sum(nums))
                if min(nums)<0: raise ValueError(code)
                totals[key]=[a+b for a,b in zip(totals[key],nums)]
                stats[key]+=1
                geom=item['geometry']
                if not geom:
                    if count: raise ValueError(code)
                    continue
                polys=geom['coordinates']
                if geom['type']=='Polygon': polys=[polys]
                elif geom['type']!='MultiPolygon': raise ValueError(code)
                most=max(nums)
                tie=nums.count(most)>1
                group=nums.index(most)
                color=None if not count else ('#978e7f' if tie else COLORS[group])+'da'
                west,north,east,south,x0,y0,scale=BOXES[key]
                rings=[]
                xs,ys=[],[]
                for poly in polys:
                    for j,ring in enumerate(poly):
                        xy=[(x+360 if key=='XAK' and x<0 else x,y) for x,y in ring]
                        if len(xy)<3: continue
                        xyq=[(round(x*100000),round(y*100000)) for x,y in xy]
                        xs.extend(x for x,y in xyq)
                        ys.extend(y for x,y in xyq)
                        rings.extend([len(xyq),*(v for pt in xyq for v in pt)])
                        if color:
                            pixels=[(x0+int((x-west)*scale),y0+int((north-y)*scale)) for x,y in xy]
                            if all(x0<=x<x0+(east-west)*scale and y0<=y<y0+(north-south)*scale for x,y in pixels):
                                if j==0: draw.polygon(pixels,fill=color)
                                else: draw.polygon(pixels,fill=(0,0,0,0))
                if not xs:
                    if count: raise ValueError(code)
                    continue
                values=[15+len(rings),int(code[:2]),int(code[2:]),*nums,min(xs),min(ys),max(xs),max(ys),*rings]
                binary=struct.pack('<%di'%len(values),*values)
                out.write(binary)
                digest.update(binary)
                # Anchor each category in a populated tract where it is the unique plurality.
                if count and not tie and most>places.get((key,group),(0,))[0]:
                    point=shape(geom).representative_point()
                    places[key,group]=(most,point.x,point.y)
    if len(seen)!=85395 or sum(totals['PRI'])!=3285874: raise ValueError(stats)
    nation=[sum(totals[k][i] for k in ('USA','XAK','XHI')) for i in range(8)]
    if nation!=[191697647,39940338,2251699,19618719,622018,1689833,13548983,62080044]:
        raise ValueError(('2020 P2 verification failed',nation))
    atlas.save(stage/'us-tracts.png')
    print('DDMV',stats,{k:sum(v) for k,v in totals.items()},digest.hexdigest())
    sections={}
    for key,counts in totals.items():
        groups=[]
        for i,value in enumerate(counts):
            if not value: continue
            group=dict(name=GROUPS[i],people=value,color=COLORS[i])
            if (key,i) in places:
                _,lon,lat=places[key,i]
                group.update(lon=lon,lat=lat)
            groups.append(group)
        sections[key]=dict(basis='government',year=2020,source=URL[:-6],scope=SCOPE[key],tracts=stats[key],
            reason='美国人口普查局 2020 DDMV 普查小区。'+SCOPE[key]+'。西语裔或拉丁裔单列，其余七类均为非西语裔。地图标示各小区人数最多的类别，并列用灰色，零人口留空。',
            groups=sorted(groups,key=lambda g:-g['people']),total=sum(counts))
    return dict(source=URL[:-6],year=2020,groups=GROUPS,colors=COLORS,boxes=BOXES,sections=sections,
                sha256=digest.hexdigest(),count=len(seen))
