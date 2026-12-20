"""Compile Europe evidence into one conditioned field; originals are provenance only.

Global channels use fixed grids, never camera-dependent regeneration. Downloaded
archives are validated and installed atomically. Re-running reuses exact originals.
"""
from project_paths import PROJECT_ROOT
from storage.field_sources import BUILD
import concurrent.futures
import datetime
import hashlib
import io
import json
import math
import re
import shutil
import struct
import urllib.request
import zipfile
import numpy as np
from PIL import Image, ImageDraw
import shapefile
import shapely
from shapely.geometry import shape, box, MultiLineString
from scipy.ndimage import distance_transform_edt

ROOT = PROJECT_ROOT
OUT = BUILD / 'BoundaryLibrary'
RAW = ROOT / 'b-Data/BoundaryLibrary/original'
YEARS = [1500, 1600, 1700, 1800, 1815, 1878, 1900, 1914, 1920, 1938, 1945, 1960, 1994, 2010]
BOUNDS = [-3757032.814272983, 2504688.542848654, 6261721.357121639, 12523442.714243278]
R = 6378137.
CLIP = box(*BOUNDS)
SOURCES = []


def fetch(item):
    name, url, license, note = item
    target = RAW / name
    def valid(p):
        if name.endswith('.zip'):
            with zipfile.ZipFile(p) as z:
                if z.testzip(): raise ValueError('ZIP checksum failed')
        elif name.endswith(('.json', '.geojson')):
            json.loads(p.read_text(encoding='utf-8-sig'))
    if not target.exists():
        # Reuse already preserved historical originals without a new network snapshot.
        old = ROOT / 'b-Data/BoundaryExperiment/original' / name
        if old.exists(): shutil.copyfile(old, target)
    for attempt in range(12):
        try:
            if target.exists(): valid(target)
            else:
                tmp = target.with_suffix(target.suffix + '.part')
                while True:
                    offset=tmp.stat().st_size if tmp.exists() else 0
                    # Bounded ranges avoid long-lived stalled continent downloads.
                    headers={'Range':f'bytes={offset}-{offset+2097151}'}
                    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=20) as r:
                        match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',r.headers.get('Content-Range',''))
                        if r.status==206 and (not match or int(match[1])!=offset): raise ValueError('Invalid resumed range')
                        with tmp.open('ab' if r.status==206 and offset else 'wb') as f:
                            while True:
                                data=r.read(65536)
                                if not data: break
                                f.write(data)
                        if r.status!=206 or tmp.stat().st_size==int(match[3]): break
                valid(tmp)
                tmp.replace(target)
            break
        except Exception as error:
            print('retry',name,attempt+1,str(error),flush=True)
            if attempt == 11: raise
            if target.exists(): target.unlink()
    print('source', name, target.stat().st_size, flush=True)
    return dict(file='original/'+name, url=url, license=license, note=note,
                bytes=target.stat().st_size, sha256=hashlib.sha256(target.read_bytes()).hexdigest())


def project(c):
    return np.column_stack((R*np.radians(c[:,0]), R*np.log(np.tan(math.pi/4+np.radians(np.clip(c[:,1],-85.05112878,85.05112878))/2))))


def lines(g):
    if g.is_empty: return
    if g.geom_type in ('LineString','LinearRing'):
        yield g
    elif g.geom_type in ('Polygon','MultiPolygon'):
        yield from lines(g.boundary)
    elif hasattr(g, 'geoms'):
        for child in g.geoms: yield from lines(child)


def features_zip(filename):
    with zipfile.ZipFile(RAW / filename) as z:
        stem = next(n[:-4] for n in z.namelist() if n.endswith('.shp'))
        reader = shapefile.Reader(shp=io.BytesIO(z.read(stem+'.shp')), shx=io.BytesIO(z.read(stem+'.shx')), dbf=io.BytesIO(z.read(stem+'.dbf')), encoding='utf-8', encodingErrors='replace')
        for record in reader.iterShapes():
            # Geographic prefilter avoids converting distant polygons.
            if record.shapeType==0: continue
            b = record.bbox
            if b[2] < -34 or b[0] > 57 or b[3] < 21 or b[1] > 75: continue
            yield shape(record.__geo_interface__)


class Channel:
    def __init__(self, name, size=4097):
        self.name, self.size, self.count = name, size, 0
        self.image = Image.new('1', (size,size))
        self.pen = ImageDraw.Draw(self.image)
    def add(self, geometry):
        if geometry.is_empty: return
        if geometry.geom_type=='GeometryCollection':
            for child in geometry.geoms: self.add(child)
            return
        # Compile line evidence, never polygon interiors. Projecting a filled
        # global polygon can create invalid Mercator rings near the poles.
        if geometry.geom_type in ('Polygon','MultiPolygon'): geometry=geometry.boundary
        if geometry.bounds[2]-geometry.bounds[0]>180:
            chunks=[]
            for line in lines(geometry):
                a=np.asarray(line.coords)
                cuts=np.flatnonzero(np.abs(np.diff(a[:,0]))>180)+1
                chunks.extend(c for c in np.split(a,cuts) if len(c)>1)
            geometry=MultiLineString(chunks)
            if geometry.is_empty:return
        g = shapely.transform(geometry, project)
        if not g.intersects(CLIP): return
        for line in lines(g.intersection(CLIP)):
            a = np.asarray(line.coords)
            p = np.column_stack(((a[:,0]-BOUNDS[0])/(BOUNDS[2]-BOUNDS[0])*(self.size-1), (BOUNDS[3]-a[:,1])/(BOUNDS[3]-BOUNDS[1])*(self.size-1)))
            self.pen.line([tuple(v) for v in p], fill=1)
            self.count += 1
    def save(self):
        if not self.count: raise ValueError('Empty evidence channel: '+self.name)
        step = (BOUNDS[2]-BOUNDS[0])/(self.size-1)
        distances = distance_transform_edt(~np.asarray(self.image,dtype=bool),sampling=(step,step)).astype('<f4')
        target = OUT / (self.name+'.grid')
        with target.open('wb') as f:
            f.write(struct.pack('<II4d',self.size,self.size,*BOUNDS)); f.write(distances.tobytes())
        result = dict(name=self.name, file=target.name, size=[self.size,self.size], spacingProjectedMetres=step,
                      clippedLineParts=self.count, sha256=hashlib.sha256(target.read_bytes()).hexdigest())
        print('compiled', self.name, self.count, flush=True)
        return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    RAW.mkdir(parents=True,exist_ok=True)
    jobs = [
        ('modern.zip','https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_admin_0_boundary_lines_land.zip','Public domain','Natural Earth land boundaries; disputed classifications remain in original.'),
        ('admin1.zip','https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_admin_1_states_provinces_lines.zip','Public domain','Natural Earth admin-1 baseline; generalized, not complete counties.'),
        ('rivers.zip','https://naturalearth.s3.amazonaws.com/10m_physical/ne_10m_rivers_lake_centerlines.zip','Public domain','Natural Earth rivers and lake centerlines; generalized network.'),
        ('nuts3-2024.geojson','https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_03M_2024_4326_LEVL_3.geojson','Eurostat GISCO administrative/statistical data reuse conditions; source acknowledged','© EuroGeographics for administrative boundaries; NUTS3 statistical areas, not a uniform county ontology.'),
        ('gisco-conditions.txt','https://ec.europa.eu/eurostat/web/gisco/geodata/statistical-units','Eurostat website terms','Original product/conditions landing page, preserved bytes.'),
        ('hydro-index.json','https://f000.backblazeb2.com/file/hydrobasins/HydroBASINSstandard_files.json','HydroSHEDS license','Official product page linked download catalog; vendor data endpoint returns 403, catalog storage host used.'),
        ('hydrosheds-license.pdf','https://data.hydrosheds.org/file/technical-documentation/HydroSHEDS_TechDoc_v1_4.pdf','HydroSHEDS license agreement in technical documentation','Lehner & Grill (2013); HydroBASINS/HydroSHEDS attribution and terms.'),
        ('historical-license.txt','https://raw.githubusercontent.com/aourednik/historical-basemaps/master/LICENSE','GPL-3.0','Historical repository license, original bytes.'),
        ('historical-readme.txt','https://raw.githubusercontent.com/aourednik/historical-basemaps/master/README.md','GPL-3.0','André Ourednik historical-basemaps; coarse work in progress.')]
    for continent in ('eu','af','as'):
        jobs.append((f'hybas_{continent}_lev08_v1c.zip',f'https://f000.backblazeb2.com/file/hydrobasins/standard/hybas_{continent}_lev08_v1c.zip','HydroSHEDS license; Lehner & Grill (2013)','Level 8 catchments; only shared polygon edges are compiled, excluding coastal and outer edges.'))
    for year in YEARS:
        jobs.append((f'world_{year}.geojson',f'https://raw.githubusercontent.com/aourednik/historical-basemaps/master/geojson/world_{year}.geojson','GPL-3.0; André Ourednik historical-basemaps','Low-confidence historical snapshot, not legal validity interval.'))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        SOURCES.extend(pool.map(fetch,jobs))
    channels=[]
    for name, file in [('modern','modern.zip'),('admin','admin1.zip'),('river','rivers.zip')]:
        channel=Channel(name)
        for g in features_zip(file): channel.add(g)
        if name=='admin':
            nuts=json.loads((RAW/'nuts3-2024.geojson').read_text(encoding='utf-8-sig'))
            for f in nuts['features']: channel.add(shape(f['geometry']))
        channels.append(channel.save())
    channel=Channel('divide')
    # Shared edges occur twice with opposite orientation in adjacent catchments.
    # Per-region streaming dictionaries avoid expensive continent-wide polygon unions.
    for continent in ('eu','af','as'):
        edge_counts={}
        for polygon in features_zip(f'hybas_{continent}_lev08_v1c.zip'):
            for ring in lines(polygon):
                a=np.round(np.asarray(ring.coords),7)
                for p,q in zip(a[:-1],a[1:]):
                    if max(p[0],q[0]) < -34 or min(p[0],q[0]) > 57 or max(p[1],q[1]) < 21 or min(p[1],q[1]) > 75: continue
                    p,q=tuple(p),tuple(q)
                    key=(p,q) if p<q else (q,p)
                    edge_counts[key]=edge_counts.get(key,0)+1
        edges=[key for key,count in edge_counts.items() if count>1]
        # Batch conversion and clipping.
        for offset in range(0,len(edges),20000): channel.add(shapely.line_merge(MultiLineString(edges[offset:offset+20000])))
        print('shared basin edges',continent,len(edges),flush=True)
        del edge_counts, edges
    channels.append(channel.save())
    for year in YEARS:
        channel=Channel('history'+str(year),2049)
        data=json.loads((RAW/f'world_{year}.geojson').read_text(encoding='utf-8-sig'))
        for f in data['features']:
            if f.get('geometry'): channel.add(shapely.make_valid(shape(f['geometry'])))
        channels.append(channel.save())
    metadata=dict(schemaVersion=1, id='europe-boundary-library-v1', builtUTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        bounds=BOUNDS, crs='EPSG:3857', geographicBounds=[-33.75,21.943,56.25,74.0195], historicalYears=YEARS,
        function='B(XY,t,c,s); cubic B-spline distance coefficients + Gaussian spatial/time kernels; normalized evidence mixture',
        calibratedProbability=False, defaultYear=1900, defaultScale=1400, defaultConditions=[.12,.6,.8,.65,.5],
        timeSigmaYears=80, historyConfidence=.35, channels=channels, sources=SOURCES,
        attribution=['Natural Earth: public domain','Eurostat GISCO; © EuroGeographics for administrative boundaries','HydroBASINS/HydroSHEDS; Lehner & Grill (2013), Hydrological Processes 27:2171–2186','André Ourednik historical-basemaps, GPL-3.0'],
        limitations=['Fixed existing Europe/Mediterranean rectangle, excludes Svalbard and territories outside it.',
          'Global administrative coverage combines generalized admin-1 and GISCO NUTS3 where available; not all European counties or municipalities.',
          'Basin shared edges are catchment divisions, not every mountain ridge; Arctic/endorheic regions may lack evidence.',
          'Historical snapshots include generalized polygon coastlines and incomplete/uncertain historical attribution; confidence 0.35.',
          'Global spatial channels ~2.45 km projected spacing, historical ~4.89 km; source detail below this is not retained.',
          'Distances are to rasterized evidence, not exact vector SDF; score is not calibrated probability.',
          'DE/LU detailed function and validated repartition remain separate local regression; global library does not enable arbitrary continental repartition.'])
    (OUT/'dataset.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf8')
    (OUT/'channels.txt').write_text(str(len(channels))+'\n'+'\n'.join(c['name']+' '+str(YEARS[i-4] if i>=4 else 0) for i,c in enumerate(channels))+'\n',encoding='ascii')
    print('Europe library complete',len(channels),'channels',flush=True)


if __name__=='__main__': main()
