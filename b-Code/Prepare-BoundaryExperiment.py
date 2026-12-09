"""Reproducible DE/LU evidence import. Originals are evidence, not runtime maps."""
from pathlib import Path
import concurrent.futures
import datetime
import hashlib
import heapq
import io
import json
import math
import struct
import urllib.parse
import urllib.request
import zipfile
import numpy as np
from PIL import Image, ImageDraw
import shapefile
import shapely
from shapely.geometry import shape, box, LineString, mapping, Point
from shapely.ops import linemerge, unary_union
from scipy.ndimage import distance_transform_edt, gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'b-Data/BoundaryExperiment'
RAW = OUT / 'original'
RAW.mkdir(parents=True, exist_ok=True)
R = 6378137.
SOURCES = []


def fetch(name, url, license, note=''):
    p = RAW / name
    if not p.exists():
        for attempt in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Nomos-boundary-research/0.9'}), timeout=110) as response:
                    data = response.read()
                p.write_bytes(data)
                break
            except Exception:
                if attempt == 3:
                    raise
    SOURCES.append(dict(file='original/' + name, url=url, license=license,
                        sha256=hashlib.sha256(p.read_bytes()).hexdigest(), note=note))
    return p


def project(c):
    c = np.asarray(c)
    return np.column_stack((R * np.radians(c[:, 0]), R * np.log(np.tan(math.pi/4 + np.radians(np.clip(c[:, 1],-85.05112878,85.05112878))/2))))


def projected(g):
    return shapely.transform(g, project)


def parts(g):
    if g.is_empty:
        return []
    if g.geom_type in ('LineString', 'LinearRing'):
        return [g]
    if g.geom_type in ('Polygon', 'MultiPolygon'):
        return parts(g.boundary)
    return [line for item in g.geoms for line in parts(item)]


def write_grid(name, values, bounds):
    # Existing Nomos grid format: north-first float32, XY sample-center bounds.
    values = np.asarray(values, dtype='<f4')
    with (OUT / (name + '.grid')).open('wb') as f:
        f.write(struct.pack('<II4d', values.shape[1], values.shape[0], *bounds))
        f.write(values.tobytes())


def rounded_curve(coords, radius=40., tolerance=1.):
    """G1 corner rounding by exact quadratic pieces; endpoints never move.

    Samples below are a bounded geometric approximation, independent of the camera.
    Shared corner entry/exit distances prevent adjacent rounding pieces overlapping.
    """
    points = np.asarray(coords, dtype=float)
    segments = []
    current = points[0]
    for i in range(1, len(points)-1):
        a, b, c = points[i-1:i+2]
        la, lb = np.linalg.norm(b-a), np.linalg.norm(c-b)
        if min(la, lb) < 1e-8:
            continue
        r = min(radius, .24*la, .24*lb)
        entry, exit = b + (a-b)*r/la, b + (c-b)*r/lb
        if np.linalg.norm(entry-current) > 1e-8:
            segments.append(['line', current.tolist(), entry.tolist()])
        segments.append(['quadratic', entry.tolist(), b.tolist(), exit.tolist()])
        current = exit
    segments.append(['line', current.tolist(), points[-1].tolist()])
    samples = [points[0].tolist()]
    for seg in segments:
        if seg[0] == 'line':
            samples.append(seg[-1])
        else:
            a, b, c = np.asarray(seg[1:])
            n = max(4, int(math.ceil(math.sqrt(np.linalg.norm(a-2*b+c)/(4*tolerance)))))
            for t in np.linspace(0, 1, n+1)[1:]:
                samples.append(((1-t)**2*a + 2*(1-t)*t*b + t*t*c).tolist())
    return segments, samples


def main():
    countries = fetch('countries.zip', 'https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_admin_0_countries.zip', 'Public domain', 'Natural Earth 5.1.1 generalized polygons; not cadastral boundaries')
    z = zipfile.ZipFile(countries)
    n = 'ne_10m_admin_0_countries'
    reader = shapefile.Reader(shp=io.BytesIO(z.read(n+'.shp')), dbf=io.BytesIO(z.read(n+'.dbf')))
    countries = {}
    for rec in reader.iterShapeRecords():
        name = rec.record.as_dict()['ADMIN']
        if name in ('Germany', 'Luxembourg'):
            countries[name] = projected(shape(rec.shape.__geo_interface__))
    de, lu = countries['Germany'], countries['Luxembourg']
    shared = linemerge(de.boundary.intersection(lu.boundary))
    if shared.geom_type != 'LineString':
        raise ValueError('Expected one DE/LU shared arc')
    coords = list(shared.coords)
    if coords[0][1] < coords[-1][1]:
        coords.reverse()
    old_segments, old_samples = rounded_curve(coords)
    union = de.union(lu)
    # Preserve the actual DE/LU union. Other German components remain untouched.
    mainland = max((p for p in union.geoms), key=lambda p:p.area) if union.geom_type == 'MultiPolygon' else union
    old_curve = LineString(old_samples)
    if not mainland.buffer(.01).covers(old_curve):
        raise ValueError('Rounded original arc left the two-country union')

    bounds = [R*math.radians(5.65), R*math.log(math.tan(math.pi/4+math.radians(49.38)/2)),
              R*math.radians(6.95), R*math.log(math.tan(math.pi/4+math.radians(50.28)/2))]
    w, h = 513, 577
    sx, sy = (bounds[2]-bounds[0])/(w-1), (bounds[3]-bounds[1])/(h-1)
    xs, ys = np.linspace(bounds[0],bounds[2],w), np.linspace(bounds[3],bounds[1],h)
    xx, yy = np.meshgrid(xs, ys)
    clip = box(*bounds)
    evidence = []
    channels = {}

    def channel(name, lines, year=None):
        lines = [p for line in lines for p in parts(line.intersection(clip)) if p.length > 0]
        im = Image.new('L', (w,h), 0)
        draw = ImageDraw.Draw(im)
        for line in lines:
            pts = [((x-bounds[0])/sx,(bounds[3]-y)/sy) for x,y in line.coords]
            if len(pts)>1:
                draw.line(pts, fill=255, width=1)
                evidence.append(dict(kind=name, year=year, points=[list(p) for p in line.coords]))
        mask = np.asarray(im)>0
        if not mask.any():
            raise ValueError('Empty evidence channel: '+name)
        dist = distance_transform_edt(~mask, sampling=(sy,sx))
        channels[name] = dist
        write_grid(name, dist, bounds)
        print(name, len(lines), 'features', flush=True)

    channel('modern', [old_curve])
    query = '[out:json][timeout:90];(way["boundary"="administrative"]["admin_level"~"^(2|4|6|7|8)$"](49.35,5.7,50.25,6.85);way["waterway"~"^(river|stream)$"](49.35,5.7,50.25,6.85););out geom;'
    osm = fetch('osm-local.json', 'https://overpass-api.de/api/interpreter?'+urllib.parse.urlencode({'data':query}), 'ODbL 1.0; © OpenStreetMap contributors', 'Local snapshot; admin_level differs by country. Includes counties, cantons and municipalities. Watercourse geometry is not a hydrological model.')
    data = json.loads(osm.read_text(encoding='utf8'))
    admin, river, streams = [], [], []
    counts = {}
    for item in data['elements']:
        points = [(p['lon'],p['lat']) for p in item.get('geometry',[]) if 'lon' in p]
        if len(points)<2:
            continue
        line = projected(LineString(points))
        tags = item.get('tags',{})
        if tags.get('boundary')=='administrative' and tags.get('admin_level') in ('4','6','7','8'):
            admin.append(line)
            key = 'admin_level_'+tags['admin_level']
            counts[key] = counts.get(key,0)+1
        if tags.get('waterway') == 'river':
            river.append(line)
        elif tags.get('waterway') == 'stream':
            streams.append(line)
    channel('admin', admin)
    channel('river', river)
    # Streams are retained in the source archive; main rivers drive this baseline.
    counts['streamsRetainedInOriginal'] = len(streams)
    fetch('historical-readme.txt','https://raw.githubusercontent.com/aourednik/historical-basemaps/master/README.md','Repository attribution; original bytes retained as text')
    fetch('historical-license.txt','https://raw.githubusercontent.com/aourednik/historical-basemaps/master/LICENSE','GPL-3.0; repository license preserved')
    for year in (1815,1900):
        f = fetch(f'world_{year}.geojson', f'https://raw.githubusercontent.com/aourednik/historical-basemaps/master/geojson/world_{year}.geojson', 'Repository GPL-3.0; preserve original LICENSE and README', 'André Ourednik historical-basemaps; coarse, work in progress; low confidence near local borders; snapshot year is not a legal validity interval')
        hist = []
        for feature in json.loads(f.read_text(encoding='utf8'))['features']:
            if feature.get('geometry'):
                g = projected(shapely.make_valid(shape(feature['geometry'])))
                if g.intersects(clip):
                    hist.extend(parts(g.boundary.intersection(clip)))
        channel('history'+str(year), hist, year)

    # Local DEM, downloaded at z11 rather than upscaled from overview.
    zlev = 11
    lon0, lat0, lon1, lat1 = 5.6,49.32,7.0,50.34
    tx0,tx1 = [int((lon+180)/360*2**zlev) for lon in (lon0,lon1)]
    ty0,ty1 = [int((1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2*2**zlev) for lat in (lat1,lat0)]
    tasks = [(x,y) for y in range(ty0,ty1+1) for x in range(tx0,tx1+1)]
    dem = np.empty(((ty1-ty0+1)*256,(tx1-tx0+1)*256),np.float32)
    def tile(task):
        x,y=task
        p=fetch(f'terrarium-{zlev}-{x}-{y}.png',f'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{zlev}/{x}/{y}.png','Mapzen terrain attribution retained in EuropeMediterranean/original/terrain-attribution.txt','Source DEM accuracy varies; projected grid spacing is not measured accuracy')
        a=np.asarray(Image.open(p).convert('RGB'),dtype=np.float32)
        return x,y,a[:,:,0]*256+a[:,:,1]+a[:,:,2]/256-32768
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for x,y,a in pool.map(tile,tasks):
            dem[(y-ty0)*256:(y-ty0+1)*256,(x-tx0)*256:(x-tx0+1)*256]=a
    step=2*math.pi*R/2**zlev
    ds=step/256
    db=[-math.pi*R+tx0*step+ds/2, math.pi*R-(ty1+1)*step+ds/2,
        -math.pi*R+(tx1+1)*step-ds/2, math.pi*R-ty0*step-ds/2]
    write_grid('height',dem,db)
    from scipy.ndimage import map_coordinates
    sampled=map_coordinates(dem,[(db[3]-yy)/ds,(xx-db[0])/ds],order=1,mode='nearest')
    write_grid('local-height',sampled,bounds)

    # Priority-flood depression filling, followed by deterministic D8 receivers.
    # This is a derived local drainage experiment, not authoritative HydroBASINS.
    filled=gaussian_filter(sampled,1.)
    seen=np.zeros((h,w),bool);parent=np.full(h*w,-1,np.int32);heap=[]
    for y in range(h):
        for x in range(w):
            if x in (0,w-1) or y in (0,h-1):
                seen[y,x]=True;heapq.heappush(heap,(float(filled[y,x]),y*w+x))
    order=[]
    while heap:
        elev,i=heapq.heappop(heap);order.append(i);y,x=divmod(i,w)
        for dy,dx in ((-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)):
            ny,nx=y+dy,x+dx
            if not(0<=ny<h and 0<=nx<w) or seen[ny,nx]:continue
            seen[ny,nx]=True;j=ny*w+nx;parent[j]=i
            filled[ny,nx]=max(float(filled[ny,nx]),elev+1e-5)
            heapq.heappush(heap,(float(filled[ny,nx]),j))
    receivers=parent.copy()
    for y in range(1,h-1):
        for x in range(1,w-1):
            i=y*w+x;best=0.
            for dy,dx in ((-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)):
                slope=(filled[y,x]-filled[y+dy,x+dx])/math.hypot(dx*sx,dy*sy)
                if slope>best:best=slope;receivers[i]=(y+dy)*w+x+dx
    accumulation=np.ones(h*w)
    for i in np.argsort(filled.ravel())[::-1]:
        j=receivers[i]
        if j>=0:accumulation[j]+=accumulation[i]
    labels=np.full(h*w,-1,np.int32)
    # D8 catchments of channels above ~12 projected km²; boundaries are divides.
    stream=accumulation*sx*sy>12e6
    for i in np.argsort(filled.ravel()):
        j=receivers[i]
        if stream[i] and (j<0 or not stream[j]):labels[i]=i
        elif stream[i]:labels[i]=labels[j] if j>=0 and labels[j]>=0 else i
        elif j>=0:labels[i]=labels[j]
    # Use coarser 8 km outlet cells so channel pixels do not all create divisions.
    for i in np.argsort(filled.ravel()):
        j=receivers[i]
        if j<0 or (stream[i] and not stream[j]):
            y,x=divmod(i,w);labels[i]=(y//24)*(w//24+1)+x//24
        else:labels[i]=labels[j]
    lab=labels.reshape(h,w)
    divide=np.zeros((h,w),bool)
    divide[:-1,:]|=lab[:-1,:]!=lab[1:,:]
    divide[:,:-1]|=lab[:,:-1]!=lab[:,1:]
    divide[[0,-1],:]=False;divide[:,[0,-1]]=False
    # Keep meaningful elevated divides, suppress flood-flat and valley artifacts.
    ridge=sampled-gaussian_filter(sampled,8)
    divide &= ridge>2
    if not divide.any():raise ValueError('Empty derived divides')
    write_grid('divide',distance_transform_edt(~divide,sampling=(sy,sx)),bounds)
    Image.fromarray((divide*255).astype('uint8')).save(OUT/'derived-divides.png')
    allowed=shapely.contains_xy(mainland,xx,yy)
    # Conservative inset prevents diagonal paths clipping the immutable exterior.
    clearance=shapely.distance(shapely.points(xx,yy),mainland.boundary)
    allowed &= clearance>max(sx,sy)*.85
    endpoints=[coords[0],coords[-1]]
    for point in endpoints:
        near=((xx-point[0])**2+(yy-point[1])**2)<(max(sx,sy)*4)**2
        allowed |= near & shapely.contains_xy(mainland,xx,yy)
    write_grid('domain',allowed.astype(float),bounds)
    nodes=[]
    for point in endpoints:
        candidates=[]
        ix=int(round((point[0]-bounds[0])/sx));iy=int(round((bounds[3]-point[1])/sy))
        for y in range(max(0,iy-6),min(h,iy+7)):
            for x in range(max(0,ix-6),min(w,ix+7)):
                if allowed[y,x] and mainland.buffer(.01).covers(LineString([point,(xs[x],ys[y])])):
                    candidates.append((math.hypot(xs[x]-point[0],ys[y]-point[1]),x,h-1-y))
        if not candidates:raise ValueError('No visible endpoint connector')
        _,x,y=min(candidates);nodes.append([x,y])
    config=dict(schemaVersion=1,id='de-lu',bounds=bounds,size=[w,h],spacing=[sx,sy],endpoints=endpoints,
                endpointNodes=nodes,endpointPolicy='fixed for this experiment; explicit editable inputs for future junction movement',
                defaultYear=1900,defaultScale=1400,weights=dict(modern=.12,admin=.6,river=.8,divide=.65,history=.5),
                historyConfidence=.35,historyTimeSigmaYears=80,probabilityMeaning='uncalibrated boundary suitability, not empirical frequency',
                channels=['modern','admin','river','divide','history1815','history1900'])
    (OUT/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf8')
    # Simple C++ text configuration, same authoritative values, no JSON dependency.
    (OUT/'config.txt').write_text(' '.join(map(str,[*endpoints[0],*endpoints[1],*nodes[0],*nodes[1]])),encoding='utf8')
    geometry=dict(crs='EPSG:3857',oldSegments=old_segments,oldPath=old_samples,endpoints=endpoints,
                  originalSharedPath=coords,countries={k:mapping(v) for k,v in countries.items()},union=mapping(union),
                  localBounds=bounds,evidence=evidence,counts=counts)
    (OUT/'geometry.json').write_text(json.dumps(geometry,ensure_ascii=False,separators=(',',':')),encoding='utf8')
    manifest=dict(schemaVersion=1,downloadedUTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),sources=sorted(SOURCES,key=lambda s:s['file']),
                  missing=[dict(source='HydroBASINS',status='download endpoint returned 403; no data imported',replacement='local DEM priority-flood + D8 derived catchment divides; experimental, boundary effects')],
                  counts=counts,rivers=len(river),demGridSpacing=ds,fieldGridSpacing=[sx,sy],
                  limitations=['Not all regional data; OSM coverage and tags vary.','Historical snapshots are generalized low-confidence evidence, not surveyed local history.','Derived divides depend on DEM, threshold, artificial sinks and regional extent.','Original datasets remain separate provenance; one continuous conditioned function is the runtime authority.'])
    (OUT/'dataset.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    print('Prepared unified boundary evidence',len(evidence),'lines',len(tasks),'DEM tiles',flush=True)


if __name__=='__main__':
    main()
