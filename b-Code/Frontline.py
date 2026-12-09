"""Compile a command timeline, verify its engine field, and render separate clips.

Only rivers, divides and cities determine movement preference.
Administrative faces define initial ownership and the neutral-country constraint.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
from pathlib import Path
from field_sources import DATA, CITY_PLACES
import argparse
import hashlib
import io
import json
import math
import shutil
import struct
import subprocess
import urllib.request
import zipfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'b-Data/Frontline'
BUILD = SOURCE / 'generated'
URL = 'http://127.0.0.1:8047'
R = 6378137.


def project(lon, lat):
    return R*np.radians(lon), R*np.log(np.tan(np.pi/4+np.radians(lat)/2))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def read_grid(path):
    with Path(path).open('rb') as f:
        w, h, *b = struct.unpack('<II4d', f.read(40))
    return np.memmap(path, '<f4', 'r', offset=40, shape=(h, w)), b


def sample_grid(grid, bounds, x, y):
    h, w = grid.shape
    gx = np.clip((x-bounds[0])/(bounds[2]-bounds[0])*(w-1), 0, w-1)
    gy = np.clip((bounds[3]-y)/(bounds[3]-bounds[1])*(h-1), 0, h-1)
    ix, iy = np.minimum(gx.astype(int), w-2), np.minimum(gy.astype(int), h-2)
    u, v = gx-ix, gy-iy
    return (grid[iy, ix]*(1-u)+grid[iy, ix+1]*u)*(1-v)+(grid[iy+1, ix]*(1-u)+grid[iy+1, ix+1]*u)*v


def validate(s):
    if s.get('schemaVersion') != 7 or s.get('crs') != 'EPSG:3857': raise ValueError('Unsupported scenario version/CRS')
    if not isinstance(s.get('id'), str) or not s['id']: raise ValueError('Missing scenario ID')
    b = s['boundsLonLat']
    if len(b) != 4 or not all(math.isfinite(v) for v in b) or not (-85 < b[1] < b[3] < 85 and -180 < b[0] < b[2] < 180): raise ValueError('Invalid bounds')
    if s['fps'] not in (24, 25, 30, 60) or s['resolution'] != [1920, 1080]: raise ValueError('Unsupported output settings')
    e = s['evidence']
    if set(e) != {'river', 'divide', 'city', 'lineScaleMetres', 'cityScaleMetres'}: raise ValueError('Only river, divide, city evidence allowed')
    if sum(e[k] for k in ('river','divide','city'))<=0:raise ValueError('Empty evidence mixture')
    if any(not math.isfinite(e[k]) or not 0 <= e[k] <= 5 for k in ('river', 'divide', 'city')): raise ValueError('Invalid evidence weights')
    if not 500<=e['lineScaleMetres']<=10000 or not 2000<=e['cityScaleMetres']<=50000:raise ValueError('Invalid evidence scales')
    c=s['campaign']
    if 'enabled' in c and not isinstance(c['enabled'],bool):raise ValueError('Invalid campaign enabled flag')
    if c['winner'] not in ('austria','hungary') or c['start']<0 or c['duration']<=0 or c['start']+c['duration']>s['duration']:raise ValueError('Invalid occupation campaign')
    dynamics=s['dynamics']
    if set(dynamics)!={'seed','temperature','thermalSpeedGroundMetresPerSecond','correlationSeconds','correlationGroundMetres','fractalAmplitudeGroundMetres','fractalScaleGroundMetres','fractalHurst','stableSeconds'} or not all(math.isfinite(v) for v in dynamics.values()):raise ValueError('Invalid analytic dynamics')
    if dynamics['seed']!=int(dynamics['seed']) or not 0<=dynamics['temperature']<=4 or not 0<=dynamics['thermalSpeedGroundMetresPerSecond']<=15000 or not .1<=dynamics['correlationSeconds']<=30 or not 1000<=dynamics['correlationGroundMetres']<=50000 or not 0<dynamics['fractalAmplitudeGroundMetres']<=20000 or not 1000<=dynamics['fractalScaleGroundMetres']<=100000 or not .1<=dynamics['fractalHurst']<=.95 or not .1<=dynamics['stableSeconds']<=30:raise ValueError('Invalid analytic dynamics range')
    if not math.isfinite(s['duration']) or not 1 <= s['duration'] <= 600: raise ValueError('Invalid movie duration')
    cursor, ids = 0., set()
    for c in s['commands']:
        if c['id'] in ids or not c['id'] or any(ch not in '0123456789abcdefghijklmnopqrstuvwxyz-' for ch in c['id']): raise ValueError('Invalid command ID')
        ids.add(c['id'])
        if c['actor'] not in ('austria', 'hungary'): raise ValueError('Unknown actor')
        if not all(math.isfinite(c[k]) for k in ('start', 'duration', 'pressureGroundMetresPerSecond', 'sectorMetres', 'rampSeconds', 'headingDegrees')): raise ValueError('Nonfinite command')
        if c['start'] < cursor or not .1 <= c['duration'] <= 300 or not 0<c['rampSeconds']<=c['duration']/2: raise ValueError('Commands must be non-overlapping and ordered')
        if not 0 <= c['pressureGroundMetresPerSecond'] <= 100000 or not 1000 <= c['sectorMetres'] <= 500000: raise ValueError('Command out of range')
        cursor = c['start']
    if not ids or max(c['start']+c['duration'] for c in s['commands']) > s['duration']: raise ValueError('Timeline duration mismatch')
    event_cursor=-1
    event_ids=set()
    for event in s['events']:
        if not event['id'] or event['id'] in event_ids or not isinstance(event['text'],str) or len(event['text'])>65: raise ValueError('Invalid event')
        event_ids.add(event['id'])
        if not math.isfinite(event['time']) or not math.isfinite(event['duration']) or event['time']<event_cursor or event['time']<0 or event['duration']<=0 or event['time']+event['duration']>s['duration']: raise ValueError('Invalid event time')
        if event.get('layer','control') not in ('control','evidence','river','divide','city'): raise ValueError('Invalid event layer')
        if 'impulse' in event:
            pulse=event['impulse']
            if set(pulse)!={'actor','target','duration','sectorMetres','pressureGroundMetresPerSecond','rampSeconds','headingDegrees'} or pulse['actor'] not in ('austria','hungary'):raise ValueError('Invalid impulse')
            if not all(math.isfinite(pulse[k]) for k in ('duration','sectorMetres','pressureGroundMetresPerSecond','rampSeconds','headingDegrees')) or not .2<=pulse['duration']<=5 or not 1000<=pulse['sectorMetres']<=50000 or not 0<pulse['pressureGroundMetresPerSecond']<=100000 or not 0<pulse['rampSeconds']<=pulse['duration']/2:raise ValueError('Invalid impulse bounds')
            if event['time']+pulse['duration']>s['duration']:raise ValueError('Impulse exceeds timeline')
        event_cursor=event['time']+event['duration']


def cities(archive, bounds, include_capitals=False):
    import shapefile
    with zipfile.ZipFile(archive) as z:
        stem = 'ne_10m_populated_places_simple'
        reader = shapefile.Reader(shp=io.BytesIO(z.read(stem+'.shp')), dbf=io.BytesIO(z.read(stem+'.dbf')), encoding='utf-8')
        result = []
        for row in reader.iterShapeRecords():
            p = {k.lower(): v for k, v in row.record.as_dict().items()}
            lon, lat = row.shape.points[0]
            x, y = project(lon, lat)
            name = p['name']
            # Include the scenario's smaller targets explicitly, not only capitals.
            capital = str(p.get('adm0cap', 0)) in ('1', '1.0')
            provincial = name == 'Pristina'
            if provincial:
                capital = False
            if bounds[0] < x < bounds[2] and bounds[1] < y < bounds[3] and (p.get('pop_max', 0) >= 150000 or (include_capitals and capital) or name in ('Sopron', 'Gyor', 'Győr', 'Vienna', 'Budapest')):
                ident = 'Gyor' if name in ('Győr', 'Gyor') else name
                result.append(dict(id=ident, name=name, x=float(x), y=float(y), population=p.get('pop_max', 0), **(dict(capital=capital) if include_capitals else {}), **(dict(provincial=True) if provincial and include_capitals else {})))
        return result


def prepare_cities(args):
    archive = args.cities_archive or CITY_PLACES
    legacy = ROOT/'b-Data/EuropeMediterranean/dataset.json'
    # Published EPSG:3857 extent of the European city layer.
    bounds = (json.loads(legacy.read_bytes())['extentEdges'] if legacy.is_file() else
              [-3757032.814272983, 2504688.542848654, 6261721.357121639, 12523442.714243278])
    rows = cities(archive, bounds, include_capitals=True)
    (DATA/'城市场').mkdir(exist_ok=True)
    save_json(DATA/'城市场/europe-cities.json', dict(schemaVersion=1, crs='EPSG:3857', bounds=bounds,
        cities=sorted(rows, key=lambda c: (-c['capital'], -c['population'], c['id'])),
        selection='Population >=150000 or national capital; retained Austria-Hungary scenario targets',
        source=dict(url='https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_populated_places_simple.zip',
                    license='Natural Earth public domain', sha256=sha(archive))))
    print('Prepared European important cities:', len(rows))


def regional_segments(path, bounds):
    with path.open('rb') as f:
        magic, count, ox, oy, spacing = struct.unpack('<8sQ3d', f.read(40))
    if magic != b'NOMSEG1\0' or spacing != 256: raise ValueError('Invalid evidence geometry')
    seg = np.memmap(path, '<f4', 'r', offset=40, shape=(count, 4))
    pieces = []
    for start in range(0, count, 200000):
        a = np.asarray(seg[start:start+200000], dtype=np.float64)
        a += [ox, oy, ox, oy]
        m = ((np.maximum(a[:, 0], a[:, 2]) >= bounds[0]-50000) & (np.minimum(a[:, 0], a[:, 2]) <= bounds[2]+50000) &
             (np.maximum(a[:, 1], a[:, 3]) >= bounds[1]-50000) & (np.minimum(a[:, 1], a[:, 3]) <= bounds[3]+50000))
        pieces.append(a[m])
    return np.concatenate(pieces)


def compile_scene(s, city_rows, segments):
    import shapely
    validate(s)
    x0, y0 = project(*s['boundsLonLat'][:2]); x1, y1 = project(*s['boundsLonLat'][2:])
    bounds = [float(x0), float(y0), float(x1), float(y1)]
    ys = np.linspace(y0, y1, 601)
    xs = np.linspace(x0, x1, 961)
    xx, yy = np.meshgrid(xs, ys)
    points = shapely.points(xx.ravel(), yy.ravel())
    supports = {}
    for kind, seg in segments.items():
        tree = shapely.STRtree(shapely.linestrings(seg.reshape(-1, 2, 2)))
        _, d = tree.query_nearest(points, return_distance=True, all_matches=False)
        supports[kind] = np.exp(-.5*(d.reshape(xx.shape)/s['evidence']['lineScaleMetres'])**2)
    city = np.zeros_like(xx)
    for c in city_rows:
        city = np.maximum(city, np.exp(-.5*((xx-c['x'])**2+(yy-c['y'])**2)/s['evidence']['cityScaleMetres']**2))
    e = s['evidence']
    supports['city']=city
    support = e['river']*supports['river']+e['divide']*supports['divide']+e['city']*city
    # Ground-scale multiresolution evidence; no lateral waveform is added.
    from scipy.ndimage import gaussian_filter
    metric=np.cosh(yy/R)
    weighted=sum(e[k]*supports[k] for k in supports)/sum(e[k] for k in supports)
    dx=(x1-x0)/(len(xs)-1)/float(np.mean(metric));dy=(y1-y0)/(len(ys)-1)/float(np.mean(metric))
    combined=sum(weight*gaussian_filter(weighted,(scale/dy,scale/dx),mode='nearest') for scale,weight in [(250,.45),(1000,.3),(4000,.18),(16000,.07)])
    # Preserve narrow ridges without saturating dense drainage regions.
    combined=np.clip(combined*1.55,0,1)**2.0
    combined=.55*gaussian_filter(combined,(900/dy,900/dx),mode='nearest')+.45*combined
    return bounds,ys,combined,supports


def prepare_countries(bounds):
    from shapely import union_all
    from shapely.geometry import Polygon, box, mapping
    from region_faces import country_face, polygons
    countries, sources = {}, []
    crop = box(*bounds)
    for name, code in [('Austria','AUT'), ('Hungary','HUN')]:
        face, inputs = country_face([code])
        if face is None:
            raise ValueError(f'Missing administrative polygons for {code}; run prepareRegions')
        clipped = union_all(list(polygons(face.intersection(crop))))
        if clipped.is_empty:
            raise ValueError(f'No administrative polygons for {code} inside the scenario')
        countries[name] = clipped
        sources.extend(inputs)
    domain = union_all(list(countries.values()))
    boundaries = {name: face.boundary for name, face in countries.items()}
    fills = {name: [] for name in countries}
    # Independently surveyed borders can enclose slivers between the two countries.
    for part in polygons(domain):
        for ring in part.interiors:
            lengths = {name: edge.intersection(ring).length for name, edge in boundaries.items()}
            if all(length > 0 for length in lengths.values()):
                fills[max(lengths, key=lengths.get)].append(Polygon(ring))
    for name, holes in fills.items():
        if holes:
            countries[name] = union_all([countries[name], *holes])
    domain = union_all(list(countries.values()))
    return dict(source='geoBoundaries gbOpen ADM, 9469f09',
                countries={k:mapping(v) for k,v in countries.items()},
                domain=mapping(domain), borders=[], administrativeDomain=True), [Path(__file__).with_name('region_faces.py'), *sources]


def prepare(args):
    s = json.loads(args.scenario.read_text(encoding='utf-8-sig')); validate(s)
    BUILD.mkdir(parents=True, exist_ok=True)
    original = CITY_PLACES.parent; original.mkdir(parents=True, exist_ok=True)
    archive = original/'ne_10m_populated_places_simple.zip'
    url = 'https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_populated_places_simple.zip'
    if not archive.exists():
        if args.cities_archive: shutil.copyfile(args.cities_archive, archive)
        else:
            with urllib.request.urlopen(url, timeout=40) as r: archive.write_bytes(r.read())
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name.endswith(('.README.html', '.VERSION.txt')): (original/Path(name).name).write_bytes(z.read(name))
    x0, y0 = project(*s['boundsLonLat'][:2]); x1, y1 = project(*s['boundsLonLat'][2:])
    bounds = [x0, y0, x1, y1]
    city_rows = cities(archive, bounds)
    segment_paths = {k: ROOT/'b-Data/BoundaryLibrary/detail'/f'{k}.segments' for k in ('river', 'divide')}
    seg = {k: regional_segments(p, bounds) for k, p in segment_paths.items()}
    print('Evidence segments', {k: len(a) for k, a in seg.items()}, 'cities', len(city_rows), flush=True)
    bounds, ys, combined, supports = compile_scene(s, city_rows, seg)
    political,political_sources=prepare_countries(bounds)
    # A small source-defined relief raster for engine preview and offline rendering.
    grid, gb = read_grid(ROOT/'b-Data/EuropeMediterranean/higher-resolution/europe.grid')
    xx, yy = np.meshgrid(np.linspace(x0, x1, 961), np.linspace(y1, y0, 601))
    height = sample_grid(grid, gb, xx, yy)
    gy, gx = np.gradient(height)
    shade = np.clip(.86+(gy-gx)*.0008, .48, 1.16)
    colors = np.stack([170+height*.015, 184+height*.008, 155+height*.006], axis=-1)*shade[..., None]
    colors[height < 1] = [73, 117, 133]
    image = Image.fromarray(np.uint8(np.clip(colors, 0, 255)))
    drawing = ImageDraw.Draw(image)
    for ax, ay, bx, by in seg['river']:
        drawing.line(((ax-x0)/(x1-x0)*960, (y1-ay)/(y1-y0)*600,
                      (bx-x0)/(x1-x0)*960, (y1-by)/(y1-y0)*600), fill=(132, 159, 165), width=1)
    for border in political['borders']:
        if {border['left'],border['right']}=={'Austria','Hungary'}:continue
        drawing.line([((x-x0)/(x1-x0)*960,(y1-y)/(y1-y0)*600) for x,y in border['points']],fill=(47,64,68),width=1)
    image.save(BUILD/'terrain.png')
    # Binary RGB is simple to load without adding a decoder dependency to C++.
    (BUILD/'terrain.rgb').write_bytes(struct.pack('<II', *image.size)+image.tobytes())
    # Display rivers independently, simplify only the display list, never solver evidence.
    river = seg['river']
    river_display = river[np.hypot(river[:, 2]-river[:, 0], river[:, 3]-river[:, 1]) > 100]
    save_json(BUILD/'rivers.json', river_display.round(2).tolist())
    evidence_max=1.0
    for kind, a in {**supports,'evidence':combined,'mobility':.008+.992*np.exp(-7*combined**1.6)}.items():
        v=np.clip(a[::-1],0,1)**.6
        colors=np.zeros((*v.shape,3))
        stops=np.array([[12,23,43],[18,84,111],[34,153,145],[246,197,75],[255,245,208]])
        for ch in range(3): colors[...,ch]=np.interp(v,[0,.2,.45,.72,1],stops[:,ch])
        Image.fromarray(np.uint8(colors)).save(BUILD/(kind+'.png'))
    heat=Image.open(BUILD/'evidence.png').convert('RGB')
    (BUILD/'evidence.rgb').write_bytes(struct.pack('<II',*heat.size)+heat.tobytes())
    inputs = [{'file': str(p.relative_to(ROOT)).replace('\\', '/'), 'sha256': sha(p)} for p in [args.scenario, Path(__file__), ROOT/'b-code-cpp内核/adapters/frontline_cli.cpp', ROOT/'b-code-cpp内核/include/nomos/frontline.hpp', ROOT/'b-code-cpp内核/include/nomos/line_field.hpp', ROOT/'b-code-TS前端/src/frontline-model.ts', ROOT/'b-code-TS前端/src/frontline-worker.ts', archive, *political_sources, *segment_paths.values(), ROOT/'b-Data/EuropeMediterranean/higher-resolution/europe.grid']]
    # FRONT-068: these arrays, not a decorated curve, initialize the solver.
    import shapely
    from shapely.geometry import shape
    from scipy.ndimage import distance_transform_edt
    w,h=321,217
    xs=np.linspace(x0,x1,w); gy=np.linspace(y1,y0,h)
    xx,yy=np.meshgrid(xs,gy);points=shapely.points(xx,yy)
    domain=shapely.contains_xy(shape(political['domain']),xx,yy)
    owner=shapely.contains_xy(shape(political['countries']['Austria']),xx,yy)
    metric=math.cosh((y0+y1)/2/R);dx=(x1-x0)/(w-1)/metric;dy=(y1-y0)/(h-1)/metric
    _,nearest=distance_transform_edt(~domain,return_indices=True)
    nearest=(nearest[0]*w+nearest[1]).ravel()
    # Extend current ownership normally through neutral borders; neutral cells
    # themselves never participate in either faction's control/history.
    owner=owner.ravel()[nearest].reshape(h,w)
    phi=distance_transform_edt(~owner,sampling=(dy,dx))-distance_transform_edt(owner,sampling=(dy,dx))
    evidence=sample_grid(combined[::-1],bounds,xx,yy)
    lookup={c['id']:c for c in city_rows}
    drives=[dict(c) for c in s['commands']]+[dict(e['impulse'],start=e['time']) for e in s['events'] if 'impulse' in e]
    for drive in drives:drive['x']=lookup[drive['target']]['x'];drive['y']=lookup[drive['target']]['y']
    grid_model=dict(version=2,representation='grid-level-set',width=w,height=h,bounds=bounds,metric=metric,dt=.05,
        phi=phi.ravel().round(3).tolist(),domain=domain.ravel().astype(int).tolist(),nearest=nearest.tolist(),
        evidence=evidence.ravel().round(6).tolist(),drives=drives,dynamics=s['dynamics'],campaign=s['campaign'])
    save_json(BUILD/'grid-model.json',grid_model)
    source_hashes=[dict(file=str((BUILD/'grid-model.json').relative_to(ROOT)).replace('\\','/'),sha256=sha(BUILD/'grid-model.json'))]
    identity=hashlib.sha256(''.join(v['sha256'] for v in source_hashes+inputs).encode()).hexdigest()
    meta=dict(schemaVersion=8,scenario=s,bounds=bounds,cities=city_rows,political=political,
        representation='grid-level-set-render-fractal',sampleSeconds=.05,gridResolution=[w,h],gridGroundSpacingMetres=[dx,dy],
        controlStyle=dict(representation='cached-front-envelope-age',stableSeconds=s['dynamics']['stableSeconds'],classes=['neutral','austria-core','austria-stable','austria-temporary','hungary-core','hungary-stable','hungary-temporary'],colors=[[0,0,0],[167,12,50],[238,64,82],[255,148,112],[18,61,204],[40,101,255],[85,184,255]],opacity=.82),
        fractal=dict(kind='render-only-world-coordinate-warp',amplitudeGridFraction=.28),campaign=s['campaign'],
        negative='austria',positive='hungary',evidenceChannels=['river','divide','city'],sourceInputs=inputs,authoritativeInputs=source_hashes,binarySha256=identity,terrainSha256=sha(BUILD/'terrain.rgb'),
        citySource=dict(url=url,license='Natural Earth public domain'),limitations=['Fictional fixed-grid level-set simulation; not a military prediction','Grid spacing and 20Hz steps limit spatial and temporal precision','Fractal rendering never feeds ownership, motion, or history','Offline export currently unavailable'])
    save_json(BUILD/'scene.json',meta)
    print('Prepared authoritative grid inputs; fractal detail is render-only. SHA256',identity,flush=True)




def request(path):
    with urllib.request.urlopen(URL+path, timeout=90) as r: return r.read()


def event_at(s,t):
    return next((e for e in s['events'] if e['time']<=t<e['time']+e['duration']),None)


def command_at(s,t):
    return next((c for c in s['commands'] if c['start']<=t<c['start']+c['duration']),None)


def render_segments(s):
    pulses=[dict(e['impulse'],id=e['id'],start=e['time'],caption=e['text']) for e in s['events'] if 'impulse' in e]
    drives=s['commands']+pulses
    bounds=sorted({0,s['duration'],*[v for c in drives for v in (c['start'],c['start']+c['duration'])]})
    result=[]
    for i,(a,b) in enumerate(zip(bounds,bounds[1:])):
        active=next((c for c in pulses if c['start']<=a<c['start']+c['duration']),None) or command_at(s,a)
        result.append(dict(id=f'{i:02d}-'+(active['id'] if active else 'hold'),start=a,duration=b-a,caption=active['caption'] if active else '相持拉锯 · 多尺度局部扰动'))
    return result


def verify(args):
    meta=json.loads((BUILD/'scene.json').read_text(encoding='utf-8'));validate(meta['scenario'])
    assert json.loads(request('/frontline-scenario'))==meta
    for item in meta['sourceInputs']+meta['authoritativeInputs']:assert sha(ROOT/item['file'])==item['sha256'],item['file']
    model=json.loads(request('/frontline-model'))
    assert model['representation']=='grid-level-set'
    assert len(model['phi'])==model['width']*model['height']
    print('PASS grid input/source identity',flush=True)



if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','prepare-cities','test'])
    p.add_argument('--scenario',type=Path,default=SOURCE/'scenario.json')
    p.add_argument('--cities-archive',type=Path)
    args=p.parse_args()
    {'prepare':prepare,'prepare-cities':prepare_cities,'test':verify}[args.action](args)
