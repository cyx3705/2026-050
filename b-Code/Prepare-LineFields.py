"""Compile world-space implicit border/river primitives from retained sources.
No camera, display size or random data participates in these functions.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import zipfile
import shutil
import numpy as np
import osmium
import shapefile
from shapely.geometry import LineString, box

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'b-Data/LineFields'
DETAIL = ROOT / 'b-Data/BoundaryLibrary/detail'
BOUNDS = [-3757032.814272983, 2504688.542848654, 6261721.357121639, 12523442.714243278]
CLIP = box(*BOUNDS)
ORIGIN = np.array(BOUNDS[:2])

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

class Writer:
    def __init__(self, name):
        self.path = OUT / (name + '.lines')
        self.f = self.path.with_suffix('.part').open('wb')
        self.f.write(struct.pack('<8sQ2d', b'NOMLIN1\0', 0, *ORIGIN))
        self.count = 0
        self.features = 0
    def add(self, points, ground_width=0., order=0, flags=0):
        p = np.asarray(points, dtype=float)
        if len(p) < 2: return
        radii = ground_width * .5 * np.cosh(p[:, 1] / 6378137.)
        a = p - ORIGIN
        rows = np.column_stack((a[:-1], a[1:], radii[:-1], radii[1:], np.full(len(a)-1,order), np.full(len(a)-1,flags)))
        rows = rows[np.any(rows[:, :2] != rows[:, 2:4], axis=1)]
        self.f.write(rows.astype('<f4').tobytes())
        self.count += len(rows)
    def finish(self):
        self.f.seek(8); self.f.write(struct.pack('<Q',self.count)); self.f.close()
        self.path.with_suffix('.part').replace(self.path)
        return dict(file=self.path.name, segmentCount=self.count, sourceFeatures=self.features, sha256=sha(self.path))

def rounded(points):
    """Same fixed 40m/.24-edge rounding as the previous overlay, flattened <=.25m.
    An endpoint-preserving numerical geometry definition, independent of zoom.
    """
    result = [np.array(points[0],dtype=float)]
    for i in range(1,len(points)-1):
        a,b,c = map(lambda p: np.array(p,dtype=float),points[i-1:i+2])
        la,lb = np.linalg.norm(b-a),np.linalg.norm(c-b)
        if la == 0 or lb == 0: continue
        r = min(40., .24*la, .24*lb)
        entry,exit = b+(a-b)*r/la,b+(c-b)*r/lb
        result.append(entry)
        n = max(1, math.ceil(math.sqrt(np.linalg.norm(entry-2*b+exit)/(4*.25))))
        for j in range(1,n+1):
            t = j/n; result.append((1-t)**2*entry+2*(1-t)*t*b+t*t*exit)
    result.append(np.array(points[-1],dtype=float))
    return result

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    borders=json.loads((ROOT/'b-Data/ModernBorders/borders.json').read_text(encoding='utf-8'))
    bw=Writer('borders')
    for line in borders['lines']:
        flags = int(any(word in line['classification'].lower() for word in ('disput','indefinite','line of control')))
        if {line['left'],line['right']} == {'Germany','Luxembourg'}: flags |= 2
        if {line['left'],line['right']} == {'Austria','Hungary'}: flags |= 4
        bw.add(rounded(line['points']),flags=flags);bw.features+=1
    border=bw.finish(); print('borders',border,flush=True)
    if '--borders-only' in sys.argv:
        metadata_path=OUT/'dataset.json'
        if not metadata_path.exists():raise ValueError('Prepare full line fields before border-only refresh')
        metadata=json.loads(metadata_path.read_text(encoding='utf-8'));metadata['border']=border
        metadata['borderSource']['sha256']=sha(ROOT/'b-Data/ModernBorders/borders.json')
        metadata['borderFlags']={'disputed':1,'Germany-Luxembourg':2,'Austria-Hungary':4}
        metadata_path.write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
        return
    rw=Writer('rivers'); missing=0; sources=[]; width_min=float('inf');width_max=0.
    hydro_pbf=ROOT/'b-Data/ModernBorders/generated/osm-planet-stage/hydro-rivers.osm.pbf'
    if not hydro_pbf.is_file(): hydro_pbf=ROOT/'b-Data/ModernBorders/generated/osm-planet-stage/hydro-only.osm.pbf'
    if not hydro_pbf.is_file(): raise FileNotFoundError(f'Missing staged OSM hydrology PBF: {hydro_pbf}')
    class OsmRiverHandler(osmium.SimpleHandler):
        def way(self, w):
            nonlocal missing, width_min, width_max
            ww=w.tags.get('waterway')
            if ww not in ('river','canal') or len(w.nodes)<2: return
            pts=[(n.lon,n.lat) for n in w.nodes if n.location.valid()]
            if len(pts)<2: return
            p=np.asarray(pts,dtype=float)
            x0,y0=p[:,0].min(),p[:,1].min(); x1,y1=p[:,0].max(),p[:,1].max()
            if x1<-33.75 or x0>56.25 or y1<21.943 or y0>74.0196: return
            raw_w=w.tags.get('width')
            width=None
            if raw_w:
                try: width=max(4.,min(800.,float(str(raw_w).split()[0].rstrip('m'))))
                except Exception: width=None
            if width is None:
                missing+=1
                width=24. if (ww=='river' and w.tags.get('name')) else (16. if ww=='river' else 14.)
            order=1 if w.tags.get('name') else 2
            width_min=min(width_min,width); width_max=max(width_max,width)
            p=np.column_stack((6378137*np.radians(p[:,0]),6378137*np.log(np.tan(math.pi/4+np.radians(np.clip(p[:,1],-85,85))/2))))
            line=LineString(p).simplify(10.,preserve_topology=False)
            if not CLIP.contains(line): line=line.intersection(CLIP)
            parts=[line] if line.geom_type=='LineString' else getattr(line,'geoms',[])
            for part in parts:
                if part.geom_type=='LineString' and not part.is_empty: rw.add(part.coords,width,order)
            rw.features+=1
            if rw.features%100000==0: print('river source features',rw.features,flush=True)
    OsmRiverHandler().apply_file(str(hydro_pbf),locations=True)
    sources.append(dict(file=str(hydro_pbf.relative_to(ROOT)).replace('\\','/'),sha256=sha(hydro_pbf)))
    river=rw.finish()
    d=dict(borderFlags={'disputed':1,'Germany-Luxembourg':2,'Austria-Hungary':4},schemaVersion=1,crs='EPSG:3857',bounds=BOUNDS,origin=BOUNDS[:2],border=border,river=river,
        borderSource=dict(file='b-Data/ModernBorders/borders.json',sha256=sha(ROOT/'b-Data/ModernBorders/borders.json'),source='Natural Earth 5.1.0 1:10m land boundaries',license='Public domain'),
        riverSources=sources,riverSource='OpenStreetMap Planet 2026-11-16 (hydro-only.osm.pbf)',
        riverLicense='© OpenStreetMap contributors (ODbL 1.0)',
        riverWidth=dict(formula='OSM width tag clamped [4, 800] m, fallback river=24/16m canal=14m',minGroundMetres=width_min,maxGroundMetres=width_max,missingFlowFeatures=missing,
            status='OSM surveyed/estimated channel widths; no season or tidal floodplain model.'),
        geometry=dict(borderRoundingProjectedMetres=40,borderFlatteningToleranceProjectedMetres=.25,riverSimplificationProjectedMetres=10,coordinateQuantizationProjectedMetres=1),
        functions=dict(border='D_B(p)=min_segments distance(p, segment); unsigned, zero set is border network',river='F_R(p)=min_segments min_0<=t<=1 (length(p-lerp(a,b,t))-lerp(ra,rb,t)); negative inside, zero banks'),
        limitations=['Natural Earth is generalized, not current surveyed political geometry. No country-inside sign is implied by a border network.',
            'HydroRIVERS does not contain all small streams. Existing OSM experimental evidence is not silently reclassified as measured river geometry.',
            'River widths are estimates and may jump between reaches; overlapping swept disks still define a continuous field.',
            'Ground widths are converted with the local Mercator scale at vertices; distances returned by field APIs are projected metres.',
            'Far-view stream-order filtering is display-only, never modifies canonical field or existing source integrals.'])
    (OUT/'dataset.json').write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Completed line fields',river,flush=True)

if __name__=='__main__':main()
