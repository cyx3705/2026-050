"""Compile noncrossing reference tubes and a shared cross-sample deformation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import hashlib,json,math,struct,sys
from pathlib import Path
import numpy as np
from shapely.geometry import LineString,box
from shapely.strtree import STRtree
sys.stdout.reconfigure(encoding='utf-8')
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'b-Data/ContourRefinement'

def main():
    source=ROOT/'b-Data/ModernBorders/borders.json';data=json.loads(source.read_text(encoding='utf-8'))
    bounds=json.loads((ROOT/'b-Data/LineFields/dataset.json').read_text(encoding='utf-8'))['bounds'];origin=np.array(bounds[:2])
    records=[]
    for line in data['lines']:
        flags=int(any(t in line['classification'].lower() for t in ('disput','indefinite','line of control')))
        if {line['left'],line['right']}=={'Germany','Luxembourg'}:flags|=2
        if {line['left'],line['right']}=={'Austria','Hungary'}:flags|=4
        a=(np.asarray(line['points'])-origin).astype('<f4')
        for x,y in zip(a,a[1:]):
            if np.array_equal(x,y):continue
            angle=math.atan2(float(y[1])-x[1],float(y[0])-x[0]);L=float(np.linalg.norm(y.astype(float)-x))
            phase=(float(x[0])*.000173+float(y[1])*.000231+angle*3.17)%(2*math.pi)
            variation=.31+((L*.0017+abs(angle)*.73)%2.3)
            records.append([*x,*y,min(1440.,L*.192),phase,variation,flags])
    rows=np.asarray(records,dtype='<f4');geoms=[LineString([s[:2],s[2:4]]) for s in rows];tree=STRtree(geoms)
    incident={}
    for i,s in enumerate(rows):
        for p in [tuple(s[:2]),tuple(s[2:4])]:incident.setdefault(p,[]).append(i)
    limiting=0;min_margin=float('inf');pairs=0
    for i,s in enumerate(rows):
        A=float(s[4]);v=s[2:4].astype(float)-s[:2];L=float(np.linalg.norm(v));adjacent=set()
        for endpoint in [0,1]:
            p=tuple(s[endpoint*2:endpoint*2+2]);outward=v if endpoint==0 else -v
            for j in incident[p]:
                if j==i:continue
                adjacent.add(j);other=rows[j]
                direction=other[2:4].astype(float)-other[:2] if tuple(other[:2])==p else other[:2].astype(float)-other[2:4]
                cosine=float(np.dot(outward,direction)/(L*np.linalg.norm(direction)));theta=math.acos(max(-1.,min(1.,cosine)))
                A=min(A,L*math.tan(min(theta/3,math.pi/3))/3.)
        # A <= .24*d for every nonincident pair. Any point of the complete curve
        # stays within A of its base; pairs of tubes are therefore disjoint.
        g=geoms[i];b=g.bounds;search=float(s[4])*4.2
        for j in tree.query(box(b[0]-search,b[1]-search,b[2]+search,b[3]+search)):
            j=int(j)
            if j==i or j in adjacent:continue
            d=g.distance(geoms[j]);A=min(A,.24*d);pairs+=1
        if A<float(s[4])*.999:limiting+=1
        # Round downward to keep the certified tube bound after float storage.
        rows[i,4]=max(0.,float(np.nextafter(np.float32(A),np.float32(0))))
        if i%5000==0:print('constraint tubes',i,'/',len(rows),flush=True)
    lengths=np.linalg.norm(rows[:,2:4].astype(float)-rows[:,:2],axis=1)
    warp=dict(spacing=float(np.median(lengths)),phaseX=float(np.arctan2(np.mean(np.sin(rows[:,5].astype(float))),np.mean(np.cos(rows[:,5].astype(float))))),phaseY=float(np.mean(rows[:,6].astype(float))))
    OUT.mkdir(parents=True,exist_ok=True);path=OUT/'borders.fractal'
    with path.open('wb') as f:f.write(struct.pack('<8sQ5d',b'NOMFRAC2',len(rows),*origin,warp['spacing'],warp['phaseX'],warp['phaseY']));f.write(rows.tobytes())
    meta=dict(schemaVersion=1,file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source=dict(file=str(source.relative_to(ROOT)).replace('\\','/'),sha256=hashlib.sha256(source.read_bytes()).hexdigest()),
        primitiveCount=len(rows),activeCount=int(np.sum(rows[:,4]>0)),constrainedCount=limiting,checkedDirectedPairs=pairs,levels=24,ratio=.64,
        maxDisplacementProjectedMetres=float(rows[:,4].max()),representation='source-conditioned-antisymmetric-zero-area-wavelet-graphs',borderStrength=1.2,wavelengthScale=7.0,bendScaleRange=[1,64],bendStrengthRange=[0,1],defaultBendStrength=.7,borderScaleDefinition="source-segment root preserved; refinements dilated about midpoint",coastScaleDefinition="world-lattice wavelength relative to native spacing",similarityPenalty="cross-scale parent and sibling coefficient attenuation",similarityPenaltyStrength=.42,algorithmRevision="source-contours-broad-bends-v2",coastAmplitude="0.55*min(900,3.0*contrast,1.4*slope*nativeSpacing)",coastModulation='continuous-spline-variance-and-slope; world-indexed-wavelets at bendScale*nativeSpacing; source and XY phase modulation slowed by bendScale; similarity-penalized; no per-cell zeroing',
        constraints=['Original source vertices and junctions stay fixed.','Nonincident displacement tubes satisfy A<=0.24*base distance.','Incident curves remain in disjoint endpoint cones.','Antisymmetric normal offset integrates to zero on every full source segment.'],
        coast='Independent source-conditioned sea/land level set; source height and landscape integrals are unchanged. Small islands may emerge; no land-area conservation claim.',
        note='Finite 24-level game refinement, not new survey evidence. Complete canonical function is independent of zoom; display uses wavelet footprint filtering.')
    meta.update(schemaVersion=2,representation='source-conditioned-level-set-pullback-through-shared-invertible-warp',binaryFormat='NOMFRAC2: 56-byte <8sQ5d header; 8 float32 values per primitive',referenceBorderScaleDefinition=meta['borderScaleDefinition'],borderScaleDefinition='Shared deformation wavelength and amplitude scale with bendScale; reference refinements dilate about their midpoint',algorithmRevision='source-contours-cross-sample-shear-v3',crossSamples=True,warp=warp,warpDefinition='Two global source-conditioned triangular shears; exact inverse; determinant one; a=.08*spacing*bendScale*bendStrength; no per-observation pinning',constraints=['Reference curves retain certified noncrossing tubes.','The shared invertible warp preserves junction incidence and noncrossing.','Source vertices including junctions may move coherently.','Reference signed strip areas remain zero; the shared warp preserves area, not weighted province resources.'])
    (OUT/'dataset.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8');print(meta,flush=True)
if __name__=='__main__':main()
