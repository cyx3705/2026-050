"""Reference detailed coefficients against retained vectors, independently of BVH.
No display zoom or cache state may alter the canonical field.
"""
from pathlib import Path
import concurrent.futures
import hashlib
import json
import math
import struct
import urllib.request
import urllib.parse
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from scipy.ndimage import map_coordinates

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'b-Data/BoundaryLibrary/detail'
BASE='http://127.0.0.1:8047'
checks=0

def check(value,message):
    global checks
    assert value,message
    checks+=1

def get(path,**q):return urllib.request.urlopen(BASE+path+'?'+urllib.parse.urlencode(q),timeout=120)
def field(**q):return json.load(get('/europe-boundary-field',**q))
def weights(t):return np.array([(1-t)**3,3*t**3-6*t*t+4,-3*t**3+3*t*t+3*t+1,t**3])/6

def select(a,px,py,radius=250000):
    candidates=[]
    for at in range(0,len(a),200000):
        block=a[at:at+200000]
        keep=(np.minimum(block[:,0],block[:,2])<=px+radius)&(np.maximum(block[:,0],block[:,2])>=px-radius)&(np.minimum(block[:,1],block[:,3])<=py+radius)&(np.maximum(block[:,1],block[:,3])>=py-radius)
        if keep.any():candidates.append(np.array(block[keep],dtype=np.float64))
    return np.concatenate(candidates) if candidates else np.empty((0,4))

def nearest(a,p):
    d=a[:,2:]-a[:,:2];q=np.array(p)-a[:,:2]
    den=np.einsum('ij,ij->i',d,d);t=np.clip(np.einsum('ij,ij->i',q,d)/np.maximum(den,1e-100),0,1)
    residual=q-d*t[:,None]
    return float(np.sqrt(np.min(np.einsum('ij,ij->i',residual,residual))))

def main():
    meta=json.loads((DATA/'dataset.json').read_text(encoding='utf8'))
    served=json.load(get('/europe-boundary-sources'))
    check(served['detail']==meta,'detailed provenance served verbatim')
    check(meta['nativeSpacingProjectedMetres']==256,'native spacing')
    check(meta['lauUnitsInDomain']>50000,'municipal coverage actually imported')
    check(meta['hydroRiverFeatures']>50000,'detailed river network actually imported')
    check(meta['osmStreamFeatures']>10000,'retained DE/LU streams active')
    arrays=[];origin=None
    overlay_meta=meta['localDerivedDivide'];overlay_file=DATA/overlay_meta['file']
    check(hashlib.sha256(overlay_file.read_bytes()).hexdigest()==overlay_meta['sha256'],'original local divide raster retained')
    ow,oh,*ob=struct.unpack('<II4d',overlay_file.read_bytes()[:40]);overlay=np.memmap(overlay_file,dtype='<f4',mode='r',offset=40,shape=(oh,ow))
    for c in meta['channels']:
        p=DATA/c['file'];check(hashlib.sha256(p.read_bytes()).hexdigest()==c['sha256'],'segment checksum')
        magic,count,ox,oy,spacing=struct.unpack('<8sQ3d',p.read_bytes()[:40]);origin=np.array([ox,oy])
        check(magic==b'NOMSEG1\0' and count==c['segmentCount'],'segment header')
        check(p.stat().st_size==40+count*16 and spacing==256,'segment length and fixed grid')
        arrays.append(np.memmap(p,dtype='<f4',mode='r',offset=40,shape=(count,4)))
    for s in meta['sources']:
        check(hashlib.sha256((DATA/s['file']).read_bytes()).hexdigest()==s['sha256'],'original source checksum')
        check(bool(s['license']) and s['url'].startswith('https://'),'license and URL')
    # These span municipal Europe, non-EU county sources and the southern shore.
    locations=[(6.25,49.8),(2.35,48.86),(-1.5,52.5),(8.5,47.4),(30.52,50.45),(18.5,44.0),(10.18,36.8)]
    changed=0
    for lon,lat in locations:
        p=np.array([6378137*math.radians(lon),6378137*math.asinh(math.tan(math.radians(lat)))])
        relative=p-origin;g=relative/256;x,y=np.floor(g).astype(int);wx,wy=weights(g[0]-x),weights(g[1]-y)
        expected=[]
        for i,a in enumerate(arrays):
            radius=250000
            while True:
                nearby=select(a,*relative,radius=radius)
                if len(nearby) and nearest(nearby,relative)<radius-2000:break
                radius*=2
                check(radius<20000000,'reference search eventually finds evidence')
            check(len(nearby)>0,'reference candidates present')
            value=0.
            for j in range(4):
                for k in range(4):
                    distance=nearest(nearby,((x+k-1)*256,(y+j-1)*256))
                    check(distance<radius-1500,'nearest cannot come from outside reference bounding box')
                    px,py=origin+np.array([(x+k-1)*256,(y+j-1)*256])
                    if i==3 and ob[0]<=px<=ob[2] and ob[1]<=py<=ob[3]:
                        edge=min(px-ob[0],ob[2]-px,py-ob[1],ob[3]-py);t=min(1,edge/4000);fade=t**3*(t*(6*t-15)+10)
                        coords=np.array([[(ob[3]-py)/(ob[3]-ob[1])*(oh-1)],[(px-ob[0])/(ob[2]-ob[0])*(ow-1)]])
                        local=float(map_coordinates(overlay,coords,order=3,prefilter=False,mode='nearest',output=np.float64)[0])
                        distance+=fade*(min(distance,local)-distance)
                    value+=float(np.float32(distance))*wx[k]*wy[j]
            expected.append(value)
        for scale in [350.,1400.,5000.]:
            q=field(x=p[0],y=p[1],year=1900,scale=scale)
            support=np.exp(-.5*(np.array(expected)/scale)**2)
            check(np.max(np.abs(support-q['support'][:4]))<2e-12,'BVH backed spline matches vector reference')
        q=field(x=p[0],y=p[1]);legacy=field(x=p[0],y=p[1],representation='legacy')
        changed+=abs(q['suitability']-legacy['suitability'])>1e-5
        check(abs(q['suitability']-field(x=p[0]+.01,y=p[1]-.01)['suitability'])<1e-4,'fine XY continuity')
        for i in range(4):
            r=get('/europe-boundary-grid',channel=i,cx=p[0],cy=p[1],sx=10000,sy=12000,resolution=1000)
            check(r.headers['X-Display-Approximation']=='native-256m','native 256 m window')
            raw=r.read();w,h,*b=struct.unpack('<II4d',raw[:40]);v=np.frombuffer(raw,dtype='<f4',offset=40).reshape(h,w)
            check((b[2]-b[0])/(w-1)==256 and (b[3]-b[1])/(h-1)==256,'world spacing')
            px=(p[0]-b[0])/256;py=(p[1]-b[1])/256;ix,iy=math.floor(px),math.floor(py)
            a,bw=weights(px-ix),weights(py-iy)
            reconstructed=sum(float(v[iy+j-1,ix+k-1])*a[k]*bw[j] for j in range(4) for k in range(4))
            check(abs(reconstructed-expected[i])<1e-7,'GPU coefficients and CPU canonical match')
        # Different overlapping windows must reuse the same world coefficients.
        before=field(x=p[0],y=p[1]);get('/europe-boundary-grid',channel=1,cx=p[0]+2000,cy=p[1]+3000,sx=17000,sy=15000,resolution=256).read()
        check(before==field(x=p[0],y=p[1]),'camera does not change field')
    check(changed>=5,'detailed evidence changes canonical values across regions')
    # Concurrent cold and warm queries see identical coefficients.
    args=dict(x=800123.4,y=6300123.4,year=1857.3,scale=950.)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:r=list(pool.map(lambda _:field(**args),range(8)))
    check(all(q==r[0] for q in r),'thread-safe deterministic coefficient cache')
    print(f'Detailed boundary evidence: {checks} checks passed')

if __name__=='__main__':main()
