"""Independent source/analytic/window checks for border and width-aware rivers."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import concurrent.futures
import hashlib
import json
from pathlib import Path
import struct
import urllib.error
import urllib.parse
import urllib.request
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'b-Data/LineFields'
URL='http://127.0.0.1:8047'
checks=0
def check(value,message):
    global checks
    checks+=1
    if not value:raise AssertionError(message)
def get(path,**params):
    if path in ('/line-field','/line-window'):params.setdefault('representation','legacy')
    with urllib.request.urlopen(URL+path+'?'+urllib.parse.urlencode(params),timeout=90) as r:return r.read()
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def numeric(rows,p):
    # Convex 1D disk-union minimization; independently avoids analytic solution.
    a=np.asarray(rows[:,:2],dtype=float);v=np.asarray(rows[:,2:4],dtype=float)-a
    r=np.asarray(rows[:,4],dtype=float);dr=np.asarray(rows[:,5],dtype=float)-r
    def f(t):return np.linalg.norm(p-a-t[:,None]*v,axis=1)-r-t*dr
    lo=np.zeros(len(rows));hi=np.ones(len(rows))
    for _ in range(75):
        x=(2*lo+hi)/3;y=(lo+2*hi)/3;left=f(x)<f(y);hi=np.where(left,y,hi);lo=np.where(left,lo,x)
    return np.minimum.reduce([f(np.zeros(len(rows))),f(np.ones(len(rows))),f((lo+hi)/2)])

meta=json.loads(get('/line-sources'))
check(meta['riverWidth']['status'].startswith('Game'),'width model disclosed')
for source in [meta['borderSource'],*meta['riverSources']]:check(sha(ROOT/source['file'])==source['sha256'],'retained source hash')
for kind,catalog in [('border',meta['border']),('river',meta['river'])]:
    path=DATA/catalog['file'];check(sha(path)==catalog['sha256'],'compiled geometry hash')
    with path.open('rb') as f:magic,count,ox,oy=struct.unpack('<8sQ2d',f.read(32))
    check(magic==b'NOMLIN1\0' and count==catalog['segmentCount'],'binary format and count')
    rows=np.memmap(path,dtype='<f4',mode='r',offset=32,shape=(count,8))
    maxr=float(np.max(rows[:,4:6]));origin=np.array([ox,oy])
    for index in np.linspace(0,count-1,12,dtype=int):
        segment=rows[index];relative=(segment[:2].astype(float)+segment[2:4])*.5
        p=relative+origin+np.array([1.73,4.91]);relative=p-origin
        R=maxr+5000
        # Every excluded segment is >5000 away even after its maximum radius.
        mask=(np.maximum(rows[:,0],rows[:,2])>=relative[0]-R)&(np.minimum(rows[:,0],rows[:,2])<=relative[0]+R)&(np.maximum(rows[:,1],rows[:,3])>=relative[1]-R)&(np.minimum(rows[:,1],rows[:,3])<=relative[1]+R)
        candidates=np.array(rows[mask]);expected=float(numeric(candidates,relative).min());check(expected<5000,'global reference exclusion bound')
        actual=json.loads(get('/line-field',kind=kind,x=p[0],y=p[1]))
        check(abs(actual['level']-expected)<1e-7,'C++ BVH versus independent numerical global minimum')
        check(actual['inside']==(kind=='river' and expected<=0),'width-aware inside sign')
        next_value=json.loads(get('/line-field',kind=kind,x=p[0]+.003,y=p[1]))['level']
        check(abs(next_value-actual['level'])<=.00300001,'continuous world field near joins')
        snapshots=[]
        for span in [1000,3700]:
            packet=get('/line-window',kind=kind,cx=p[0]+13,cy=p[1]-7,sx=span,sy=span,pixel=1,minOrder=1 if kind=='river' else 0)
            n,order,cx,cy=struct.unpack('<II2d',packet[:24]);display=np.frombuffer(packet,offset=24,dtype='<f4').reshape(n,8)
            query=np.array([p[0]-cx,p[1]-cy]);sample=float(numeric(display,query).min());check(abs(sample-expected)<.002,'GPU window preserves physical widths and world geometry')
            snapshots.append(sample)
        check(abs(snapshots[0]-snapshots[1])<.002,'camera window size does not redefine function')
    if kind=='river':check(count>5000000 and catalog['sourceFeatures']>1000000,'actual detailed river geometry present')
    else:check(maxr==0 and count>80000,'modern borders are zero-radius continuous distance primitives')
    del rows
queries=[dict(kind='river',x=859000+i*19.7,y=6175000+i*33.1) for i in range(12)]
serial=[get('/line-field',**q) for q in queries]
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:parallel=list(pool.map(lambda q:get('/line-field',**q),queries))
check(serial==parallel,'concurrent deterministic query replay')
for params in [dict(kind='unknown'),dict(kind='river',x='nan'),dict(kind='river',minOrder=1.5),dict(kind='river',sx=-1)]:
    endpoint='/line-window' if 'minOrder' in params or 'sx' in params else '/line-field'
    try:get(endpoint,**params);check(False,'invalid query accepted')
    except urllib.error.HTTPError as e:check(e.code==400,'invalid parameters rejected')
print(f'PASS {checks} line-field checks: actual sources, continuous levels, physical widths, camera invariance and deterministic queries')
