"""Independent continent-wide field, provenance, window and continuity checks."""
from pathlib import Path
import hashlib
import json
import math
import struct
import urllib.parse
import urllib.request
import urllib.error
import numpy as np
from scipy.ndimage import map_coordinates

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'b-Data/BoundaryLibrary'
BASE='http://127.0.0.1:8047'
checks=0

def check(ok,message):
    global checks
    assert ok,message
    checks+=1

def request(path,**q):
    # Retain independent regression of the original overview representation.
    # Detailed canonical behavior is verified by Test-BoundaryEvidence.py.
    q.setdefault('representation','legacy')
    return urllib.request.urlopen(BASE+path+'?'+urllib.parse.urlencode(q),timeout=50)

def query(**q):
    return json.load(request('/europe-boundary-field',**q))

def spline(channel,x,y):
    a,bounds=channel
    px=(x-bounds[0])/(bounds[2]-bounds[0])*(a.shape[1]-1)
    py=(bounds[3]-y)/(bounds[3]-bounds[1])*(a.shape[0]-1)
    return float(map_coordinates(a,np.array([[py],[px]]),order=3,mode='nearest',prefilter=False,output=np.float64)[0])

def main():
    meta=json.loads((DATA/'dataset.json').read_text(encoding='utf8'))
    served=json.load(request('/europe-boundary-sources'))
    check(served==meta,'served provenance differs')
    check(len(meta['historicalYears'])==14 and len(meta['channels'])==18,'channel catalog')
    check(meta['calibratedProbability'] is False,'uncalibrated score semantics')
    channels=[]
    for c in meta['channels']:
        p=DATA/c['file']
        check(hashlib.sha256(p.read_bytes()).hexdigest()==c['sha256'],'coefficient checksum '+c['name'])
        w,h,*bounds=struct.unpack('<II4d',p.read_bytes()[:40])
        a=np.memmap(p,dtype='<f4',mode='r',offset=40,shape=(h,w))
        check(np.isfinite(a).all() and (a>=0).all(),'finite nonnegative distances')
        check(list(bounds)==meta['bounds'] and c['clippedLineParts']>0,'nonempty common domain')
        channels.append((a,bounds))
    for source in meta['sources']:
        p=DATA/source['file']
        check(hashlib.sha256(p.read_bytes()).hexdigest()==source['sha256'],'source checksum')
        check(bool(source['license']) and source['url'].startswith('https://'),'source provenance')
    # Geographically distinct probes, including islands and adjacent Mediterranean shores.
    locations=[(-21.94,64.15),(-6.26,53.35),(-.13,51.51),(2.35,48.86),(6.13,49.61),(13.4,52.5),(12.5,41.9),(18.1,59.3),(24.94,60.17),(25.3,54.7),(30.52,50.45),(37.6,55.75),(26.1,44.4),(23.73,37.98),(28.98,41.0),(-6.8,34.0),(3.06,36.75),(10.18,36.8),(33.4,35.2)]
    for n,(lon,lat) in enumerate(locations):
        x=6378137*math.radians(lon);y=6378137*math.asinh(math.tan(math.radians(lat)))
        d=np.array([spline(c,x,y) for c in channels])
        for year,scale in [(1500,300),(1815,1400),(1900,5000),(2010,10000),(1753.5,2375.5)]:
            supports=np.exp(-.5*(d/np.array([scale]*4+[3*scale]*14))**2)
            time=np.exp(-.5*((year-np.array(meta['historicalYears']))/80)**2)
            expected=(np.dot([.12,.6,.8,.65],supports[:4])+.35*.5*np.dot(time,supports[4:])/max(1,time.sum()))/(.12+.6+.8+.65+.35*.5)
            result=query(x=x,y=y,year=year,scale=scale)
            check(abs(result['suitability']-expected)<2e-12,'Python/C++ field '+str(n))
            check(np.max(np.abs(np.array(result['support'])-supports))<2e-12,'channel reconstruction parity')
        center=query(x=x,y=y)['suitability']
        check(abs(center-query(x=x+.01,y=y-.01)['suitability'])<1e-4,'XY continuity')
        check(abs(center-query(x=x,y=y,year=1900.0001)['suitability'])<1e-6,'time continuity')
        for i,key in enumerate(['modern','admin','river','divide','history']):
            weights=dict.fromkeys(['modern','admin','river','divide','history'],0);weights[key]=1
            result=query(x=x,y=y,**weights)['suitability']
            if i<4: expected=math.exp(-.5*(d[i]/1400)**2)
            else:
                t=np.exp(-.5*((1900-np.array(meta['historicalYears']))/80)**2)
                expected=np.dot(t,np.exp(-.5*(d[4:]/4200)**2))/max(1,t.sum())
            check(abs(result-expected)<2e-12,'independent condition channel')
    # Native coefficient subsets must agree across overlapping GPU windows.
    for i in [0,1,2,3,4,10,17]:
        windows=[]
        for cx in [900000,930000]:
            r=request('/europe-boundary-grid',channel=i,cx=cx,cy=6400000,sx=100000,sy=130000,resolution=1000)
            check(r.headers['X-Field-Stride']=='1','native window flag')
            raw=r.read();w,h,*bounds=struct.unpack('<II4d',raw[:40]);a=np.frombuffer(raw,dtype='<f4',offset=40).reshape(h,w)
            source,full=channels[i];sx=(full[2]-full[0])/(source.shape[1]-1);sy=(full[3]-full[1])/(source.shape[0]-1)
            xa=round((bounds[0]-full[0])/sx);ya=round((full[3]-bounds[3])/sy)
            check(np.array_equal(a[::-1],source[ya:ya+h,xa:xa+w]),'native window exact coefficients')
            windows.append((a,bounds))
        x,y=920123,6400123
        check(abs(spline((windows[0][0][::-1],windows[0][1]),x,y)-spline((windows[1][0][::-1],windows[1][1]),x,y))<1e-7,'overlap seam invariance')
    for q in [dict(year=1499),dict(scale=0),dict(channel=18),dict(channel=.5),dict(x=1e8),dict(modern=0,admin=0,river=0,divide=0,history=0),dict(year='nan')]:
        endpoint='/europe-boundary-grid' if 'channel' in q else '/europe-boundary-field'
        try:
            request(endpoint,**q)
            check(False,'invalid query accepted')
        except urllib.error.HTTPError as e: check(e.code==400,'invalid query status')
    # Display budgets do not alter canonical field or unrelated source integrals.
    before=query(x=1000000,y=6000000)
    r=request('/europe-boundary-grid',resolution=256,channel=0)
    check(int(r.headers['X-Field-Stride'])>1,'overview explicitly approximate');r.read()
    check(query(x=1000000,y=6000000)==before,'canonical query independent of display budget')
    print(f'Europe boundary library: {checks} checks passed')

if __name__=='__main__':main()
