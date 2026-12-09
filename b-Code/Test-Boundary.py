"""Independent field, topology, integration and replay checks for first DE/LU case."""
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import urllib.request
import urllib.error
import urllib.parse
import numpy as np
import shapely
from shapely.geometry import shape, LineString

ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'b-Data/BoundaryExperiment'
spec=importlib.util.spec_from_file_location('finalize',ROOT/'b-Code/Finalize-BoundaryExperiment.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
Grid=module.Grid
checks=0


def check(ok,message):
    global checks
    checks+=1
    if not ok:raise AssertionError(message)


def request(path,**query):
    return urllib.request.urlopen('http://127.0.0.1:8047'+path+'?'+urllib.parse.urlencode(query),timeout=90)


def get(path,**query):return json.load(request(path,**query))


def main():
    config=json.loads((DATA/'config.json').read_text(encoding='utf8'))
    result=json.loads((DATA/'result.json').read_text(encoding='utf8'))
    event=json.loads((DATA/'event.json').read_text(encoding='utf8'))
    source=json.loads((DATA/'dataset.json').read_text(encoding='utf8'))
    for record in source['sources']:
        check(hashlib.sha256((DATA/record['file']).read_bytes()).hexdigest()==record['sha256'],'Source provenance hash mismatch')
    for name,sha in event['fieldSha256'].items():check(hashlib.sha256((DATA/(name+'.grid')).read_bytes()).hexdigest()==sha,'Field evidence changed after accepted event')
    grids=[Grid(DATA/(name+'.grid')) for name in config['channels']]
    def independent(point,year=1900,scale=1400):
        d=np.array([g.sample(np.asarray([point]))[0] for g in grids])
        tw=np.exp(-.5*((year-np.array([1815.,1900.]))/80)**2)
        weights=np.r_[.12,.6,.8,.65,.35*.5*tw/max(1,tw.sum())]
        sigmas=np.r_[[scale]*4,[3*scale]*2]
        return float(np.dot(weights,np.exp(-.5*(d/sigmas)**2))/(.12+.6+.8+.65+.35*.5))
    x0,y0,x1,y1=config['bounds']
    for fx,fy in ((.1,.2),(.3,.4),(.5,.5),(.7,.8),(.9,.9)):
        p=[x0+fx*(x1-x0),y0+fy*(y1-y0)]
        for year,scale in ((1815,500),(1900,1400),(2026,4000)):
            v=get('/boundary-field',x=p[0],y=p[1],year=year,scale=scale)
            check(abs(v['suitability']-independent(p,year,scale))<2e-12,'C++ and independent spline evidence disagree')
            check(0<=v['suitability']<=1 and not v['calibratedProbability'],'Suitability semantics/bounds')
        # Source-cell seams must not introduce a discontinuity.
        seam=x0+170*grids[0].sx
        a=get('/boundary-field',x=seam-.001,y=p[1])['suitability'];b=get('/boundary-field',x=seam+.001,y=p[1])['suitability']
        check(abs(a-b)<1e-5,'Continuous field seam')
    p=[(x0+x1)/2,(y0+y1)/2]
    check(get('/boundary-field',x=p[0],y=p[1],year=1815)!=get('/boundary-field',x=p[0],y=p[1],year=2026),'Time conditioning has an effect')
    for i,g in enumerate(grids):
        b=request('/boundary-grid',channel=i).read();w,h,*bounds=struct.unpack('<II4d',b[:40])
        check(w==g.w and h==g.h and bounds==g.b,'GPU coefficient header mismatch')
        a=np.frombuffer(b,dtype='<f4',offset=40).reshape(h,w)
        check(np.array_equal(a,np.asarray(g.a)[::-1]),'GPU south-first transfer changed coefficients')
    for bad in ({'scale':0},{'year':'nan'},{'x':0,'y':0},{'modern':0,'admin':0,'river':0,'divide':0,'history':0}):
        try:get('/boundary-field',**bad);raise AssertionError('Bad query accepted')
        except urllib.error.HTTPError as e:check(e.code==400,'Wrong invalid-query status')
    old=shape(result['oldFaces']['LUX']).union(shape(result['oldFaces']['DEU']))
    new_lu,new_de=shape(result['newFaces']['LUX']),shape(result['newFaces']['DEU'])
    curve=LineString(result['newPath'])
    check(curve.is_simple and old.buffer(.01).covers(curve),'Accepted curve simple and inside immutable union')
    check(new_lu.is_valid and new_de.is_valid,'New face validity')
    check(new_lu.intersection(new_de).area<.01,'New faces overlap')
    check(new_lu.union(new_de).symmetric_difference(old).area<.01,'Two-face union changed')
    check(new_lu.union(new_de).boundary.symmetric_difference(old.boundary).length<.01,'Immutable exterior changed')
    check(result['newPath'][0]==config['endpoints'][0] and result['newPath'][-1]==config['endpoints'][1],'Exact fixed endpoints moved')
    check(result['refinement']['accepted'] and result['refinement']['finalEnergy']<=result['refinement']['initialEnergy'],'Continuous refinement must improve the objective')
    # Cartographic bends should survive refinement without becoming graph-grid
    # zigzags. Measure the actual curve at fixed world intervals, not pixels.
    probes=np.asarray([curve.interpolate(d).coords[0] for d in np.arange(0,curve.length,350)])
    delta=np.diff(probes,axis=0)
    turning=np.diff(np.unwrap(np.arctan2(delta[:,1],delta[:,0])))
    sinuosity=np.asarray([LineString(probes[i:i+7]).length/np.linalg.norm(probes[i+6]-probes[i]) for i in range(len(probes)-6)])
    check(float(sinuosity.mean())>1.005,'Local evidence bends were over-smoothed away')
    check(float(np.quantile(np.abs(turning),.99))<np.deg2rad(75),'Local refinement created abrupt backtracking')
    for segments in (result['oldSegments'],result['newSegments']):
        for a,b in zip(segments,segments[1:]):
            check(a[-1]==b[1],'Continuous curve pieces have a gap')
            ta=np.asarray(a[-1])-np.asarray(a[-2]);tb=np.asarray(b[2])-np.asarray(b[1])
            la,lb=np.linalg.norm(ta),np.linalg.norm(tb)
            if la*lb>1e-12:
                check(abs(ta[0]*tb[1]-ta[1]*tb[0])/(la*lb)<1e-6 and np.dot(ta,tb)>0,'Curve tangent discontinuity')
    for key in ('area','heightIntegral','landscapeIntegral'):
        before=sum(n[key] for n in result['beforeNodes']);after=sum(n[key] for n in result['afterNodes'])
        check(abs(before-after)<=1e-12*max(abs(before),1),'Transfer ledger conservation failed')
    check(result['transferToLuxembourgValues'][0]>1e4 and result['transferToGermanyValues'][0]>1e4,'Both transfer polygons should be nonempty')
    with tempfile.TemporaryDirectory(prefix='nomos-boundary-') as temp:
        output=Path(temp)/'route.json'
        subprocess.run([str(ROOT/'b-code-cpp内核/build/BoundaryExperiment.exe'),str(DATA),str(output)],check=True,capture_output=True)
        check(output.read_bytes()==(DATA/'route.json').read_bytes(),'Deterministic C++ route replay differs')
    check(hashlib.sha256((DATA/'route.json').read_bytes()).hexdigest()==event['routeSha256'],'Accepted event route hash mismatch')
    replay=get('/boundary-resegment')
    check(replay['newSegments']==result['newSegments'] and replay['afterNodes']==result['afterNodes'],'HTTP first transaction replay differs')
    for i,(node,difference) in enumerate(zip(result['afterNodes'],result['checks']['independentIntegrationResidual'])):
        # Independent triangulations have different quadrature errors. Check useful
        # relative agreement, without mistaking an estimate for a certified bound.
        check(abs(difference[1])/max(abs(node['heightIntegral']),1)<2e-5,'Independent new-face height quadrature disagreement')
        check(abs(difference[2])/max(abs(node['landscapeIntegral']),1)<2e-6,'Independent new-face landscape quadrature disagreement')
    print(f'PASS {checks} boundary checks: provenance, continuous conditioned field, GPU transfer, exact local topology, ledger conservation and route replay')


if __name__=='__main__':main()
