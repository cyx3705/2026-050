"""Verify source-constrained contour reconstruction independently of the viewer."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import concurrent.futures,hashlib,json,math,struct,urllib.request,urllib.parse
import numpy as np
from shapely.geometry import LineString,box
from shapely.strtree import STRtree

ROOT=Path(__file__).resolve().parents[1];URL='http://127.0.0.1:8047';checks=0
def check(ok,why):
    global checks
    checks+=1
    if not ok:raise AssertionError(why)
def get(path,**params):
    with urllib.request.urlopen(URL+path+'?'+urllib.parse.urlencode(params),timeout=90) as r:return r.read()
def api(path,**params):return json.loads(get(path,**params))
def offset(t,s,wavelength=7,strength=.7):
    t=np.asarray(t);total=np.zeros_like(t,dtype=float)
    for side,sign in [(t,1),(1-t,-1)]:
        for k in range(24):
            u=(side if k==0 else .5+(side-.5)/wavelength)*2**k;i=np.floor(u).astype(np.int64);v=u-i
            c=np.sin(float(s[5])+.73*k+(i%127)*float(s[6]))*np.cos(float(s[6])+.37*k+(i%61)*float(s[5])*.13)
            if k:
                parent=np.sin(float(s[5])+.73*(k-1)+((i//2)%127)*float(s[6]))*np.cos(float(s[6])+.37*(k-1)+((i//2)%61)*float(s[5])*.13)
                sibling=np.sin(float(s[5])+.73*k+((i^1)%127)*float(s[6]))*np.cos(float(s[6])+.37*k+((i^1)%61)*float(s[5])*.13)
                similarity=.5*(1-abs(c-parent)*.5)+.5*(1-abs(c-sibling)*.5)
                c*=1-.42*np.clip(similarity,0,1)**2
            total+=sign*.36*.64**k*c*48*v*v*(1-v)*(1-v)*(2*v-1)
    return strength*float(s[4])*16*t*t*(1-t)*(1-t)*total*.5
def levels(rows,p):
    v=rows[:,2:4].astype(float)-rows[:,:2];L=np.linalg.norm(v,axis=1);local=p-rows[:,:2];x=np.sum(local*v,axis=1)/L;y=(local[:,1]*v[:,0]-local[:,0]*v[:,1])/L;t=np.clip(x/L,0,1)
    d=np.array([offset(tt,s).item() for tt,s in zip(t,rows)])
    return np.hypot(x-np.clip(x,0,L),y-d)

meta=api('/contour-sources');path=ROOT/'b-Data/ContourRefinement'/meta['file']
check(hashlib.sha256(path.read_bytes()).hexdigest()==meta['sha256'],'fractal source compilation hash')
check(hashlib.sha256((ROOT/meta['source']['file']).read_bytes()).hexdigest()==meta['source']['sha256'],'retained border source hash')
with path.open('rb') as f:magic,count,ox,oy,warp_spacing,warp_phase_x,warp_phase_y=struct.unpack('<8sQ5d',f.read(56))
rows=np.memmap(path,dtype='<f4',mode='r',offset=56,shape=(count,8));origin=np.array([ox,oy])
check(magic==b'NOMFRAC2' and count==meta['primitiveCount'],'world-space format and primitive count')
def warp(p,scale=7,strength=.7,inverse=False,spacing=warp_spacing,phases=(warp_phase_x,warp_phase_y)):
    x,y=map(float,p);k=2*math.pi/(spacing*scale);a=.08*spacing*scale*strength
    bend=lambda t,phase:(math.sin(t+phase)+.25*math.sin(2*t-phase))/1.25
    if inverse:y-=a*bend(k*x,phases[1]);x-=a*bend(k*y,phases[0])
    else:x+=a*bend(k*y,phases[0]);y+=a*bend(k*x,phases[1])
    return np.array([x,y])
check(meta['warp']==dict(spacing=warp_spacing,phaseX=warp_phase_x,phaseY=warp_phase_y),'binary and source metadata use the same fixed warp')
for p0 in [(-8000000,-17000000),(0,0),(859000,6175000),(1026314,5073509)]:
    for scale,strength in [(1,0),(7,.7),(31.25,.43),(64,1)]:
        moved=warp(p0,scale,strength)
        check(np.linalg.norm(warp(moved,scale,strength,True)-p0)<1e-7,'global warp has an exact stable inverse across coordinates and parameters')
# Measure shape at equal normalized amplitude, separately from topology clipping.
# A lower high-frequency power fraction detects broader bends, not just dimmer
# detail. Use many retained source phases so one specially chosen curve cannot
# accidentally satisfy the requirement.
t=np.linspace(0,1,8193)[:-1];old_power=np.zeros(4097);new_power=np.zeros(4097)
for index in np.linspace(0,count-1,64,dtype=int):
    s=np.array(rows[index],dtype=float);s[4]=1
    old_power+=abs(np.fft.rfft(offset(t,s,1)))**2
    new_power+=abs(np.fft.rfft(offset(t,s)))**2
old_fraction=old_power[16:].sum()/old_power.sum();new_fraction=new_power[16:].sum()/new_power.sum()
check(new_fraction<old_fraction*.65,'broader source-conditioned bends reduce normalized fine-frequency power by at least 35 percent')
print('PASS broader bends: power above 16 cycles/source segment',old_fraction,'->',new_fraction,flush=True)
geometries=[LineString([s[:2],s[2:4]]) for s in rows];tree=STRtree(geometries);incident={}
for i,s in enumerate(rows):
    for p in [tuple(s[:2]),tuple(s[2:4])]:incident.setdefault(p,[]).append(i)
for i,s in enumerate(rows):
    A=float(s[4]);g=geometries[i];v=s[2:4].astype(float)-s[:2];L=float(np.linalg.norm(v));adjacent=set()
    for end in [0,1]:
        p=tuple(s[end*2:end*2+2]);u=v if end==0 else -v
        for j in incident[p]:
            if j==i:continue
            adjacent.add(j);other=rows[j];w=other[2:4].astype(float)-other[:2] if tuple(other[:2])==p else other[:2].astype(float)-other[2:4]
            theta=math.acos(np.clip(np.dot(u,w)/(L*np.linalg.norm(w)),-1,1))
            check(A/L*(64/27)<=math.tan(min(theta/3,math.pi/3))+1e-7,'endpoint cone prevents adjacent refined branches from crossing')
    if A==0:continue
    b=g.bounds;r=A*4.2
    for j in tree.query(box(b[0]-r,b[1]-r,b[2]+r,b[3]+r)):
        j=int(j)
        if j==i or j in adjacent:continue
        distance=g.distance(geometries[j]);check(A<=.24*distance+1e-5,'nonincident full-level displacement tube preserves separation')
print('PASS source tube and junction constraints',checks,flush=True)
for i in np.linspace(0,count-1,24,dtype=int):
    s=rows[i];t=np.linspace(0,1,2049);d=offset(t,s)
    check(d[0]==0 and d[-1]==0,'reference vertices remain joined before the shared warp')
    check(abs(np.trapezoid(d,t))<1e-7,'independent numerical strip area remains zero')
    check(np.max(np.abs(d))<=s[4]+1e-6,'all sampled scales stay inside certified tube')
    for tt in [.237,.5,.731]:
        v=s[2:4].astype(float)-s[:2];L=np.linalg.norm(v);normal=np.array([-v[1],v[0]])/L
        reference=origin+s[:2]+v*tt+normal*offset(tt,s);point=warp(reference)
        for scale,strength in [(1,0),(3,.4),(8,1),(32,.7),(64,1)]:
            moved=warp(origin+s[:2]+v*tt+normal*offset(tt,s,scale,strength),scale,strength)
            result=api('/line-field',kind='border',x=moved[0],y=moved[1],bendScale=scale,bendStrength=strength)
            check(result['level']<1e-5,'adjustable border scale/strength preserve independent zero set and BVH selection')
        value=api('/line-field',kind='border',x=point[0],y=point[1])
        check(value['level']<1e-5,'C++ full field zero follows independent fractal geometry')
        for span in [1500,5700]:
            packet=get('/line-window',kind='border',cx=point[0]+17,cy=point[1]-31,sx=span,sy=span,pixel=.3,minOrder=0)
            n,_,cx,cy=struct.unpack('<II2d',packet[:24]);window=np.frombuffer(packet,offset=24,dtype='<f4').reshape(n,8)
            field=float(levels(window,warp(point,inverse=True)-np.array([cx,cy])).min())
            check(field<.03,'display window rebasing preserves refined zero geometry')

# Former source observations now migrate; shared vertices still have a single
# image and zero set. Check the released position, not merely interior detail.
moved_count=0;released_count=0
for i in np.linspace(0,count-1,64,dtype=int):
    q=origin+rows[i,:2];p0=warp(q)
    moved_count+=int(np.linalg.norm(p0-q)>1)
    result=api('/line-field',kind='border',x=p0[0],y=p0[1])
    check(result['level']<1e-5,'moved original observation remains on the joined border network')
    old=api('/line-field',kind='border',x=q[0],y=q[1])
    released_count+=int(old['level']>1)
check(moved_count>=60 and released_count>=50,'original source positions are no longer compulsory interpolation points')
print('PASS released observations',moved_count,'moved;',released_count,'old XY positions off the new border',flush=True)
for q0,segments in list(incident.items())[::97]:
    if len(segments)<2:continue
    p0=warp(origin+np.array(q0))
    check(api('/line-field',kind='border',x=p0[0],y=p0[1])['level']<1e-5,'shared source junctions move as one joined point')

# Coast samples use independent raw observation reconstruction and full source
# context. Ground-truth height remains the existing spline and its exact integral.
def weights(t):return np.array([(1-t)**3,3*t**3-6*t*t+4,-3*t**3+3*t*t+3*t+1,t**3])/6
def derivative(t):return np.array([-.5*(1-t)**2,1.5*t*t-2*t,-1.5*t*t+t+.5,.5*t*t])
def coast_reference(a,p,bounds,bendScale=7,bendStrength=.7,cross=True,warp_phases=None):
    height,width=a.shape;x0,y0,x1,y1=bounds;sx=(x1-x0)/(width-1);sy=(y1-y0)/(height-1)
    if cross:
        center=float(a[height-1-height//2,width//2])
        phases=(math.fmod(.013*float(a[-1,0])+.007*center+.003*float(a[0,-1]),2*math.pi),math.fmod(.011*float(a[-1,-1])+.017*float(a[0,0])+.005*center,2*math.pi))
        p=warp(p,bendScale,bendStrength,True,math.sqrt(sx*sy),warp_phases if warp_phases is not None else phases);p=np.clip(p,[x0,y0],[x1,y1])
    gx=(p[0]-x0)/sx;gy=(p[1]-y0)/sy;ix=int(np.floor(gx));iy=int(np.floor(gy));x=gx-ix;y=gy-iy
    patch=np.array([[a[height-1-np.clip(iy+j,0,height-1),np.clip(ix+i,0,width-1)] for i in range(-1,3)] for j in range(-1,3)],dtype=float)
    wx=weights(x);wy=weights(y);dx=derivative(x);dy=derivative(y)
    h=float(wy@patch@wx);grad=np.array([wy@patch@dx/sx,dy@patch@wx/sy]);contrast=math.sqrt(max(0,float(wy@((patch-h)**2)@wx)))
    A=bendStrength*.55*min(900,contrast*3.0,np.linalg.norm(grad)*math.sqrt(sx*sy)*1.4)
    if A<1e-8 or abs(h-1)>4*A:return h-1
    phase=(h*.013+contrast*.007+grad[0]*sx*.113+grad[1]*sy*.157)/bendScale+math.fmod((p[0]*.0037+p[1]*.0053)/bendScale,200*math.pi);variation=.3+min(2.3,contrast*.017/bendScale)
    def spectrum(t,phase,var):
        value=0.
        for k in range(24):
            i=(math.floor(t)*2**k+math.floor((t%1)*2**k))%15494;c=np.sin(phase+.73*k+(i%127)*var)*np.cos(var+.37*k+(i%61)*phase*.13)
            if k:
                parent=np.sin(phase+.73*(k-1)+((i//2)%127)*var)*np.cos(var+.37*(k-1)+((i//2)%61)*phase*.13)
                sibling=np.sin(phase+.73*k+((i^1)%127)*var)*np.cos(var+.37*k+((i^1)%61)*phase*.13)
                similarity=.5*(1-abs(c-parent)*.5)+.5*(1-abs(c-sibling)*.5);c*=1-.42*np.clip(similarity,0,1)**2
            u=(t%1)*2**k%1;value+=.36*.64**k*c*48*u*u*(1-u)*(1-u)*(2*u-1)
        return value
    gate=np.clip((abs(h-1)-2*A)/(2*A),0,1);gate=1-gate*gate*(3-2*gate)
    return h-1+gate*A*.5*(spectrum((.8*p[0]+.6*p[1])/(bendScale*math.sqrt(sx*sy))+.173,phase,variation)+spectrum((-.6*p[0]+.8*p[1])/(bendScale*math.sqrt(sx*sy))+.371,phase+1.7,variation+.41))

for name in ['europe','corsica']:
    path=ROOT/f'b-Data/EuropeMediterranean/higher-resolution/{name}.grid'
    with path.open('rb') as f:w,h,*bounds=struct.unpack('<II4d',f.read(40))
    raster=np.memmap(path,dtype='<f4',offset=40,mode='r',shape=(h,w));sx=(bounds[2]-bounds[0])/(w-1);sy=(bounds[3]-bounds[1])/(h-1)
    # Samples around an actual land/sea transition, plus its neighboring source cells.
    sample=raster[100:-100:3,100:-100:3];mask=(sample[:,:-1]<=0)&(sample[:,1:]>3)
    rr,cc=np.where(mask);check(len(rr)>0,'actual source coast transition exists')
    for index in np.linspace(0,len(rr)-1,14,dtype=int):
        col=100+cc[index]*3+1.273;row=100+rr[index]*3+.619;p=[bounds[0]+col*sx,bounds[3]-row*sy]
        for scale,strength in [(1,0),(3,.4),(8,1),(32,.7),(64,1)]:
            expected=coast_reference(raster,p,bounds,scale,strength)
            result=api('/coast-field',region=name,x=p[0],y=p[1],bendScale=scale,bendStrength=strength)
            check(abs(result['level']-expected)<1e-7,'adjustable coast scale/strength match independent source reconstruction')
        expected_old=coast_reference(raster,p,bounds,cross=False)
        old=api('/coast-field',region=name,x=p[0],y=p[1],crossSamples=0)
        check(abs(old['level']-expected_old)<1e-7,'explicit reference representation remains available for comparison')
        expected=coast_reference(raster,p,bounds);actual=api('/coast-field',region=name,x=p[0],y=p[1])
        check(abs(actual['level']-expected)<1e-7,'complete coast agrees with independent source-neighborhood reconstruction')
        q=api('/coast-field',region=name,x=p[0],y=p[1],pixel=1000)
        check(q['level']==actual['level'],'display footprint cannot alter canonical coast level')
        check(actual['sourceHeightUnchanged'],'coast is separate from conserved height source')
        if index in [int(rr0) for rr0 in np.linspace(0,len(rr)-1,14,dtype=int)[::4]]:
            query=urllib.parse.urlencode(dict(cx=p[0],cy=p[1],sx=.01,sy=.01,resolution=1000,region=name))
            with urllib.request.urlopen(URL+'/gpu-height?'+query) as response:
                packet=response.read();source_phase=tuple(map(float,response.headers['X-Contour-Warp-Phase'].split(',')))
            ww,hh,*wb=struct.unpack('<II4d',packet[:40]);patch=np.frombuffer(packet,offset=40,dtype='<f4').reshape(hh,ww)[::-1]
            for scale in [1,7,64]:
                local=coast_reference(patch,p,wb,scale,.7,warp_phases=source_phase)
                complete=coast_reference(raster,p,bounds,scale,.7)
                check(abs(local-complete)<1e-5,'native display guard retains the complete warped 4x4 source context even at scale 64')
    del raster
queries=[dict(kind='border',x=859000+i*19.7,y=6175000+i*33.1) for i in range(12)]
serial=[get('/line-field',**q) for q in queries]
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:parallel=list(pool.map(lambda q:get('/line-field',**q),queries))
check(serial==parallel,'refined border field deterministic under concurrent query replay')
for endpoint,params in [('/line-field',dict(kind='border')),('/coast-field',dict(region='corsica',x=1026314,y=5073509))]:
    for invalid in [dict(bendScale=0),dict(bendScale=65),dict(bendStrength=-.1),dict(bendStrength=1.1),dict(bendScale='nan'),dict(crossSamples=2)]:
        try:get(endpoint,**params,**invalid)
        except urllib.error.HTTPError as error:check(error.code==400,'reject invalid bend controls before evaluating geometry')
        else:check(False,'invalid bend controls must fail')
print(f'PASS {checks} fractal contour checks: certified reference tubes, coherent moving junctions, released samples, continuous detail, source coast, GPU windows and replay')
