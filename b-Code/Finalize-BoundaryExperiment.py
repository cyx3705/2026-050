"""Validate the C++ route, split the actual DE/LU union, integrate and record preview.

This is an offline validated first transaction, not an unrestricted runtime editor.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import math
import struct
import numpy as np
import shapely
from shapely.geometry import shape, LineString, Point, mapping
from shapely.ops import split
from scipy.optimize import minimize

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'b-Data/BoundaryExperiment'
spec=importlib.util.spec_from_file_location('prepare',ROOT/'b-Code/Prepare-BoundaryExperiment.py')
prepare=importlib.util.module_from_spec(spec);spec.loader.exec_module(prepare)


class Grid:
    def __init__(self,path):
        with path.open('rb') as f:self.w,self.h,*self.b=struct.unpack('<II4d',f.read(40))
        self.a=np.memmap(path,dtype='<f4',mode='r',offset=40,shape=(self.h,self.w))
        self.sx=(self.b[2]-self.b[0])/(self.w-1);self.sy=(self.b[3]-self.b[1])/(self.h-1)
    def sample(self,xy):
        x=(xy[:,0]-self.b[0])/self.sx;y=(self.b[3]-xy[:,1])/self.sy
        ix=np.floor(x).astype(int);iy=np.floor(y).astype(int)
        def weights(t):return [(1-t)**3/6,(3*t**3-6*t*t+4)/6,(-3*t**3+3*t*t+3*t+1)/6,t**3/6]
        wx,wy=weights(x-ix),weights(y-iy);v=np.zeros(len(x))
        for j in range(4):
            for i in range(4):v+=wx[i]*wy[j]*self.a[np.clip(iy+j-1,0,self.h-1),np.clip(ix+i-1,0,self.w-1)]
        return v
    def jet(self,xy):
        # Derivative of the SAME cubic basis used by the C++ canonical query.
        x=(xy[:,0]-self.b[0])/self.sx;y=(self.b[3]-xy[:,1])/self.sy
        ix=np.floor(x).astype(int);iy=np.floor(y).astype(int);u=x-ix;v=y-iy
        def weights(t):return [(1-t)**3/6,(3*t**3-6*t*t+4)/6,(-3*t**3+3*t*t+3*t+1)/6,t**3/6]
        def deriv(t):return [-.5*(1-t)**2,1.5*t*t-2*t,-1.5*t*t+t+.5,.5*t*t]
        wx,wy,dx,dy=weights(u),weights(v),deriv(u),deriv(v)
        value=np.zeros(len(xy));grad=np.zeros_like(xy)
        for j in range(4):
            for i in range(4):
                a=self.a[np.clip(iy+j-1,0,self.h-1),np.clip(ix+i-1,0,self.w-1)]
                value+=wx[i]*wy[j]*a;grad[:,0]+=dx[i]*wy[j]*a/self.sx;grad[:,1]-=wx[i]*dy[j]*a/self.sy
        return value,grad


def refine_route(raw,mainland,config):
    """Remove graph-direction artifacts by optimizing the continuous field.

    Endpoints stay exact. The exact union checks reject any optimization that
    changes topology; the graph result remains the safe fallback.
    """
    # A broad route alone erases the kinks found in rivers and administrative
    # corridors. Keep denser controls and query the SAME evidence at a smaller
    # world scale, with a weak curvature penalty instead of inventing noise.
    spacing=180.
    n=max(3,int(math.ceil(raw.length/spacing)))
    base=np.asarray([raw.interpolate(t,normalized=True).coords[0] for t in np.linspace(0,1,n)])
    base[0]=config['endpoints'][0];base[-1]=config['endpoints'][1]
    grids=[Grid(OUT/(name+'.grid')) for name in config['channels']]
    tw=np.exp(-.5*((1900-np.array([1815.,1900.]))/80)**2)
    weights=np.r_[.12,.6,.8,.65,.35*.5*tw/max(1,tw.sum())]
    denominator=.12+.6+.8+.65+.35*.5
    def rates(p):
        b=np.zeros((2,len(p)));grad=np.zeros((2,len(p),2))
        for i,g in enumerate(grids):
            d,gd=g.jet(p)
            for k,scale in enumerate((1400.,350.)):
                sigma=scale*(3 if i>=4 else 1)
                kernel=np.exp(-.5*(d/sigma)**2)
                b[k]+=weights[i]*kernel;grad[k]+=(-weights[i]*kernel*d/sigma**2)[:,None]*gd
        b/=denominator;grad/=denominator
        rate=.12-np.log(.02+.98*b);derivative=-.98*grad/(.02+.98*b)[:,:,None]
        return .6*rate[0]+.4*rate[1],.6*derivative[0]+.4*derivative[1]
    def objective(flat):
        p=base.copy();p[1:-1]=flat.reshape(-1,2)
        rate,gr=rates(p);delta=np.diff(p,axis=0);length=np.maximum(np.linalg.norm(delta,axis=1),1e-6)
        mid=.5*(rate[:-1]+rate[1:]);direction=delta/length[:,None]
        energy=np.dot(length,mid);gradient=np.zeros_like(p)
        gradient[:-1]-=mid[:,None]*direction;gradient[1:]+=mid[:,None]*direction
        gradient[:-1]+=.5*length[:,None]*gr[:-1];gradient[1:]+=.5*length[:,None]*gr[1:]
        second=p[:-2]-2*p[1:-1]+p[2:];bend=.025/spacing
        energy+=bend*np.sum(second**2)
        gradient[:-2]+=2*bend*second;gradient[1:-1]-=4*bend*second;gradient[2:]+=2*bend*second
        return energy,gradient[1:-1].ravel()
    initial=objective(base[1:-1].ravel())[0]
    bounds=[(config['bounds'][0],config['bounds'][2]),(config['bounds'][1],config['bounds'][3])]*(n-2)
    result=minimize(objective,base[1:-1].ravel(),jac=True,method='L-BFGS-B',bounds=bounds,
                    options={'maxiter':1800,'ftol':1e-8,'gtol':1e-4,'maxls':30})
    proposed=base.copy();proposed[1:-1]=result.x.reshape(-1,2)
    accepted=base;fraction=0.
    for factor in (1.,.75,.5,.25,0.):
        candidate=base+(proposed-base)*factor;line=LineString(candidate)
        if line.is_simple and mainland.buffer(.01).covers(line):
            accepted=candidate;fraction=factor;break
    line=LineString(accepted)
    if not line.is_simple or not mainland.buffer(.01).covers(line):
        return list(raw.coords),dict(accepted=False,reason='continuous candidate failed domain validation')
    final=objective(accepted[1:-1].ravel())[0]
    return accepted.tolist(),dict(accepted=True,iterations=int(result.nit),optimizerConverged=bool(result.success),
                                 initialEnergy=float(initial),finalEnergy=float(final),acceptedFraction=fraction,
                                 controlSpacingMetres=spacing,evidenceScalesMetres=[1400,350],scaleWeights=[.6,.4],
                                 curvatureWeight=.025,cornerRadiusMetres=12,
                                 note='Finite continuous optimization, not a proof of global optimality')


def triangles(g,max_edge):
    if g.is_empty:return np.empty((0,3,2))
    tris=shapely.constrained_delaunay_triangles(g)
    pending=np.asarray([np.asarray(t.exterior.coords)[:3] for t in tris.geoms])
    result=[]
    while len(pending):
        lengths=np.linalg.norm(pending-np.roll(pending,-1,axis=1),axis=2)
        done=np.max(lengths,axis=1)<=max_edge
        result.append(pending[done])
        pending=pending[~done]
        if not len(pending):break
        edges=np.argmax(lengths[~done],axis=1);rows=np.arange(len(pending))
        a=pending[rows,edges];b=pending[rows,(edges+1)%3];c=pending[rows,(edges+2)%3];m=(a+b)/2
        pending=np.concatenate((np.stack((a,m,c),axis=1),np.stack((m,b,c),axis=1)))
    return np.concatenate(result)


def integrate(g,height,landscape,edge):
    t=triangles(g,edge)
    if not len(t):return np.zeros(3)
    v=t[:,1]-t[:,0];w=t[:,2]-t[:,0];areas=np.abs(v[:,0]*w[:,1]-v[:,1]*w[:,0])/2
    # Degree-two triangle rule, independently refined for an error indicator.
    total=np.array([areas.sum(),0.,0.])
    for bary in ((2/3,1/6,1/6),(1/6,2/3,1/6),(1/6,1/6,2/3)):
        p=t[:,0]*bary[0]+t[:,1]*bary[1]+t[:,2]*bary[2]
        total[1]+=np.dot(areas,height.sample(p))/3
        total[2]+=np.dot(areas,landscape.sample(p))/3
    return total


def json_geom(g):return mapping(g)


def main():
    data=json.loads((OUT/'geometry.json').read_text(encoding='utf8'))
    route=json.loads((OUT/'route.json').read_text(encoding='utf8'))
    config=json.loads((OUT/'config.json').read_text(encoding='utf8'))
    union=shape(data['union'])
    mainland=max(union.geoms,key=lambda p:p.area) if union.geom_type=='MultiPolygon' else union
    others=union.difference(mainland)
    raw=LineString(route['path'])
    if not raw.is_simple or not mainland.buffer(.01).covers(raw):raise ValueError('Raw route is not simple/contained')
    refined,refinement=refine_route(raw,mainland,config)
    segments,path=prepare.rounded_curve(refined,radius=12.,tolerance=.25)
    curve=LineString(path)
    if not curve.is_simple or not mainland.buffer(.01).covers(curve):raise ValueError('Smooth route is not simple/contained')
    if path[0]!=data['endpoints'][0] or path[-1]!=data['endpoints'][1]:raise ValueError('Endpoints changed')
    lu_seed=Point(*prepare.project([[6.13,49.61]])[0])
    de_seed=Point(*prepare.project([[6.64,49.75]])[0])
    def partition(line):
        pieces=list(split(mainland,line).geoms)
        if len(pieces)!=2:raise ValueError(f'Expected two faces, got {len(pieces)}')
        lux=[p for p in pieces if p.covers(lu_seed)]
        if len(lux)!=1:raise ValueError('Luxembourg seed is not unique')
        lux=lux[0];germany=mainland.difference(lux).union(others)
        if not germany.covers(de_seed):raise ValueError('German anchor changed sides')
        if not lux.is_valid or not germany.is_valid:raise ValueError('Invalid partition')
        if lux.intersection(germany).area>.01 or lux.union(germany).symmetric_difference(union).area>.01:raise ValueError('Partition coverage/overlap failed')
        return lux,germany
    old_lu,old_de=partition(LineString(data['oldPath']))
    new_lu,new_de=partition(curve)
    to_lu=new_lu.difference(old_lu);to_de=old_lu.difference(new_lu)
    if to_lu.area+to_de.area<10000:raise ValueError('Route did not produce a meaningful repartition')
    # Full-country source fields: both nodes integrate the SAME XY functions.
    # Local DEM is evidence for drainage; source height remains the existing field.
    height=Grid(ROOT/'b-Data/EuropeMediterranean/higher-resolution/europe.grid')
    landscape=Grid(ROOT/'b-Data/EuropeMediterranean/landscape.grid')
    before=[];errors=[]
    for name,g in [('Luxembourg',old_lu),('Germany',old_de)]:
        coarse=integrate(g,height,landscape,4000)
        fine=integrate(g,height,landscape,2000)
        before.append(fine);errors.append(np.abs(fine-coarse))
        print(name,'integrated',fine.tolist(),flush=True)
    plus=integrate(to_lu,height,landscape,500)
    minus=integrate(to_de,height,landscape,500)
    transfer=plus-minus
    # Single transfer ledger guarantees equal/opposite updates; independent
    # integration below checks that this agrees with the actual new geometries.
    after=[before[0]+transfer,before[1]-transfer]
    direct=[integrate(new_lu,height,landscape,2000),integrate(new_de,height,landscape,2000)]
    residual=np.sum(after,axis=0)-np.sum(before,axis=0)
    def node(id,g,v,e):
        return dict(id=id,geometryArea=g.area,area=v[0],heightIntegral=v[1],landscapeIntegral=v[2],
                    meanHeight=v[1]/v[0],meanLandscape=v[2]/v[0],quadratureRefinementDifference=e.tolist(),
                    areaUnit='projected m²',heightIntegralUnit='m × projected m²')
    checks=dict(fixedEndpoints=True,simpleCurve=curve.is_simple,insideUnion=mainland.buffer(.01).covers(curve),
                twoMainlandFaces=True,overlapArea=new_lu.intersection(new_de).area,
                unionSymmetricDifferenceArea=new_lu.union(new_de).symmetric_difference(union).area,
                immutableExteriorDifferenceLength=new_lu.union(new_de).boundary.symmetric_difference(union.boundary).length,
                conservativeLedgerResidual=residual.tolist(),independentIntegrationResidual=[(direct[i]-after[i]).tolist() for i in range(2)])
    event=dict(type='repartition-two-faces',schemaVersion=1,algorithm='conditioned-field-A*-multiscale-refinement-quadratic-rounding-v2',
               faceIDs=['LUX','DEU'],endpoints=data['endpoints'],endpointPolicy='fixed',query=dict(year=1900,scale=1400,conditions=config['weights']),
               routeSha256=hashlib.sha256((OUT/'route.json').read_bytes()).hexdigest(),
               fieldSha256={name:hashlib.sha256((OUT/(name+'.grid')).read_bytes()).hexdigest() for name in config['channels']},
               acceptedCurveSegments=segments,refinement=refinement,checks=checks,mode='validated reproducible preview; modern source data unchanged')
    result=dict(schemaVersion=1,status='validated-preview',crs='EPSG:3857',config=config,
                oldPath=data['oldPath'],oldSegments=data['oldSegments'],newPath=path,newSegments=segments,endpoints=data['endpoints'],
                beforeNodes=[node(id,g,v,e) for id,g,v,e in zip(('LUX','DEU'),(old_lu,old_de),before,errors)],
                afterNodes=[node(id,g,v,np.abs(direct[i]-v)) for i,(id,g,v) in enumerate(zip(('LUX','DEU'),(new_lu,new_de),after))],
                transferToLuxembourg=json_geom(to_lu),transferToGermany=json_geom(to_de),
                transferToLuxembourgValues=plus.tolist(),transferToGermanyValues=minus.tolist(),
                newFaces={'LUX':json_geom(new_lu),'DEU':json_geom(new_de)},oldFaces={'LUX':json_geom(old_lu),'DEU':json_geom(old_de)},
                checks=checks,solver=route['solver'],refinement=refinement,cost=route['cost'],expanded=route['expanded'],
                curveGeometricSamplingToleranceMetres=.25,
                integration='Constrained polygon triangulation, degree-two quadrature, 4km/2km refinement; transfer at 500m. Refinement differences are indicators, not certified error bounds. Units are EPSG:3857 projected area.',
                note='Experiment conditions favour river/admin/divide evidence; inferred border is a game preview, not a historical claim. Coarse source polygons define the immutable union.')
    (OUT/'result.json').write_text(json.dumps(result,ensure_ascii=False,separators=(',',':')),encoding='utf8')
    (OUT/'event.json').write_text(json.dumps(event,ensure_ascii=False,indent=2),encoding='utf8')
    # Lean UI metadata; the bulk evidence remains in provenance/continuous grids.
    preview=dict(config=config,oldPath=data['oldPath'],oldSegments=data['oldSegments'],endpoints=data['endpoints'],counts=data['counts'],
                 sourceSummary='OSM administrative levels 4/6/7/8 and rivers; DEM-derived drainage divides; low-confidence historical snapshots 1815/1900; Natural Earth DE/LU union',
                 unionOutline=json_geom(union.intersection(shapely.geometry.box(*config['bounds'])).boundary))
    (OUT/'preview.json').write_text(json.dumps(preview,ensure_ascii=False,separators=(',',':')),encoding='utf8')
    print('Validated two-face split; transfer projected km2',to_lu.area/1e6,to_de.area/1e6,'ledger residual',residual,flush=True)


if __name__=='__main__':main()
