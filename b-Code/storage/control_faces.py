"""DATA-ROUTE-A. Compile control faces from a dated role graph and a pinned
survey. Only an interior sample queries the old triangles. Geometry and area
come from the noded parent perimeter and the two roles of the new graph.
"""
import collections
import hashlib
import json
import struct
import numpy as np
import shapely as sh
from storage import boundary_field as bf
from storage.field_sources import DATA, cache
from storage import great_lakes as gl, flatten_partitions as fp
from collections import defaultdict
from functools import lru_cache
from scipy.spatial import cKDTree


def split_shape(parts,cuts):
 # Break rings at the actual junctions. Node only components touched by
 # an interior survey. All other islands are inherited whole.
 q=gl.lines(cuts)
 st=sh.STRtree(q)
 active=defaultdict(set)
 if len(q):
  whole=np.array(parts,object)
  u,j=st.query(whole)
  sh.prepare(whole[np.unique(u)])
  keep=sh.intersects(whole[u],q[j])
  u,j=u[keep],j[keep]
  for a,b in zip(u.tolist(),j.tolist()):active[a].add(b)
 untouched=np.delete(np.asarray(parts,dtype=object),list(active))
 faces=list(untouched[~sh.is_empty(untouched)])
 for i in sorted(active):
  part=parts[i]
  if part.is_empty:continue
  if i not in active:
   faces.append(part)
   continue
  paths=q[sorted(active[i])]
  g=sh.make_valid(part,method='structure',keep_collapsed=False) if not sh.is_valid(part) else part
  env=sh.get_rings(sh.get_parts(g))
  if not len(env):continue
  # Connect projections to the precise exterior at a contour vertex.
  raw=sh.get_coordinates(paths)
  v,n=np.unique(raw,axis=0,return_counts=True)
  tips=v[n==1]
  if len(tips):
   coords,ix=sh.get_coordinates(env,return_index=True)
   segs=sh.linestrings(np.stack((coords[:-1],coords[1:]),axis=1)[ix[1:]==ix[:-1]])
   nn=sh.STRtree(segs)
   sample=sh.points(tips)
   nearest=nn.nearest(sample)
   link=sh.shortest_line(sample,segs[nearest])
   ds=sh.length(link)
   # Extend the virtual node past the survey contour by 1 cm. Only the
   # segment inside the owner survives polygonization.
   raw=sh.get_coordinates(paths).reshape(-1,2,2)
   a,b=np.unique(raw.reshape(-1,2),axis=0,return_index=True)
   ix=b[n==1]
   ends=raw.reshape(-1,2)[ix^1]
   direction=tips-ends
   length=np.linalg.norm(direction,axis=1)
   delta=direction/np.maximum(length[:,None],1e-5)
   pick=ds<.01
   if pick.any():
    extra=sh.linestrings(np.stack((tips[pick],tips[pick]+delta[pick]*.02),axis=1))
    paths=np.r_[paths,extra]
   pick=(ds>=.01)&(ds<700)
   if pick.any():
    conn=sh.get_coordinates(link[pick]).reshape(-1,2,2)
    conn[:,1]+=(conn[:,1]-conn[:,0])*.001
    paths=np.r_[paths,sh.linestrings(conn)]
  try:contour=sh.node(sh.multilinestrings(np.r_[env,paths]))
  except sh.errors.GEOSException:contour=sh.union_all(np.r_[env,paths],grid_size=.0001)
  polys=sh.get_parts(sh.polygonize(sh.get_parts(contour)))
  sh.prepare(g)
  inside=sh.contains(g,sh.point_on_surface(polys))
  kept=polys[inside]
  expected=g.area
  actual=sh.area(kept).sum()
  if abs(expected-actual)>max(1,expected*1e-9,sh.length(g)*.0002):raise ValueError(('area',expected,actual))
  faces.extend(kept)
 return np.array(faces,dtype=object)

def triangle_union(t):
 tris=sh.polygons(t)
 good=tris[sh.area(tris)>0]
 if not len(good):raise ValueError('No positive source triangle')
 try:
  combined=sh.coverage_union_all(good)
  if combined.is_valid and abs(combined.area-sh.area(good).sum())<combined.area*1e-10:return combined
 except sh.errors.GEOSException:pass
 return sh.union_all(good)

def coast_test(pts):
 idx=np.argsort(pts[:,1]);xx,yy=pts[idx].T
 parity=np.zeros(len(idx),np.uint32)
 ext=(DATA/'边界场/exterior.bin').read_bytes()
 pos=4
 for _ in range(struct.unpack_from('<I',ext)[0]):
  n,=struct.unpack_from('<I',ext,pos)
  x,y=np.frombuffer(ext,'<f8',2*n,pos+4).reshape(-1,2).T
  pos+=4+n*16
  if n<4 or x.min()>xx.max()or x.max()<xx.min() or y.min()>yy.max() or y.max()<yy.min():continue
  for a in range(0,n-1,300000):
   b=min(n,a+300001)
   ids=np.searchsorted(yy,y[a:b],'left')
   bot=np.minimum(ids[:-1],ids[1:])
   counts=np.abs(np.diff(ids))
   k=np.repeat(np.arange(a,b-1),counts)
   if not len(k):continue
   j=np.repeat(bot-np.cumsum(counts)+counts,counts)+np.arange(len(k))
   xe=x[k]+(yy[j]-y[k])*(x[k+1]-x[k])/(y[k+1]-y[k])
   parity+=np.bincount(j[xx[j]<xe],minlength=len(idx)).astype(np.uint32)
 return (parity[np.argsort(idx)]%2).astype(bool)

from storage import great_lakes as gl
def reduce_contacts(work):
    from collections import defaultdict
    from storage import boundary_field as bf
    p=np.fromfile(work/'contact.raw',bf.ROLE_RAW)
    h=np.fromfile(work/'history.raw',bf.RAW)
    def overlaps(a,b,same):
        i,j,lo,hi=gl.split_overlaps(a['xy'],b['xy'])
        use=(a['start'][i]<b['end'][j])&(b['start'][j]<a['end'][i])
        if same:use&=(i<j)
        return i[use],j[use],lo[use],hi[use]
    def trim(p,ref,same):
        i,j,lo,hi=overlaps(p,ref,same)
        clips=defaultdict(list)
        for a,b,x,y in zip(i,j,lo,hi):
            clips[a].append((max(p['start'][a],ref['start'][b]),min(p['end'][a],ref['end'][b]),x,y))
        if not clips:return p
        keep=[]
        for k,cuts in clips.items():
            r=p[k]
            a,b=r['xy'].reshape(2,2)
            length=np.linalg.norm(a-b)
            axis=(b-a)/length
            dates=sorted({r['start'],r['end']}|{d for x,y,*_ in cuts for d in [x,y]})
            for s,t in zip(dates,dates[1:]):
                spans=sorted((x,y)for l,h,x,y in cuts if l<=s<h)
                edge=0
                for x,y in spans+[(length,length)]:
                    if x-edge>1e-5:keep.append((np.r_[a+edge*axis,a+x*axis],s,t,2))
                    edge=max(edge,y)
        return np.concatenate([np.delete(p,list(clips)),np.array(keep,dtype=bf.ROLE_RAW)])
    p=trim(p,h,False)
    p=trim(p,p,True)
    p=bf.expand_periods(bf.compact(p)[0])
    if len(overlaps(p,p,True)[0]) or len(overlaps(p,h,False)[0]):raise ValueError('Unresolved shared arc')
    p.tofile(work/'nonduplicate.raw')
    print('nonduplicate',len(p))

from scipy.spatial import cKDTree
def joint_edges(work):
 p=np.fromfile(work/'nonduplicate.raw',bf.ROLE_RAW)
 points,index=np.unique(p['xy'].reshape(-1,2),axis=0,return_inverse=True)
 pairs=cKDTree(points).query_pairs(.000001,output_type='ndarray')
 refs=np.arange(len(points))
 for i,j in pairs:
  refs[max(i,j)]=min(refs[i],refs[j])
 while not np.array_equal(refs,refs[refs]):refs=refs[refs]
 out=points[refs[index]].reshape(-1,4)
 ds=np.max(np.abs(p['xy']-out))
 if ds>1e-5:raise ValueError('Excess joint shift')
 p['xy']=out
 keep=np.any(out[:,:2]!=out[:,2:],axis=1)
 raw=bf.expand_periods(bf.compact(p[keep])[0])
 print('joints',len(pairs),ds,len(raw),flush=True)
 raw.tofile(work/'welded.raw')


def project(work, parent, owners, *, rank=0, workers=1):
    if not 0 <= rank < workers:
        raise ValueError('Invalid work partition')
    work = cache.require_workspace(work)
    job = work.parent
    files = fp.pinned(DATA, parent)
    plan = fp.read(DATA / '内点政权场/composition.json')
    pol = fp.read(DATA / '政权归属场/points.json')['polities']
    shapes = cache.point_object(plan['history']['binSha256'])
    p = np.fromfile(work/'interior-v3.raw',bf.ROLE_RAW)
    h = np.fromfile(work/'history.raw',bf.RAW)
    def dated(row):
        return bf.day(row['start']),bf.day(row['until'])
    def read_shape(r):
     with shapes.open('rb') as file:
      file.seek(r['byteOffset'])
      raw=file.read(r['byteLength'])
     m=struct.unpack_from('<I',raw,32)[0]
     parts=np.frombuffer(raw,dtype='<u4',count=6*m,offset=36).reshape(-1,6)[:,4:]
     offset=36+24*m
     nrings=struct.unpack_from('<I',raw,offset)[0]
     sizes=np.frombuffer(raw,dtype='<u4',count=nrings,offset=offset+8)
     xy=np.frombuffer(raw,dtype='<f4',offset=offset+8+4*nrings).reshape(-1,2)
     return parts,sizes,xy
    def parts_for(r):
     p,n,x=read_shape(r)
     cuts=np.r_[0,np.cumsum(n,dtype=np.int64)]
     assert cuts[-1]==len(x)
     return [sh.Polygon(x[cuts[i]:cuts[i+1]],[x[cuts[j]:cuts[j+1]]for j in range(i+1,i+k)])for i,k in p.astype(int)]
    from base64 import b64decode
    def meshes():
     for path in sorted(files):
      if not path.startswith('政权分区场/polity-'):continue
      src=json.loads(fp.survey_bytes(path,files))
      idx=next(i for i,p in enumerate(pol)if p['id']==src['owner'])
      yield idx,src
    def sources(src):
     raw=b64decode(src['vertices'])
     assert hashlib.sha256(raw).hexdigest()==src['sha256']
     vertices=np.frombuffer(raw,'<f4').reshape(-1,2).astype('f8')+src['origin']
     for span in src['spans']:
      yield vertices[span['first']:span['first']+span['count']].reshape(-1,3,2)

    def rows_for(idx):
     return json.loads((job/(f'bands-{idx}' if idx in (33,38) else f'history-{idx}')/'result.json').read_bytes())
    def paint_rebuild(idx,src):
     dest=work/'verified-controls'/str(idx);dest.mkdir(exist_ok=True,parents=True)
     # Only genuine owner intersections may contribute a layer.
     r0=rows_for(idx)
     byshape=defaultdict(list)
     for r in r0:
      if r['area']>0:byshape[r['shape']].append(r)
     meta={r['byteOffset']:r for r in plan['history']['records']if r['polityIndex']==idx}
     triangles=list(sources(src))
     @lru_cache(1024)
     def original(j):
      g=triangle_union(triangles[j])
      sh.prepare(g)
      return g
     groups=defaultdict(list);wires={}
     for offset,refs in byshape.items():
      active=defaultdict(dict)
      for r in refs:
       a,b=dated(r)
       active[a,b][r['span']]=r['area']
      for (lo,hi),record in active.items():
       changes=sorted({t for t in np.unique(np.r_[p['start'],p['end'],h['start'],h['end']])if lo<t<hi}|{lo,hi})
       for t,u in zip(changes,changes[1:]):
        v=p['xy'][(p['start']<=t)&(t<p['end'])]
        v=np.vstack((v,h['xy'][(h['start']<=t)&(h['end']>t)]))
        box=meta[offset]['bounds']
        v=v[(v[:,0]<=box[2])&(v[:,2]>=box[0])&(np.minimum(v[:,1],v[:,3])<=box[3])&(np.maximum(v[:,1],v[:,3])>=box[1])]
        wires[hashlib.sha256(v.tobytes()).hexdigest()]=v
        groups[offset,hashlib.sha256(v.tobytes()).hexdigest()].append((int(t),int(u),record))
     print('start',idx,len(groups),flush=True)
     for k,((offset,wire),windows)in enumerate(groups.items()):
      if k%workers!=rank:continue
      target=dest/(str(k)+'.json')
      if target.is_file():
       cached=fp.read(target)
       if cached['offset']!=offset or cached['roleDigest']!=wire:
        raise ValueError("Obsolete control graph")
       continue
      parts=parts_for(meta[offset])
      cuts=wires[wire];wire=cuts.tobytes()
      faces=split_shape(parts,cuts)
      dots=sh.point_on_surface(faces)
      ok=sh.contains(faces,dots)
      if not ok.all():
       assert sh.area(faces[~ok]).sum()<1
       faces=faces[ok];dots=dots[ok]
      xy=sh.get_coordinates(dots)
      areas=sh.area(faces)
      water=np.asarray([r[:2] for r in fp.read(work/'sea-controls.json')],dtype='<f8')
      sea=np.isin(xy.copy().view('V16').ravel(),water.view('V16').ravel())
      if sea.any():
       for g in faces[sea]:
        payload=sh.to_wkb(g)
        loc=dest/(hashlib.sha256(payload).hexdigest()+'.sea')
        if not loc.exists():loc.write_bytes(payload)
       faces=faces[~sea]
       areas=areas[~sea]
       xy=xy[~sea]
      results=[];probes={}
      for j in sorted({j for _,_,w in windows for j in w}):
       mask=original(j)
       take=np.flatnonzero(sh.contains_xy(mask,*xy.T))
       spans=[[a,b,w[j]] for a,b,w in windows if j in w]
       results.append([j,spans,float(areas[take].sum()),len(take)])
       if not len(take):raise ValueError(('No class',idx,j,k,spans))
       selected=faces[take]
       digest=hashlib.sha256(sh.get_coordinates(selected).tobytes()+sh.get_num_coordinates(selected).tobytes()).hexdigest()
       header=dest/(digest+'.mesh')
       if header.exists():
        row=json.loads(header.read_bytes())
       else:
        picks,area,body=fp.triangles(selected,src['origin'])
        point=np.column_stack((picks,area)).astype('<f8').tobytes()
        row=dict(area=area.sum(),points=hashlib.sha256(point).hexdigest(),mesh=hashlib.sha256(body).hexdigest())
        for tag,binary in [('mesh',body),('points',point)]:
         path=dest/row[tag]
         if not path.exists():
          tmp=path.with_suffix('.'+str(rank))
          tmp.write_bytes(binary)
          tmp.replace(path)
        tmp=header.with_suffix('.tmp'+str(rank))
        fp.put(tmp,row);tmp.replace(header)
       probes[j]=dict(row,ref=digest)
      fp.put(target,dict(offset=offset,roleDigest=hashlib.sha256(wire).hexdigest(),classes=results,meshes=probes))
      if k%5==rank:print('group',idx,k,len(groups),flush=True)
     print('done',idx,flush=True)
    def controls(owners):
     with cache.job_lease('route-a-paint-faces'),cache.write_space(600000000):
      for idx,src in meshes():
       if idx in owners:paint_rebuild(idx,src)

    controls(owners)
    fp.pinned(DATA,parent)
