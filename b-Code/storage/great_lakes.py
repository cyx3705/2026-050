"""DATA-ROUTE-A. Rejoin the US states across the Great Lakes.

The three probes identify existing administrative cells, not water polygons.
The shore network is never an input. Survey coordinates select junctions of
the actual dated graph; only certified original points are used as terminals.
"""
from collections import defaultdict
import json
import hashlib
import struct
import numpy as np
import shapely as sh
from storage import boundary_field as bf, point_units as pu
from storage.field_sources import DATA, cache
from storage import modern_gaps as mg

def polygons(raw):
 m=struct.unpack_from('<I',raw,32)[0]
 parts=np.frombuffer(raw,dtype='<u4',count=6*m,offset=36).reshape(-1,6)[:,4:].astype(int)
 offset=36+24*m
 nrings=struct.unpack_from('<I',raw,offset)[0]
 sizes=np.frombuffer(raw,dtype='<u4',count=nrings,offset=offset+8)
 pts=np.frombuffer(raw,dtype='<f4',offset=offset+8+4*nrings).reshape(-1,2)
 cuts=np.r_[0,np.cumsum(sizes,dtype=np.int64)]
 return [sh.Polygon(pts[cuts[i]:cuts[i+1]],[pts[cuts[j]:cuts[j+1]]for j in range(i+1,i+k)])for i,k in parts]
def dated(row):
 return bf.day(row['start']),bf.day(row['until'])
def poly(g):
 if g.is_empty:return sh.Polygon()
 if not sh.is_valid(g):g=sh.make_valid(g)
 if g.geom_type in ('Polygon','MultiPolygon'):return g
 return sh.union_all([poly(e) for e in g.geoms if e.geom_type in ('Polygon','MultiPolygon','GeometryCollection')])
def modern_parts(job,files):
 v=json.loads((job/'modern-cert.json').read_bytes())
 handles={q:cache.point_object(files['内点政权场/'+q+'units.bin']).open('rb') for q in ('','world-')}
 for o,i,c,a,b,x,y,z in v:
  if a!=pu.WORLD or c not in ('mi','mn','wi','ny','oh','in','il','pa'):continue
  parts=[]
  for digest,(t,who,pos,n,*_)in z.items():
   f=handles['' if t&8 else 'world-']
   f.seek(pos);raw=f.read(n);assert hashlib.sha256(raw).hexdigest()==digest
   parts.extend(polygons(raw))
  yield c,sh.union_all([poly(x)for x in parts])
 for f in handles.values():f.close()
def historical_parts(key,files):
 m=mg.read('内点政权场/'+key+'.json')
 src=cache.point_object(files['内点政权场/'+m['segments']])
 with src.open('rb') as f:
  for c in m['chunks']:
   if c['fromYear']>=1900 or c['bounds'][0]>-60 or c['bounds'][2]<-110 or c['bounds'][1]>57 or c['bounds'][3]<27:continue
   f.seek(c['offset'])
   yield c,np.frombuffer(f.read(c['count']*32),'<f8').reshape(-1,4)
def askey(xy,dtype='<f8'):
 return np.ascontiguousarray(xy,dtype).view('V'+str(4*np.dtype(dtype).itemsize)).ravel()
def tips(arr):
 v,n=np.unique(arr.reshape(-1,2),axis=0,return_counts=True)
 return v[n==1]
def added_tips(a,q,hit,add=None):
 ls=a[~hit]
 orig=tips(np.vstack([a,q]))
 new=tips(np.vstack([ls,q]+([]if add is None else [add])))
 return new[~np.isin(new.view("V16").ravel(),orig.view("V16").ravel())]
from north_america import canada_water_preview as water
def lines(a):return sh.linestrings(a.reshape(-1,2,2))
def shore_graph(a,q):
 xy=np.vstack([a,q])
 polys=sh.get_parts(sh.polygonize(lines(xy)))
 tree=sh.STRtree(polys)
 labels=[]
 for x,y in [(-87,44.5),(-81.2,42.1),(-77.7,43.5)]:
  i,=tree.query(sh.Point(water.project(x,y)),predicate='within')
  labels.append(i)
 raw,i=sh.get_coordinates(sh.get_rings(polys[labels]),return_index=True);keep=i[:-1]==i[1:]
 faces=bf.canonical(np.column_stack([raw[:-1][keep],raw[1:][keep]]))
 return polys,labels,np.isin(askey(a),askey(faces))
# Source coordinates are survey search hints. Every output endpoint is
# taken from an existing administrative arc or the sovereign perimeter.
CONTACTS={
 'pa-oh':[(0,(-8963382,5157614))],'pa-ny':[(1,(-8879060,5201491))],
 'mi-oh':[(1,(-9293234,5120942))],'mi-in':[(0,(-9665296,5125133))],
 'in-il':[(0,(-9743133,5117390))],'il-wi':[(0,(-9773915,5234955))],
 'mi-wi':[(0,(-10065301,5871535)),(1,(-9750719,5636453))],
 'wi-mn':[(0,(-10260016,5896482))]}
def survey(v,a,q,hit):
 from shapely.ops import substring
 anchors=added_tips(a,q,hit)
 border=np.unique(q.reshape(-1,2),axis=0)
 records=[]
 for key,links in {**CONTACTS,'il-mi':[(-1,None)],'mi-mn':[(-1,None)]}.items():
  left,right=key.split('-')
  g=sh.line_merge(v[left].intersection(v[right]))
  for side,pt in links:
   if pt:
    anchor=anchors[np.linalg.norm(anchors-pt,axis=1).argmin()]
    if np.linalg.norm(anchor-pt)>100:raise ValueError('Unmatched historical endpoint '+key)
    step=g.project(sh.Point(anchor))
    arc=substring(g,0,step)if side==0 else substring(g,step,g.length)
    vertices=sh.get_coordinates(arc)
    vertices[-1 if side==0 else 0]=anchor
   else:vertices=sh.get_coordinates(g)
   if key in ('pa-ny','pa-oh','mi-mn','mi-oh'):
    k=min((0,-1),key=lambda j:np.linalg.norm(border-vertices[j],axis=1).min())
    delta=np.linalg.norm(border-vertices[k],axis=1)
    if delta.min()>1:raise ValueError('Unmatched national junction '+key)
    vertices[k]=border[delta.argmin()]
   records.append((key,vertices))
 return records
def segs(paths):
 return np.vstack([np.column_stack([v[:-1],v[1:]])for _,v in paths])
STARTS={'pa-oh':'1792-03-03','pa-ny':'1792-03-03','mi-oh':'1803-03-01','mi-in':'1816-12-11','in-il':'1816-12-11','il-wi':'1818-12-03','il-mi':'1818-12-03','mi-wi':'1837-01-26','mi-mn':'1837-01-26','wi-mn':'1848-05-29'}
def bridges_for(dt,b,hits,paths):
 candidates=tips(b[~hits])
 add=[]
 for c,x in paths:
  if dt<STARTS[c]:continue
  y=x.copy()
  if c=='mi-oh' and dt<'1833-02-18':k=0
  elif c=='wi-mn'and dt<'1858-05-11':k=-1
  else:k=None
  if k is not None:
   d=np.linalg.norm(candidates-y[k],axis=1)
   pt=candidates[d.argmin()]
   if c=='mi-oh':
    if d.min()>5000:
     previous=b[~hits].reshape(-1,2)
     delta=np.linalg.norm(previous-[-9298147,5120763],axis=1)
     if delta.min()>5:raise ValueError((dt,c,delta.min()))
     pt=previous[delta.argmin()]
    # Clip back the western tip before binding to the contemporary junction.
    y=y[np.r_[True,y[1:,0]>pt[0]]]
   elif d.min()>5000:raise ValueError((dt,c,d.min()))
   y[k]=pt
  add.append((c,y))
 return segs(add)if add else np.empty((0,4))
def windows(items):
 # Keep an overlap margin around the terminal survey nodes. Edges touching
 # the boundary of this window are retained unless they are themselves
 # certified duplicates.
 for c,e in items:
  if c['lod'] or c['untilDate']<='1787-12-12':continue
  z=bf.canonical(e)
  keep=(z[:,0]<-8340000)&(z[:,2]>-10390000)&(np.maximum(z[:,1],z[:,3])>4950000)&(np.minimum(z[:,1],z[:,3])<6250000)
  if keep.any():yield c['fromDate'],c['untilDate'],z[keep],c['iso']
def refine(old,border,new,remove):
 # Node survey intersections on both sides. Do not split the national
 # perimeter. Shared vertices are already anchored to that perimeter.
 keep=np.flatnonzero(~remove)
 tree=sh.STRtree(lines(old[keep]))
 w=lines(new)
 i,j=tree.query(w,predicate='crosses')
 if not len(i):return new,remove,0
 hits=sh.get_coordinates(sh.intersection(w[i],tree.geometries[j]))
 cut=defaultdict(list)
 for k,l,pt in zip(i,j,hits,strict=True):
  cut[int(k)].append(pt)
  cut[-1-int(keep[l])].append(pt)
 parts=[new[~np.isin(np.arange(len(new)),i)]]
 for k,xy in cut.items():
  p,q=(new[k] if k>=0 else old[-1-k]).reshape(2,2)
  if k<0:remove[-1-k]=True
  nodes=np.array([p]+sorted(xy,key=lambda u:np.linalg.norm(u-p))+[q])
  parts.append(bf.canonical(np.column_stack((nodes[:-1],nodes[1:]))))
 return np.concatenate(parts),remove,len(i)
def prune_tips(b,q,mask,w):
 # Prune only newly disconnected remnants of survey contours. A path
 # required by another state, by a frontier or by an original open end
 # remains in the graph.
 from collections import defaultdict
 baseline=defaultdict(int)
 for pt in b.reshape(-1,2).view('V16').ravel().tolist():baseline[pt]+=1
 fixed=defaultdict(int)
 for pt in np.vstack([q,w]).reshape(-1,2).view('V16').ravel().tolist():fixed[pt]+=1
 edges=defaultdict(set)
 pairs=b.reshape(-1,2).view('V16').reshape(-1,2).tolist()
 for i in np.flatnonzero(~mask):
  for pt in pairs[i]:edges[pt].add(i)
 pending=list(set(baseline)|set(fixed))
 failed=[]
 while pending:
  pt=pending.pop()
  if len(edges[pt])+fixed[pt]!=1:continue
  if fixed[pt]:
   if baseline[pt]:failed.append(pt)
   continue
  if baseline[pt]<2:continue
  i=next(iter(edges[pt]))
  mask[i]=True
  for z in pairs[i]:
   edges[z].remove(i)
   if z!=pt:pending.append(z)
 return mask,np.frombuffer(b''.join(failed),'<f8').reshape(-1,2)
def borders():
 from storage import boundary_edit as ed,boundary_links as bl
 groups=defaultdict(list)
 for a,b,xy in bl.protected(ed.active(),bf.day('1787-12-12'),bf.HISTORICAL_END,
                            (-10390000,4950000,-8340000,6250000)):
  groups[a,b].append(xy)
 for (a,b),rows in sorted(groups.items()):
  yield str(np.datetime64(a,'D')),str(np.datetime64(b,'D')),bf.canonical(np.vstack(rows)),None

def plan_cuts(paths,reference,files):
 admin=list(windows(historical_parts('region-field',files)))
 primary=list(borders())
 events=sorted({d for u,v,_,_ in admin+primary for d in (u,v)if '1787-12-12'<=d<='1900-01-01'}|set(STARTS.values()))
 def make(dt,items):
  return np.vstack([e for lo,hi,e,who in items if lo<=dt<hi])
 cache0={}
 for dt,until in zip(events,events[1:]):
  all_active=tuple(i for i,(lo,hi,e,who) in enumerate(admin+primary) if lo<=dt<hi)
  token=all_active,tuple(k for k,v in STARTS.items()if dt>=v)
  if token not in cache0:
   b=make(dt,admin)
   q=make(dt,primary)
   owner=np.concatenate([np.full(len(e),who=='USA')for lo,hi,e,who in admin if lo<=dt<hi])
   hit=np.isin(askey(b),reference)&owner
   w=bridges_for(dt,b,hit,paths)
   noded,mask,count=refine(b,q,w,hit.copy())
   dropped,tips0=prune_tips(b,q,mask,noded)
   other=(~owner&dropped).sum()
   if other:raise ValueError(('foreign',dt,other))
   cache0[token]=b[dropped],noded,tips0,count
  yield dt,until,*cache0[token]
from collections import defaultdict
def full_check(job,files):
 dt='1899-12-01'
 p=[(c,e)for c,e in historical_parts('region-field',files)if not c['lod'] and c['fromDate']<=dt<c['untilDate']]
 a=bf.canonical(np.vstack([e for m,e in p]))
 q=bf.canonical(np.vstack([e for lo,hi,e,_ in borders() if lo<=dt<hi]))
 _,_,h=shore_graph(a,q)
 paths=survey(dict(modern_parts(job,files)),a,q,h)
 seen=set();res=[];pairs=[]
 admin=list(windows(historical_parts("region-field",files)))
 primary=list(borders())
 for start,end,remove,add,bad,n in plan_cuts(paths,askey(a[h]),files):
  dt=start
  b=np.vstack([e for lo,hi,e,who in admin if lo<=dt<hi])
  border=np.vstack([e for lo,hi,e,who in primary if lo<=dt<hi])
  hit=np.isin(askey(b),askey(remove))
  arr=np.vstack([b[~hit],border,add])
  x=sh.STRtree(lines(arr))
  u,j=x.query(lines(add),predicate='crosses')
  touch=x.query(lines(add),predicate='overlaps')
  # Differential census for hanging links, including national endpoints.
  pts=tips(arr)
  prior=tips(np.vstack([b,border]))
  dangling=pts[~np.isin(pts.view('V16').ravel(),prior.view('V16').ravel())]
  key=len(u),len(touch[0]),len(dangling),len(bad)
  if key not in seen:
   print(start,key,dangling[:3].tolist(),arr[j[:1]].tolist(),flush=True)
   seen.add(key)
  res.append([start,end,len(remove),len(add),n,*key])
  pairs.append((start,end,remove,add))
 print('total',len(res),len(seen),res[-1])
 if any(any(row[-4:]) for row in res):raise ValueError('Great Lakes topology regression')
 return res,pairs
def split_overlaps(xy,cut,eps=1e-5):
 # Find and subtract exactly the collinear subintervals, irrespective of
 # noding or direction, never a nearest-line buffer.
 a=xy[:,:2];b=xy[:,2:]
 idx,j=sh.STRtree(lines(cut)).query(lines(xy),predicate='dwithin',distance=eps)
 axis=b[idx]-a[idx]
 l=np.linalg.norm(axis,axis=1)
 e=axis/l[:,None]
 t=cut[j].reshape(-1,2,2)-a[idx,None,:]
 normal=e[:,[1,0]]*[-1.,1.]
 offset=(normal[:,None,:]*t).sum(axis=2)
 proj=(e[:,None,:]*t).sum(axis=2)
 lo=np.maximum(proj.min(1),0)
 hi=np.minimum(proj.max(1),l)
 hit=(np.max(np.abs(offset),axis=1)<=eps)&(hi-lo>eps)
 return idx[hit],j[hit],lo[hit],hi[hit]
def subtract_lines(history, removed, tol=1e-5):
    """Subtract spatial and calendar intersections, with no buffering."""
    x=history['xy']
    local=(x[:,0]<-8300000)&(x[:,2]>-10400000)&(np.maximum(x[:,1],x[:,3])>4900000)&(np.minimum(x[:,1],x[:,3])<6300000)
    ids=np.flatnonzero(local)
    i,j,lo,hi=split_overlaps(x[ids],removed['xy'],tol)
    dates=defaultdict(list)
    area=np.zeros(len(removed))
    for k,m,p,q in zip(ids[i],j,lo,hi):
        a=max(history[k]['start'],removed[m]['start'])
        b=min(history[k]['end'],removed[m]['end'])
        if a>=b:continue
        dates[k].append((a,b,p,q))
        area[m]+=(b-a)*(q-p)
    length=np.linalg.norm(removed['xy'][:,:2]-removed['xy'][:,2:],axis=1)
    err=area/(removed['end']-removed['start'])-length
    missing=np.flatnonzero(abs(err)>tol)
    if len(missing):
        raise ValueError(('Missing time or length',len(missing),removed[missing[0]],err[missing[0]]))
    rows=[]
    for k,hits in dates.items():
        p,q=x[k].reshape(2,2)
        length=np.linalg.norm(q-p)
        def pos(t):
            if t<tol:return p
            if t>length-tol:return q
            return p+(q-p)*(t/length)
        limits=sorted({d for a,b,_,_ in hits for d in (a,b)}|{history[k]['start'],history[k]['end']})
        for a,b in zip(limits,limits[1:]):
            cursor=0.
            for low,high in sorted((c,d)for s,t,c,d in hits if s<=a<t):
                if low-cursor>tol:rows.append(([*pos(cursor),*pos(low)],a,b))
                cursor=max(cursor,high)
            if length-cursor>tol:rows.append(([*pos(cursor),*q],a,b))
    return np.concatenate((np.delete(history,list(dates)),np.array(rows,dtype=bf.RAW)))

def stitch(history, removed, added, protected):
    """Node affected primary edges, discard only disjoint spur fragments.
    No operation on one survey window may change another window.
    """
    network=subtract_lines(history,removed)
    def local(r):
        x=r['xy']
        return ((x[:,0]<-8340000)&(x[:,2]>-10390000)&(np.maximum(x[:,1],x[:,3])>4950000)
            &(np.minimum(x[:,1],x[:,3])<6250000)&(r['end']>removed['start'].min()))
    def at(r,d):return r['xy'][(r['start']<=d)&(d<r['end'])]
    district=local(network)
    new=network[district]
    old=history[local(history)]
    bounds=np.unique(np.concatenate([r[k] for r in (new,added,old,protected) for k in ('start','end')]))
    bounds=bounds[(bounds>=removed['start'].min())&(bounds<=bf.HISTORICAL_END)]
    previous=new[new['start']<bounds[0]].copy()
    previous['end']=bounds[0]
    result=[network[~district],previous]
    audit=[]
    for lo,hi in zip(bounds,bounds[1:]):
        base=at(old,lo)
        extras=at(added,lo)
        current=np.vstack([at(new,lo),extras])
        orig=tips(base)
        tree=sh.STRtree(lines(current))
        stamps=tips(current)
        not_before=~np.isin(stamps.view('V16').ravel(),orig.view('V16').ravel())
        terminals=stamps[not_before]
        if len(terminals):
            pt,idx=tree.query(sh.points(terminals),predicate='dwithin',distance=1e-6)
            affected=defaultdict(list)
            for t,k in zip(pt,idx):
                p,q=current[k].reshape(2,2)
                if not np.array_equal(p,terminals[t]) and not np.array_equal(q,terminals[t]):
                    affected[k].append(terminals[t])
            pieces=[]
            for k,pts in affected.items():
                p,q=current[k].reshape(2,2)
                seq=np.array([p]+sorted(pts,key=lambda u:np.linalg.norm(u-p))+[q])
                pieces.extend(np.column_stack([seq[:-1],seq[1:]]))
            if pieces:current=np.vstack([np.delete(current,list(affected),axis=0),pieces])
        lost=[]
        while True:
            pts=tips(current)
            extra=pts[~np.isin(pts.view('V16').ravel(),orig.view('V16').ravel())]
            if not len(extra):break
            keep=~np.isin(current.reshape(-1,2).view('V16'),extra.view('V16')).reshape(-1,2).any(1)
            lost.extend(current[~keep])
            current=current[keep]
        erased=np.vstack([at(removed,lo),np.array(lost).reshape(-1,4)])
        if len(split_overlaps(erased,at(protected,lo))[0]):
            raise ValueError(('Lost national border',lo))
        if len(lost) and len(split_overlaps(np.array(lost),extras)[0]):
            raise ValueError(('Lost administrative link',lo))
        tree=sh.STRtree(lines(current))
        for mode in ('crosses','overlaps'):
            i,j=tree.query(lines(extras),predicate=mode)
            if len(i):raise ValueError((mode,lo,len(i)))
        out=np.empty(len(current),bf.RAW)
        out['xy']=current;out['start']=lo;out['end']=hi
        audit.append([int(lo),int(hi),len(base),len(out),len(lost)])
        result.append(out)
    return bf.expand_periods(bf.compact(np.concatenate(result))[0]),audit
def day_text(t):
    return str(np.datetime64('1970-01-01')+np.timedelta64(int(t),'D'))


def revise_administration(work,files,removed,added):
    """Rebuild early state lines at both LODs. Untouched chunks are copied
    by digest and byte range. The sovereign layer is never opened for write."""
    from storage.field_store import filehash
    from storage.point_names import encode
    target=work/'release/内点政权场'
    target.mkdir(exist_ok=True,parents=True)
    index=mg.read('内点政权场/region-field.json')
    binary=index['segments']
    current=cache.point_object(files['内点政权场/'+binary])
    if filehash(current)!=index['segmentSha256']:raise ValueError('Corrupt administrative input')
    # All terminals to remove are certified on full-resolution chunks.
    # Re-emit only touched early chunks with identical geometry at both LODs.
    groups=defaultdict(list)
    for k,r in zip(askey(removed['xy']).tolist(),removed):
        groups[k].append((int(r['start']),int(r['end'])))
    chunks=[]
    consumed=defaultdict(list)
    def affected(c):
        return c['fromYear']<1900 and c['iso']=='USA' and c['untilDate']>'1787-12-12'
    def page(c,xy,lo,hi):
        if not len(xy):return
        coords=xy.reshape(-1,2)/6378137.
        coords[:,1]=np.arctan(np.sinh(coords[:,1]))
        bounds=np.degrees([*coords.min(0),*coords.max(0)]).tolist()
        head=dict(c,offset=dst.tell(),count=len(xy),bounds=bounds,
                  fromDate=day_text(lo),untilDate=day_text(hi),
                  fromYear=int(day_text(lo)[:4]),toYear=int(day_text(hi-1)[:4]))
        dst.write(xy.astype('<f8').tobytes())
        chunks.extend([dict(head,lod=n)for n in (0,1)])
    with current.open('rb') as src,(target/binary).open('wb') as dst:
        copies={}
        for c in index['chunks']:
            if affected(c):continue
            key=c['offset'],c['count']*32
            if key not in copies:
                copies[key]=dst.tell()
                src.seek(key[0])
                buf=src.read(key[1])
                if len(buf)!=key[1]:raise ValueError(key)
                dst.write(buf)
            chunks.append(dict(c,offset=copies[key]))
        for c in index['chunks']:
            if not affected(c) or c['lod']:continue
            src.seek(c['offset'])
            xy=np.frombuffer(src.read(c['count']*32),'<f8').reshape(-1,4)
            intervals=defaultdict(list)
            low,high=bf.interval(c)
            keys=askey(bf.canonical(xy)).tolist()
            if len(keys)!=len(xy):raise ValueError('Zero length administrative segment')
            for i,key in enumerate(keys):
                changes=groups.get(key,[])
                for a,b in changes:
                    if low<b and high>a:consumed[key].append((max(low,a),min(high,b)))
                for span in bf.subtract((low,high),bf.merged(changes)):
                    intervals[span].append(i)
            for (s,t),ids in intervals.items():page(c,xy[ids],s,t)
        for key,dates in groups.items():
            if list(bf.merged(dates))!=list(bf.merged(consumed[key])):raise ValueError('Stale lake delta')
        for s,t in sorted(set(zip(added['start'].tolist(),added['end'].tolist()))):
            edges=added['xy'][(added['start']==s)&(added['end']==t)]
            page(dict(iso='USA',early=False,level=1),edges,s,t)
    index.update(chunks=chunks,segmentSha256=filehash(target/binary))
    (target/'region-field.json').write_bytes(encode(index))
    return len(chunks),index['segmentSha256']
