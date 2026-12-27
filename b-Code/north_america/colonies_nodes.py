"""DATA-ATLANTIC-002. Node shared administrative contacts on a dated source graph."""
from collections import defaultdict
import numpy as np
import shapely as sh
from storage import boundary_field as bf, boundary_edit as ed, boundary_projection as bp
from storage.field_sources import DATA


def records(groups):
    result=[]
    for (a,b),xy in sorted(groups.items()):
        q=np.empty(len(xy),bf.ROLE_RAW)
        q['start'],q['end'],q['xy'],q['flags']=bf.day(a),bf.day(b),ed.coordinates(xy),1
        result.append(q)
    return np.concatenate(result)


def links(a,b):
    left=ed.lines(a['xy'])
    right=ed.lines(b['xy'])
    i,j=sh.STRtree(right).query(left,predicate='intersects')
    active=(a['start'][i]<b['end'][j])&(a['end'][i]>b['start'][j])
    if a is b:active&=i<j
    i,j=i[active],j[active]
    test=~sh.relate_pattern(left[i],right[j],'FF*F*****')
    i,j=i[test],j[test]
    return i,j,sh.intersection(left[i],right[j])


def parts(xy,points):
    nodes={tuple(xy[:2]),tuple(xy[2:]),*points}
    start=xy[:2]
    order=sorted(nodes,key=lambda p:np.linalg.norm(start-p))
    chain=bf.canonical(np.column_stack((order[:-1],order[1:])))
    # The source path and endpoints must be identical on every inherited edge.
    if len(order)>2 and (sh.distance(sh.LineString(xy.reshape(2,2)),sh.points(order)).max()>1e-7 or
            abs(sh.length(ed.lines(chain)).sum()-np.linalg.norm(xy[2:]-start))>1e-7):
        raise ValueError('Moved inherited edge')
    return chain


def coastline(bounds,ring_ids=None):
    # Ring coordinates are sequential. Carry the last vertex across blocks.
    from struct import unpack
    with (DATA/'边界场/exterior.bin').open('rb') as f:
        def count():
            return unpack('<I',f.read(4))[0]
        for ring in range(count()):
            remaining=count()
            prev=None
            while remaining:
                n=min(remaining,65536)
                block=np.frombuffer(f.read(n*16),'<f8').reshape(-1,2)
                if prev is not None:block=np.vstack([prev,block])
                prev=block[-1].copy()
                remaining-=n
                if len(block)<2:continue
                w,s,e,north=bounds
                if block[:,0].min()>e or block[:,0].max()<w:continue
                a,b=block[:-1],block[1:]
                low=np.minimum(a,b)
                high=np.maximum(a,b)
                mask=(low[:,0]<=e)&(low[:,1]<=north)&(high[:,0]>=w)&(high[:,1]>=s)
                if mask.any():
                    if ring_ids is not None:ring_ids.append(np.full(mask.sum(),ring,'i4'))
                    yield np.column_stack((a[mask],b[mask]))


def attach_shore(new):
    # The published coast is immutable. Clip the last fractional metre at
    # actual shore intersections of the selection lattice.
    xy=new['xy']
    g=ed.lines(xy)
    idx=sh.STRtree(g)
    indices=[]
    crossings=[]
    for block in coastline(bp_window(xy)):
        shore=ed.lines(block)
        j,i=idx.query(shore,predicate='intersects')
        if len(i):
            indices.extend(i)
            crossings.extend(sh.intersection(g[i],shore[j]))
    i=indices
    hits=np.asarray(crossings,dtype=object)
    if (sh.length(hits)>0).any():raise ValueError('Imported coast overlap')
    drop=set()
    for k,p in zip(i,hits):
        v=xy[k].reshape(2,2)
        pt=np.array(p.coords[0])
        d=np.linalg.norm(v-pt,axis=1)
        if d.min()>12:
            raise ValueError(('Coast crossing',xy[k],d))
        # Oblique hits may lie several metres along the same source edge.
        v[d.argmin()]=pt
        if np.all(v[0]==v[1]):drop.add(k)
    if drop:new=np.delete(new,sorted(drop))
    new['xy']=bf.canonical(new['xy'])
    print('Shore junctions',len(i),flush=True)
    return new


def bp_window(xy):
    pts=xy.reshape(-1,2)
    return (*(pts.min(0)-1),*(pts.max(0)+1))


def insert(draft,lines,*,coastal=True):
    new=records(lines)
    if coastal:new=attach_shore(new)
    bounds=bp_window(new['xy'])
    start,end=int(new['start'].min()),int(new['end'].max())
    old=draft.query(start,end,bounds)
    remaining=defaultdict(list)
    shared=defaultdict(list)
    cuts=defaultdict(list)
    nodes=defaultdict(set)
    def pinned(pt,ends):
        for endpoint in ends.reshape(2,2):
            if np.max(np.abs(endpoint-pt))<1e-7:return tuple(endpoint)
        return pt
    if not coastal:
        # Split the traced path at existing junctions before intersecting
        # grades. Rounded intersection coordinates need not be GEOS-collinear.
        newtree=sh.STRtree(ed.lines(new['xy']))
        outer=old['xy'].reshape(-1,2)
        i,j=newtree.query(sh.points(outer),predicate='dwithin',distance=1e-7)
        pins=defaultdict(set)
        for k,b in zip(i,j):
            a=k//2
            if new[b]['start']<old[a]['end'] and new[b]['end']>old[a]['start']:
                e=new[b]['xy']
                if np.min(np.linalg.norm(e.reshape(2,2)-outer[k],axis=1))>1e-7:
                    pins[b].add(tuple(outer[k]))
        traced=[]
        for k,r in enumerate(new):
            if k not in pins:traced.append(r)
            else:
                for xy in parts(r['xy'],pins[k]):
                    record=r.copy()
                    record['xy']=xy
                    traced.append(record)
        new=np.asarray(traced,dtype=bf.ROLE_RAW)
        prior=sh.STRtree(ed.lines(old['xy']))
        pts=new['xy'].reshape(-1,2)
        i,j=prior.query(sh.points(pts),predicate='dwithin',distance=1e-7)
        for k,b in zip(i,j):
            if new[k//2]['start']<old[b]['end'] and new[k//2]['end']>old[b]['start']:
                pts[k]=pinned(pts[k],old[b]['xy'])
    for u,v in ((new,new),(new,old)):
        i,j,points=links(u,v)
        for a,b,p in zip(i,j,points):
            if p.geom_type!='Point':
                lo=max(int(u[a]['start']),int(v[b]['start']))
                hi=min(int(u[a]['end']),int(v[b]['end']))
                if v is new:raise ValueError('Coincident administrative segments')
                shared[a].append((lo,hi))
                if v[b]['flags']&1:
                    for pt in p.coords:
                        if pt not in (tuple(v[b]['xy'][:2]),tuple(v[b]['xy'][2:])):
                            cuts[b].append((lo,hi,pt))
                    for segment in sh.get_parts(ed.lines(u[a]['xy'])[0].difference(p)):
                        if segment.length:remaining[lo,hi].append(sh.get_coordinates(segment).reshape(4))
                elif np.array_equal(u[a]['xy'],v[b]['xy']):
                    cuts[b].append((lo,hi,None))
                else:raise ValueError('Coincident partial control segment')
                continue
            pt=tuple(p.coords[0])
            if not coastal:
                pt=pinned(pinned(pt,u[a]['xy']),v[b]['xy'])
                for existing in nodes[a]:
                    if np.max(np.abs(np.subtract(pt,existing)))<1e-7:
                        pt=existing
                        break
            nodes[a].add(pt)
            if v is new:nodes[b].add(pt)
            elif pt not in (tuple(v[b]['xy'][:2]),tuple(v[b]['xy'][2:])):
                cuts[b].append((max(int(u[a]['start']),int(v[b]['start'])),
                                min(int(u[a]['end']),int(v[b]['end'])),pt))
    if not coastal:
        # A perpendicular foot on a double-precision segment can miss the
        # exact intersection predicate by one ulp. Split at the actual foot.
        pts=new['xy'].reshape(-1,2)
        i,j=prior.query(sh.points(pts),predicate='dwithin',distance=1e-7)
        for k,b in zip(i,j):
            a=k//2
            lo=max(int(new[a]['start']),int(old[b]['start']))
            hi=min(int(new[a]['end']),int(old[b]['end']))
            pt=tuple(pts[k])
            if lo<hi and pt not in (tuple(old[b]['xy'][:2]),tuple(old[b]['xy'][2:])):
                cuts[b].append((lo,hi,pt))
    edits=defaultdict(lambda:([],[]))
    changes=defaultdict(list)
    incoming=remaining
    for k,r in enumerate(new):
        a,b=int(r['start']),int(r['end'])
        for t,u in bf.subtract((a,b),shared[k]):
            incoming[t,u].extend(parts(r['xy'],nodes[k]) if k in nodes else [r['xy']])
    for k,spans in cuts.items():
        r=old[k]
        for a,b in bp.spans({day for x,y,_ in spans for day in (x,y)}):
            split=[pt for x,y,pt in spans if x<=a<y]
            if not split:continue
            role=int(r['flags'])
            prior,after=edits[a,b,role,3 if None in split else role]
            prior.append(r['xy'])
            after.extend(parts(r['xy'],[pt for pt in split if pt is not None]))
            changes[tuple(r['xy'])].append((a,b,role))
    # Materialize only the pages containing a dated junction.
    out=[]
    touched=0
    needles=ed.keys(np.asarray(list(changes)).reshape(-1,4))
    for page,rows in draft.select(start,end,bounds):
        idx=np.flatnonzero(np.isin(ed.keys(rows['xy']),needles)&ed.dated(rows,start,end,3))
        remove=[]
        rest=[]
        for i in idx:
            r=rows[i]
            periods=[(a,b) for a,b,m in changes[tuple(r['xy'])] if r['flags']==m and r['start']<=a<b<=r['end']]
            if not periods:continue
            remove.append(i)
            touched+=len(periods)
            for a,b in bf.subtract((r['start'],r['end']),periods):
                item=r.copy()
                item['start'],item['end']=a,b
                rest.append(item)
        if remove:draft.changed[page]=np.concatenate((np.delete(rows,remove),np.array(rest,dtype=bf.ROLE_RAW)))
    if touched!=sum(len(c) for c,_ in edits.values()):raise ValueError('Incomplete junction removal')
    jobs=[]
    reports=[]
    def add(a,b,m,c,n):
        affected=ed.coordinates(n)
        jobs.append((a,b,ed.coordinates(c),affected,m))
        reports.append(dict(start=ed.stamp(a),until=ed.stamp(b),bounds=list(map(float,bp_window(affected if len(affected) else np.asarray(c)))),
                            role=m,remove=len(c),add=len(n),administrative=True))
        part=np.empty(len(affected),bf.ROLE_RAW)
        part['xy'],part['start'],part['end'],part['flags']=affected,a,b,m
        out.append(part)
    for (a,b,m,role),(c,n) in sorted(edits.items()):
        if role==m:add(a,b,m,c,n)
        else:
            add(a,b,m,c,[])
            add(a,b,role,[],n)
    count=len(out)
    # A tracing can encounter an already split sequence of inherited edges.
    # Subtract their active periods after noding, when the keys are exact.
    existing=defaultdict(list)
    for block in [draft.query(start,end,bounds,1),*out]:
        for row in block[block['flags']&1!=0]:
            existing[tuple(row['xy'])].append((int(row['start']),int(row['end'])))
    fresh=defaultdict(list)
    for span,n in sorted(incoming.items()):
        for edge in n:
            key=tuple(edge)
            for period in bf.subtract(span,existing[key]):
                fresh[period].append(edge)
            existing[key].append(span)
    for (a,b),n in sorted(fresh.items()):add(a,b,1,[],n)
    revised=np.concatenate(out)
    draft.changed[len(draft.pages)]=revised
    draft.undo_stack=[({},r) for r in reports]
    seams=np.concatenate(out[count:])
    for v in (seams,draft.query(start,end,bounds)):
        i,j,hits=links(seams,v)
        same=(seams['xy'][i]==v['xy'][j]).all(axis=1)
        if v is seams or same.sum()!=len(seams):
            if len(i):
                bad=np.flatnonzero(np.bincount(i[same],minlength=len(seams))!=1)
                print('Intersection counts',len(i),int(same.sum()),len(seams),len(bad),seams[bad[:2]],flush=True)
                if (~same).any():
                    z=np.flatnonzero(~same)[0]
                    raise ValueError(('Unsplit contact',seams[i[z]],v[j[z]]))
                raise ValueError('Duplicate or missing contact')
        if (~same).any():
            k=np.flatnonzero(~same)[0]
            raise ValueError(('Unsplit junction',seams[i[k]],v[j[k]]))
    print('Verified graph',len(seams),'dated contacts,',touched,'inherited junctions',flush=True)
    return jobs,reports
