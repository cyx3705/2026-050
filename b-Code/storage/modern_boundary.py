"""DATA-080. Offline cutting and dated endpoint connections to the ocean rings."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import islice
import json

import numpy as np
import shapely as sh
from scipy.spatial import cKDTree

from storage import boundary_field as b


def pages(source,meta):
    digest=sha256()
    with (source/'edges.bin').open('rb') as fp:
        for p in meta['pages']:
            if fp.tell()!=p['offset']:
                raise ValueError('Boundary page offset')
            blob=fp.read(p['size'])
            digest.update(blob)
            yield p,blob
        if fp.read(1) or digest.hexdigest()!=meta['sha256']:
            raise ValueError('Boundary checksum')


def batches(pool,fn,items):
    while group:=list(islice(items,12)):
        yield from pool.map(fn,group)

START,END=b.day('1900-01-01'),b.day('2001-01-01')


MAX_REACH=3000.  # projected metres; keep enough context for every approach
EPS=1e-8


def coastal_rows(source,meta,land,workers=6):
    def collect(pair):
        p,blob=pair
        xy,ends,times=b.verify_page(blob,p)
        state=land.classify(xy)
        wet=state==3
        mask=state!=0
        mask &= np.logical_or.reduceat((times[:,0]<END)&(times[:,1]>START),np.r_[0,ends[:-1]].astype(int))
        sizes=np.diff(np.r_[0,ends])
        return np.flatnonzero(mask),xy[mask],sizes[mask],times[np.repeat(mask,sizes)],wet[mask]
    with ThreadPoolExecutor(workers) as pool:
        rows=[]
        for i,row in enumerate(batches(pool,collect,pages(source,meta))):
            rows.append(row)
            if i%250==0:
                print('Boundary pages',i,len(meta['pages']),flush=True)
    ids,xy,sizes,times,wet=zip(*rows)
    return ids,np.vstack(xy),np.concatenate(sizes),np.vstack(times),np.concatenate(wet)


def split_at_ocean(xy,wet,coast,land):
    """Return the surviving land pieces, source IDs and new exterior junctions.
    Crossing an inlet can yield several land portions of a single input edge.
    An inland lake is never part of the ocean-face index.
    """
    # Normalise differing evaluation orders of the same projection at a
    # shared node. This is a sub-micrometre test, not a spatial gap filler.
    xy=xy.copy()
    vertices=cKDTree(coast[:,:2])
    points=xy.reshape(-1,2)
    dist,nearest=vertices.query(points,distance_upper_bound=1.e-6,workers=5)
    near=dist<1.e-6
    points[near]=coast[nearest[near],:2]
    del vertices,dist,nearest
    shores=sh.linestrings(coast.reshape(-1,2,2))
    index=sh.STRtree(shores)
    rows=[];sources=[];locks=[]
    for start in range(0,len(xy),65536):
        part=xy[start:start+65536]
        lines=sh.linestrings(part.reshape(-1,2,2))
        a,j=index.query(lines,predicate='intersects')
        valid=~wet[start:start+len(part)]
        valid[a]=False
        rows.append(part[valid])
        sources.append(start+np.flatnonzero(valid))
        if not len(a):continue
        intersections=sh.intersection(lines[a],shores[j])
        hits,k=sh.get_coordinates(intersections,return_index=True)
        which=a[k]
        edge=j[k]
        at=np.unique(a)
        # Order the cuts along each original, canonically directed line.
        ids=np.r_[at,which,at]
        pts=np.vstack((part[at,:2],hits,part[at,2:]))
        sort=np.lexsort((pts[:,1],pts[:,0],ids))
        pts=pts[sort]; ids=ids[sort]
        good=(ids[:-1]==ids[1:])&(np.linalg.norm(np.diff(pts,axis=0),axis=1)>EPS)
        cut=np.column_stack((pts[:-1][good],pts[1:][good]))
        parent=ids[:-1][good]
        mid=(cut[:,:2]+cut[:,2:])*.5
        keep=land.classify(cut)!=3
        # Remove shared runs of the exterior, including collinear overlaps
        # where rounding can classify a midpoint on the landward side.
        if sh.get_dimensions(intersections).max(initial=0)>0:
            i,_=index.query(sh.points(mid),predicate='dwithin',distance=EPS)
            keep[i]=False
        rows.append(cut[keep]);sources.append(start+parent[keep])
        inside=np.all(np.linalg.norm(hits[:,None]-coast[edge].reshape(-1,2,2),axis=2)>EPS,axis=1)
        locks.append(np.column_stack((edge[inside],hits[inside])))
    joined=np.vstack(rows)
    owner=np.concatenate(sources)
    valid=np.any(joined[:,:2]!=joined[:,2:],axis=1)
    return joined[valid],owner[valid],np.vstack(locks) if locks else np.empty((0,3))

def attach(parts,owner,sizes,times,coast,locks,land):
    """Resolve unmatched tips only in their free time intervals. Existing
    Planet seams are exact, so these are cut endpoints of mixed sources."""
    ends=np.cumsum(sizes)
    def spans(i):
        row=owner[i]
        return [(max(int(a),START),min(int(z),END)) for a,z in times[ends[row]-sizes[row]:ends[row]] if a<END and z>START]
    # Tips of degree >1 can be free at other dates. The segment mask is
    # conservative out to MAX_REACH, including lines spanning several pages.
    tips=parts.reshape(-1,2)
    ids=np.arange(len(tips))
    # Group incident edges by coordinate. Only use periods when no other
    # incident segment exists (including T contacts in the middle of a line).
    values,inverse,degree=np.unique(tips[ids].view('V16').ravel(),return_inverse=True,return_counts=True)
    order=np.argsort(inverse)
    ids=ids[order]
    offsets=np.r_[0,np.cumsum(degree)]
    free=[]
    for a,z in zip(offsets[:-1],offsets[1:]):
        if z-a==1:
            free.append(ids[a])
        elif z-a<32:
            dates=[spans(i//2) for i in ids[a:z]]
            if any(x!=dates[0] for x in dates):
                free.extend(ids[a:z])
    if not free:return np.empty(0,b.RAW),locks
    # Only materialise potential contact edges, at full source resolution.
    ids=np.asarray(free)
    selected=land.near(np.tile(tips[ids],(1,2)),1.e-6)
    exact=cKDTree(np.vstack((coast[selected,:2],locks[:,1:])))
    ids=ids[exact.query(tips[ids],distance_upper_bound=1.e-6)[0]>1.e-6]
    selected=land.near(np.tile(tips[ids],(1,2)),MAX_REACH)
    print('Unmatched endpoints',len(ids),'candidate shores',len(selected),flush=True)
    if not len(selected):return np.empty(0,b.RAW),locks
    coast=coast[selected]
    lines=sh.linestrings(coast.reshape(-1,2,2))
    shore=sh.STRtree(lines)
    internal=sh.STRtree(sh.linestrings(parts.reshape(-1,2,2)))
    q=sh.points(tips[ids])
    ix,dist=shore.query_nearest(q,max_distance=MAX_REACH,return_distance=True,all_matches=False)
    proposals=[]
    for (k,j),d in zip(ix.T,dist):
        if d<=1e-6:continue
        at=ids[k]
        u=tips[at]
        direction=u-tips[at^1]
        direction/=np.linalg.norm(direction)
        ray=sh.LineString([u,u+direction*MAX_REACH])
        e=coast[j,:2];v=coast[j,2:]-e
        foot=e+v*np.clip((u-e)@v/(v@v),0.,1.)
        # First transverse intersection only. No jump across a bay. A
        # nearest-foot fallback is confined to short, forward-facing gaps.
        options=[]
        for arc in shore.query(ray,predicate='intersects'):
            hit=ray.intersection(lines[arc])
            if hit.geom_type=='Point':
                pt=np.array(hit.coords[0])
                length=np.linalg.norm(pt-u)
                if length<=max(100,2*d):
                    options.append((length,arc,pt))
        if options:
            length,j,target=min(options,key=lambda row:(row[0],row[1]))
        elif d<=350 and (foot-u)@direction>=d*.5:
            target=foot
        else:
            continue
        if d>1000:
            # Long historical gaps are ambiguous, leave them unmodified.
            continue
        line=sh.LineString([u,target])
        if line.length<=1e-6:continue
        blockers=internal.query(line,predicate='intersects')
        gaps=[s for i in blockers if i!=at//2 for s in spans(i)]
        active=[p for span in spans(at//2) for p in b.subtract(span,gaps)]
        if active:proposals.append((line,active,j))
    rows=[];extra=[]
    if proposals:
        other=sh.STRtree([p[0] for p in proposals])
        for i,(line,active,j) in enumerate(proposals):
            avoid=[s for k in other.query(line,predicate='crosses') if k!=i for s in proposals[k][1]]
            remaining=[p for span in active for p in b.subtract(span,avoid)]
            if not remaining:continue
            u,v=line.coords
            rows.extend([((*min(u,v),*max(u,v)),a,z) for a,z in remaining])
            if not (np.asarray(v)==coast[j].reshape(2,2)).all(axis=1).any():
                extra.append((selected[j],*v))
    print('New connections',len(rows),flush=True)
    return np.array(rows,b.RAW),np.vstack((locks,np.asarray(extra).reshape(-1,3)))

def exterior_bytes(coast,locks,start=None,crossings=()):
    """Directed cyclic chains of the unbounded face in the same edge payload.
    Store each coordinate once per chain, plus the closing reference expected
    by the existing GPU spatial-index builder."""
    import struct
    from io import BytesIO
    if start is None:
        start=np.r_[0,np.flatnonzero((coast[:-1,2:]!=coast[1:,:2]).any(1))+1]
    end=np.r_[start[1:],len(coast)]
    if not np.array_equal(coast[start,:2],coast[end-1,2:]):
        raise ValueError('Broken ocean cycle')
    # Node proper crossings already present in the Planet snapshot.
    # The intervening loop becomes a second cycle with a shared vertex.
    splits={}
    added=[]
    for a,z in crossings:
        i,j=np.searchsorted(start,[a,z],side='right')-1
        l,r=sh.linestrings(coast[[a,z]].reshape(2,2,2))
        if not l.crosses(r):continue
        vertex=l.intersection(r).coords[0]
        added.extend([(a,*vertex),(z,*vertex)])
        if i==j:
            if i in splits:raise ValueError('Multiple self-intersections in a single Planet cycle')
            splits[i]=vertex
    locks=np.unique(np.vstack((locks,np.asarray(added).reshape(-1,3))),axis=0)
    ids=locks[:,0].astype(int)
    along=np.linalg.norm(locks[:,1:]-coast[ids,:2],axis=1)
    order=np.lexsort((along,ids))
    ids=ids[order]
    pos=ids+1+np.arange(len(ids))
    keep=np.ones(len(coast)+len(ids),bool)
    keep[pos]=False
    xy=np.empty((len(keep),2),'<f8')
    xy[keep]=coast[:,:2]
    xy[pos]=locks[order,1:]
    cuts=np.r_[start,len(coast)]
    cuts+=np.searchsorted(ids,cuts)
    buf=BytesIO()
    count=len(start)+len(splits)
    buf.write(struct.pack('<I',count))
    def emit(points):
        if len(points)<3:raise ValueError('Degenerate ocean cycle')
        buf.write(struct.pack('<I',len(points)+1))
        buf.write(points.tobytes())
        buf.write(points[0].tobytes())
    for k,(i,j) in enumerate(zip(cuts[:-1],cuts[1:])):
        ring=xy[i:j]
        if k in splits:
            a,z=np.flatnonzero((ring==splits[k]).all(1))
            emit(ring[a:z])
            ring=np.vstack((ring[:a],ring[z:]))
        emit(ring)
    return buf.getvalue(),count,len(xy)


def assemble(source,folder,meta,ids,parts,owner,extra,coast,locks,stats):
    from storage.field_store import filehash
    exterior,nrings,segments=exterior_bytes(coast,locks,stats.get("starts"),stats.get("crossings",()))
    order=np.argsort(owner,kind='stable')
    owner=owner[order]
    parts=parts[order]
    limits=np.cumsum([0]+list(map(len,ids)))
    bounds=np.searchsorted(owner,limits)
    def pack(raw):
        result=[]
        if not len(raw):return result
        (xy,ends,times),_=b.compact(raw)
        for i in range(0,len(xy),65536):
            last=min(i+65536,len(xy))
            offset=int(ends[i-1]) if i else 0
            result.append(b.packed_page(xy[i:last],ends[i:last]-offset,times[offset:ends[last-1]]))
        return result
    def rewrite(args):
        i,(p,blob)=args
        if not len(ids[i]):return [(blob,p)]
        xy,ends,times=b.verify_page(blob,p)
        sizes=np.diff(np.r_[0,ends])
        target=ids[i]
        rows=b.expand_periods((xy,ends,times))
        active=(rows['start']<END)&(rows['end']>START)
        replace=np.zeros(len(xy),bool)
        replace[target]=True
        affected=np.repeat(replace,sizes)&active
        # Split at the era boundaries; preserve every original date and
        # coordinate outside the modern base, including a straddling period.
        before=rows[affected&(rows['start']<START)]
        before['end']=START
        after=rows[affected&(rows['end']>END)]
        after['start']=END
        sel=slice(bounds[i],bounds[i+1])
        local=target[owner[sel]-limits[i]]
        count=sizes[local].astype(np.int64)
        rep=np.repeat(np.arange(len(local)),count)
        at=np.arange(len(rep))+np.repeat(ends[local].astype('i8')-np.cumsum(count),count)
        modern=rows[at]
        modern['xy']=parts[sel][rep]
        modern['start']=np.maximum(modern['start'],START)
        modern['end']=np.minimum(modern['end'],END)
        return pack(np.concatenate((rows[~affected],before,after,modern[modern['start']<modern['end']])))
    folder.mkdir(parents=True,exist_ok=False)
    index=[]
    with (folder/'edges.bin').open('xb') as out,ThreadPoolExecutor(5) as pool:
        def write(batch):
            for blob,p in batch:
                index.append(dict(p,offset=out.tell()))
                out.write(blob)
        for batch in batches(pool,rewrite,enumerate(pages(source,meta))):
            write(batch)
        write(pack(extra))
    (folder/'exterior.bin').write_bytes(exterior)
    outer=dict(file='exterior.bin',offset=0,size=len(exterior),sha256=sha256(exterior).hexdigest(),
               encoding='directed-rings-u32-f64le',components=nrings,segments=segments,
               source='OpenStreetMap Planet 2026-11-16',attribution='© OpenStreetMap contributors (ODbL 1.0)',
               junctions=stats['protected'],tolerance=stats['tolerance'],minSpan=stats['minSpan'],
               inputSha256=meta['sha256'],connections=len(extra))
    result=dict(meta,exterior=outer,pages=index,count=sum(p['count'] for p in index),
                periods=sum(p['periods'] for p in index),sha256=filehash(folder/'edges.bin'))
    (folder/'field.json').write_bytes(json.dumps(result,ensure_ascii=False,separators=(',',':')).encode())
    print('Integrated boundary',result['count'],outer,flush=True)

def integrate(source,folder,planet,work):
    from storage import planet_topology as pt
    meta=json.loads((source/'field.json').read_bytes())
    if 'exterior' in meta or 'cycleCleanup' in meta:
        raise ValueError('Use a fresh unpruned boundary base')
    pt.extract_planet(planet,work)
    pt.shore_network(work)
    pt.coordinates(work)
    coast,stats=pt.outer_edges(work)
    finish(source,folder,meta,coast,stats,work)


def finish(source,folder,meta,coast,stats,work):
    from storage.planet_topology import Network
    land=Network(coast,work)
    try:
        stats['crossings']=land.crossings()
        ids,xy,sizes,times,wet=coastal_rows(source,meta,land)
        selected=land.near(xy,1.e-6)
        parts,owner,locks=split_at_ocean(xy,wet,coast[selected],land)
        locks[:,0]=selected[locks[:,0].astype(int)]
        extra,locks=attach(parts,owner,sizes,times,coast,locks,land)
    finally:
        land.close()
    assemble(source,folder,meta,ids,parts,owner,extra,coast,locks,stats)
