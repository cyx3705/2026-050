"""Dated refinement of long source chords in coast-closed historical rings."""
from collections import defaultdict, Counter
from hashlib import sha256
import struct
import zlib

import numpy as np
import shapely as sh

from storage import boundary_edit as ed, boundary_projection as bp, ownership_faces as of
from storage.field_sources import DATA

bf = ed.bf
MIN = 7500


def edge(a,b):
    return (a,b) if a<b else (b,a)


def bits(x):
    return np.ascontiguousarray(x,'<f4').view('<u8').ravel()


def candidates(counts,coords):
    """Find long sides including the implicit closing side of each ring."""
    xy=coords.view('<f4').reshape(-1,2)
    end=np.cumsum(counts,dtype='i8')-1
    flag=np.flatnonzero((np.abs(np.diff(xy[:,0]))>MIN*.7)|(np.abs(np.diff(xy[:,1]))>MIN*.7))
    flag=np.setdiff1d(flag,end,assume_unique=True)
    i=np.r_[flag,end]
    j=np.r_[flag+1,end-counts+1].astype(int)
    ok=np.sum((xy[i]-xy[j])**2,axis=1)>=MIN**2
    return i[ok],j[ok]


def sparse(counts,coords):
    i,j=candidates(counts,coords)
    return Counter(edge(a,b) for a,b in zip(coords[i].tolist(),coords[j].tolist()))


def read(f,k,n):
    f.seek(k)
    block=f.read(n)
    if len(block)!=n:raise ValueError('Truncated ring data')
    return block


def index(plan,levels,owners,span,bounds):
    """Index only sparse edges, using the published ring calendars, including neighbours."""
    first,last=span
    area=sh.box(*bounds)
    hs=defaultdict(list)
    gs=defaultdict(list)
    hits=defaultdict(list)
    for r in plan['history']['records']:
        a,b=bf.interval(r)
        if a<last and b>first and area.intersects(sh.box(*r['bounds'])):
            hs[r['byteOffset'],r['byteLength']].append((a,b,owners[r['polityIndex']]['id']))
    for w in levels['windows']:
        if w['start']<last and w['end']>first:
            gs[w['offset'],w['length']].append(w)
    with (DATA/bp.SHAPES).open('rb') as f,(DATA/bp.INDEX).open('rb') as g:
        for key,dates in hs.items():
            raw=read(f,*key)
            ct,_,xy=of.shape_rings(raw)
            for p,n in sparse(ct,xy).items():
                hits[p].extend((a,b,name,'shape',key,n) for a,b,name in dates)
            for w in gs[key]:
                ref=w['index'],w['size']
                ct,_,xy=of.decode_index(raw,read(g,*ref))
                for p,n in sparse(ct,xy).items():
                    hits[p].append((w['start'],w['end'],w['owner'],'grade',ref,n))
    with (DATA/bp.UNITS).open('rb') as f:
        for r in bp.pu.ROW.iter_unpack((DATA/bp.ROWS).read_bytes()):
            if r[0]>=last or r[1]<=first or r[2]!=2 or not area.intersects(sh.box(*r[8:12])):continue
            ct,_,xy=of.shape_rings(read(f,*r[-2:]))
            for p in sparse(ct,xy):hits[p].append((*r[:2],None,'unit',r[-2:],1))
    return hits


def lineage(adm,span,bounds):
    mapped=defaultdict(list)
    area=sh.box(*bp.boxes(np.array(bounds).reshape(1,4)))
    with (DATA/bp.SEG).open('rb') as f:
        for i,c in enumerate(adm['chunks']):
            a,b=bf.interval(c)
            if c['lod'] or a>=span[1] or b<=span[0] or not area.intersects(sh.box(*c['bounds'])):continue
            xy=np.frombuffer(read(f,c['offset'],c['count']*32),'<f8').reshape(-1,4)
            for j in np.flatnonzero(np.linalg.norm(xy[:,:2]-xy[:,2:],axis=1)>=MIN):
                mapped[edge(*bits(xy[j]).tolist())].append((a,b,i,int(j)))
    return mapped


def splice(ct,coords,paths):
    """Apply the same directed substitutions to every occurrence, retaining ring order."""
    i,j=candidates(ct,coords)
    ends=ct.cumsum(dtype='i8')
    edits=[]
    delta=np.zeros(len(ct),'i8')
    found=Counter()
    for a,b,x,y in zip(i,j,coords[i].tolist(),coords[j].tolist()):
        key=edge(x,y)
        if key not in paths:continue
        path=paths[key]
        if x!=key[0]:path=path[::-1]
        ring=np.searchsorted(ends,a,side='right')
        edits.append((a,path[:-1]))
        delta[ring]+=len(path)-2
        found[key]+=1
    if set(found)!=set(paths):raise ValueError('Missing ring occurrence')
    changed=dict(edits)
    incoming={}
    for a,b in zip(i,j):
        if a not in changed:continue
        p=edge(int(coords[a]),int(coords[b]))
        v=paths[p]
        incoming[b]=v[-1] if int(coords[a])==p[0] else v[0]
    # Both the preceding and following side must meet the moved endpoint.
    # An unmodified short side may not be present in the sparse index.
    for k in changed.keys()|incoming.keys():
        if incoming.get(k,coords[k])!=(changed[k][0] if k in changed else coords[k]):
            raise ValueError(('Broken junction in projected ring',k))
    start=0
    pieces=[]
    for at,part in sorted(edits,key=lambda x:x[0]):
        pieces.extend((coords[start:at],part))
        start=at+1
    pieces.append(coords[start:])
    return (ct+delta).astype('<u4'),np.concatenate(pieces),found


def shape(raw,paths):
    counts,_,coords=of.shape_rings(raw)
    ct,xy,found=splice(counts,coords,paths)
    if any(n!=1 for n in found.values()):raise ValueError('Repeated perimeter')
    m=struct.unpack_from('<I',raw,32)[0]
    head=bytearray(raw[:36+24*m])
    offsets=np.frombuffer(head,'<u4',6*m,36).reshape(-1,6)[:,4].copy()
    x,y=xy.view('<f4').reshape(-1,2).T
    starts=np.r_[0,ct.cumsum(dtype='i8')[:-1]][offsets]
    bounds=np.array([np.minimum.reduceat(x,starts),np.minimum.reduceat(y,starts),
                     np.maximum.reduceat(x,starts),np.maximum.reduceat(y,starts)]).T
    np.frombuffer(head,'<f4',6*m,36).reshape(-1,6)[:,:4]=bounds
    struct.pack_into('<4d',head,0,x.min(),y.min(),x.max(),y.max())
    return b''.join((head,struct.pack('<II',len(ct),len(xy)),ct.tobytes(),xy.tobytes()))


def grades(raw,target,block,paths):
    ct,labels,coords=of.decode_index(raw,block)
    counts,xy,found=splice(ct,coords,paths)
    for key,n in found.items():
        if n not in (1,2):raise ValueError('Ambiguous grade incidence')
    # Existing literal references and base offsets change when a coast-closed
    # ring grows. Bind only the changed date's index to the new vertex table.
    base=of.xy_of(target).view('<u8').ravel()
    order=base.argsort()
    pos=order[np.minimum(np.searchsorted(base[order],xy),len(base)-1)]
    missing=base[pos]!=xy
    extra,ix=np.unique(xy[missing],return_inverse=True)
    pos[missing]=len(base)+ix
    data=zlib.compress(b''.join((struct.pack('<III',len(counts),len(pos),len(extra)),
        labels.tobytes(),counts.tobytes(),extra.tobytes(),np.diff(pos,prepend=0).astype('<i4').tobytes())),3)
    for check,expected in zip(of.decode_index(target,data),(counts,labels,xy)):
        if not np.array_equal(check,expected):raise ValueError('Grade ring changed on readback')
    return data


def twice_area(raw):
    ct,_,coords=of.shape_rings(raw)
    x,y=coords.view('<f4').reshape(-1,2).astype('f8').T
    start=np.r_[0,ct.cumsum(dtype='i8')[:-1]]
    end=start+ct-1
    v=x*np.roll(y,-1)-y*np.roll(x,-1)
    v[end]=x[end]*y[start]-y[end]*x[start]
    areas=np.abs(np.add.reduceat(v,start))
    m=struct.unpack_from('<I',raw,32)[0]
    shell=np.frombuffer(raw,'<u4',6*m,36).reshape(-1,6)[:,4]
    return 2*areas[shell].sum()-areas.sum()


def fixed_anchors(paths):
    province=ed.mg.read('省份归属场/name-ink.json')['rows']
    anchors=sh.STRtree(sh.points(np.array([[(entry[1]['x'],entry[1]['y']) for entry in row[2:]]
                                          for row in province]).reshape(-1,2)))
    for p,v in paths.items():
        area=sh.MultiPoint(np.r_[np.asarray(p,'<u8'),v].view('<f4').reshape(-1,2)).convex_hull
        if len(anchors.query(area,predicate='intersects')):return False
    return True


def project(plan,files,levels,adm,segments,owners,batch):
    by_shape,by_grade,by_chunk=batch
    if not fixed_anchors({p:v for paths in by_shape.values() for p,v in paths.items()}):
        raise ValueError('A province label crosses the moving frontier')
    body=bp.Product(bp.SHAPES,files)
    out=bp.Product(bp.INDEX,files)
    changed=set()
    dirty=set()
    shapes={}
    areas={}
    for key,paths in by_shape.items():
        raw=body.read(*key)
        dest=shape(raw,paths)
        shapes[key]=body.append(dest),len(dest),list(struct.unpack_from('<4d',dest))
        areas[key]=twice_area(dest)-twice_area(raw)
    for r in plan['history']['records']:
        key=r['byteOffset'],r['byteLength']
        if key not in shapes:continue
        r['byteOffset'],r['byteLength'],r['bounds']=shapes[key]
        r['area']+=areas[key]
        changed.add((r['fromDate'],owners[r['polityIndex']]['id']))
    plan['history']['binSha256']=body.publish(files)
    memo={}
    for w in levels['windows']:
        key=w['offset'],w['length']
        ix=w['index'],w['size']
        if key not in shapes and ix not in by_grade:continue
        dest=shapes.get(key,key)[:2]
        if (key,ix) not in memo:
            old=out.read(*ix)
            if sha256(old).hexdigest()!=w['hash']:raise ValueError('Stale level index')
            data=grades(body.read(*key),body.read(*dest),old,by_grade.get(ix,{}))
            memo[key,ix]=out.append(data),len(data),sha256(data).hexdigest()
        w['offset'],w['length']=dest
        w['index'],w['size'],w['hash']=memo[key,ix]
        dirty.add((w['owner'],w['start'],w['end']))
    levels.update(index=out.publish(files),size=out.end)
    # Keep the coarse administrative view on the same chain and calendar.
    def group(c):
        return (c['iso'],c['level'],c['early'],*bf.interval(c))
    touched={group(adm['chunks'][i]) for i in by_chunk}
    for i,paths in by_chunk.items():
        c=adm['chunks'][i]
        arr=np.frombuffer(segments.read(c['offset'],c['count']*32),'<f8').reshape(-1,4)
        new=np.concatenate([arr[[j]] if j not in paths else ed.segments(paths[j]) for j in range(len(arr))])
        c.update(count=len(new),offset=segments.append(new.tobytes()),bounds=bp.boxes(new))
    if by_chunk:
        adm['chunks']=[item for c in adm['chunks'] for item in
                       ([c] if group(c) not in touched else [] if c['lod'] else [c,dict(c,lod=1)])]
        adm['segmentSha256']=segments.publish(files)
        bp.cache_json(bp.ADMIN,adm,files)
    return changed,dirty


def batch(d,rows,hits,admin,selected):
    """Edit exact source records, preserving every intervening date and untouched page."""
    by_shape,by_grade,by_chunk=defaultdict(dict),defaultdict(dict),defaultdict(dict)
    groups=defaultdict(list)
    for i,(path,pieces) in selected.items():
        r=rows[i]
        a,b,k=map(int,r.tolist()[1:])
        groups[a,b,k].append((r['xy'],path))
        for p,q in pieces:
            v=bits(q)
            if p[0]!=min(p,key=lambda n:tuple(np.array([n],'<u8').view('<f4'))):
                # Keys are sorted by the unsigned representation, not by longitude.
                v=v[::-1]
            for t,u,name,kind,ref,n in hits[p]:
                if not (a<u and t<b):continue
                if kind=='unit' or n!=k:raise ValueError(('Unverified edge',p,kind,n))
                dest=by_shape if kind=='shape' else by_grade
                dest[ref][p]=v
            if k==1:
                for t,u,j,z in admin[p]:
                    if t<b and a<u:by_chunk[j][z]=q
    jobs=[]
    reports=[]
    for (a,b,k),pairs in sorted(groups.items()):
        cut=ed.coordinates([x for x,_ in pairs])
        add=ed.coordinates(np.vstack([ed.segments(path) for _,path in pairs]))
        jobs.append((a,b,cut,add,k))
        bounds=sh.total_bounds(ed.lines(np.vstack([cut,add])))
        reports.append(dict(start=ed.stamp(a),until=ed.stamp(b),bounds=(bounds+[-1,-1,1,1]).tolist(),
                            role=k,remove=len(cut),add=len(add),refinement=True))
    for p in {key for _,pieces in selected.values() for key,_ in pieces}:
        covered=bf.merged((int(rows[i]['start']),int(rows[i]['end'])) for i,(_,parts) in selected.items()
                          if any(key==p for key,_ in parts))
        for t,u,_,kind,ref,n in hits[p]:
            if kind=='unit':continue
            if p in (by_shape if kind=='shape' else by_grade).get(ref,{}) and not any(a<=t<u<=b for a,b in covered):
                raise ValueError(('Spill into adjacent interval',p,t,u))
        for t,u,j,z in admin.get(p,[]):
            if z in by_chunk.get(j,{}) and not any(a<=t<u<=b for a,b in covered):
                raise ValueError('Administrative interval overflow')
    chosen=rows[list(selected)]
    token=np.dtype('V'+str(bf.ROLE_RAW.itemsize))
    wanted=chosen.view(token)
    count=0
    for j,source in d.decoded.items():
        hit=np.isin(source.view(token),wanted)
        if hit.any():
            count+=int(hit.sum())
            d.changed[j]=source[~hit]
    if count!=len(wanted):raise ValueError('Changed source selection')
    additions=[]
    for a,b,cut,add,k in jobs:
        chunk=np.empty(len(add),bf.ROLE_RAW)
        chunk['xy'],chunk['start'],chunk['end'],chunk['flags']=add,a,b,k
        additions.append(chunk)
    d.changed[len(d.pages)]=np.concatenate(additions)
    d.undo_stack=[({},item) for item in reports]
    return jobs,(by_shape,by_grade,by_chunk)
