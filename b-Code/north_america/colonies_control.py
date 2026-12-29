"""DATA-ATLANTIC-003. Regrade only dated administrative land; no new sovereign shape."""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import struct,json,zlib
import numpy as np
import shapely as sh
from storage import ownership_faces as of,boundary_field as bf,boundary_edit as ed
from storage import boundary_projection as bp
from storage.field_sources import DATA,cache
from storage.point_migration import POINT_V2
from north_america.colonies import OWNERS,LAST,BOX,pub

POL='政权归属场/points'
PROV='省份归属场/points'
FIRST='1609-01-01'
LO,HI=bf.day(FIRST),bf.day(LAST)


def placements():
    names=ed.mg.read(POL+'.json')['polities']
    owner={names[i]['id']:v for i,v in OWNERS.items()}
    windows=[w for w in ed.mg.read(bp.LEVEL)['windows'] if w['owner'] in owner and w['start']<HI and LO<w['end']]
    from storage.point_migration import point_records
    pts=point_records(ed.mg.read(PROV+'.json'),(DATA/(PROV+'.bin')).read_bytes())
    x,y=pts['xy'].T
    pts=pts[(x>BOX[0])&(x<BOX[2])&(y>BOX[1])&(y<BOX[3])&(pts['start']<HI)&(pts['end']>LO)]
    groups=defaultdict(list)
    for p in pts:groups[tuple(p['xy'])].append(p)
    dates={LO,HI}
    units=[]
    for r in bp.pu.ROW.iter_unpack((DATA/bp.ROWS).read_bytes()):
        if r[2]!=1 or r[3] not in OWNERS.values() or r[1]<=LO or r[0]>=HI:continue
        for p in groups.get(r[4:6],()):
            a,b=max(LO,r[0],int(p['start'])),min(HI,r[1],int(p['end']))
            if a<b:
                dates.update([a,b])
                units.append((a,b,r))
    for w in windows:dates.update((w['start'],w['end']))
    for a,b in bp.spans(dates):
        w,=[r for r in windows if r['start']<=a<r['end']]
        cells=[r for start,end,r in units if start<=a<end]
        if not cells or any(r[3]!=owner[w['owner']] for r in cells):raise ValueError(ed.stamp(a))
        yield a,b,w,cells


def packed(key,pos,n):
    with (DATA/key).open('rb') as f:
        f.seek(pos)
        return f.read(n)


@lru_cache(20)
def area(pos,n):
    g=sh.MultiPolygon(bp.gl.polygons(packed(bp.UNITS,pos,n)))
    sh.prepare(g)
    return g


def polygonal(g):
    if g.is_empty:return sh.Polygon()
    if not g.is_valid:g=sh.make_valid(g)
    if g.geom_type in ('Polygon','MultiPolygon'):return g
    return sh.union_all([p for p in sh.get_parts(g) if p.area])


def parity_parts(ring,cell):
    # Ownership rings are closed even-odd walks and can visit a junction
    # repeatedly. A polygon clip of such a walk can invert entire districts.
    # Clip only its linework, then choose bounded faces by the original parity.
    if len(ring.exterior.coords)<2000 and ring.is_valid:return [ring]
    w,s,e,n=cell.bounds
    bounds=w-1,s-1,e+1,n+1
    lines=sh.clip_by_rect(ring.exterior,*bounds)
    net=sh.node(sh.GeometryCollection([lines,sh.box(*bounds).exterior]))
    faces=sh.get_parts(sh.polygonize(sh.get_parts(net)))
    sh.prepare(ring)
    return faces[sh.contains(ring,sh.point_on_surface(faces))]


def transfer(grade,cells):
    # Work in even-odd rings. Each intersection is removed from one
    # grade and assigned to grade 3 using exactly the same vertices.
    counts,labels,coords=grade
    xy=coords.view('<f4').reshape(-1,2)
    ends=counts.cumsum(dtype=int)
    starts=ends-counts
    low=np.minimum.reduceat(xy,starts,axis=0)
    high=np.maximum.reduceat(xy,starts,axis=0)
    boxes=sh.STRtree(sh.box(*low.T,*high.T))
    parts=[]
    for r in cells:
        cell=area(*r[-2:])
        ids=boxes.query(cell)
        ids=ids[labels[ids]!=3]
        if not len(ids):continue
        rings=sh.polygons(sh.linearrings(xy[np.concatenate([np.arange(starts[i],ends[i]) for i in ids])],indices=np.repeat(np.arange(len(ids)),counts[ids])))
        full=sh.contains_properly(cell,rings)
        for i in ids[full]:parts.append((int(labels[i]),coords[starts[i]:ends[i]]))
        ids=ids[~full&sh.intersects(cell,rings)]
        tiles={}
        for i in ids:
            ring=sh.Polygon(xy[starts[i]:ends[i]])
            pieces=parity_parts(ring,cell)
            if not len(pieces):continue
            ring=sh.coverage_union_all(pieces) if len(pieces)>1 else pieces[0]
            if not ring.is_valid:raise ValueError('Invalid even-odd components')
            w,s,e,n=ring.bounds
            d=max(5000,2**int(np.ceil(np.log2(max(e-w,n-s,1)))))
            key=int(w//d)*d,int(s//d)*d,d
            if key not in tiles:
                x,y,_=key
                tiles[key]=polygonal(sh.clip_by_rect(cell,x-1,y-1,x+2*d+1,y+2*d+1))
            piece=tiles[key].intersection(ring)
            if not piece.area:continue
            for line in sh.get_rings(sh.get_parts(piece)):
                v=sh.get_coordinates(line)[:-1].astype('<f4').view('<u8').ravel()
                v=v[v!=np.roll(v,1)]
                if len(v)>=3:parts.append((int(labels[i]),v))
    return parts


def original(w):
    raw=packed(bp.SHAPES,w['offset'],w['length'])
    block=packed(bp.INDEX,w['index'],w['size'])
    if sha256(block).hexdigest()!=w['hash']:raise ValueError('Stale control index')
    return raw,block,of.decode_index(raw,block)


def encode(raw,block,transfers):
    # One identical toggle in each of the two parity domains. Never rewrite
    # a single vertex of the inherited sovereign contour.
    if not transfers:return block
    buf=zlib.decompress(block)
    n,m,k=struct.unpack_from('<III',buf)
    pos=12+8*n
    labels=np.frombuffer(buf,'<u4',n,12)
    counts=np.frombuffer(buf,'<u4',n,12+4*n)
    old=np.frombuffer(buf,'<u8',k,pos)
    paths=np.frombuffer(buf,'<i4',m,pos+k*8)
    sizes=np.array([len(v) for l,v in transfers],'<u4')
    grades=np.array([l for l,v in transfers],'<u4')
    if sizes.min()<3 or grades.max()>2:raise ValueError('Bad grade ring')
    nodes,ix=np.unique(np.concatenate([v for _,v in transfers]),return_inverse=True)
    ix=ix.astype('<i4')+int(k+len(of.xy_of(raw)))
    new=np.diff(np.r_[np.int32(paths.sum()),ix,ix]).astype('<i4')
    out=zlib.compress(b''.join([struct.pack('<III',n+2*len(sizes),m+len(new),k+len(nodes)),
        np.r_[labels,grades,grades*0+3].astype('<u4').tobytes(),
        np.r_[counts,sizes,sizes].tobytes(),old.tobytes(),nodes.tobytes(),
        paths.tobytes(),new.tobytes()]),3)
    sizes2,labels2,data=of.decode_index(raw,out)
    if not (np.array_equal(data[m:m+len(ix)],data[m+len(ix):]) and
            (labels2[n+len(sizes):]==3).all() and np.array_equal(sizes2[n:n+len(sizes)],sizes)):
        raise ValueError('Control transfer changed the sovereign perimeter')
    return out


def points(root):
    """Split grade witnesses at admission and transfer dates, never at render time."""
    meta=ed.mg.read(POL+'.json')
    key=POL+'.bin'
    info=meta['levelMeta']
    size=POINT_V2.itemsize
    # Fetch only the two owners' witness groups, not the base point field.
    groups=info['groups']
    samples={}
    with (DATA/key).open('rb') as f:
        cursor=meta['baseCount']
        for k,g in enumerate(groups):
            if cursor!=g['pointFirst']:raise ValueError('Non-contiguous groups')
            cursor+=g['pointCount']
            if g['owner'] not in OWNERS.values():continue
            f.seek(g['pointFirst']*size)
            p=np.frombuffer(f.read(g['pointCount']*size),POINT_V2)
            for name in ('id','start','end','level','priority','flags'):
                if np.any(p[name]!=p[name][0]):raise ValueError('Mixed grade group')
            if p['id'][0]!=g['owner'] or p['priority'][0]!=10*p['level'][0]:raise ValueError('Invalid grade')
            if p['level'][0]!=3:samples[k]=p
    if cursor!=meta['count']:raise ValueError('Unbound witnesses')
    xy=np.vstack([p['xy'] for p in samples.values()])
    coords,inv=np.unique(xy.view('V16').ravel(),return_inverse=True)
    ids=np.split(inv,np.cumsum(list(map(len,samples.values())))[:-1])
    which=dict(zip(samples,ids,strict=True))
    tree=sh.STRtree(sh.points(coords.view('<f8').reshape(-1,2)))
    epochs=list(placements())
    seeds=defaultdict(list)
    membership=[]
    @lru_cache(30)
    def inside(offset,n):
        return tree.query(area(offset,n),predicate='covers')
    for a,b,w,cells in epochs:
        mask=np.zeros(len(coords),bool)
        for r in cells:
            mask[inside(*r[-2:])]=True
            seeds[r[3],r[4:6]].append((a,b))
        membership.append((a,b,mask))
    new=[]
    delta=bytearray()
    refs=[(True,0,meta['baseCount']*size)]
    cur=meta['baseCount']
    links={}
    for r in info['sources']:
        if r['id'] not in OWNERS.values():continue
        periods=bf.merged([d for (o,_),times in seeds.items() if o==r['id'] for d in times])
        (a,b),=periods
        links[r['id']]=len(r['spans'])
        r['spans'].append(dict(code='chartered-provinces',start=ed.stamp(a),until=ed.stamp(b),
                               ink=meta['levels'][3],priority=30,evidence='DATA-ATLANTIC-003'))
    def emit(group,rows):
        nonlocal cur
        refs.append((False,len(delta),rows.nbytes))
        delta.extend(rows.tobytes())
        new.append(dict(group,pointFirst=cur,pointCount=len(rows)))
        cur+=len(rows)
    promoted=0
    for k,g in enumerate(groups):
        pieces=[]
        if k in samples:
            p=samples[k]
            lo,hi=int(p[0]['start']),int(p[0]['end'])
            start=np.full(len(p),lo,dtype='i4')
            state=None
            day=lo
            def flush(end,idx):
                if not len(idx):return
                for on in (False,True):
                    hits=idx[state[idx]==on]
                    for date in np.unique(start[hits]):
                        subset=hits[start[hits]==date]
                        pieces.append((on,int(date),end,subset))
            for a,b,m in membership:
                if a>=hi or b<=lo:continue
                if day!=max(lo,a):raise ValueError('Missing control dates')
                day=min(hi,b)
                nxt=m[which[k]]
                if state is not None:
                    ix=np.flatnonzero(state!=nxt)
                    flush(a,ix)
                    start[ix]=a
                state=nxt
            if day!=hi:raise ValueError('Incomplete group')
            flush(hi,np.arange(len(p)))
        if not any(on for on,*_ in pieces):
            refs.append((True,g['pointFirst']*size,g['pointCount']*size))
            new.append(dict(g,pointFirst=cur))
            cur+=g['pointCount']
            continue
        duration=np.zeros(len(p),dtype='i4')
        for on,a,b,ix in pieces:
            duration[ix]+=b-a
            part=p[ix]
            part['start'],part['end']=a,b
            # Imported area describes the entire original group. Retain it
            # as provenance, never as a measured area of a split subset.
            link=dict(g,originalArea=g['area'],originalFirst=g['pointFirst'],originalSource=g['source'])
            del link['area']
            if on:
                part['level'],part['priority']=3,30
                link['source']=links[g['owner']]
                promoted+=len(part)
            emit(link,part)
        if not np.all(duration==hi-lo):raise ValueError('Changed witness duration')
    extra=defaultdict(list)
    for (o,pt),periods in seeds.items():
        for a,b in bf.merged(periods):extra[o,a,b].append(pt)
    for (o,a,b),pts in sorted(extra.items()):
        p=np.zeros(len(pts),POINT_V2)
        p['xy'],p['id'],p['level'],p['priority'],p['flags'],p['start'],p['end']=pts,o,3,30,10,a,b
        emit(dict(owner=o,source=links[o],flags=10),p)
    info['groups']=new
    summary=dict(promoted=promoted,seeds=sum(map(len,extra.values())),count=cur,groups=len(new))
    print('Witnesses',summary,flush=True)
    if not promoted or not summary['seeds']:raise ValueError('No new grade witnesses')
    with cache.write_space(len(delta)+(16<<20)):
        (root/'witness.bin').write_bytes(delta)
        (root/'witness.json').write_bytes(bp.encode(dict(parent=ed.mg.parent(),original=meta['sha256'],refs=refs,
            info=info,summary=summary,delta=sha256(delta).hexdigest())))


def grades_at(index,sites):
    counts,labels,coords=index
    x,y=coords.view('<f4').reshape(-1,2).T
    end=counts.cumsum(dtype=int)
    v=np.roll(y,-1)
    v[end-1]=y[end-counts]
    points=np.asarray(sites)
    order=np.argsort(points[:,1])
    ys=points[order,1]
    f=np.searchsorted(ys,y)
    g=np.roll(f,-1)
    g[end-1]=f[end-counts]
    i=np.flatnonzero(f!=g)
    j=i+1
    rings=np.searchsorted(end,i,side='right')
    j[j==end[rings]]-=counts[rings[j==end[rings]]].astype(int)
    result=[]
    width=max(4,int(np.max(labels,initial=0))+1)
    for k,(px,py) in enumerate(points[order]):
        hit=(f[i]<=k)!=(g[i]<=k)
        a,b=i[hit],j[hit]
        xx=x[a]+(x[b].astype(float)-x[a])*(py-y[a])/(y[b].astype(float)-y[a])
        result.append(np.bincount(labels[rings[hit][xx>px]],minlength=width)%2)
    return np.asarray(result)[order.argsort()]


def rebuild(task):
    root,items=task
    raw,block,grade=original(items[0][2])
    by={}
    result=[]
    for a,b,w,cells,sites in items:
        checkpoint=root/('review-'+str(a)+'.json')
        if checkpoint.exists():
            result.append(json.loads(checkpoint.read_bytes()))
            continue
        transfers=[]
        for r in cells:
            if r[-2] not in by:by[r[-2]]=transfer(grade,[r])
            transfers.extend(by[r[-2]])
        updated=encode(raw,block,transfers)
        body,odd=of.close_world(raw,[of.decode_index(raw,updated)])
        if odd:raise ValueError(('Changed sovereign perimeter',a,odd))
        key=sha256(body).hexdigest()
        before=grades_at(grade,sites)
        after=grades_at(of.decode_index(raw,body),sites)
        expected=before.copy()
        expected[:len(cells)]=[0,0,0,1]
        errors=[(sites[i],before[i].tolist(),after[i].tolist(),bool(i<len(cells)))
                for i in np.flatnonzero((after!=expected).any(axis=1))]
        if errors:print('Mismatch',ed.stamp(a),errors[:3],flush=True)
        dest=root/key
        if not dest.exists():dest.write_bytes(body)
        entry=[[a,b,w['index'],key,len(transfers)],len(cells),len(sites)-len(cells),errors]
        if not errors:checkpoint.write_bytes(bp.encode(entry))
        result.append(entry)
    return result


def assemble(root):
    from concurrent.futures import ProcessPoolExecutor,as_completed
    parent=ed.mg.parent()
    if parent!=json.loads((root/'witness.json').read_bytes())['parent']:raise ValueError('Changed parent')
    tasks=defaultdict(list)
    for a,b,w,cells in placements():
        sites=[r[4:6] for r in cells]
        for lon in range(-87,-67,2):
            for lat in range(27,49,3):
                x,y=np.radians([lon+.123,lat+.321])
                pt=(6378137*x,6378137*np.arcsinh(np.tan(y)))
                if not any(r[8]<=pt[0]<=r[10] and r[9]<=pt[1]<=r[11] and
                           area(*r[-2:]).covers(sh.Point(pt)) for r in cells):
                    sites.append(pt)
        tasks[w['index'],w['offset']].append((a,b,w,cells,sites))
    checks=defaultdict(int)
    issues=[]
    rows=[]
    with cache.write_space(1100<<20),ProcessPoolExecutor(max_workers=7) as pool:
        q=[pool.submit(rebuild,(root,items)) for items in reversed(list(tasks.values()))]
        for i,f in enumerate(as_completed(q)):
            for row,n,m,errors in f.result():
                checks['inside']+=n
                checks['outside']+=m
                if errors:issues.append([row[0],errors])
                rows.append(row)
            if i%4==0:print('Regraded',i+1,len(rows),'failures',len(issues),flush=True)
        (root/'dissolved.json').write_bytes(bp.encode(dict(parent=parent,rows=sorted(rows),checks=checks,issues=issues)))
    print('Review',checks,len(issues),flush=True)


if __name__=='__main__':
    from uuid import uuid4
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume')
    opts=parser.parse_args()
    base=cache.workspace(pub.LIVE)
    folder=cache.require_staging(base/(opts.resume or 'boundary-edit-'+uuid4().hex))
    if folder.parent!=base:raise ValueError('Invalid staging area')
    print('Control workspace',folder.name,flush=True)
    if not opts.resume:
        folder.mkdir()
        points(folder)
    assemble(folder)
