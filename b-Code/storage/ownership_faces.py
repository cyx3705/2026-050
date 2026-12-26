"""NOMOS-POINT-005. A face has one owner, one dated grade and one perimeter.

World references address existing administrative units. Earlier contours
reuse runs of the dated sovereign perimeter and nodes of the role graph.
"""
import json, struct, zlib, time
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import numpy as np
import shapely as sh
from storage import boundary_field as bf, great_lakes as gl, point_units as pu
from storage import control_faces as cf, point_migration as pm, modern_gaps as mg
from storage.field_sources import DATA, cache

HEADER='内点政权场/membership-levels.json'
INDEX='内点政权场/ownership.idx'
OLD='内点政权场/level-faces.bin'
PLAN='内点政权场/composition.json'

def number(date):return int(np.datetime64(date,'D').astype(int))
def digest(block):return sha256(block).hexdigest()
def compact(x):return json.dumps(x,separators=(',',':'),ensure_ascii=False).encode()

def edges():
    header=mg.read('边界场/field.json')
    raw=[]
    with (DATA/'边界场/edges.bin').open('rb') as f:
        for entry in header['pages']:
            if entry['end']>pu.WORLD:continue
            f.seek(entry['offset'])
            raw.append(bf.expand_periods(bf.verify_page(f.read(entry['size']),entry,roles=True)))
    return np.concatenate(raw)

class Projection:
    def __init__(self):
        self.rev=mg.parent()
        self.folder=cache.require_staging(cache.workspace(Path(DATA).resolve())/('owner-faces-'+self.rev[:16]))
        self.plan=mg.read(PLAN)
        meta=self.meta=mg.read('政权归属场/points.json')
        from storage.field_store import read_bound
        data=read_bound(DATA/'政权归属场/points.bin',meta['sha256'])
        self.rows=pm.point_records(meta,data)
        self.groups=defaultdict(list)
        self.ids={p['pointId']:i for i,p in enumerate(meta['polities'])}
        for g in meta['levelMeta']['groups']:
            i=g['pointFirst']
            r=self.rows[i:i+g['pointCount']]
            if not len(r) or not (r['id']==g['owner']).all():raise ValueError('Bad witness directory')
            self.groups[self.ids[g['owner']]].append((int(r['start'][0]),int(r['end'][0]),i,len(r)))
        self.records=defaultdict(list)
        for r in self.plan['history']['records']:
            if r['byteLength']:self.records[r['polityIndex']].append((number(r['fromDate']),number(r['untilDate']),r))
        self.wires=edges()
        self.shapes=cache.point_object(self.plan['history']['binSha256'])

    def earlier(self,idx):
        groups=self.groups[idx]
        changes={d for a,b,*_ in groups for d in (a,b)}
        parts=defaultdict(list)
        for a,b,r in self.records[idx]:
            if a>=pu.WORLD:continue
            lo,hi=r['byteOffset'],r['byteLength']
            parts[lo,hi,tuple(r['bounds'])].append((a,min(b,pu.WORLD)))
        for (lo,hi,(w,s,e,n)),times in parts.items():
            ar=self.wires
            x,y,u,v=ar['xy'].T
            ar=ar[(x<=e)&(u>=w)&(np.minimum(y,v)<=n)&(np.maximum(y,v)>=s)]
            timeline=changes|set(np.unique(np.r_[ar['start'],ar['end']]).tolist())
            tasks={}
            for a,b in bf.merged(times):
                days=sorted({a,b}|{d for d in timeline if a<d<b})
                for t,f in zip(days,days[1:]):
                    active=tuple((i,j) for l,h,i,j in groups if l<=t<h)
                    if not active:continue
                    keep=(ar['start']<=t)&(t<ar['end'])
                    cuts=ar['xy'][keep]
                    key=digest(cuts.tobytes())
                    if key not in tasks:tasks[key]=(t,defaultdict(list))
                    tasks[key][1][active].append((int(t),int(f)))
            for key,(t,windows) in tasks.items():
                yield (idx,lo,hi,key),ar['xy'][(ar['start']<=t)&(t<ar['end'])],windows

def xy_of(raw):
    h=36+24*struct.unpack_from('<I',raw,32)[0]
    n,m=struct.unpack_from('<II',raw,h)
    return np.frombuffer(raw,dtype='<f4',count=2*m,offset=h+8+4*n).reshape(-1,2)

def classify(faces,selected):
    # Query a tree of witnesses, not a tree of million-vertex coast rings.
    # Within one owner the highest statutory priority wins exactly once.
    tree=sh.STRtree(sh.points(selected['xy']))
    i,j=tree.query(faces,predicate='contains')
    order=np.lexsort((selected['level'][j],selected['priority'][j],i))
    i,j=i[order],j[order]
    last=np.r_[i[1:]!=i[:-1],True] if len(i) else np.empty(0,bool)
    level=np.zeros(len(faces),'<u4')
    level[i[last]]=selected['level'][j[last]]
    lost=np.setdiff1d(np.arange(len(selected)),j)
    return level,lost

def ring_index(raw,faces,levels):
    # Delta coded runs of existing owner vertices. Only new interior junctions
    # need literal coordinates. All levels, including the default, share a table.
    order=levels.argsort(kind='stable')
    rings,parents=sh.get_rings(faces[order],return_index=True)
    counts=sh.get_num_coordinates(rings).astype('<u4')
    coords=sh.get_coordinates(rings).astype('<f4').view('<u8').ravel()
    base=xy_of(raw).view('<u8').ravel()
    idx=base.argsort()
    pos=idx[np.minimum(np.searchsorted(base[idx],coords),len(base)-1)]
    missing=base[pos]!=coords
    extra,ix=np.unique(coords[missing],return_inverse=True)
    pos[missing]=len(base)+ix
    delta=np.diff(pos,prepend=0).astype('<i4')
    if not np.array_equal(np.r_[base,extra][np.cumsum(delta)],coords):raise ValueError('Ring roundtrip')
    return zlib.compress(b''.join((struct.pack('<III',len(rings),len(delta),len(extra)),
        levels[order][parents].tobytes(),counts.tobytes(),extra.tobytes(),delta.tobytes())),2)

def compute(q,task):
    key,cuts,windows=task
    idx,lo,hi,_=key
    label=digest(compact([key,list(windows)]))
    target=q.folder/(label+'.part')
    if target.exists():return
    with q.shapes.open('rb') as f:
        f.seek(lo)
        raw=f.read(hi)
    faces=cf.split_shape(gl.polygons(raw),cuts)
    faces=faces[sh.area(faces)>0]
    results=[]
    payload=[]
    for active,seq in windows.items():
        witness=np.concatenate([q.rows[i:i+n] for i,n in active])
        levels,lost=classify(faces,witness)
        block=ring_index(raw,faces,levels)
        results.append(dict(periods=list(bf.merged(seq)),size=len(block),hash=digest(block),counts=len(witness),
          missing=witness['xy'][lost].tolist(),units=len(faces),grades=np.bincount(levels).tolist()))
        payload.append(block)
    info=compact(dict(owner=idx,offset=lo,length=hi,results=results))
    body=struct.pack('<I',len(info))+info+b''.join(payload)
    tmp=target.with_suffix('.tmp')
    tmp.write_bytes(body)
    tmp.replace(target)
    return len(body),sum(len(r['missing'])for r in results)


def task_file(q,key,windows):
    return q.folder/(digest(compact([key,list(windows)]))+'.part')

def build_early(indices,workers=3,budget=300<<20):
    from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
    with cache.job_lease('owner-faces'),cache.write_space(budget):
        q=Projection()
        q.folder.mkdir(exist_ok=True)
        used=0
        with ThreadPoolExecutor(workers) as pool:
            for idx in indices:
                tick=time.time()
                pending=set()
                count=0
                def collect():
                    nonlocal used,count,pending
                    done,pending=wait(pending,return_when=FIRST_COMPLETED)
                    for job in done:
                        size,miss=job.result()
                        used+=size
                        count+=1
                        if count%10==0 or miss:print(idx,count,miss,used,round(time.time()-tick),flush=True)
                        if used+32*1024**2>budget:raise OSError('Stage reservation limit')
                for task in q.earlier(idx):
                    if task_file(q,task[0],task[2]).exists():continue
                    pending.add(pool.submit(compute,q,task))
                    if len(pending)>=workers:collect()
                while pending:collect()
                print('finished',idx,count,used,round(time.time()-tick),flush=True)


def write_candidate(path,data):
    with cache.write_space(len(data)+4096):
        path.write_bytes(data)

def world(q):
    # One administrative unit can have many islands. The witness of *each*
    # component is generated in the same CRS, before any display operation.
    import contextlib
    from functools import lru_cache
    meta=q.meta
    polity=meta['polities']
    owners={p['id']:p['pointId'] for p in polity}
    tables=defaultdict(list)
    src=q.plan['inputs']
    def resource(name):
        return cache.point_object(src['内点政权场/'+name])
    for a,b,tier,who,*_,pos,n in pu.ROW.iter_unpack(resource('world-units.idx').read_bytes()):
        if tier&3!=1:continue
        tables[who].append((a,b,int(bool(tier&8)),pos,n))
    out=[]
    with contextlib.ExitStack() as scope:
        streams=[scope.enter_context(resource(k).open('rb')) for k in ['world-units.bin','units.bin']]
        @lru_cache(None)
        def sample(i,pos,n):
            f=streams[i]
            f.seek(pos)
            raw=f.read(n)
            parts=np.asarray(gl.polygons(raw),object)
            probe=sh.point_on_surface(parts)
            valid=sh.contains(parts,probe)
            for j in np.flatnonzero(~valid):
                pieces=sh.get_parts(sh.make_valid(parts[j]))
                probe[j]=sh.point_on_surface(pieces[np.argmax(sh.area(pieces))])
            dots=sh.get_coordinates(probe)
            return dots,sh.area(parts).sum()
        for idx,groups in q.groups.items():
            if not any(b>pu.WORLD for a,b,*_ in groups):continue
            name=polity[idx]['id']
            family=[owners[name]]+[owners[k]for k,v in meta['territories'].items()
                    if k in owners and meta['codes'].get(v.get('parent'))==name and v.get('source')==v.get('parent')]
            dates=sorted({max(pu.WORLD,d) for a,b,*_ in groups for d in (a,b)}
                        |{d for pid in family for a,b,*_ in tables[pid]for d in (a,b)})
            for t,u in zip(dates,dates[1:]):
                active=[q.rows[i:i+n] for a,b,i,n in groups if a<=t<b]
                if not active:continue
                witness=np.concatenate(active)
                wanted={tuple(x['xy']):int(x['level'])for x in witness}
                if len(wanted)!=len(witness):raise ValueError(('Conflicting world points',name,t))
                for pid in family:
                    spans=[]
                    hits=0
                    for a,b,k,pos,n in tables[pid]:
                        if not a<=t<b:continue
                        dots,area=sample(k,pos,n)
                        grade=[wanted.pop(tuple(xy),0)for xy in dots]
                        hits+=sum(bool(x)for x in grade)
                        spans.append([k,pos,n,grade])
                    if hits:
                        out.append(dict(owner=polity[q.ids[pid]]['id'],palette=name,start=t,end=u,units=spans,hits=hits))
                if wanted:raise ValueError(('Missing world witness',name,t,len(wanted),list(wanted.items())[:3]))
            print('World',name,len(out),sample.cache_info(),flush=True)
    return out


def shape_rings(raw,grades=None):
    m=struct.unpack_from('<I',raw,32)[0]
    h=36+24*m
    n=struct.unpack_from('<I',raw,h)[0]
    lengths=np.frombuffer(raw,'<u4',n,h+8)
    if grades is None:grades=[0]*m
    parts=np.frombuffer(raw,'<u4',m*6,36).reshape(-1,6)[:,5]
    levels=np.repeat(grades,parts)
    if len(levels)!=n:raise ValueError('Incomplete unit components')
    return lengths,levels,xy_of(raw).view('<u8').ravel()

def decode_index(raw,block):
    data=zlib.decompress(block)
    n,m,k=struct.unpack_from('<III',data)
    if len(data)!=12+8*n+8*k+4*m:raise ValueError('Invalid connectivity size')
    grade=np.frombuffer(data,'<u4',n,12)
    counts=np.frombuffer(data,'<u4',n,12+n*4)
    extra=np.frombuffer(data,'<u8',k,12+n*8)
    indices=np.cumsum(np.frombuffer(data,'<i4',m,12+8*n+8*k))
    coords=np.r_[xy_of(raw).view('<u8').ravel(),extra]
    if counts.sum()!=m or counts.min()<3 or indices.min()<0 or indices.max()>=len(coords):
        raise ValueError('Invalid point or ring extent')
    return counts,grade,coords[indices]

def chains(paths):
    # Splice complete shared runs. Vertices at a high-valence junction may
    # admit several tours, all with the same even-odd coverage.
    graph=defaultdict(set)
    for i,p in enumerate(paths):
        graph[p[0]].add(i*2)
        graph[p[-1]].add(i*2+1)
    if any(len(v)%2 for v in graph.values()):raise ValueError('Open ownership perimeter')
    for p in paths:
        head=p[0]
        while graph[head]:
            at=head
            ring=[]
            while True:
                j=graph[at].pop()
                a=paths[j//2]
                if j&1:a=a[::-1]
                ring.append(a[:-1])
                at=a[-1]
                graph[at].remove(j^1)
                if at==head:break
            seq=np.concatenate(ring)
            if len(seq)>=3:yield seq

def parity_edges(x,counts):
    end=counts.cumsum(dtype=np.int64)
    y=np.roll(x,-1)
    y[end-1]=x[end-counts]
    return (np.minimum(x,y)<<32)|np.maximum(x,y)

def odd_indices(values):
    order=values.argsort()
    a=values[order]
    start=np.flatnonzero(np.r_[True,a[1:]!=a[:-1]])
    return order[start[(np.diff(np.r_[start,len(a)])&1)!=0]]

def close_world(raw,components):
    # Resolve centimetre-scale contour disagreements before rasterization.
    # Edge keys are exact (two 32-bit vertex indices), never lossy hashes.
    original,_,xy=shape_rings(raw)
    sizes,grades,coords=[np.concatenate(group)for group in zip(*components)]
    vertices,ids=np.unique(np.r_[xy,coords],return_inverse=True)
    ids=ids.astype('u8')
    outer=parity_edges(ids[:len(xy)],original)
    unit=ids[len(xy):]
    edges=parity_edges(unit,sizes)
    labels=np.repeat(grades,sizes)
    combined=np.r_[edges,outer]
    odd_at=odd_indices(combined)
    ids_at=combined[odd_at]
    odd_at=odd_at[(ids_at>>32)!=(ids_at&0xffffffff)]
    odd=combined[odd_at]
    # Resolve residual circuits at a noded contour (rounded junctions,
    # differently split collinear runs and make_valid slivers). Never
    # assign a different sovereign. The exact original perimeter wins.
    corrections=defaultdict(list)
    if len(odd):
        from collections import Counter
        incident={int(edges[i]):int(labels[i]) for i in odd_at if i<len(edges)}
        paths=list(np.column_stack((odd>>32,odd&0xffffffff)))
        for loop in chains(paths):
            votes=Counter()
            a=int(loop[-1])
            for node in loop:
                b=int(node)
                grade=incident.get((min(a,b)<<32)|max(a,b))
                if grade is not None:votes[grade]+=1
                a=b
            grade=votes.most_common(1)[0][0] if votes else 0
            corrections[grade].append(loop)
    level_values=[]
    rings=[]
    for grade in sorted(set(map(int,grades))|set(corrections)):
        selected=np.flatnonzero(labels==grade)
        extra=corrections[int(grade)]
        seq=np.r_[unit[selected],*extra]
        counts=np.r_[sizes[grades==grade],np.array(list(map(len,extra)),dtype='i8')]
        codes=parity_edges(seq,counts)
        keep=np.zeros(len(seq),dtype=bool)
        keep[odd_indices(codes)]=True
        keep[(codes>>32)==(codes&0xffffffff)]=False
        start=0
        parts=[]
        for count in counts:
            end=start+count
            path=seq[start:end]
            mask=keep[start:end]
            start=end
            if mask.all():
                rings.append(path)
                level_values.append(int(grade))
            elif mask.any():
                # Start immediately after a removed edge, so no kept run wraps.
                pivot=np.flatnonzero(~mask)[0]+1
                path=np.roll(path,-pivot)
                mask=np.roll(mask,-pivot)
                a=np.flatnonzero(mask&~np.roll(mask,1))
                b=np.flatnonzero(mask&~np.roll(mask,-1))
                parts.extend(path[i:j+2] for i,j in zip(a,b,strict=True))
        for ring in chains(parts):
            rings.append(ring);level_values.append(int(grade))
    lengths=np.array(list(map(len,rings)),dtype='<u4')
    coords=np.concatenate(rings)
    # The entire perimeter, including every hole, must match exactly.
    check=np.r_[outer,parity_edges(coords,lengths)]
    check=check[(check>>32)!=(check&0xffffffff)]
    if len(odd_indices(check)):raise ValueError('Shared edge mismatch')
    lookup=np.full(len(vertices),-1,'i8')
    lookup[ids[:len(xy)]]=np.arange(len(xy))
    more=np.unique(coords[lookup[coords]<0])
    lookup[more]=len(xy)+np.arange(len(more))
    delta=np.diff(lookup[coords],prepend=0).astype('<i4')
    data=b''.join((struct.pack('<III',len(lengths),len(delta),len(more)),
        np.asarray(level_values,'<u4').tobytes(),lengths.tobytes(),vertices[more].tobytes(),delta.tobytes()))
    return zlib.compress(data,3),len(odd)

def prepare_world(q,windows):
    files=[cache.point_object(q.plan['inputs']['内点政权场/'+k]) for k in ['world-units.bin','units.bin','shapes.bin']]
    tables=[]
    for w in windows:
        idx=next(i for i,v in enumerate(q.meta['polities']) if v['id']==w['owner'])
        (start,n),={(r['byteOffset'],r['byteLength'])for a,b,r in q.records[idx] if a<w['end'] and w['start']<b}
        target=q.folder/('world-'+digest(compact(w))+'.bin')
        if not target.exists():
            def get(k,x,y):
                with files[k].open('rb') as f:
                    f.seek(x);return f.read(y)
            raw=get(2,start,n)
            components=[shape_rings(get(k,x,y),grades) for k,x,y,grades in w['units']]
            block,changed=close_world(raw,components)
            decode_index(raw,block)
            write_candidate(target,block)
            print('Closed',idx,w['start'],changed,len(block),flush=True)
        item={k:v for k,v in w.items()if k!='units'}
        tables.append((dict(item,offset=start,length=n),target))
    return tables


def read_part(path):
    with path.open('rb')as f:
        z=json.loads(f.read(int.from_bytes(f.read(4),'little')))
        for row in z['results']:
            payload=f.read(row['size'])
            if digest(payload)!=row['hash']:raise ValueError('Connectivity checksum')
            yield z,row,payload
        if f.read(1):raise ValueError('Trailing face bytes')

def normalized(q,z,row):
    return q.folder/('closed-'+str(z['offset'])+'-'+row['hash']+'.bin')

def normalize_parts(owners,rank=0,workers=1,limit=140<<20):
    with cache.job_lease('owner-verify'),cache.write_space(limit):
        q=Projection()
        tick=time.time()
        used=0;count=0
        paths=sorted(q.folder.glob('*.part'),key=lambda p:p.stat().st_size)
        for path in paths:
            for z,row,payload in read_part(path):
                if z['owner'] not in owners or int(row['hash'][:6],16)%workers!=rank:continue
                target=normalized(q,z,row)
                if target.exists():continue
                with q.shapes.open('rb') as f:
                    f.seek(z['offset'])
                    raw=f.read(z['length'])
                decoded=decode_index(raw,payload)
                block,n=close_world(raw,[decoded])
                counts,levels,pts=decode_index(raw,block)
                if not len(levels) or int(levels.max())>=len(q.meta['levels']):
                    raise ValueError('Invalid ownership labels')
                used+=len(block)
                if used>limit:raise ValueError('Exceeded normalization grant')
                temp=target.with_suffix('.private')
                temp.write_bytes(block)
                temp.replace(target)
                count+=1
                if count%20==0:print(rank,count,used,round(time.time()-tick),flush=True)
        print('Closed',rank,count,used,round(time.time()-tick),flush=True)


def window_components(q):
    # Island palette periods are selectors of complete components. A window
    # intersecting only part of a component must never create a new outline.
    styles=mg.read('政权归属场/inks.json')
    for palette,definition in styles['sharedPalettes'].items():
        for span in definition.get('periods',[]):
            if not span.get('windows'):continue
            idx=next(i for i,p in enumerate(q.meta['polities'])if p['id']==span['owner'])
            value=q.meta['levels'].index(span['ink'])
            batches=defaultdict(list)
            for start,end,r in q.records[idx]:
                a,b=max(start,number(span['start'])),min(end,number(span['until']))
                if a<b:batches[r['byteOffset'],r['byteLength']].append((a,b))
            for (offset,size),periods in batches.items():
                with q.shapes.open('rb') as f:
                    f.seek(offset);raw=f.read(size)
                m=struct.unpack_from('<I',raw,32)[0]
                table=np.frombuffer(raw,'<f4',6*m,36).reshape(-1,6)
                w,s,e,n=table[:,:4].T
                grade=np.zeros(m,dtype='<u4')
                for x,y,u,v in span['windows']:
                    inside=(w>=x)&(s>=y)&(e<=u)&(n<=v)
                    meets=(w<u)&(s<v)&(e>x)&(n>y)
                    if not inside.any() or np.any(inside!=meets):raise ValueError('Island selector crosses an owner')
                    grade[inside]=value
                counts,levels,xy=shape_rings(raw,grade)
                delta=np.ones(len(xy),'<i4');delta[0]=0
                block=zlib.compress(b''.join((struct.pack('<III',len(counts),len(xy),0),
                    levels.astype('<u4').tobytes(),counts.tobytes(),delta.tobytes())),3)
                for a,b in bf.merged(periods):
                    yield dict(owner=span['owner'],palette=palette,start=a,end=b,offset=offset,length=size),block

def validate_header(header,files,plan,meta):
    if header['version']!=3:
        raise ValueError('Unexpected ownership index version')
    keys=(HEADER,INDEX,'政权归属场/points.bin','边界场/edges.bin','内点政权场/shapes.bin')
    if any(files[k]!=plan['inputs'][k]for k in keys) or (header['points']!=meta['sha256'] or
            header['edges']!=meta['boundary']['edges'] or header['index']!=files[INDEX] or
            header['levels']!=meta['levels']):raise ValueError('Stale ownership projection')
    by_owner=defaultdict(list)
    known=defaultdict(list)
    for r in plan['history']['records']:
        name=meta['polities'][r['polityIndex']]['id']
        known[name,r['byteOffset'],r['byteLength']].append((number(r['fromDate']),number(r['untilDate'])))
    runs={}
    for w in header['windows']:
        name=w['owner']
        a,b=w['start'],w['end']
        if not a<b<=bf.POLITICAL_END or not any(x<=a and b<=y for x,y in
                bf.merged(known[name,w['offset'],w['length']])):
            raise ValueError(('Owner shape not active',name,a,b))
        by_owner[name].append((a,b))
        key=(w['size'],w['hash'])
        if w['size']<=0 or runs.setdefault(w['index'],key)!=key:raise ValueError('Overlapping face index')
    for name,seq in by_owner.items():
        seq.sort()
        if any(x[1]>y[0] for x,y in zip(seq,seq[1:])):raise ValueError(('Overlapping owners',name))
    end=0
    for start,(size,h)in sorted(runs.items()):
        if start<end or len(h)!=64:raise ValueError('Overlapping ownership data')
        end=start+size
    if end>header['size'] or not runs:raise ValueError('Missing ownership topology')
    if any(p['owner']not in by_owner for p in header['owners']):raise ValueError('Unbound grade owner')

def assemble(q):
    from storage import field_store as fs
    from contextlib import closing
    if mg.parent()!=q.rev:raise ValueError('Parent changed')
    with closing(fs.reader(DATA))as db:before=fs.logical_files(db)
    old=mg.read(HEADER)
    release=q.folder/'release'
    release.mkdir(exist_ok=True)
    (release/'内点政权场').mkdir(exist_ok=True)
    def write(key,obj):
        file=release/key
        file.parent.mkdir(exist_ok=True)
        write_candidate(file,compact(obj))
        return fs.filehash(file)
    offsets={}
    body=bytearray()
    rows=[]
    clipped=[]
    def add(row,block):
        h=digest(block)
        if h not in offsets:
            offsets[h]=len(body)
            body.extend(block)
        rows.append(dict(row,index=offsets[h],size=len(block),hash=h))
    for idx in q.groups:
        owner=q.meta['polities'][idx]['id']
        for key,cuts,windows in q.earlier(idx):
            path=task_file(q,key,windows)
            for (z,s,_),(groups,dates) in zip(read_part(path),windows.items(),strict=True):
                block=normalized(q,z,s).read_bytes()
                if (s['counts']!=sum(n for i,n in groups) or bf.merged(dates)!=list(map(tuple,s['periods']))
                        or (z['owner'],z['offset'],z['length'])!=key[:3]):raise ValueError('Stale stage')
                if s['missing']:
                    with q.shapes.open('rb')as f:
                        f.seek(z['offset']);raw=f.read(z['length'])
                    polygons=gl.polygons(raw)
                    for xy in s['missing']:
                        d=float(sh.distance(sh.boundary(polygons),sh.Point(xy)).min())
                        if not 0<=d<1:raise ValueError(('Unresolved witness',idx,xy,d))
                        clipped.append([idx,xy,d,s['periods']])
                for a,b in s['periods']:
                    add(dict(owner=owner,palette=owner,start=a,end=b,offset=z['offset'],length=z['length']),block)
        print('Bound',owner,len(rows),len(body),flush=True)
    for row,file in prepare_world(q,world(q)):add(row,file.read_bytes())
    for row,block in window_components(q):add(row,block)
    rows.sort(key=lambda w:(w['owner'],w['start']))
    merged=[]
    for r in rows:
        if merged and merged[-1]['end']==r['start'] and all(merged[-1][k]==r[k]for k in
                ('owner','palette','index','offset','length')):
            merged[-1]['end']=r['end']
        else:merged.append(r)
    write_candidate(release/INDEX,body)
    owners=[dict(owner=w['owner'],origin=w['origin'],inks=w['inks'] if 'inks' in w else sorted({s['ink'] for s in w['spans']}))
            for w in old['owners']]
    h=dict(version=3,index=digest(body),size=len(body),levels=q.meta['levels'],
        points=q.meta['sha256'],edges=q.meta['boundary']['edges'],windows=merged,owners=owners,
        origin=old['origin'],spans=old['spans'])
    inputs=q.plan['inputs']
    inputs.pop(OLD,None)
    inputs[INDEX]=h['index']
    inputs[HEADER]=write(HEADER,h)
    after={**before,**inputs,PLAN:write(PLAN,q.plan)}
    after.pop(OLD,None)
    validate_header(h,after,q.plan,q.meta)
    pu.validate_mapping(q.plan,after)
    if any(before[k]!=v for k,v in inputs.items()if k not in (INDEX,HEADER)):raise ValueError('Source drift')
    # Only topology references changed. Keep the actual name glyphs intact.
    for k in pu.IMPRINTS:
        header=mg.read(k)
        if any(before[key]!=v for key,v in header['sources'].items()):raise ValueError('Stale artwork')
        header['sources'][PLAN]=after[PLAN]
        write(k,header)
    write_candidate(q.folder/'parent',q.rev.encode())
    write_candidate(q.folder/'clipped.json',compact(clipped))
    print('Shared ownership',len(merged),len(body),len(clipped),flush=True)
    return release
