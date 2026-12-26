"""Update control-level rings in affected owner windows, preserving all other offsets."""
from collections import defaultdict
from hashlib import sha256
import numpy as np
import shapely as sh
from storage import boundary_projection as bp, ownership_faces as of


def polygonal(g):
    return bp.gl.poly(g) if g.area else sh.Polygon()


def grade_gain(previous,current):
    # Match the stored county and control vertices before subtracting. Otherwise
    # clipping against the stored edge can create two different rounded endpoints.
    current=bp.pu.merged_unit_polygon(current)
    if previous.is_empty:return current
    return polygonal(current.difference(bp.pu.merged_unit_polygon(previous)))


def modified(raw,block,target,paint):
    """Intersect parity rings with the delta before union. Preserve all other loops."""
    counts,grades,coords=of.decode_index(raw,block)
    xy=coords.view('<f4').reshape(-1,2)
    ends=counts.cumsum(dtype='i8')
    starts=np.r_[0,ends[:-1]]
    w,s,e,n=paint.region.bounds
    hit=((np.minimum.reduceat(xy[:,0],starts)<=e)&(np.maximum.reduceat(xy[:,0],starts)>=w)&
         (np.minimum.reduceat(xy[:,1],starts)<=n)&(np.maximum.reduceat(xy[:,1],starts)>=s))
    local=defaultdict(sh.Polygon)
    sh.prepare(paint.region)
    for i in np.flatnonzero(hit):
        ring=sh.Polygon(xy[starts[i]:ends[i]])
        if not paint.region.intersects(ring):continue
        # Clip only the runs that enter the edit window before resolving
        # self-touching contours. A parity loop can span a whole continent.
        clipped=sh.clip_by_rect(ring,w-1,s-1,e+1,n+1)
        part=polygonal(polygonal(clipped).intersection(paint.region))
        if part.area:
            grade=int(grades[i])
            local[grade]=local[grade].symmetric_difference(part)
    domain=sh.union_all(list(local.values()))
    if raw!=target:
        old=bp.geometry(raw)
        new=bp.geometry(target)
        domain=polygonal(domain.difference(old.difference(new)).union(new.difference(old)))
    extra=[]
    for grade in sorted(set(local)|set(paint.by_grade)):
        goal=polygonal(domain.intersection(paint.by_grade.get(grade,sh.Polygon())))
        delta=polygonal(local[grade].symmetric_difference(goal))
        for ring in sh.get_rings(sh.get_parts(delta)):
            seq=sh.get_coordinates(ring)[:-1].astype('<f4').view('<u8').ravel()
            seq=seq[seq!=np.roll(seq,1)]
            if len(seq)>=3:extra.append((np.array([len(seq)],'<u4'),np.array([grade],'<u4'),seq))
    if not extra and raw==target:return block
    if raw!=target:
        out,_=of.close_world(target,[(counts,grades,coords),*extra])
    else:
        # The two sides must toggle precisely the same edges. Merge the toggles
        # into the affected rings only, without rounding any inherited vertex.
        sizes,labels,vertices=[np.concatenate(g) for g in zip(*extra)]
        _,ids=np.unique(vertices,return_inverse=True)
        if len(of.odd_indices(of.parity_edges(ids.astype('u8'),sizes))):
            raise ValueError('Grade transfer changes the sovereign perimeter')
        out=reconnect(raw,block,counts,grades,coords,starts,ends,hit,extra)
    of.decode_index(target,out)
    return out


def reconnect(raw,block,counts,grades,coords,starts,ends,hit,extra):
    import struct,zlib
    data=zlib.decompress(block)
    n,m,k=struct.unpack_from('<III',data)
    literals=np.frombuffer(data,'<u8',k,12+n*8)
    positions=np.cumsum(np.frombuffer(data,'<i4',m,12+n*8+k*8))
    keep=np.ones(n,bool)
    fresh=[]
    order=[]
    add=[]
    base=of.xy_of(raw).nbytes//8+k
    for grade in sorted(set(int(g[0]) for _,g,_ in extra)):
        first=len(fresh)
        paths=[p for _,g,p in extra if g[0]==grade]
        nodes=np.unique(np.concatenate(paths))
        # Use the existing vertex indices on both sides. Only the new nodes
        # need literals, even if the shared loop includes an entire coastline.
        ref=np.full(len(nodes),-1,'i8')
        dirty=[]
        for i in np.flatnonzero(hit&(grades==grade)):
            path=coords[starts[i]:ends[i]]
            ix=np.flatnonzero(np.isin(path,nodes))
            if len(ix):
                dirty.append(i)
                ref[np.searchsorted(nodes,path[ix])]=positions[starts[i]+ix]
        unknown=ref<0
        ref[unknown]=base+np.arange(unknown.sum())
        add.append(nodes[unknown])
        base+=unknown.sum()
        paths=[ref[np.searchsorted(nodes,p)] for p in paths]
        for i in dirty:
            keep[i]=False
            path=positions[starts[i]:ends[i]].copy()
            points=coords[starts[i]:ends[i]]
            ix=np.flatnonzero(np.isin(points,nodes))
            path[ix]=ref[np.searchsorted(nodes,points[ix])]
            paths.append(path)
        sizes=np.array(list(map(len,paths)))
        edges=of.parity_edges(np.concatenate(paths).astype('u8'),sizes)
        take=np.zeros(len(edges),bool)
        take[of.odd_indices(edges)]=True
        take[(edges>>32)==(edges&0xffffffff)]=False
        runs=[]
        for path,mask in zip(paths,np.split(take,sizes.cumsum()[:-1])):
            if mask.all():
                fresh.append((grade,path))
            elif mask.any():
                pivot=np.flatnonzero(~mask)[0]+1
                path,mask=np.roll(path,-pivot),np.roll(mask,-pivot)
                a=np.flatnonzero(mask&~np.roll(mask,1))
                b=np.flatnonzero(mask&~np.roll(mask,-1))
                runs.extend(path[i:j+2] for i,j in zip(a,b,strict=True))
        fresh.extend((grade,p) for p in of.chains(runs))
        order.extend((dirty+[n]*(len(fresh)-first))[:len(fresh)-first])
    lengths=np.r_[counts[keep],np.array([len(p) for g,p in fresh],'<u4')]
    owners=np.r_[grades[keep],np.array([g for g,p in fresh],'<u4')]
    new=np.concatenate(add)
    seq=np.argsort(np.r_[np.flatnonzero(keep),np.asarray(order,dtype='i8')],kind='stable')
    runs=[positions[starts[i]:ends[i]] for i in np.flatnonzero(keep)]+[p for g,p in fresh]
    lengths,owners=lengths[seq],owners[seq]
    pos=np.concatenate([runs[i] for i in seq])
    delta=np.diff(pos,prepend=0).astype('<i4')
    return zlib.compress(b''.join((struct.pack('<III',len(lengths),len(pos),k+len(new)),
        owners.tobytes(),lengths.tobytes(),literals.tobytes(),new.tobytes(),delta.tobytes())),3)


def witnesses(meta,owner,lo,hi):
    from storage.point_migration import POINT_V2
    from storage.field_sources import DATA
    # Each group is homogeneous in owner and dates. Check its first row
    # before requesting the rest. The catalog pins the immutable source.
    rows=[np.empty(0,POINT_V2)]
    with (DATA/'政权归属场/points.bin').open('rb') as f:
        for g in meta['levelMeta']['groups']:
            if g['owner']!=owner:continue
            p,n=g['pointFirst'],g['pointCount']
            f.seek(p*POINT_V2.itemsize)
            head=np.frombuffer(f.read(POINT_V2.itemsize),POINT_V2)[0]
            if head['start']>=hi or head['end']<=lo:continue
            f.seek(p*POINT_V2.itemsize)
            part=np.frombuffer(f.read(n*POINT_V2.itemsize),POINT_V2,count=n)
            if not (part['id']==owner).all():raise ValueError('Invalid control group')
            rows.append(part)
    return np.concatenate(rows)


def update(plan,files,levels,jobs,layers,world):
    from types import SimpleNamespace
    from storage.boundary_edit import stamp
    from storage.boundary_field import day
    meta=layers['政权归属场']
    owners={p['id']:p['pointId'] for p in meta['polities']}
    current=defaultdict(list)
    for row in plan['history']['records']:
        name=meta['polities'][row['polityIndex']]['id']
        current[name].append((day(row['fromDate']),day(row['untilDate']),row))
    result=[]
    out=bp.Product(bp.INDEX,files)
    shapes=bp.Product(bp.SHAPES,files)
    memo={}
    dirty=set()
    for window in levels['windows']:
        name=window['owner']
        lo,hi=window['start'],window['end']
        records=[(a,b,row) for a,b,row in current[name] if lo<b and hi>a]
        relevant=[]
        for i,job in enumerate(jobs):
            a,b,removed,added,periods,left,right,_,role=job
            if a>=hi or b<=lo:continue
            box=sh.box(*sh.total_bounds(bp.ed.lines(np.vstack([removed,added]))))
            if any(box.intersects(sh.box(*row['bounds'])) for _,_,row in records):
                relevant.append(i)
        if not relevant:
            result.append(window)
            continue
        if lo>=bp.pu.WORLD and not any(jobs[i][-1]&2 for i in relevant) and not any(
                a<hi and b>lo and owner==owners[name] for a,b,owner,_,_ in world.transfers):
            result.append(window)
            continue
        first=max(lo,min(jobs[i][0] for i in relevant))
        last=min(hi,max(jobs[i][1] for i in relevant))
        owned=witnesses(meta,owners[window.get('palette',name)],first,last)
        dates={lo,hi}
        if world:
            dates.update(d for a,b,owner,_,_ in world.transfers if owner==owners[name] for d in (a,b))
        for i in relevant:
            for q in jobs[i][4]:dates.update([day(q['start']),day(q['until'])])
        dates.update(t for a,b,_ in records for t in (a,b))
        dates.update(np.unique(np.r_[owned['start'],owned['end']]).tolist())
        for t,u in bp.spans(d for d in dates if lo<=d<=hi):
            row,=[r for a,b,r in records if a<=t<b]
            window_out=dict(window,start=t,end=u)
            active=[i for i in relevant if jobs[i][0]<=t<jobs[i][1]]
            off,size=row['byteOffset'],row['byteLength']
            if active:
                edits=[]
                if world and t>=bp.pu.WORLD:
                    sample=owned[(owned['start']<=t)&(t<owned['end'])]
                    for start,end,owner,shape,gain in world.transfers:
                        if not start<=t<end or owner!=owners[name]:continue
                        # Modern levels are carried by the administrative parent component.
                        components=sh.get_parts(shape)
                        for part in sh.get_parts(gain):
                            shared=sh.length(sh.intersection(sh.boundary(components),part.boundary))
                            if not shared.any():raise ValueError('Unattached administrative gain')
                            component=components[shared.argmax()]
                            hits=sample[sh.contains_xy(component,*sample['xy'].T)]
                            labels=set(map(int,hits['level']))
                            if len(labels)>1:raise ValueError('Conflicting parent control grades')
                            edits.append((part,next(iter(labels),0)))
                for i in active:
                    _,_,_,_,_,left,right,_,role=jobs[i]
                    if t>=bp.pu.WORLD and not role&2:continue
                    before,after=bp.changed_faces(bp.segment_ranges(left,t,3),bp.segment_ranges(right,t,3))
                    if not len(after):continue
                    footprint=sh.coverage_union_all(after)
                    if not footprint.intersects(sh.box(*row['bounds'])):continue
                    sample=owned[(owned['start']<=t)&(t<owned['end'])]
                    sample=sample[sh.contains_xy(footprint,*sample['xy'].T)]
                    grades,lost=of.classify(after,sample)
                    if len(lost):raise ValueError('Control witness on changed edge at '+stamp(t))
                    if (off,size)==(window['offset'],window['length']):
                        if not len(sample):continue
                        old_grades,lost=of.classify(before,sample)
                        if len(lost):raise ValueError('Unmatched control witness at '+stamp(t))
                        for label in np.unique(grades):
                            new=sh.coverage_union_all(after[grades==label])
                            prev=sh.coverage_union_all(before[old_grades==label])
                            delta=grade_gain(prev,new)
                            if delta.area:edits.append((delta,int(label)))
                        continue
                    edits.extend(zip(after,grades.tolist()))
                if edits:
                    per_grade=defaultdict(list)
                    for face,level in edits:per_grade[level].append(face)
                    parts={k:sh.union_all(v) for k,v in per_grade.items()}
                    region=sh.union_all(list(parts.values()))
                    key=(window['index'],off,tuple((k,g.wkb) for k,g in sorted(parts.items())))
                    if key not in memo:
                        raw=shapes.read(window['offset'],window['length'])
                        target=raw if off==window['offset'] else bp.br.piece(files,bp.SHAPES,off,size)
                        old=out.read(window['index'],window['size'])
                        if sha256(old).hexdigest()!=window['hash']:raise ValueError('Corrupt control block')
                        block=modified(raw,old,target,SimpleNamespace(region=region,by_grade=parts))
                        memo[key]=dict(index=window['index'] if block==old else out.append(block),
                                       size=len(block),hash=sha256(block).hexdigest(),offset=off,length=size)
                    window_out.update(memo[key])
                    if window_out['hash']!=window['hash']:dirty.add((name,t,u))
            if result and result[-1]['end']==t and dict(result[-1],start=t,end=u)==window_out:
                result[-1]['end']=u
            else:result.append(window_out)
    if any(j[-1]&2 for j in jobs) and not dirty:raise ValueError('No control grade affected')
    levels.update(windows=result,index=out.publish(files),size=out.end)
    return dirty
