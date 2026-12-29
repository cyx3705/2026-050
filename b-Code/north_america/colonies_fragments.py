"""DATA-HISTORICAL-FRAGMENTS-001. Audit all eras and retire unoccupied slivers in historical faces.

Never delete an outer shell by dimensions. The only transfers are three
documented crop remnants with paired, exact holes and generated witnesses.
"""
from collections import Counter, defaultdict
import struct
import numpy as np
import shapely as sh
from north_america import colonies_corrections as co
from north_america.colonies_corrections import (
    DATA, POL, POINTS, POINT_V2, EDGES, BRITAIN, REVOLUTION, bp, ed, fs, pub,
    cc, of, h, cache, logical_files, closing, day, stamp, sha256, uuid4, json
)


def rings(raw):
    count=struct.unpack_from('<I',raw,32)[0]
    cells=np.frombuffer(raw,'<u4',count*6,36).reshape(-1,6)
    sizes,_,packed=of.shape_rings(raw)
    xy=packed.view('<f4').reshape(-1,2)
    starts=np.empty(len(sizes),int)
    starts[0]=0
    starts[1:]=np.cumsum(sizes[:-1])
    heads=cells[:,4]
    interior=np.ones(len(sizes),bool)
    interior[heads]=False
    return xy,starts,sizes,interior


def census(plan,meta):
    records=defaultdict(list)
    for r in plan['history']['records']:
        if r['byteLength']:records[r['byteOffset'],r['byteLength']].append(r)
    tally=Counter()
    holes=defaultdict(list)
    outlines=defaultdict(list)
    for (pos,n),rows in sorted(records.items()):
        raw=cc.packed(bp.SHAPES,pos,n)
        xy,starts,sizes,inner=rings(raw)
        who=meta['polities'][rows[0]['polityIndex']]['id']
        tally.update(shapes=1,intervals=len(rows),shells=int((~inner).sum()),holes=int(inner.sum()))
        for i in np.flatnonzero(inner):
            if sizes[i]>1500:continue
            v=xy[starts[i]:starts[i]+sizes[i]]
            p=sh.Polygon(v)
            area=p.area
            if not p.length:continue
            if area/p.length<250 or not p.is_valid:
                holes[who,sha256(v.tobytes()).digest()].append((p,rows))
        if len(starts)>1:
            hulls=np.flatnonzero(~inner)
            lengths=sizes[hulls]
            for i in hulls[(lengths<=100)&(lengths>=3)]:
                v=xy[starts[i]:starts[i]+sizes[i]]
                if np.ptp(v[:,0])+np.ptp(v[:,1])<2000:continue
                poly=sh.Polygon(v)
                if poly.area<250*poly.length:outlines[who,sha256(v.tobytes()).digest()].append((poly,rows))
    print('global',dict(tally),'narrow or invalid holes',len(holes),'narrow shells',len(outlines),flush=True)
    return holes,outlines


def review(plan,meta,points,levels):
    holes,_=census(plan,meta)
    painted={w['owner'] for w in levels['windows']}

    pool={}
    for (who,key),lst in holes.items():
        g=lst[0][0]
        if any(r['untilDate']>'1900-01-01' for _,rows in lst for r in rows):continue
        if who in painted or g.area>250*g.length or g.length>100000:continue
        pool[who,key]=lst
    print('checking',len(pool))
    if not pool:return {}
    a=list(pool)
    regions=[sh.make_valid(lst[0][0])for lst in pool.values()]
    tree=sh.STRtree(regions)
    bad={}
    def reject(i,reason):bad.setdefault(i,reason)
    # Check all witnesses, including control points.
    for j in range(0,len(points),50000):
        group=points[j:j+50000]
        k,ids=tree.query(sh.points(group['xy']),predicate='intersects')
        for p,i in zip(group[k],ids):
            if any(day(rows[0]['fromDate'])<p['end'] and day(rows[-1]['untilDate'])>p['start'] for _,rows in pool[a[i]]):reject(i,'point')
    from north_america.colonies_nodes import coastline
    boxes=sh.bounds(regions)
    for block in coastline(sh.total_bounds(regions)):
        lo=block.reshape(-1,2).min(axis=0);hi=block.reshape(-1,2).max(axis=0)
        if not len(tree.query(sh.box(*lo,*hi))):continue
        for i in np.unique(tree.query(ed.lines(block),predicate='intersects')[1]):reject(i,'shore')
    print('first',Counter(bad.values()),flush=True)
    # For each simultaneous outside map, reject even containment in another outer shell.
    by=defaultdict(list)
    for r in plan['history']['records']:
        if r['byteLength']:by[r['byteOffset'],r['byteLength']].append(r)
    for addr,rows in by.items():
        r=rows[0]
        todo=[]
        for i in tree.query(sh.box(*r['bounds'])):
            if i in bad:continue
            if any(sub[0]['fromDate']<rows[-1]['untilDate'] and sub[-1]['untilDate']>r['fromDate'] for _,sub in pool[a[i]]):
                todo.append(i)
        if not todo:continue
        xy,starts,sizes,inner=rings(cc.packed(bp.SHAPES,*addr))
        lo=np.minimum.reduceat(xy,starts,axis=0);hi=np.maximum.reduceat(xy,starts,axis=0)
        for i in todo:
            w,s,e,n=boxes[i]
            itself=any(sub[0]['byteOffset']==addr[0] for _,sub in pool[a[i]])
            for k in np.flatnonzero((lo[:,0]<=e)&(lo[:,1]<=n)&(hi[:,0]>=w)&(hi[:,1]>=s)):
                if inner[k] and not itself:continue
                v=xy[starts[k]:starts[k]+sizes[k]]
                if inner[k] and sha256(v.tobytes()).digest()==a[i][1]:continue
                g=sh.Polygon(v)
                if itself and not inner[k] and g.contains(regions[i].representative_point()):
                    if g.boundary.intersects(regions[i]) or not g.contains(regions[i]):reject(i,'exterior')
                    continue
                if g.intersects(regions[i]):reject(i,'surface');break
    # A nested island or an unowned hole outside its own enclosing shell is never infill.
    for i,k in enumerate(a):
        if i in bad:continue
        for g,rows in pool[k]:
            if any(meta['polities'][r['polityIndex']]['id']!=k[0] for r in rows):reject(i,'shared')
    print('reject',Counter(bad.values()),'pass',Counter(k[0] for i,k in enumerate(a) if i not in bad),flush=True)
    return {k:pool[k] for i,k in enumerate(a) if i not in bad}


def audit():
    parent=ed.mg.parent()
    plan=ed.mg.read(bp.PLAN)
    meta=ed.mg.read(POL+'.json')
    points=np.frombuffer((DATA/POINTS).read_bytes(),POINT_V2)
    candidates=review(plan,meta,points,ed.mg.read(bp.LEVEL))
    if parent!=ed.mg.parent():raise ValueError('Source moved')
    out=cache.require_staging(cache.workspace(pub.LIVE)/('boundary-edit-'+uuid4().hex))
    out.mkdir()
    result=dict(parent=parent,holes=[
                    [who,key.hex(),list(g.bounds),g.area,[(rows[0]['byteOffset'],rows[0]['fromDate'],rows[-1]['untilDate']) for _,rows in spans]]
                    for (who,key),spans in candidates.items() for g,_ in spans[:1]])
    (out/'audit.json').write_bytes(bp.encode(result))
    print(out.name,flush=True)

# In the 1763 homeland reconstruction the province mask cuts three pieces
# south of Montréal out of the continuous homeland. Date each loss of
# connectivity, not the original witness. Never extrapolate before the split.
HAUD=425
FIRST=day('1764-07-20')
LATER=day('1769-01-01')
CROPS={(-8150109.956714701,5640828.):FIRST,
       (-8227151.56981417,5664430.5):LATER,
       (-8256552.28125,5664855.75):LATER}


def transfer(a,b,owner,xy):
    cut=CROPS.get(tuple(xy))
    if cut is None or owner!=HAUD or b<=cut or a>=REVOLUTION:return [(a,b,owner)]
    spans=[(max(a,cut),min(b,REVOLUTION),BRITAIN)]
    if a<cut:spans.insert(0,(a,cut,owner))
    if b>REVOLUTION:spans.append((REVOLUTION,b,owner))
    return spans


def signature(path):
    return sha256(np.asarray(path.coords[:-1],'<f4').tobytes()).hexdigest()


def interiors(g):
    cells=sh.get_parts(sh.polygonize(sh.get_parts(sh.node(g.boundary))))
    inside=[p for p in cells if g.contains(p.representative_point())]
    if not inside or abs(sum(p.area for p in inside)-g.area)>.01:raise ValueError('Ambiguous parity')
    return [p.representative_point().coords[0] for p in inside]


def filtered(raw,drop,omit):
    """Copy the original ring buffers verbatim, even for weakly simple coast paths."""
    count=struct.unpack_from('<I',raw,32)[0]
    cells=np.frombuffer(raw,'<u4',count*6,36).reshape(-1,6)
    n,_,xy=of.shape_rings(raw)
    keep=np.ones(len(n),bool)
    kept=[]
    delta=0.
    first=0
    seen=set()
    for j,row in enumerate(cells):
        start,length=map(int,row[4:])
        if j in omit:
            if length!=1:raise ValueError('Nested island')
            keep[start]=False
            continue
        for i in range(start+1,start+length):
            if i in drop:
                keep[i]=False
                seen.add(i)
        size=int(keep[start:start+length].sum())
        kept.append((*row[:4],first,size))
        first+=size
    if seen!=set(drop) or len(kept)+len(omit)!=count or not kept:raise ValueError('Missing rings')
    table=np.asarray(kept,'<u4')
    box=table.view('<f4')[:,:4]
    extent=(*box[:,:2].min(axis=0),*box[:,2:].max(axis=0))
    sizes=n[keep].astype('<u4')
    vertices=xy[np.repeat(keep,n)]
    result=(struct.pack('<4dI',*extent,len(table))+table.tobytes()+
            struct.pack('<II',len(sizes),len(vertices))+sizes.tobytes()+vertices.tobytes())
    old=np.r_[0,n.cumsum(dtype=int)].astype(int)
    for i in np.flatnonzero(~keep):
        g=sh.Polygon(xy[old[i]:old[i+1]].view('<f4').reshape(-1,2))
        delta+=g.area if i in drop else -g.area
    return result,delta


class Repair:
    __name__='north_america.colonies_fragments'

    def __init__(self,review,plan,meta):
        if review['parent']!=ed.mg.parent():raise ValueError('Stale audit')
        self.holes=defaultdict(set)
        self.regions={}
        names=meta['polities']
        for who,key,_,_,refs in review['holes']:
            for pos,_,until in refs:
                if until>'1900-01-01':raise ValueError('Modern shape')
                self.holes[who,pos].add(key)
        self.changes={}
        seen=set()
        history=plan['history']['records']
        for r in history:
            owner=names[r['polityIndex']]
            i=owner['pointId']
            a,b=day(r['fromDate']),day(r['untilDate'])
            pos=r['byteOffset']
            key=owner['id'],pos
            if key in self.holes:
                if b>bp.pu.WORLD:raise ValueError('Reused modern shape')
                seen.add(key)
                if pos in self.changes:continue
                raw=cc.packed(bp.SHAPES,pos,r['byteLength'])
                drop={}
                j=0
                for g in bp.gl.polygons(raw):
                    j+=1
                    for path in g.interiors:
                        token=signature(path)
                        if token in self.holes[key]:
                            drop[j]=token
                            self.regions[token]=sh.Polygon(path)
                        j+=1
                if set(drop.values())!=self.holes[key] or len(drop)!=len(set(drop.values())):
                    raise ValueError('Hole identity')
                self.changes[pos]=(drop,set())
        if seen!=self.holes.keys():raise ValueError('Incomplete hole census')
        self.montreal={}
        for r in history:
            a,b=day(r['fromDate']),day(r['untilDate'])
            if b<=FIRST or a>=REVOLUTION or names[r['polityIndex']]['pointId']!=HAUD:continue
            paired,=[p for p in history if p['fromDate']==r['fromDate']
                     and names[p['polityIndex']]['pointId']==BRITAIN]
            if paired['untilDate']!=r['untilDate']:raise ValueError('Unpaired dates')
            def parts(rec):return bp.gl.polygons(cc.packed(bp.SHAPES,rec['byteOffset'],rec['byteLength']))
            pieces=parts(r)
            holes={}
            j=0
            for g in parts(paired):
                j+=1
                for path in g.interiors:
                    holes[j]=sh.Polygon(path)
                    j+=1
            targets={xy for xy,t in CROPS.items() if a>=t}
            omit=set()
            fill=set()
            for xy in targets:
                k,=[k for k,p in enumerate(pieces) if p.contains(sh.Point(xy))]
                piece=pieces[k]
                if not piece.is_valid or len(piece.interiors) or tuple(piece.representative_point().coords[0])!=xy:
                    raise ValueError('Unrecognized crop')
                match,=[j for j,g in holes.items() if g.equals(piece)]
                if not self.montreal.setdefault(xy,piece).equals(piece):raise ValueError('Changed enclave')
                omit.add(k)
                fill.add(match)
            if len(omit)!=len(targets) or len(fill)!=len(omit):raise ValueError('Duplicate crop')
            for rec,change in ((r,({},omit)),(paired,(fill,set()))):
                if self.changes.setdefault(rec['byteOffset'],change)!=change:
                    raise ValueError('Ambiguous shared shape')
        if set(self.montreal)!=set(CROPS):raise ValueError('Missing paired region')
        print('Validated holes',len(self.regions),'paired crops',len(self.montreal),flush=True)

    def retime_boundaries(self,draft):
        # Only retire free-standing loops. Shared vertices and junctions remain
        # in the original graph for province/selection and other dated uses.
        jobs=[]
        for xy,g in self.montreal.items():
            if CROPS[xy]!=LATER:continue
            box=g.buffer(2).bounds
            v=draft.query(LATER,REVOLUTION,box)
            coords=np.asarray(g.exterior.coords)
            expected=ed.coordinates(np.column_stack((coords[:-1],coords[1:])))
            use=np.isin(ed.keys(ed.bf.canonical(v['xy'].astype('<f4').astype(float))),ed.keys(expected))
            selected=v[use]
            if len(selected)!=len(expected) or not np.all((selected['flags']==1)&
                    (selected['start']<=LATER)&(selected['end']>=REVOLUTION)):
                raise ValueError('Unexpected loop reuse')
            geom=sh.line_merge(sh.multilinestrings(ed.lines(selected['xy'])))
            if not geom.is_ring or sh.intersects(geom,ed.lines(v['xy'][~use])).any():
                raise ValueError('Not an isolated ring')
            cut=selected['xy'].copy()
            for j,rows in draft.select(LATER,REVOLUTION,box):
                hit=ed.dated(rows,LATER,REVOLUTION,1)&np.isin(ed.keys(rows['xy']),ed.keys(cut))
                if hit.any():draft.changed[j]=ed.remove_roles(rows,hit,LATER,REVOLUTION,1)
            jobs.append((LATER,REVOLUTION,cut,np.empty((0,4)),1))
        return jobs

    def retime_points(self,base):
        result=base.copy()
        append=[]
        self.spans=Counter()
        for j in np.flatnonzero(base['id']==HAUD):
            r=base[j]
            xy=tuple(r['xy'])
            for k,(a,b,i) in enumerate(transfer(r['start'],r['end'],HAUD,xy)):
                p=r.copy()
                if i==BRITAIN:
                    if r['level'] or r['priority'] or r['flags']!=1:raise ValueError('Explicit control point')
                    self.spans[a,b,xy]+=1
                p['start'],p['end'],p['id']=a,b,i
                if k:append.append(p)
                else:result[j]=p
        for xy,t in CROPS.items():
            spans=sorted((a,b)for a,b,p in self.spans.elements() if p==xy)
            if [a for a,b in spans]+[REVOLUTION]!=[t]+[b for a,b in spans]:raise ValueError('Point gap')
        return np.concatenate([result,np.array(append,dtype=base.dtype)])

    def retime_units(self,rows,append):
        result=[]
        spans=Counter()
        for r in rows:
            for a,b,i in transfer(*r[:2],r[3],r[4:6]):
                if i!=r[3]:
                    if r[4:6]!=r[6:8] or r[2] not in (1,2):raise ValueError('Grouped selection')
                    spans[r[2],a,b,r[4:6]]+=1
                result.append((a,b,r[2],i,*r[4:]))
        if spans!=Counter((k,*s)for s in self.spans.elements() for k in (1,2)):
            raise ValueError('Selection mismatch')
        return result

    def timeline(self,plan,meta,files):
        bins=bp.Product(bp.SHAPES,files)
        updates={}
        changed={}
        balance=defaultdict(float)
        for r in plan['history']['records']:
            pos=r['byteOffset']
            if pos not in self.changes:continue
            a,b=day(r['fromDate']),day(r['untilDate'])
            owner=meta['polities'][r['polityIndex']]
            i=owner['pointId']
            if b>bp.pu.WORLD:raise ValueError('Modern reference')
            if i in (HAUD,BRITAIN):
                if a<FIRST or b>REVOLUTION:raise ValueError('Out of scope')
            elif (owner['id'],pos) not in self.holes:raise ValueError('Shared shape')
            if pos not in updates:
                old=bins.read(pos,r['byteLength'])
                new,delta=filtered(old,*self.changes[pos])
                if i in (HAUD,BRITAIN):
                    targets=[p for p,t in CROPS.items() if a>=t]
                    hits=cc.grades_at(of.shape_rings(new),targets)
                    if not np.all(hits.sum(axis=1)==int(i==BRITAIN)):raise ValueError('Polity parity')
                else:
                    probes=[pt for key in self.changes[pos][0].values() for pt in interiors(self.regions[key])]
                    if cc.grades_at(of.shape_rings(old),probes).any() or not cc.grades_at(of.shape_rings(new),probes)[:,0].all():
                        raise ValueError(('Hole parity',owner['id'],pos))
                updates[pos]=(bins.append(new),len(new),list(struct.unpack_from('<4d',new)),2*delta)
            offset,size,bounds,delta=updates[pos]
            if i in (HAUD,BRITAIN):balance[a]+=delta
            r.update(byteOffset=offset,byteLength=size,bounds=bounds,area=r['area']+delta)
            if r['area']<=0:raise ValueError('Lost polity')
            changed[a,i]=r
        if any(balance.values()):raise ValueError('Area imbalance')
        plan['history']['binSha256']=bins.publish(files)
        print('Changed blocks',len(updates),'records',len(changed),flush=True)
        return bins,changed


def grade(w,raw,a,i):
    n,l,data=cc.original(w)[2]
    use=l>0
    live=(n[use],l[use],data[np.repeat(use,n)])
    components=[of.shape_rings(raw),live,(live[0],live[1]*0,live[2])]
    body,odd=of.close_world(raw,components)
    if odd:raise ValueError('Unclosed grade')
    sites=[xy for xy,t in CROPS.items() if t<=a]
    decoded=of.decode_index(raw,body)
    hits=cc.grades_at(decoded,sites)
    if not hits[:,0].all() or hits[:,1:].any():raise ValueError(('Unexpected grade',stamp(a),hits))
    return body


def prepare(folder):
    with cache.job_lease('boundary-local'):
        workspace=cache.workspace(pub.LIVE)
        audit_dir=cache.require_staging(workspace/folder)
        if audit_dir.parent!=workspace:raise ValueError('Unexpected job')
        review=json.loads((audit_dir/'audit.json').read_bytes())
        plan=ed.mg.read(bp.PLAN)
        meta=ed.mg.read(POL+'.json')
        batch=Repair(review,plan,meta)
        root,report,draft=co.prepare([batch])
        with closing(fs.reader(pub.LIVE)) as db:
            db.execute('BEGIN')
            if pub.head(db)!=report['parent'] or report['parent']!=review['parent']:raise ValueError('Changed baseline')
            base=logical_files(db)
        files=base.copy()
        bp.br.bind(files,EDGES,draft.parts,draft.delta)
        if files[EDGES]!=report['source']:raise ValueError('Source revision')
        co.point_source(root,files,meta,[batch])
        for key in ('边界场/field.json',POL+'.json','省份归属场/points.json'):
            files[key]=fs.filehash(root/key)
        incidence=co.selections(root,files,base,draft,[batch])
        if any(base[k]!=v for k,v in plan['inputs'].items()):raise ValueError('Stale projection')
        plan['boundaryUpdate']=dict(previous=base[bp.PLAN],source=files[EDGES],priorEdges=base[EDGES],
                                    windows=report['edits'],fragmentAudit=review)
        bins,changed=batch.timeline(plan,meta,files)
        levels=h.controls(root,plan,meta,files,bins,render=grade,start=FIRST,end=REVOLUTION,affected={BRITAIN})
        h.finalize(root,base,files,meta,plan,bins,changed,{},levels,incidence)
        stage=cache.require_staging(workspace/('boundary-publish-'+uuid4().hex))
        changes={k:v for k,v in files.items() if base.get(k)!=v}
        print('Candidate',stage.name,flush=True)
        state,files,_=pub.candidate(root,dict(parent=report['parent'],changes=changes,
                         removed=base.keys()-files.keys()),stage)
        pub.seal(stage,report['parent'],state,files,incidence)
        print('Verified',root.name,stage.name,pub.revision(files),flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--audit',action='store_true')
    mode.add_argument('--prepare')
    args=parser.parse_args()
    if args.audit:
        with cache.job_lease('boundary-local'):audit()
    else:prepare(args.prepare)
