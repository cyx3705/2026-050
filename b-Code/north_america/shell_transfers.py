"""DATA-HISTORICAL-FRAGMENTS-002. Apply only the externally reviewed shell transactions."""
from collections import defaultdict, Counter
from contextlib import closing
from hashlib import sha256
from uuid import uuid4
import argparse
import json
import numpy as np
import shapely as sh

from north_america import historical_shells as hs, colonies_fragments as cf
from north_america.colonies_corrections import (
    DATA, POL, POINTS, POINT_V2, EDGES, bp, ed, pub, fs, logical_files, cache, day,
    stamp, of, h, cc, boundary_arcs
)
from storage.point_migration import POINT
from storage.publish_point_delta import KEY as DELTA

WORLD = bp.P+'world-units.idx'
EARLY = bp.ROWS


def coverage(rows):
    return {key:tuple(map(tuple,ed.bf.merged(periods)))
            for key,periods in boundary_arcs.calendars(rows).items()}


def real(g):
    if g.is_valid:
        return g
    parts = sh.get_parts(sh.polygonize(sh.get_parts(sh.node(g.boundary))))
    inside = [p for p in parts if g.contains(p.representative_point())]
    if not inside:
        raise ValueError('No interior')
    return sh.union_all(inside)


def identity(g):
    return {sha256(np.asarray(v, '<f4').tobytes()).hexdigest() for v in (g.exterior.coords[:-1],g.exterior.coords[:])}


def paths(seq, remove):
    stops=np.flatnonzero(remove)
    if not len(stops):
        raise ValueError('No common edge')
    for i,j in zip(stops,np.r_[stops[1:],stops[0]+len(seq)]):
        if j-i<=1:
            continue
        yield seq[i+1:j+1] if j<len(seq) else np.r_[seq[i+1:],seq[:j%len(seq)+1]]


def stitch(parts, rows):
    """Cancel whole source half-edges. Long inherited arcs never go through overlay."""
    holes={}
    outer={}
    for j,p in enumerate(parts):
        for k,hole in enumerate(p.interiors):
            holes.setdefault(hole.bounds,[]).append((j,k,hole))
    remove=defaultdict(set)
    extra=[]
    for idx,row,region in rows:
        for j,k,hole in holes.get(tuple(row['bounds']),()):
            if k not in remove[j] and real(sh.Polygon(hole)).equals(region):
                remove[j].add(k)
                break
        else:
            extra.append((idx,row))
    for j,omit in remove.items():
        p=parts[j]
        parts[j]=sh.Polygon(p.exterior,[r for k,r in enumerate(p.interiors) if k not in omit])
    if not extra:
        return
    wanted=defaultdict(list)
    def edge(u,v):
        return (min(u,v),max(u,v))
    for idx,row in extra:
        v=np.asarray(row['xy'][:-1],'<f4').view('<u8').ravel()
        outer[-1-idx]=v
        for k,(a,b) in enumerate(zip(v,np.roll(v,-1))):
            if a!=b:
                wanted[edge(a,b)].append((-1-idx,k))
    nodes=np.unique(np.concatenate(list(outer.values())))
    mask={}
    inner={}
    def candidates():
        for j,p in enumerate(parts):
            yield j,p.exterior
            for k,h in enumerate(p.interiors):
                slot=len(parts)+len(inner)
                inner[slot]=j,k
                yield slot,h
    for j,p in candidates():
        x,y,r,s=p.bounds
        if not any(x<=a[2] and y<=a[3] and r>=a[0] and s>=a[1] for _,row in extra for a in [row['bounds']]):
            continue
        v=sh.get_coordinates(p)[:-1].astype('<f4').view('<u8').ravel()
        hits=np.isin(v,nodes)
        for k in np.flatnonzero(hits & np.roll(hits,-1)):
            key=edge(v[k],v[(k+1)%len(v)])
            if key in wanted:
                wanted[key].append((j,k))
                outer[j]=v
    parent={k:k for k in outer}
    def head(j):
        while parent[j]!=j:
            j=parent[j]
        return j
    for entries in wanted.values():
        if len(entries)!=2:
            continue
        (a,f),(b,g)=entries
        if a==b:
            continue
        parent[head(a)]=head(b)
        for j,k in entries:
            if j not in mask:
                mask[j]=np.zeros(len(outer[j]),bool)
            mask[j][k]=True
    groups=defaultdict(list)
    for j in outer:
        groups[head(j)].append(j)
    add=[]
    omit=set()
    for block in sorted(groups.values(),key=lambda g:not any(j in inner for j in g)):
        hosts=[j for j in block if j>=0]
        ids=[-j-1 for j in block if j<0]
        if not hosts:
            raise ValueError(('No receiver edge',ids))
        runs=[p for j in block for p in paths(outer[j],mask[j])]
        rings=list(of.chains(runs))
        if not rings or (len(rings)!=1 and not all(j in inner for j in hosts)):
            raise ValueError(('Unexpected cycles',[(len(r),sh.Polygon(r.view('<f4').reshape(-1,2)).area) for r in rings],ids,[j in inner for j in hosts]))
        coords=rings[0].view('<f4').reshape(-1,2)
        if any(j in inner for j in hosts):
            if len(hosts)!=1:
                raise ValueError(('Multiple inner hosts',ids))
            j,k=inner[hosts[0]]
            p=parts[j]
            retained=[coords if i==k else h for i,h in enumerate(p.interiors)]
            retained.extend(r.view('<f4').reshape(-1,2) for r in rings[1:])
            parts[j]=sh.Polygon(p.exterior,retained)
            continue
        add.append(sh.Polygon(coords,
                              [h for j in hosts for h in parts[j].interiors]))
        omit.update(hosts)
    parts[:]=[p for j,p in enumerate(parts) if j not in omit]+add


def intervals(a,b,cuts):
    at = a
    for x,y,target in sorted(set(cuts)):
        x,y = max(x,a),min(y,b)
        if x>=y:
            continue
        if x<at:
            raise ValueError('Ambiguous ownership period')
        if x>at:
            yield at,x,None
        yield x,y,target
        at=y
    if at<b:
        yield at,b,None


def split(a,b,owner,xy,actions):
    runs = []
    for x,y,i in intervals(a,b,actions.get((owner,*xy),())):
        target = owner if i is None else i
        if runs and runs[-1][2]==target:
            runs[-1]=(runs[-1][0],y,target)
        else:
            runs.append((x,y,target))
    return runs


class Transactions:
    __name__ = 'north_america.shell_transfers'

    def __init__(self, rows, ledger, meta, plan):
        self.shapes = {}
        self.operations = defaultdict(list)
        self.actions = defaultdict(list)
        self.ledger = ledger
        self.rows = rows
        self.names = {p['pointId']:p['id'] for p in meta['polities']}
        self.lookup = {(r['fromDate'],meta['polities'][r['polityIndex']]['pointId']):r
                       for r in plan['history']['records']}
        self.province_proofs = set()
        self.details = []
        self.dates = set()
        self.who = set()
        self.losses = {}
        self.blocks={}
        self.folds=set()
        self.levels={}
        self.modern = False

    def stage(self, idx, fix):
        row = self.rows[idx]
        if fix.get('cancelFold'):
            self.folds.add(idx)
        first, last = fix['start'],fix['until']
        a,b = day(first),day(last)
        owner, = {i for x,y,_,_,i in row['spans'] if x<last and first<y}
        target = fix['to']
        region = real(sh.Polygon(row['xy']))
        duplicate = fix.get('duplicate',False)
        self.shapes[idx] = region
        for x,y,pos,size,i in row['spans']:
            if not (x<last and first<y):
                continue
            r = self.lookup[x,owner]
            if (r['byteOffset'],r['byteLength'],r['untilDate'])!=(pos,size,y):
                raise ValueError(('Stale source',idx))
            if target:
                receive = self.lookup[x,target]
                if receive['untilDate']!=y or not receive['byteLength']:
                    raise ValueError(('Missing receiver',idx))
            self.operations[x,owner].append((idx,2 if target==owner else -1))
            if target and target!=owner:
                self.operations[x,target].append((idx,0 if duplicate else 1))
                if fix.get('level'):
                    self.levels[x,target,idx]=fix['level']
        self.dates.update((a,b))
        self.who.add(owner)
        if target and not duplicate:
            self.who.add(target)
        self.modern |= b > bp.pu.WORLD
        self.details.append((idx,a,b,owner,target,duplicate))

    def bind(self, points, province):
        ids = sorted(self.shapes)
        by_idx = defaultdict(list)
        for row in self.details:
            by_idx[row[0]].append(row)
        tree = sh.STRtree([self.shapes[i] for i in ids])
        blocked = set()
        found = Counter()
        for j in range(0,len(points),50000):
            chunk = points[j:j+50000]
            hits, indices = tree.query(sh.points(chunk['xy']),predicate='within')
            for p,k in zip(chunk[hits],indices):
                for idx,a,b,owner,target,dup in by_idx[ids[k]]:
                    start,until = max(a,int(p['start'])), min(b,int(p['end']))
                    if start>=until:
                        continue
                    if owner==target:
                        blocked.add((idx,'duplicate with witness'))
                        continue
                    if p['id']!=owner:
                        if p['id']!=target and self.shapes[idx].boundary.distance(sh.Point(p['xy']))>np.linalg.norm(np.spacing(np.asarray(p['xy'],'f4')))*.5:
                            blocked.add((idx,'other polity'))
                        continue
                    if p['flags']!=1 or p['priority'] or p['level']:
                        blocked.add((idx,'graded witness'))
                        continue
                    self.actions[owner,*p['xy']].append((start,until,0 if dup else target))
                    found[idx]+=1
        hits,indices = tree.query(sh.points(province['xy']),predicate='within')
        for p,k in zip(province[hits],indices):
            for idx,a,b,owner,target,_ in by_idx[ids[k]]:
                if p['start']<b and a<p['end']:
                    self.province_proofs.add((idx,a,b,owner,target,tuple(p['xy'])))
        if blocked:
            raise ValueError(('Review conflicts',sorted(blocked)))
        print('Witness addresses',len(self.actions),'point-free',len(ids)-len(found),flush=True)

    def retime_points(self, base):
        edited, added = [], []
        for j,r in enumerate(base):
            key = (int(r['id']),*r['xy'])
            if key not in self.actions:
                continue
            runs = split(r['start'],r['end'],key[0],r['xy'],self.actions)
            if len(runs)==1 and runs[0][2]==key[0]:
                continue
            edited.append(j)
            for a,b,owner in runs:
                if owner:
                    p=r.copy()
                    p['start'],p['end'],p['id']=a,b,owner
                    added.append(p)
        return np.concatenate([np.delete(base,edited),np.asarray(added,dtype=base.dtype)])

    def units(self, data):
        rows,origins = [],[]
        for j,r in enumerate(data.rows):
            if r[3:6] not in self.actions:
                rows.append(r)
                origins.append(j)
                continue
            for a,b,i in split(*r[:2],r[3],r[4:6],self.actions):
                if i!=r[3] and r[4:6]!=r[6:8]:
                    raise ValueError(('Group changed',r[:8]))
                if i:
                    v = (a,b,r[2],i,*r[4:])
                    rows.append(v)
                    origins.append(j if v==r else -1)
        return rows,origins

    def targets(self,ops):
        for idx,s in ops:
            for p in sh.get_parts(self.shapes[idx]):
                yield idx,s,p

    def fold(self,idx,s,p):
        xy=np.asarray(p.exterior.coords,'f4')
        grid=np.linalg.norm(np.spacing(xy),axis=1).max()
        return (s==1 and idx in self.folds and not self.rows[idx]['valid']
                and len(p.exterior.coords)==4 and p.area<grid*grid*32
                and p.area*2/p.length<grid*.5)

    def revise(self, raw, ops):
        parts = bp.gl.polygons(raw)
        total = sum(p.area for p in parts)
        delta = 0.
        received=[]
        for idx,sign in ops:
            region = self.shapes[idx]
            if sign<0 or sign==2:
                j, = [j for j,p in enumerate(parts)
                      if p.bounds==tuple(self.rows[idx]['bounds']) and self.rows[idx]['key'] in identity(p)]
                old=parts.pop(j)
                if sign==2:
                    if not any(p.covers(region) for p in parts):
                        raise ValueError(('Missing original shell',idx))
                    sign=-1
                if len(old.interiors) or not real(old).equals(region):
                    raise ValueError(('Nested island or different polygon',idx))
            elif sign:
                received.append((idx,self.rows[idx],region))
            else:
                if not any(p.covers(region) for p in parts):
                    raise ValueError(('Duplicate not exact',idx))
            delta += sign*self.rows[idx]['area']
        if received:
            stitch(parts,received)
        if not parts:
            raise ValueError('Last sovereign component')
        result = bp.payload(sh.GeometryCollection(parts)) if any(s for _,s in ops) else raw
        after = bp.gl.polygons(result)
        if abs(sum(p.area for p in after)-total-delta)>max(.01,16*np.spacing(total)):
            raise ValueError(('Area loss',sum(p.area for p in after)-total-delta))
        old = of.shape_rings(raw)
        new = of.shape_rings(result)
        probes=list(self.targets(ops))
        samples=[p.representative_point().coords[0] for _,_,p in probes]
        checks=zip(probes,cc.grades_at(old,samples)[:,0],cc.grades_at(new,samples)[:,0])
        for (idx,s,p),a,b in checks:
            if (a,b)==(1,0) and self.fold(idx,s,p):
                continue
            if (a,b)!=(int(s<=0),int(s>=0)):
                raise ValueError(('Polygon parity',idx))
        return result,delta

    def transactions(self):
        for r in self.ledger:
            for fix in r['fixes']:
                self.stage(r['id'],fix)

    def calendar(self, files, publish):
        self.bins=bp.Product(bp.SHAPES,files)
        grouped=defaultdict(list)
        changed={}
        for key,ops in self.operations.items():
            r=self.lookup[key]
            grouped[r['byteOffset'],r['byteLength'],tuple(sorted(ops))].append(key)
        failures=[]
        total=0
        print('Affected geometry blocks',len(grouped),'time records',len(self.operations),flush=True)
        with (DATA/bp.SHAPES).open('rb') as source:
            for j,((pos,n,ops),keys) in enumerate(sorted(grouped.items())):
                source.seek(pos)
                raw=source.read(n)
                try:
                    new,delta=self.revise(raw,ops)
                except (ValueError,sh.errors.GEOSException) as err:
                    failures.append((keys[0],str(err)[:220],ops))
                    continue
                if new==raw:
                    continue
                total+=len(new)
                if not publish:
                    continue
                offset=self.bins.append(new)
                for key in keys:
                    t,i=key
                    sig=tuple((index,s,self.levels.get((t,i,index))) for index,s in ops)
                    self.blocks[i,offset]=sig
                    self.losses[i,offset]=[idx for idx,s in ops if s<0]
                    r=self.lookup[key]
                    r.update(byteOffset=offset,byteLength=len(new),
                             bounds=list(bp.struct.unpack_from('<4d',new)),area=r['area']+2*delta)
                    if not r['area']>0:
                        raise ValueError(('Invalid area',key))
                    changed[day(t),i]=r
                if j%20==0:
                    print('Checked geometry',j+1,total,flush=True)
        print('Geometry bytes',total,'topology rejections',len(failures),flush=True)
        if failures:
            raise ValueError(Counter(err for _,err,_ in failures))
        return changed

    def grade(self,w,raw,a,i):
        components=[of.shape_rings(raw)]
        n,l,data=cc.original(w)[2]
        active=l>0
        pos=self.bins.parts[sha256(raw).digest()][0]
        losses=self.losses[i,pos]
        if active.any():
            n,l,data=n[active],l[active],data[np.repeat(active,n)]
            components.extend(((n,l,data),(n,l*0,data)))
            for idx in losses:
                cf.co.clipped(components,(n,l,data),self.shapes[idx])
        # Carry the reviewed neighbouring grade across exactly the same source edges.
        ops=self.blocks[i,pos]
        for idx,s,grade in ops:
            if grade:
                v=np.asarray(self.rows[idx]['xy'][:-1],'<f4').view('<u8').ravel()
                sizes=np.array([len(v)],'<u4')
                labels=np.array([grade],'<u4')
                if s!=1 or not np.any(l==grade):
                    raise ValueError('Missing neighbour grade')
                components.extend(((sizes,labels,v),(sizes,labels*0,v)))
        body,odd=of.close_world(raw,components)
        if odd:
            raise ValueError(('Open control ring',i,stamp(a)))
        index=of.decode_index(raw,body)
        probes=list(self.targets([(idx,s) for idx,s,_ in ops]))
        sites=[p.representative_point().coords[0] for _,_,p in probes]
        hits=cc.grades_at(index,sites)
        expected=cc.grades_at(components[0],sites)[:,0]
        for (idx,s,p),count,want in zip(probes,hits.sum(axis=1),expected):
            if count!=want:
                raise ValueError(('Overlapping control levels',idx,stamp(a),i,s,count,want))
        return body

    def selections(self,files,root=None):
        revisions={}
        pending=self.province_proofs.copy()
        changed=Counter()
        for k,body in [(EARLY,bp.UNITS),(WORLD,bp.P+'world-units.bin')]:
            if not any((a<bp.pu.WORLD if k==EARLY else b>bp.pu.WORLD)
                       for _,a,b,*_ in self.details):
                continue
            data=bp.UnitDirectory(files,k,body)
            for proof in self.province_proofs:
                idx,a,b,owner,target,xy=proof
                matched=[r for r in data.rows if r[4:6]==xy]
                def references(i,when):
                    return {(r[2],*r[4:]) for r in matched if r[3]==i and when(r)}
                before=references(owner,lambda r:r[0]<b and r[1]>a)
                adjacent=references(target,lambda r:r[0]==b or r[1]==a)
                if before and before==adjacent and {r[0]&3 for r in before}=={1,2}:
                    pending.discard(proof)
            rows,origins=self.units(data)
            changed[k]=sum(x<0 for x in origins)
            if coverage(rows)!=coverage(data.rows):
                raise ValueError(('Changed selection footprint',k))
            if rows==data.rows:
                continue
            if root is not None:
                bp.br.directory(files,k,data.rows,rows,origins)
            revisions[k]=(data,rows,origins)
        if pending:raise ValueError(('Administrative parent',sorted(pending)))
        print('Selection changes',dict(changed),flush=True)
        return revisions


def finish(root,base,files,meta,plan,batch,changed,levels,incidence):
    plan['inputs']={k:files[k] for k in plan['inputs']}
    spec=plan['pointUnits']
    if EARLY in incidence['revisions']:
        spec['earlySource']=fs.hash_bytes(bp.encode([spec['earlySource'],files[EARLY],files[bp.SEG],files[bp.SHAPES]]))
    bp.pu.validate_mapping(plan,files)
    of.validate_header(levels,files,plan,meta)
    bp.cache_json(bp.PLAN,plan,files)
    if DELTA in base:
        edits=ed.mg.read(DELTA)
        cuts_by_xy=defaultdict(list)
        for (_,x,y),cuts in batch.actions.items():
            cuts_by_xy[x,y].extend(cuts)
        for p in edits['periods']:
            for edit in p['edits']:
                obj=edits['blocks'][edit['block']] if 'block' in edit else edit
                if any(start<edit['end'] and edit['start']<end
                       for g in obj['groups'] for point in g['members']
                       for start,end,_ in cuts_by_xy.get(tuple(point),())):
                    raise ValueError('Overlapping later point edit')
        updated=bp.rebase_edits(edits,base[bp.PLAN],files[bp.PLAN],incidence['revisions'])
        bp.cache_json(DELTA,updated,files)
    province='省份归属场/points.json'
    (root/province).write_bytes((DATA/province).read_bytes())
    h.imprints(root,files,meta,plan,batch.bins,changed,{})
    fixed=[EDGES,boundary_arcs.KEY,'边界场/field.json','边界场/exterior.bin','省份归属场/points.bin',
           province,bp.ADMIN,bp.SEG,bp.UNITS,bp.P+'world-units.bin',bp.P+'units.bin']
    if not batch.modern:
        fixed.append(WORLD)
    if any(base[k]!=files[k] for k in fixed):
        raise ValueError('Unrelated field changed')


def build(folder, publish=False):
    review=hs.job(folder)
    rows,ledger,fixes=hs.load(review)
    if not fixes:
        raise ValueError('No reviewed transaction')
    with closing(fs.reader(pub.LIVE)) as db:
        db.execute('BEGIN')
        parent,base=pub.head(db),logical_files(db)
    files=base.copy()
    plan=ed.mg.read(bp.PLAN)
    if any(base[k]!=v for k,v in plan['inputs'].items()):
        raise ValueError('Stale inherited fields')
    meta=ed.mg.read(POL+'.json')
    task=Transactions(rows,ledger,meta,plan)
    task.transactions()
    task.bind(np.frombuffer((DATA/POINTS).read_bytes(),POINT_V2),
              np.frombuffer((DATA/'省份归属场/points.bin').read_bytes(),POINT))
    if not publish:
        task.selections(files)
        task.calendar(files,False)
        return
    root=hs.job('boundary-edit-'+uuid4().hex)
    print('Source',root.name,parent,flush=True)
    for layer in ('边界场','政权归属场','省份归属场'):
        (root/layer).mkdir(parents=True)
    review_hash=fs.hash_bytes(bp.encode(ledger))
    source=dict(parent=parent,source=base[EDGES],review=review_hash)
    (root/'verified-source.json').write_bytes(bp.encode(source))
    cf.co.point_source(root,files,meta,[task])
    files[POL+'.json']=fs.filehash(root/(POL+'.json'))
    revisions=task.selections(files,root)
    sections={}  # Same faces, same coverage and half-edges. Only owners change.
    incidence=dict(draft=ed.active(),sections=sections,revisions=revisions)
    plan['boundaryUpdate']=dict(previous=base[bp.PLAN],source=files[EDGES],priorEdges=base[EDGES],
                                windows=[],review=review_hash,transfers=task.details)
    changed=task.calendar(files,True)
    plan['history']['binSha256']=task.bins.publish(files)
    levels=h.controls(root,plan,meta,files,task.bins,render=task.grade,
                      start=min(task.dates),end=max(task.dates),affected=task.who)
    finish(root,base,files,meta,plan,task,changed,levels,incidence)
    stage=hs.job('boundary-publish-'+uuid4().hex)
    changes={k:v for k,v in files.items() if base.get(k)!=v}
    print('Candidate',stage.name,flush=True)
    state,files,_=pub.candidate(root,dict(parent=parent,changes=changes,removed=base.keys()-files.keys()),stage)
    pub.seal(stage,parent,state,files,incidence)
    print('Sealed',root.name,stage.name,pub.revision(files),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('review')
    parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    with cache.job_lease('boundary-local'):
        build(args.review,args.prepare)
