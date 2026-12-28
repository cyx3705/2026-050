"""DATA-ATLANTIC-005. Consolidate dated transfers against a single immutable source."""
from collections import defaultdict
from contextlib import closing
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from uuid import uuid4
import argparse
import json
import numpy as np
import shapely as sh

from north_america import colonies_restore as restore, colonies_cut, colonies_control as cc
from north_america.colonies_restore import h,bp,ed,of,fs,pub,day,stamp,POL,POINTS,EDGES
from storage import boundary_arcs
from storage.field_sources import cache,logical_files,DATA
from storage.point_migration import POINT_V2

JAN,TREATY=day('1763-01-01'),day('1763-02-10')
REVOLUTION,CONFEDERATION=day('1775-01-01'),day('1867-07-01')
BRITAIN,FRANCE,SPAIN=477,416,424


def extend_gulf(meta,points,areas):
    # Treaty-dated grade witnesses were truncated at the preceding calendar year.
    # A shared French group can include land beyond the restored Mobile district.
    info=meta['levelMeta']
    spans={s['id']:s['spans'] for s in info['sources']}
    for g in info['groups']:
        i=g['owner']
        if i not in (SPAIN,FRANCE):continue
        span=spans[i][g['source']]
        if span['until']!=stamp(TREATY):continue
        pos=g['pointFirst']
        v=points[pos:pos+g['pointCount']]
        active=(v['end']==JAN)
        if i==FRANCE:active&=sh.contains_xy(areas[i],*v['xy'].T)
        v['end'][active]=TREATY


def point_ranges(old,base,points,count):
    """Reuse existing physical slices for unchanged points, including the paint tail."""
    size=POINT_V2.itemsize
    positions={p.tobytes():j for j,p in enumerate(old[:count])}
    delta=bytearray()
    refs=[]
    def emit(inherit,offset,length):
        if refs and refs[-1][0]==inherit and refs[-1][1]+refs[-1][2]==offset:
            refs[-1][2]+=length
        else:refs.append([inherit,offset,length])
    for p in base:
        buf=p.tobytes()
        j=positions.get(buf)
        if j is None:
            emit(False,len(delta),size)
            delta.extend(buf)
        else:emit(True,j*size,size)
    mask=old[count:].view('V'+str(size))!=points[count:].view('V'+str(size))
    cuts=np.r_[0,np.flatnonzero(np.diff(mask))+1,len(mask)]
    for a,b in zip(cuts,cuts[1:]):
        length=int(b-a)*size
        if mask[a]:
            emit(False,len(delta),length)
            delta.extend(points[count+a:count+b].tobytes())
        else:emit(True,int(count+a)*size,length)
    return refs,delta


def point_source(root,files,meta,modules):
    count=meta['baseCount']
    old=np.frombuffer((DATA/POINTS).read_bytes(),POINT_V2)
    if len(old)!=meta['count'] or files[POINTS]!=meta['sha256']:raise ValueError('Point baseline')
    points=old.copy()
    base=points[:count]
    for mod in modules:
        base=mod.retime_points(base)
        if mod.__name__.endswith('.colonies_florida'):
            extend_gulf(meta,points,{i:g for i,sign,g in mod.patches(JAN) if sign>0})
    if any(np.any(v['start']>=v['end']) for v in (base,points[count:])):raise ValueError('Empty points')
    refs,delta=point_ranges(old,base,points,count)
    if delta:
        original=bp.br.original(POINTS,files[POINTS],old.nbytes)
        digest=fs.hash_bytes(delta)
        bp.br.bind(files,POINTS,bp.br.splice(original,refs,digest),digest)
        (root/POINTS).write_bytes(delta)
    elif sum(n for _,_,n in refs)!=old.nbytes:raise ValueError('Deletion without new witnesses')
    meta.update(count=len(old)+len(base)-count,baseCount=len(base),sha256=files[POINTS])
    for g in meta['levelMeta']['groups']:g['pointFirst']+=len(base)-count
    meta['boundary']['edges']=files[EDGES]
    (root/(POL+'.json')).write_bytes(bp.encode(meta))
    print('Changed points',len(delta)//POINT_V2.itemsize,'net',len(base)-count,flush=True)


def prepare(modules):
    draft=ed.active()
    jobs=[]
    for mod in modules:
        # Keep appended source pages visible to every successive noding pass.
        slot=len(draft.pages)
        if slot in draft.changed:
            spare=max(draft.changed)+1
            draft.changed[spare]=draft.changed.pop(slot)
        group=mod.retime_boundaries(draft)
        jobs.extend((a,b,c,n,r,mod.__name__) for a,b,c,n,r in group)
        print(mod.__name__,len(group),'edits',flush=True)
    draft.undo_stack=[({},dict(start=stamp(a),until=stamp(b),role=r,
        remove=len(c),add=len(n),bounds=bp.boxes(np.vstack((c,n))),evidence=name))
        for a,b,c,n,r,name in jobs]
    report=ed.stage(draft,jobs=[job[:5] for job in jobs])
    root=Path(report['folder'])
    print('Source',root.name,report['parent'],flush=True)
    return root,report,ed.Draft.staged(root/'边界场',ed.active())


def selections(root,files,base,draft,modules):
    data=bp.Units(files)
    old=data.rows
    rows=list(old)
    for mod in modules:rows=mod.retime_units(rows,data.data.append)
    positions={r:i for i,r in enumerate(old)}
    origins=[positions.get(r,-1) for r in rows]
    touched={r[2:6] for r,i in zip(rows,origins) if i<0}
    grouped=defaultdict(list)
    for r in rows:
        if r[2:6] in touched:grouped[r[2:6]].append(r[:2])
    for k,spans in grouped.items():
        spans.sort()
        if any(a>=b for a,b in spans) or any(x[1]>y[0] for x,y in zip(spans,spans[1:])):
            raise ValueError(('Selection dates',k,spans))
    bp.br.directory(files,bp.ROWS,old,rows,origins)
    data.data.publish(files)
    revisions={bp.ROWS:(data,rows,origins)}
    sections=boundary_arcs.revise(root,files,base,revisions)
    return dict(draft=draft,revisions=revisions,sections=sections)


class Calendar:
    def __init__(self,regions):
        self.modules=[]
        self.dates=set()
        self.north=None
        self.east=None
        self.gulf=None
        if 'east' in regions:
            from north_america import colonies_disputed as east
            self.east=east
            self.modules.append(east)
            self.dates.update(t for a,b,_ in east.restoration().epochs for t in (a,b))
        if 'gulf' in regions:
            from north_america import colonies_florida as gulf
            self.gulf=gulf
            self.dates.update((JAN,TREATY))
            self.modules.append(gulf)
        if 'north' in regions:
            from north_america import colonies_northern_era as north
            self.north=north
            self.dates.update(map(day,north.DATES))
            self.modules.append(north)
        self.first,self.last=min(self.dates),max(self.dates)
        self.losses={}
        self.earlier={}

    @lru_cache(96)
    def patches(self,a):
        changes=defaultdict(list)
        if self.east and JAN<=a<REVOLUTION:
            for i,gain,loss in self.east.patches(a):
                if not gain.is_empty:changes[i].append(('east',1,gain))
                if not loss.is_empty:changes[i].append(('east',-1,loss))
        if self.gulf and JAN<=a<TREATY:
            for i,sign,g in self.gulf.patches(a):changes[i].append(('gulf',sign,g))
        for i,entries in changes.items():
            if len(entries)>1 and entries[0][2].intersection(entries[1][2]).area>1:
                raise ValueError(('Regional overlap',stamp(a),i))
        if abs(sum(sign*g.area for values in changes.values() for _,sign,g in values))>1:
            raise ValueError(('Unbalanced transfer',stamp(a)))
        return changes

    def revise(self,raw,i,a,entries):
        delta=0
        losses=[]
        for region,sign,g in entries:
            if region=='gulf':raw=self.gulf.revise(raw,i,a)
            elif sign<0:raw=colonies_cut.subtract(raw,g)
            else:
                previous=bp.geometry(raw)
                if previous.intersection(g).area>1:raise ValueError(('Repeated territory',i,stamp(a)))
                raw=bp.payload(bp.pu.merged_unit_polygon(previous.union(g)))
            if sign<0:losses.append(g)
            delta+=sign*g.area
        if self.north and REVOLUTION<=a<CONFEDERATION:
            new=self.north.revise(raw,i,a)
            if new!=raw:
                loss=self.north.loss(raw,i,a)
                delta-=loss.area
                losses.append(loss)
                raw=new
        return raw,delta,losses

    def timeline(self,plan,meta,files):
        owners=meta['polities']
        bins=bp.Product(bp.SHAPES,files)
        history=plan['history']
        by=defaultdict(list)
        for r in history['records']:by[r['fromDate']].append(r)
        periods=[]
        records=[]
        touched={}
        changed={}
        labels={}
        for p in plan['periods']:
            origin=stamp(p['start'])
            source=by[origin]
            if p['end']<=self.first or p['start']>=self.last:
                periods.append(p)
                records.extend(source)
                continue
            dates={p['start'],p['end'],*(t for t in self.dates if p['start']<t<p['end'])}
            for a,b in bp.spans(dates):
                transfers=self.patches(a)
                expected=set(transfers)
                for old in source:
                    i=owners[old['polityIndex']]['pointId']
                    r=h.period_record(old,a,b) if len(dates)>2 else old
                    if r is not old:labels[r['fromDate'],i]=origin
                    north=self.north and REVOLUTION<=a<CONFEDERATION and i==485
                    if i in transfers or north:
                        expected.discard(i)
                        entries=transfers.get(i,[])
                        key=i,old['byteOffset'],old['byteLength'],tuple(entries),bool(north and a>=day('1809-03-30'))
                        if key not in touched:
                            raw=bins.read(*key[1:3])
                            new,delta,losses=self.revise(raw,i,a,entries)
                            update={}
                            if new!=raw:
                                pos=bins.append(new)
                                self.losses[i,pos]=losses
                                update=dict(byteOffset=pos,byteLength=len(new),
                                    bounds=list(bp.struct.unpack_from('<4d',new)),area=old['area']+2*delta)
                                if update['area']<=0:raise ValueError(('Invalid area',i,a))
                            touched[key]=update
                        if touched[key]:
                            r=dict(r,**touched[key])
                            changed[a,i]=r
                    records.append(r)
                if expected:raise ValueError(('Missing calendar owners',stamp(a),expected))
                periods.append(dict(start=a,end=b,count=len(source)))
        history.update(records=records,recordCount=len(records),binSha256=bins.publish(files))
        plan['periods']=periods
        print('New shapes',len(bins.parts),'changed records',len(changed),flush=True)
        return bins,changed,labels

    def controls(self,root,plan,meta,files,bins,checkpoints):
        extra=[]
        if self.gulf:
            header=ed.mg.read(bp.LEVEL)
            names={p['id']:p['pointId'] for p in meta['polities']}
            for w in header['windows']:
                i=names[w['owner']]
                if i in (SPAIN,FRANCE) and w['end']==JAN:self.earlier[i]=w
            extra=[dict(self.earlier[SPAIN],start=JAN,end=TREATY)]
        if self.east or self.gulf:restore.sites()
        for losses in self.losses.values():
            for area in losses:sh.prepare(area)
        self.bins=bins
        return h.controls(root,plan,meta,files,bins,render=self.graded,start=self.first,end=self.last,
                          affected={i for i,_ in self.losses},extra=extra,checkpoints=checkpoints)

    def graded(self,w,raw,a,i):
        pos=self.bins.parts[sha256(raw).digest()][0]
        components=[of.shape_rings(raw)]
        if i!=SPAIN:
            n,l,data=cc.original(w)[2]
            active=l>0
            if active.any():
                n,l,data=n[active],l[active],data[np.repeat(active,n)]
                components.extend(((n,l,data),(n,l*0,data)))
                for g in self.losses[i,pos]:clipped(components,(n,l,data),g)
        if i in (FRANCE,SPAIN):
            g,=[g for k,s,g in self.gulf.patches(a) if k==i and s==1]
            clipped(components,cc.original(self.earlier[i])[2],g)
        body,odd=of.close_world(raw,components)
        if odd:raise ValueError('Open control face')
        check=of.decode_index(raw,body)
        if i in (FRANCE,SPAIN,BRITAIN):
            ports=[h.gulf.center(p) for p in h.gulf.PORTS]
            hits=cc.grades_at(check,ports)
            if self.gulf and a<TREATY:
                want=np.zeros((3,4),int)
                if i==SPAIN:want[:2,3]=1
                if i==FRANCE:want[2,3]=1
                if not np.array_equal(hits,want):raise ValueError(('Port owner',i,stamp(a),hits))
            if i==BRITAIN:
                sites=next(c for x,y,c in restore.sites() if x<=a<y)
                state=cc.grades_at(check,sites)
                if len(state)!=13 or not state[:,3].all() or state.sum()!=13:
                    raise ValueError(('Province grade',stamp(a)))
                if a>=TREATY:
                    for row,p in zip(hits,h.gulf.PORTS):
                        if not row[3 if a>=day(p[3]) else 1] or row.sum()!=1:raise ValueError('Port date')
        return body


class Region:
    """Key repeated clips by identity without serialising the shoreline for every ring."""
    def __init__(self,area):self.area=area
    def __hash__(self):return id(self.area)
    def __eq__(self,other):return self.area is other.area


def clipped(components,grade,area):
    # XOR cancels a lost intersection in every old ring, including nested holes.
    n,l,data=grade
    xy=data.view('<f4').reshape(-1,2)
    starts=np.r_[0,n.cumsum(dtype=int)[:-1]]
    lo=np.minimum.reduceat(xy,starts,axis=0)
    hi=np.maximum.reduceat(xy,starts,axis=0)
    x,y,r,s=area.bounds
    region=Region(area)
    edges=[]
    grades=[]
    for j in np.flatnonzero((l!=0)&(lo[:,0]<=r)&(hi[:,0]>=x)&(lo[:,1]<=s)&(hi[:,1]>=y)):
        buf=data[starts[j]:starts[j]+n[j]].tobytes()
        for path in intersection(region,buf):
            edges.append(path)
            grades.append(l[j])
    if edges:
        counts=np.asarray(list(map(len,edges)),'<u4')
        labels=np.asarray(grades,'<u4')
        ids=np.concatenate(edges)
        components.extend(((counts,labels,ids),(counts,labels*0,ids)))


@lru_cache(2048)
def intersection(region,buf):
    area=region.area
    ring=sh.Polygon(np.frombuffer(buf,'<f4').reshape(-1,2))
    if not area.intersects(ring):return []
    if area.contains_properly(ring):return [np.frombuffer(buf,'<u8')]
    result=[]
    for face in cc.parity_parts(ring,area):
        if not area.intersects(face):continue
        if area.covers(face):g=face
        else:
            w,s,e,n=face.bounds
            local=sh.clip_by_rect(area,w-1,s-1,e+1,n+1)
            if not local.is_valid:local=area
            g=cc.polygonal(face.intersection(local))
        for line in sh.get_rings(sh.get_parts(g)):
            v=sh.get_coordinates(line)[:-1].astype('<f4').view('<u8').ravel()
            v=v[v!=np.roll(v,1)]
            if len(v)>=3:result.append(v)
    return result


def run(regions,reuse=()):
    with cache.job_lease('boundary-local'):
        calendar=Calendar(regions)
        root,report,draft=prepare(calendar.modules)
        with closing(fs.reader(pub.LIVE)) as db:
            db.execute('BEGIN')
            if pub.head(db)!=report['parent']:raise ValueError('Changed baseline')
            base=logical_files(db)
        files=base.copy()
        bp.br.bind(files,EDGES,draft.parts,draft.delta)
        if files[EDGES]!=report['source']:raise ValueError('Source revision')
        meta=ed.mg.read(POL+'.json')
        point_source(root,files,meta,calendar.modules)
        for key in ('边界场/field.json',POL+'.json','省份归属场/points.json'):
            files[key]=fs.filehash(root/key)
        incidence=selections(root,files,base,draft,calendar.modules)
        plan=ed.mg.read(bp.PLAN)
        if any(base[k]!=v for k,v in plan['inputs'].items()):raise ValueError('Stale projection')
        plan['boundaryUpdate']=dict(previous=base[bp.PLAN],source=files[EDGES],priorEdges=base[EDGES],
                                     windows=report['edits'])
        bins,changed,labels=calendar.timeline(plan,meta,files)
        if not changed:raise ValueError('Empty transfer')
        checkpoints=[]
        for name in reuse:
            previous=cache.require_staging(root.parent/name)
            if previous.parent!=root.parent:raise ValueError('Foreign checkpoint')
            source=json.loads((previous/'verified-source.json').read_bytes())
            if source['parent']!=report['parent']:raise ValueError('Stale checkpoint')
            checkpoints.append(previous)
        levels=calendar.controls(root,plan,meta,files,bins,checkpoints)
        h.finalize(root,base,files,meta,plan,bins,changed,labels,levels,incidence)
        stage=cache.require_staging(cache.workspace(pub.LIVE)/('boundary-publish-'+uuid4().hex))
        changes={k:v for k,v in files.items() if base.get(k)!=v}
        print('Candidate',stage.name,flush=True)
        state,files,edits=pub.candidate(root,dict(parent=report['parent'],changes=changes,
                          removed=base.keys()-files.keys()),stage)
        pub.seal(stage,report['parent'],state,files,incidence)
        print('Verified',root.name,stage.name,pub.revision(files),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--reuse',nargs='+',default=[])
    what=parser.add_mutually_exclusive_group(required=True)
    what.add_argument('--prepare',nargs='+',choices=['east','gulf','north'])
    what.add_argument('--activate',nargs=3,metavar=('SOURCE','CANDIDATE','REVISION'))
    args=parser.parse_args()
    if args.activate:restore.activate(*args.activate)
    else:run(args.prepare,args.reuse)
