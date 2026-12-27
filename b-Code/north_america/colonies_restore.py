"""DATA-ATLANTIC-004. Reopen dated non-chartered cells, keeping the province calendar."""
from collections import defaultdict
from contextlib import closing
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from uuid import uuid4
import argparse,json
import numpy as np
import shapely as sh

from north_america import colonies_homelands as hm, colonies_handover as h, colonies_control as cc
from storage import boundary_arcs, publish_point_delta
from storage.field_sources import cache,logical_files,DATA
from storage.point_migration import POINT_V2
from north_america.colonies_handover import bf,bp,of,ed,pub,fs,day,stamp,POL,POINTS,EDGES

# These three contain non-provincial garrisons or settlement witnesses.
# No land transfer is admitted until their frontage is determined.
PENDING={425,432,417}
START,END=hm.START,hm.END


def eligible():
    data=hm.restoration()
    data.ground={k:g for k,g in data.ground.items() if k[0] not in PENDING}
    for a,b,group in data.epochs:
        for i in PENDING:group.pop(i,None)
    return data


def point_source(root,files,meta):
    count=meta['baseCount']
    old=np.frombuffer((DATA/POINTS).read_bytes(),POINT_V2)
    out=hm.retime_points(old[:count])
    if not np.array_equal(old[:count],out[:count]):raise ValueError('Moved existing point')
    extra=out[count:]
    if not len(extra) or set(extra['id'])!=(hm.NATIONS.keys()-PENDING):raise ValueError('Unexpected batch')
    # Paint-only witnesses can describe charter claims beyond a sovereign.
    # Active control and settlement, unlike claims, may not be displaced.
    active=old[(old['id']==hm.GB)&(old['level']>=2)&(old['start']<END)&(old['end']>START)]
    for a,b,group in hm.restoration().epochs:
        pts=active[(active['start']<b)&(active['end']>a)]
        for k in group.values():
            if sh.contains_xy(hm.restoration().ground[k],*pts['xy'].T).any():
                raise ValueError(('Unresolved control point',k[0],stamp(a)))
    raw=extra.tobytes()
    pos=count*POINT_V2.itemsize
    refs=[(True,0,pos),(False,0,len(raw)),(True,pos,old.nbytes-pos)]
    base=bp.br.original(POINTS,files[POINTS],old.nbytes)
    digest=fs.hash_bytes(raw)
    bp.br.bind(files,POINTS,bp.br.splice(base,refs,digest),digest)
    (root/POINTS).write_bytes(raw)
    meta.update(count=len(old)+len(extra),baseCount=len(out),sha256=files[POINTS])
    meta['boundary']['edges']=files[EDGES]
    for g in meta['levelMeta']['groups']:g['pointFirst']+=len(extra)
    (root/(POL+'.json')).write_bytes(bp.encode(meta))
    return extra


def prepare():
    data=eligible()
    draft=ed.active()
    jobs=hm.retime_boundaries(draft)
    report=ed.stage(draft,jobs=jobs)
    root=Path(report['folder'])
    print('Sealed source',root.name,flush=True)
    with cache.write_space(32<<20):
        (root/'selected.json').write_bytes(bp.encode(dict(parent=draft.parent,
            spans=[[a,b,[[k[0],data.ground[k].wkb_hex] for k in group.values()]]
                   for a,b,group in data.epochs])))
    return root,report,ed.Draft.staged(root/'边界场',ed.active())


def units(files,base,draft,root):
    data=bp.Units(files)
    old=data.rows
    rows=hm.retime_units(old,data.data.append)
    if rows[:len(old)]!=old:raise ValueError('Changed previous unit')
    origins=[*range(len(old)),*([-1]*(len(rows)-len(old)))]
    bp.br.directory(files,bp.ROWS,old,rows,origins)
    data.data.publish(files)
    revisions={bp.ROWS:(data,rows,origins)}
    sections=boundary_arcs.revise(root,files,base,revisions)
    return dict(draft=draft,revisions=revisions,sections=sections)

def groups_at(a):
    return next(g for start,end,g in hm.restoration().epochs if start<=a<end)


@lru_cache(2500)
def overlap(token,buf):
    g=hm.restoration().ground[token]
    ring=sh.Polygon(np.frombuffer(buf,'<f4').reshape(-1,2))
    if not g.intersects(ring):return []
    if g.contains_properly(ring):return [np.frombuffer(buf,'<u8')]
    result=[]
    for face in cc.parity_parts(ring,g):
        clip=cc.polygonal(face.intersection(g))
        for line in sh.get_rings(sh.get_parts(clip)):
            v=sh.get_coordinates(line)[:-1].astype('<f4').view('<u8').ravel()
            v=v[v!=np.roll(v,1)]
            if len(v)>=3:result.append(v)
    return result


@lru_cache(1)
def sites():
    return [(a,b,[r[4:6] for r in c]) for a,b,w,c in cc.placements() if a>=START]


def graded(w,raw,a,owner):
    if owner!=hm.GB:raise ValueError('Unexpected grades')
    n,labels,coords=cc.original(w)[2]
    selected=labels!=0
    data=coords[np.repeat(selected,n)]
    n,l=n[selected],labels[selected]
    xy=data.view('<f4').reshape(-1,2)
    starts=np.r_[0,n.cumsum(dtype=int)[:-1]]
    low=np.minimum.reduceat(xy,starts,axis=0)
    high=np.maximum.reduceat(xy,starts,axis=0)
    extras=[]
    for token in groups_at(a).values():
        g=hm.restoration().ground[token]
        x,y,r,s=g.bounds
        for i in np.flatnonzero((low[:,0]<=r)&(high[:,0]>=x)&(low[:,1]<=s)&(high[:,1]>=y)):
            for path in overlap(token,data[starts[i]:starts[i]+n[i]].tobytes()):
                extras.append((l[i],path))
    if extras:
        n=np.r_[n,np.asarray([len(p) for _,p in extras],'<u4')]
        l=np.r_[l,np.asarray([label for label,_ in extras],'<u4')]
        data=np.concatenate([data,*(p for _,p in extras)])
    # Double entry is an exact XOR, including holes in old grade rings.
    block,odd=of.close_world(raw,[of.shape_rings(raw),(n,l,data),(n,l*0,data)])
    if odd:raise ValueError('Open grade perimeter')
    check=of.decode_index(raw,block)
    state=next(c for x,y,c in sites() if x<=a<y)
    restored=[xy for x,y,i,xy,bb,buf in hm.transfers() if x<=a<y]
    if len(state)!=13:raise ValueError('Province count')
    probes=[h.gulf.center(p) for p in h.gulf.PORTS]
    hits=cc.grades_at(check,state+restored+probes)
    if not (hits[:13,3].all() and np.all(hits[:13].sum(axis=1)==1)):
        raise ValueError(('Lost province grade',stamp(a)))
    if hits[13:-3].any():raise ValueError(('British grade outside territory',stamp(a),hits[13:-3].sum(axis=0)))
    if a>=h.gulf.TREATY:
        for row,p in zip(hits[-3:],h.gulf.PORTS):
            if not row[3 if a>=day(p[3]) else 1] or row.sum()!=1:raise ValueError('Port regression')
    return block


def timeline(plan,meta,files):
    from north_america.colonies_cut import subtract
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
    dates={t for t,u,g in hm.restoration().epochs}
    for p in plan['periods']:
        origin=stamp(p['start'])
        source=by[origin]
        if p['end']<=START or p['start']>=END:
            periods.append(p)
            records.extend(source)
            continue
        for a,b in bp.spans({p['start'],p['end'],*(t for t in dates if p['start']<t<p['end'])}):
            group=groups_at(a)
            for old in source:
                owner=owners[old['polityIndex']]['pointId']
                r=h.period_record(old,a,b)
                labels[r['fromDate'],owner]=origin
                if owner==hm.GB or owner in group:
                    token=tuple(group.values()) if owner==hm.GB else group[owner]
                    key=owner,old['byteOffset'],old['byteLength'],token
                    if key not in touched:
                        raw=bins.read(*key[1:3])
                        if owner==hm.GB:
                            lost=hm.patches(a)[-1][2]
                            updated=subtract(raw,lost)
                            delta=-lost.area
                        else:
                            add=hm.restoration().ground[token]
                            before=bp.geometry(raw)
                            if before.intersection(add).area>1:raise ValueError(('Repeated territory',owner))
                            result=bp.pu.merged_unit_polygon(before.union(add))
                            updated=bp.payload(result)
                            delta=add.area
                        sites_=[xy for x,y,i,xy,bb,buf in hm.transfers() if x<=a<y and owner in (i,hm.GB)]
                        test=cc.grades_at(of.shape_rings(updated),sites_)
                        if not np.all(test[:,0]==int(owner!=hm.GB)):raise ValueError(('Witness',owner,stamp(a)))
                        touched[key]=dict(byteOffset=bins.append(updated),byteLength=len(updated),
                            bounds=list(bp.struct.unpack_from('<4d',updated)),area=old['area']+2*delta)
                    r.update(touched[key])
                    changed[a,owner]=r
                records.append(r)
            periods.append(dict(start=a,end=b,count=len(source)))
    history.update(records=records,recordCount=len(records),binSha256=bins.publish(files))
    plan['periods']=periods
    print('Restored',len(touched),'shapes',len(changed),'records',flush=True)
    return bins,changed,labels

def run():
    with cache.job_lease('boundary-local'):
        root,report,draft=prepare()
        with closing(fs.reader(pub.LIVE)) as db:
            db.execute('BEGIN')
            if pub.head(db)!=report['parent']:raise ValueError('Changed baseline')
            base=logical_files(db)
        files=base.copy()
        bp.br.bind(files,EDGES,draft.parts,draft.delta)
        if files[EDGES]!=report['source']:raise ValueError('Source revision')
        meta=ed.mg.read(POL+'.json')
        extra=point_source(root,files,meta)
        for key in ('边界场/field.json',POL+'.json','省份归属场/points.json'):
            files[key]=fs.filehash(root/key)
        incidence=units(files,base,draft,root)
        plan=ed.mg.read(bp.PLAN)
        if any(base[k]!=v for k,v in plan['inputs'].items()):raise ValueError('Stale projection')
        plan['boundaryUpdate']=dict(previous=base[bp.PLAN],source=files[EDGES],priorEdges=base[EDGES],
                                     windows=report['edits'])
        bins,changed,labels=timeline(plan,meta,files)
        sites()
        levels=h.controls(root,plan,meta,files,bins,render=graded)
        h.finalize(root,base,files,meta,plan,bins,changed,labels,levels,incidence)
        stage=cache.require_staging(cache.workspace(pub.LIVE)/('boundary-publish-'+uuid4().hex))
        changes={k:v for k,v in files.items() if base.get(k)!=v}
        state,files,edits=pub.candidate(root,dict(parent=report['parent'],changes=changes,
                          removed=base.keys()-files.keys()),stage)
        pub.seal(stage,report['parent'],state,files,incidence)
        print('Verified',len(extra),'new witnesses',stage.name,pub.revision(files),flush=True)


def activate(root,stage,revision):
    # Rebuild pack tails in memory, never rerun the geometry to switch the
    # catalog. Check the staged source, active parent and sealed bindings.
    with cache.job_lease('boundary-local'):
        workspace=cache.workspace(pub.LIVE)
        root=cache.require_staging(workspace/root)
        stage=cache.require_staging(workspace/stage)
        if root.parent!=workspace or stage.parent!=workspace:raise ValueError('Not a local job')
        source=json.loads((root/'verified-source.json').read_bytes())
        if source['parent']!=ed.mg.parent():raise ValueError('Review expired')
        with closing(fs.reader(pub.LIVE)) as old,closing(fs.reader(stage)) as candidate:
            base=logical_files(old)
            files=logical_files(candidate)
            if pub.head(candidate)!=revision or pub.revision(files)!=revision or files[EDGES]!=source['source']:
                raise ValueError('Different candidate')
            changes={k:v for k,v in files.items() if base.get(k)!=v}
            import sqlite3
            with closing(sqlite3.connect(':memory:')) as db:
                db.executescript(fs.SCHEMA)
                db.executemany('INSERT INTO objects VALUES(?,?)',old.execute(
                    'SELECT hash,size FROM objects WHERE hash IN (SELECT object FROM files WHERE rev=?)',
                    (source['parent'],)))
                edits=pub.Inserts(db,old)
                edits.collect(root,changes)
                edits.spatial(root,changes,files)
                for obj in changes.values():
                    if db.execute('SELECT size FROM objects WHERE hash=?',(obj,)).fetchone()!=candidate.execute(
                       'SELECT size FROM objects WHERE hash=?',(obj,)).fetchone():
                        raise ValueError('Size mismatch')
        pub.activate(stage,files,edits)
        print('Activated',pub.revision(files),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--activate',nargs=3,metavar=('SOURCE','CANDIDATE','REVISION'))
    review=parser.parse_args().activate
    if review:activate(*review)
    else:run()
