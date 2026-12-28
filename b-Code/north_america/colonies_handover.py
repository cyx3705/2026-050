"""DATA-ATLANTIC-004 • Local source change and dated projection for British America.

Run from the data project's b-Code directory with python -B -m north_america.colonies_handover.
The default produces a sealed candidate only. No historical converter is involved.
"""
import argparse
from collections import defaultdict
from contextlib import closing
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import shapely as sh

from storage import boundary_arcs, publish_point_delta, field_store as fs
from storage.field_sources import DATA,cache,logical_files
from storage.point_migration import POINT_V2
from north_america.colonies_control import bf,bp,ed,of,pub,POL,grades_at,original
from north_america import colonies_islands as islands, colonies_gulf as gulf, colonies_labrador as north

stamp=ed.stamp
day=bf.day
EMPTY=sh.Polygon()
START=day('1762-01-01')
END=day('1775-01-01')
DATES=sorted(set(map(day,islands.DATES+north.DATES+gulf.DATES)))
POINTS=POL+'.bin'
EDGES='边界场/edges.bin'


def point_source(root,files,meta):
    # Only the changed records enter the new extent. Other groups keep
    # their exact backing, including previously spliced source blocks.
    size=POINT_V2.itemsize
    old=np.frombuffer((DATA/POINTS).read_bytes(),POINT_V2)
    count=meta['baseCount']
    if len(old)!=meta['count'] or files[POINTS]!=meta['sha256']:raise ValueError('Point baseline')
    points=old.copy()
    gulf.retime_points(meta,points)
    base=north.retime_points(islands.retime_points(points[:count]))
    meta['polities']=islands.retime_names(meta['polities'])
    ids=np.flatnonzero(~((old['id'][:count]==477)&(old['xy'][:count]==north.HAMILTON).all(1)
                        &(old['start'][:count]==north.START)))
    if not np.array_equal(old[ids]['xy'],base['xy']):raise ValueError('Unexpected witness move')
    points[ids]=base
    selected=np.r_[ids,np.arange(count,len(old))]
    delta=bytearray()
    refs=[]
    changed=old.view('V'+str(size))!=points.view('V'+str(size))
    cuts=np.flatnonzero((np.diff(selected)!=1)|(np.diff(changed[selected])!=0))+1
    for group in np.split(selected,cuts):
        if changed[group[0]]:
            refs.append((False,len(delta),len(group)*size))
            delta.extend(points[group].tobytes())
        else:refs.append((True,int(group[0])*size,len(group)*size))
    src=bp.br.original(POINTS,files[POINTS],len(old)*size)
    digest=fs.hash_bytes(delta)
    bp.br.bind(files,POINTS,bp.br.splice(src,refs,digest),digest)
    (root/POINTS).write_bytes(delta)
    meta.update(count=len(selected),baseCount=len(base),sha256=files[POINTS])
    for g in meta['levelMeta']['groups']:g['pointFirst']+=len(base)-count
    meta['boundary']['edges']=files[EDGES]
    (root/(POL+'.json')).write_bytes(bp.encode(meta))
    if np.any(points['start'][selected]>=points['end'][selected]):raise ValueError('Empty point interval')
    print('Point edits',len(delta)//size,'removed',count-len(base),flush=True)


def source():
    draft=ed.active()
    jobs=[]
    for module in (islands,gulf,north):
        for job in module.retime_boundaries(draft):
            a,b,cut,add,role=job
            jobs.append(job)
            draft.undo_stack.append(({},dict(start=stamp(a),until=stamp(b),role=role,
                remove=len(cut),add=len(add),bounds=bp.boxes(np.vstack((cut,add))),
                evidence=module.__name__)))
    report=ed.stage(draft,jobs=jobs)
    root=Path(report['folder'])
    print('Staged',root.name,report['pagesWritten'],flush=True)
    return root,report,ed.Draft.staged(root/'边界场',ed.active())


def unit_source(root,files,base,draft):
    data=bp.Units(files)
    old=data.rows
    rows=north.retime_units(islands.retime_units(old))
    positions={r:i for i,r in enumerate(old)}
    origins=[positions.get(r,-1) for r in rows]
    seen=defaultdict(list)
    for r in rows:seen[r[2:6]].append(r[:2])
    for k,times in seen.items():
        times.sort()
        if any(a>=b for a,b in times) or any(a[1]>b[0] for a,b in zip(times,times[1:])):
            raise ValueError(('Conflicting selection',k))
    bp.br.directory(files,bp.ROWS,old,rows,origins)
    data.data.publish(files)
    revisions={bp.ROWS:(data,rows,origins)}
    sections=boundary_arcs.revise(root,files,base,revisions)
    return dict(draft=draft,revisions=revisions,sections=sections)


def same(a,b):
    # WKB comparison retains all vertices, including repeated bank visits.
    return a.bounds==b.bounds and sh.equals_exact(a,b,0)


def replace(raw,swaps):
    parts=bp.gl.polygons(raw) if raw else []
    delta=0.
    for before,after in swaps:
        if not before.is_empty:
            matches=[i for i,g in enumerate(parts) if same(g,before)]
            if len(matches)!=1:raise ValueError(('Missing original component',before.bounds,matches))
            parts.pop(matches[0])
        if not after.is_empty:parts.extend(sh.get_parts(after))
        delta+=after.area-before.area
    if not parts:raise ValueError('Empty active polity')
    return bp.payload(sh.GeometryCollection(parts)),delta


def period_record(r,a,b):
    return dict(r,fromDate=stamp(a),untilDate=stamp(b),fromYear=int(stamp(a)[:4]),toYear=int(stamp(b-1)[:4]))


def timeline(plan,meta,files):
    owners=meta['polities']
    id_of=lambda r: owners[r['polityIndex']]['pointId']
    bins=bp.Product(bp.SHAPES,files)
    history=plan['history']
    by=defaultdict(list)
    for r in history['records']:by[r['fromDate']].append(r)
    template={id_of(r):r for r in by['1763-01-01']}
    periods=[]
    records=[]
    touched={}
    changed={}
    label_from={}
    for p in plan['periods']:
        origin=stamp(p['start'])
        source=by[origin]
        if len(source)!=p['count'] or any(day(r['untilDate'])!=p['end'] for r in source):
            raise ValueError(('Inconsistent period',origin))
        if p['end']<=START or p['start']>=END:
            periods.append(p)
            records.extend(source)
            continue
        for a,b in bp.spans({p['start'],p['end'],*(t for t in DATES if p['start']<t<p['end'])}):
            n=len(records)
            extra={i for i,end in ((523,islands.MARIE_OUT),(525,islands.MART_OUT)) if islands.PARIS<=a<end}
            for old in source+[template[k] for k in sorted(extra)]:
                owner=id_of(old)
                r=period_record(old,a,b)
                label_from[r['fromDate'],owner]='1763-01-01' if owner in extra else origin
                swaps=islands.replacements(a,owner)+north.replacements(a,owner)
                if swaps:
                    offset,size=(0,0) if owner in extra else (old['byteOffset'],old['byteLength'])
                    key=owner,offset,size,tuple((x.bounds if not x.is_empty else (),y.bounds if not y.is_empty else (),
                        int(sh.get_num_coordinates(y))) for x,y in swaps)
                    if key not in touched:
                        new,delta=replace(bins.read(offset,size),swaps)
                        touched[key]=dict(byteOffset=bins.append(new),byteLength=len(new),
                            bounds=list(bp.struct.unpack_from('<4d',new)),area=(old['area'] if size else 0)+2*delta)
                    r.update(touched[key])
                    if r['area']<=0:raise ValueError(('Invalid area',owner,a,r['area']))
                    changed[a,owner]=r
                records.append(r)
            periods.append(dict(start=a,end=b,count=len(records)-n))
    history.update(records=records,recordCount=len(records),binSha256=bins.publish(files))
    plan['periods']=periods
    print('Changed shapes',len(touched),'dated records',len(changed),'new bytes',bins.end-bins.size,flush=True)
    return bins,changed,label_from

def graded(w,raw,a,owner):
    _,_,grade=original(w)
    counts,labels,xy=grade
    if owner==477:labels=gulf.labels_at(grade,a)
    # Zero is the exact residual inside the new perimeter. Cancel each
    # non-base face once in the residual and preserve its original label.
    take=labels>0
    components=[of.shape_rings(raw)]
    if take.any():
        c,l,v=counts[take],labels[take],xy[np.repeat(take,counts)]
        components.extend([(c,l,v),(c,l*0,v)])
    body,odd=of.close_world(raw,components)
    if odd:raise ValueError('Broken ownership perimeter')
    decoded=of.decode_index(raw,body)
    if owner==477:
        sites=[gulf.center(p) for p in gulf.PORTS]+[north.HAMILTON,*north.RETAIN,
                                                     islands.HAVANA,islands.LUCIA,(-8801219.,5350400.)]
        obs=grades_at(decoded,sites)
        if np.any(obs.sum(axis=1)>1):raise ValueError(('Overlapping categories',stamp(a),obs))
        if north.START<=a<north.END:
            if obs[3].any() or not obs[4:7].sum(axis=1).all() or (a>=north.NAIN and not obs[7].any()):
                raise ValueError(('Northern coverage',stamp(a),obs[3:8]))
        if gulf.TREATY<=a:
            for i,port in enumerate(gulf.PORTS):
                expected=3 if a>=day(port[3]) else 1
                if not obs[i,expected]:raise ValueError((stamp(a),port,obs[i]))
        for i,(start,end) in enumerate(((islands.HAVANA_IN,islands.HAVANA_OUT),
                                        (islands.LUCIA_IN,islands.LUCIA_OUT))):
            if bool(obs[8+i].any())!=(start<=a<end):raise ValueError(('Island grade',i,stamp(a)))
    return body


def controls(root,plan,meta,files,bins,*,render=graded,start=START,end=END,
             affected=(416,424,477),extra=(),checkpoints=()):
    levels=ed.mg.read(bp.LEVEL)
    levels['windows'].extend(extra)
    first,last=stamp(start),stamp(end)
    names={p['id']:p['pointId'] for p in meta['polities']}
    by=defaultdict(list)
    for r in plan['history']['records']:
        if r['fromDate']<last and r['untilDate']>first:
            by[meta['polities'][r['polityIndex']]['pointId']].append((day(r['fromDate']),day(r['untilDate']),r))
    index=bp.Product(bp.INDEX,files)
    changed=[]
    result=[]
    pending={}
    for w in levels['windows']:
        owner=names[w['owner']]
        if w['end']<=start or w['start']>=end or owner not in affected:
            result.append(w)
            continue
        a=w['start']
        while a<w['end']:
            b=w['end']
            pos,size=w['offset'],w['length']
            if a<start:b=min(b,start)
            elif a<end:
                _,until,r=next(x for x in by[owner] if x[0]<=a<x[1])
                b=min(b,until)
                pos,size=r['byteOffset'],r['byteLength']
            row=dict(w,start=a,end=b,offset=pos,length=size)
            retime=render is graded and owner==477 and gulf.TREATY<=a<day(gulf.DATES[-1])
            if retime or (pos,size)!=(w['offset'],w['length']):
                key=(w['index'],pos,size,tuple(a<day(t) for t in gulf.DATES) if retime else ())
                pending.setdefault(key,[]).append((row,w,owner))
                changed.append((w['owner'],a,b))
            if b<=a:raise ValueError('Calendar loop')
            if a>w['start'] and not retime and dict(result[-1],start=a,end=b)==row:
                result[-1]['end']=b
            else:result.append(row)
            a=b
    print('Control blocks',len(pending),flush=True)
    from concurrent.futures import ThreadPoolExecutor
    def task(items):
        r,w,owner=items[0]
        raw=bins.read(r['offset'],r['length'])
        ident=fs.hash_bytes(bp.encode([w['hash'],fs.hash_bytes(raw),owner,r['start'],gulf.DATES,render.__module__]))
        path=root/('control-'+ident)
        for directory in (root,*checkpoints):
            previous=directory/path.name
            if not previous.exists():continue
            saved=previous.read_bytes()
            if sha256(saved[32:]).digest()!=saved[:32]:raise ValueError('Bad checkpoint')
            of.decode_index(raw,saved[32:])
            return saved[32:]
        body=render(w,raw,r['start'],owner)
        with cache.write_space(len(body)+32):path.write_bytes(sha256(body).digest()+body)
        return body
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,(items,body) in enumerate(zip(pending.values(),pool.map(task,pending.values()),strict=True)):
            pos=index.append(body)
            for r,w,owner in items:r.update(index=pos,size=len(body),hash=fs.hash_bytes(body))
            if i%5==0:print('Checked',i+1,stamp(r['start']),flush=True)
    levels.update(windows=result,points=files[POINTS],edges=files[EDGES],size=index.end,index=index.publish(files))
    bp.cache_json(bp.LEVEL,levels,files)
    plan['boundaryUpdate']['grades']=changed
    return levels

def imprints(root,files,meta,plan,bins,changed,origin):
    from storage import admin_imprint as ai
    province=ed.mg.read('省份归属场/name-ink.json')
    anchor=np.array([[(v[1]['x'],v[1]['y']) for v in r[2:]] for r in province['rows']])
    names=meta['polities']
    key='政权归属场/name-ink.json'
    ink=ed.mg.read(key)
    old={(date,ink['rows'][j][0]):j for date,indices in ink['periods'] for j in indices}
    periods=defaultdict(list)
    memo={}
    for r in plan['history']['records']:
        owner=names[r['polityIndex']]
        date=r['fromDate']
        i=owner['pointId']
        j=old[origin.get((date,i),date),owner['id']]
        if (day(date),i) in changed:
            token=j,r['byteOffset']
            if token not in memo:
                raw=bins.read(r['byteOffset'],r['byteLength'])
                parts=bp.gl.polygons(raw)
                row=ink['rows'][j]
                layout=row[2:]
                def position(layout):return np.array([[v['x'],v['y']] for _,v in layout])
                def covers(points):
                    x,y=points.T
                    result=np.zeros(len(x),dtype=bool)
                    for poly in parts:
                        w,s,e,n=poly.bounds
                        near=(x>=w)&(x<=e)&(y>=s)&(y<=n)
                        if near.any():result[near]|=sh.contains_xy(poly,x[near],y[near])
                    return result
                if not covers(position(layout)).all():
                    if i==477:
                        layout=ink['rows'][old['1762-01-01',owner['id']]][2:]
                    if not covers(position(layout)).all():
                        # An island can survive the departure from the main
                        # colony. Keep its text run, fit it to surviving land.
                        largest=max(parts,key=lambda g:g.area)
                        center=largest.representative_point()
                        room=center.distance(largest.boundary)
                        layout=[[run,dict(box,x=center.x,y=center.y,size=min(box['size'],
                              room/max(1,ink['runs'][run][1]/ink['runs'][run][2])))] for run,box in layout]
                    if not covers(position(layout)).all():raise ValueError(('Label outside',owner['id'],date))
                hits=covers(anchor.reshape(-1,2)).reshape(-1,2)
                memo[token]=len(ink['rows'])
                ink['rows'].append([row[0],r['area'],*layout])
                ink['children'].append([np.flatnonzero(col).tolist() for col in hits.T])
            j=memo[token]
        periods[date].append(j)
    ink['periods']=list(periods.items())
    for layer,data in (('政权归属场',ink),('省份归属场',province)):
        data['sources']={k:files[k] for k in data['sources']}
        k=layer+'/'+ai.META
        b=bp.encode(data)
        (root/k).write_bytes(b)
        files[k]=fs.hash_bytes(b)
    bp.check_labels(root,files)
    if sum(len(g) for g in periods.values())!=plan['history']['recordCount']:raise ValueError('Name dates')


def build(root,report,draft,files,base):
    edges='边界场/field.json'
    bp.br.bind(files,EDGES,draft.parts,draft.delta)
    if files[EDGES]!=report['source']:raise ValueError('Source revision')
    meta=ed.mg.read(POL+'.json')
    point_source(root,files,meta)
    for key in (edges,POL+'.json','省份归属场/points.json'):
        files[key]=fs.filehash(root/key)
    incidence=unit_source(root,files,base,draft)
    plan=ed.mg.read(bp.PLAN)
    if any(base[k]!=v for k,v in plan['inputs'].items()):raise ValueError('Stale projection')
    plan['boundaryUpdate']=dict(previous=base[bp.PLAN],source=files[EDGES],priorEdges=base[EDGES],
                                 windows=report['edits'])
    bins,changed,labels=timeline(plan,meta,files)
    levels=controls(root,plan,meta,files,bins)
    return finalize(root,base,files,meta,plan,bins,changed,labels,levels,incidence)


def finalize(root,base,files,meta,plan,bins,changed,labels,levels,incidence):
    plan['inputs']={k:files[k] for k in plan['inputs']}
    spec=plan['pointUnits']
    spec['earlySource']=fs.hash_bytes(bp.encode([spec['earlySource'],files[bp.ROWS],files[bp.SEG],files[bp.SHAPES]]))
    bp.pu.validate_mapping(plan,files)
    of.validate_header(levels,files,plan,meta)
    bp.cache_json(bp.PLAN,plan,files)
    key=publish_point_delta.KEY
    if key in base:
        updates=ed.mg.read(key)
        if any(p['start']<END and p['end']>START and p['edits'] for p in updates['periods']):
            raise ValueError('Conflicting active point edits')
        bp.cache_json(key,bp.rebase_edits(updates,base[bp.PLAN],files[bp.PLAN],incidence['revisions']),files)
    imprints(root,files,meta,plan,bins,changed,labels)
    for k in ('边界场/exterior.bin','省份归属场/points.bin',bp.ADMIN,bp.SEG,
              bp.P+'world-units.idx',bp.P+'world-units.bin'):
        if base[k]!=files[k]:raise ValueError('Unexpected modification '+k)
    return incidence


def run(resume=None,activate=False):
    with cache.job_lease('boundary-local'):
        if resume:
            root=cache.require_staging(cache.workspace(pub.LIVE)/resume)
            if root.parent!=cache.workspace(pub.LIVE):raise ValueError('Unexpected workspace')
            report=json.loads((root/'verified-source.json').read_bytes())
            live=ed.active()
            draft=ed.Draft.staged(root/'边界场',live)
            jobs=[job for mod in (islands,gulf,north) for job in mod.retime_boundaries(live)]
            bp.verify_source(ed.active(),draft,jobs)
        else:root,report,draft=source()
        with closing(fs.reader(pub.LIVE)) as db:
            db.execute('BEGIN')
            if pub.head(db)!=report['parent']:raise ValueError('Changed baseline')
            base=logical_files(db)
        files=base.copy()
        incidence=build(root,report,draft,files,base)
        stage=cache.require_staging(cache.workspace(pub.LIVE)/('boundary-publish-'+uuid4().hex))
        changes={k:v for k,v in files.items() if base.get(k)!=v}
        state,files,edits=pub.candidate(root,dict(parent=report['parent'],changes=changes,
                          removed=base.keys()-files.keys()),stage)
        pub.seal(stage,report['parent'],state,files,incidence)
        if activate:
            if pub.revision(files)!=activate:raise ValueError('Not the reviewed revision')
            pub.activate(stage,files,edits)
        print('Activated' if activate else 'Sealed',pub.revision(files),stage.name,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume')
    parser.add_argument('--activate',metavar='REVIEWED_REVISION')
    args=parser.parse_args()
    run(args.resume,args.activate)
