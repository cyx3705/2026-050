"""DATA-HISTORICAL-FRAGMENTS-002. Node spanning segments in place at reviewed contacts."""
import json
import argparse
from collections import defaultdict
from contextlib import closing
from uuid import uuid4
import numpy as np

from north_america import historical_shells as hs
from north_america.shell_transfers import Transactions,POINT,DELTA,EARLY,WORLD
from north_america.colonies_corrections import (
    DATA, POL, POINTS, POINT_V2, EDGES, bp, ed, pub, fs, logical_files, cache, day,
    stamp, of, boundary_arcs
)
from checks.verify_historical_shells import approvals


def read(file):
    return json.loads(file.read_bytes())


def cuts(review,source):
    checked=approvals(review)
    result=[]
    for j,m,xy,changes,outer,added in read(source/'lines.json'):
        if not outer and not added:continue
        item=checked.pop((j,m))
        retain=item.get('retain',[])
        if item.get('duplicate'):
            if not added or outer or retain:raise ValueError('Unexpected duplicate interval')
            for start,end in changes:
                result.append(dict(page=j,index=m,start=start,end=end,old=[xy[0]+xy[1]],parts=[],keep=[]))
            continue
        if not retain:
            if item['ok'] is not True:raise ValueError(('Unreviewed span',j,m))
            continue
        if added or not outer or changes!=outer:
            raise ValueError(('Variable long line',j,m))
        a,b=np.asarray(xy)
        v=b-a
        stops=sorted(set([0.,1.,*(p for limits in retain for p in limits)]))
        if stops[0]!=0 or stops[-1]!=1 or len(stops)<3 or any(l>=r for l,r in retain):
            raise ValueError(('Invalid split',j,m))
        nodes=np.asarray([a if t==0 else b if t==1 else a+v*t for t in stops])
        edges=ed.segments(nodes)
        if (not np.array_equal(edges[0,:2],a) or not np.array_equal(edges[-1,2:],b)
                or not np.array_equal(edges[1:,:2],edges[:-1,2:])
                or abs(np.linalg.norm(edges[:,:2]-edges[:,2:],axis=1).sum()-np.linalg.norm(v))>1e-7):
            raise ValueError('Source line moved')
        flags=[any(l<=x and y<=r for l,r in retain) for x,y in zip(stops,stops[1:])]
        for start,end in outer:
            result.append(dict(page=j,index=m,start=start,end=end,old=[a.tolist()+b.tolist()],
                             parts=edges.tolist(),keep=flags))
    if checked:raise ValueError('Unknown reviewed line')
    return result


def jobs(cases):
    return [(d['start'],d['end'],np.asarray(d['old']),np.asarray(d['parts']).reshape(-1,4),1) for d in cases]


def stage(cases):
    draft=ed.active()
    groups=defaultdict(list)
    for row,op in zip(cases,jobs(cases)):
        groups[row['page']].append(op)
    for j,ops in groups.items():
        data=ed.bf.expand_periods(ed.bf.verify_page(draft.blob(j),draft.pages[j],roles=True))
        draft.decoded[j]=data
        for start,end,old,parts,role in ops:
            hit=(data['xy']==old).all(axis=1)&ed.dated(data,start,end,role)
            actual=[(max(start,int(r['start'])),min(end,int(r['end']))) for r in data[hit]]
            if list(ed.bf.merged(actual))!=[(start,end)]:
                raise ValueError('Missing source span')
            if not len(parts):
                a,b=old.reshape(2,2)
                adjacent=data[ed.dated(data,start,end,role)]
                def around(node):
                    return {tuple(y) for u,v in ((0,2),(2,0))
                            for x,y in [(adjacent['xy'][:,u:u+2],adjacent['xy'][:,v:v+2])]
                            for y in y[(x==node).all(axis=1)]}
                if not any(np.linalg.norm(np.asarray(x)-a)+np.linalg.norm(np.asarray(x)-b)
                           < np.linalg.norm(a-b)+1 for x in around(a)&around(b)):
                    raise ValueError('Missing alternate source edges')
            data=ed.remove_roles(data,hit,start,end,role)
            draft.undo_stack.append(({},dict(start=stamp(start),until=stamp(end),role=role,
                remove=1,add=len(parts),bounds=bp.boxes(old),evidence='reviewed shared line')))
            if not len(parts):continue
            extra=np.empty(len(parts),ed.bf.ROLE_RAW)
            extra['xy'],extra['start'],extra['end'],extra['flags']=parts,start,end,role
            k=len(draft.pages)+int(start>=bp.pu.WORLD)
            draft.changed[k]=np.concatenate([draft.changed[k],extra]) if k in draft.changed else extra

        draft.changed[j]=data
    report=ed.stage(draft,jobs=jobs(cases))
    return hs.job(ed.Path(report['folder']).name),report


def build(review,source,candidate):
    before=hs.job(source)
    folder=hs.job(review)
    data,ledger,fixes=hs.load(folder)
    with closing(fs.reader(pub.LIVE)) as db,closing(fs.reader(hs.job(candidate))) as proposed:
        parent=pub.head(db)
        base=logical_files(db)
        files=logical_files(proposed)
        original=pub.head(proposed)
        pin=read(before/'verified-source.json')
        if (pub.revision(files)!=original or parent!=pin['parent']
                or fs.hash_bytes(bp.encode(ledger))!=pin['review']):
            raise ValueError('Expired source')
    cases=cuts(folder,before)
    if not cases:raise ValueError('No splits')
    print('Spanning lines',len(cases),'pieces',sum(len(d['parts']) for d in cases),flush=True)
    root,report=stage(cases)
    print('Source',root.name,flush=True)
    draft=ed.Draft.staged(root/'边界场',ed.active())
    report.update(review=pin['review'],original=original,cuts=cases)
    (root/'verified-source.json').write_bytes(bp.encode(report))
    bp.br.bind(files,EDGES,draft.parts,draft.delta)
    if files[EDGES]!=report['source']:raise ValueError('Source digest')
    meta=read(before/(POL+'.json'))
    meta['boundary']['edges']=files[EDGES]
    (root/(POL+'.json')).write_bytes(bp.encode(meta))
    (root/POINTS).write_bytes((before/POINTS).read_bytes())
    for key in ('边界场/field.json',POL+'.json','省份归属场/points.json'):
        files[key]=fs.filehash(root/key)
    boundary_arcs.revise(root,files,base,{})
    initial=ed.mg.read(bp.PLAN)
    task=Transactions(data,ledger,meta,initial)
    task.transactions()
    task.bind(np.frombuffer((DATA/POINTS).read_bytes(),POINT_V2),
              np.frombuffer((DATA/'省份归属场/points.bin').read_bytes(),POINT))
    revisions=task.selections(base)
    incidence=dict(draft=draft,sections={},revisions=revisions)
    def product(key):return read(cache.point_object(files[key]))
    levels=product(bp.LEVEL)
    levels['edges']=files[EDGES]
    bp.cache_json(bp.LEVEL,levels,files)
    plan=product(bp.PLAN)
    prior=files[bp.PLAN]
    plan['inputs']={k:files[k] for k in plan['inputs']}
    plan['boundaryUpdate'].update(source=files[EDGES],windows=report['edits'])
    bp.pu.validate_mapping(plan,files)
    of.validate_header(levels,files,plan,meta)
    bp.cache_json(bp.PLAN,plan,files)
    edits=product(DELTA)
    if edits['base']!=prior:raise ValueError('Stale owner projection')
    edits['base']=files[bp.PLAN]
    bp.cache_json(DELTA,edits,files)
    for key in bp.pu.IMPRINTS:
        label=read(before/key)
        label['sources']={k:files[k] for k in label['sources']}
        (root/key).write_bytes(bp.encode(label))
        files[key]=fs.filehash(root/key)
    bp.check_labels(root,files)
    dest=hs.job('boundary-publish-'+uuid4().hex)
    changes={k:v for k,v in files.items() if k!=pub.HISTORY_INDEX and base.get(k)!=v}
    state,files,_=pub.candidate(root,dict(parent=parent,changes=changes,removed=base.keys()-files.keys()),dest)
    pub.seal(dest,parent,state,files,incidence)
    print('Sealed',root.name,dest.name,pub.revision(files),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('review','source','candidate'):parser.add_argument(key)
    with cache.job_lease('boundary-local'):
        build(**vars(parser.parse_args()))
