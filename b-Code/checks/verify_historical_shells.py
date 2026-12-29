"""DATA-HISTORICAL-FRAGMENTS-002. Verify a sealed candidate before switching the active catalog."""
from bisect import bisect_left, bisect_right
from collections import Counter
from contextlib import closing
from functools import lru_cache
import argparse
import json

import numpy as np
import shapely as sh

from north_america import historical_shells as hs
from north_america.shell_transfers import Transactions, EARLY, WORLD, POINT, boundary_arcs
from north_america.colonies_corrections import (
    bp, ed, fs, pub, cache, logical_files, DATA, day, POL, POINTS, POINT_V2, EDGES
)
from storage import boundary_links as bl, compile_display as cd


class Unit:
    def __init__(self,key,files):
        self.key=key
        self.files=files

    def read_bytes(self):
        layout=self.files[self.key]
        prefix=bp.br.extent_key(self.key.split('/')[0],layout)
        parts=sorted((pos,v,off,n) for k,v in self.files.items() if k.startswith(prefix)
                     for pos,off,n in [map(int,k[len(prefix):].split('-'))])
        if not parts or bp.br.layout_id(parts)!=layout:
            raise ValueError('Invalid selection layout')
        chunks=[]
        paths={}
        for pos,v,off,n in parts:
            if v not in paths:
                paths[v]=cache.point_object(v)
            with paths[v].open('rb') as f:
                f.seek(off)
                raw=f.read(n)
            if len(raw)!=n:raise ValueError('Short slice')
            chunks.append(raw)
        return b''.join(chunks)


class Preview:
    def __init__(self,base,files):
        self.base=base
        self.files=files

    def __truediv__(self,key):
        if key in (EARLY,WORLD) and self.files[key]!=self.base[key]:
            return Unit(key,self.files)
        return DATA/key


def on_original_edge(xy,ring):
    """Check the exact stored incidence criterion for a spanning source segment."""
    u,v=xy
    a,b=np.asarray(ring.coords)[:-1],np.asarray(ring.coords)[1:]
    d=b-a
    w=v-u
    delta=(u+v)*.5-a
    length=np.linalg.norm(d,axis=1)
    eps=np.maximum(1,np.max(np.abs(np.c_[a,b]),axis=1))*np.finfo('f4').eps
    margin=length*eps
    along=(delta*d).sum(axis=1)
    size=(d*d).sum(axis=1)
    dot=np.abs(d@w)
    cross=np.abs(d[:,0]*w[1]-d[:,1]*w[0])
    return bool(np.any((length>0)&(dot>0)&(along>=-margin)&(along<=size+margin)
                       &(along+.5*dot>0)&(along-.5*dot<size)
                       &(np.abs(delta[:,0]*d[:,1]-delta[:,1]*d[:,0])<=margin)
                       &(cross<=np.minimum(.1*dot,2*eps*(length+np.linalg.norm(w))))))


def approvals(folder):
    checked={}
    for team in hs.TEAMS:
        p=folder/(team+'-lines.json')
        if not p.exists():continue
        for item in json.loads(p.read_bytes()):
            key=item['page'],item['index']
            if key in checked or not item['reason'].strip():raise ValueError(('Duplicate or unsupported',key))
            checked[key]=dict(item,group=team)
    return checked


def reviewed_lines(folder,root,differences,regions):
    """An endpoint outside the shell needs its own dated two-sided review."""
    lines=root/'lines.json'
    original=json.loads(lines.read_bytes()) if lines.exists() else []
    if original and original!=differences:raise ValueError('Line evidence changed')
    if not original:
        lines.write_bytes(bp.encode(differences))
    checked=approvals(folder)
    pending=[]
    accepted=[]
    for page,m,line,dates,spans,added in differences:
        if not spans and not added:continue
        key=page,m
        item=checked.pop(key,None)
        if not item or (item['ok'] is not True and not item.get('retain') and not item.get('duplicate')):
            pending.append(key)
            continue
        if spans:
            xy=np.array(line)
            x,y=xy.mean(axis=0)
            cover=[]
            for g,a,b in regions:
                lo,bt,r,t=g.bounds
                if lo-2<=x<=r+2 and bt-2<=y<=t+2 and on_original_edge(xy,g):
                    cover.append((a,b))
            if any(not any(x<=a and b<=y for x,y in ed.bf.merged(cover)) for a,b in spans):
                raise ValueError(('No original contact for period',key))
        accepted.append(item)
    if pending or checked:
        raise ValueError(('Unconfirmed source lines',len(pending),pending[:6],list(checked)[:6]))
    return accepted


def compare(draft,old,new,prior,files,regions,root,folder):
    cuts=bl.source_dates(DATA,draft,prior)
    for _,a,b in regions:
        cuts.update((a,b))
    dates,n0,a0,entries=bl.calendars(DATA,old,prior,cuts=cuts)
    dates2,n1,a1,updated=bl.calendars(Preview(prior,files),new,files,cuts=cuts)
    if dates!=dates2:raise ValueError('Changed calendar')
    print('Global intervals',len(dates)-1,flush=True)
    @lru_cache(None)
    def span(a,b):
        return (1<<bisect_left(dates,b))-(1<<max(0,bisect_right(dates,a)-1))
    shapes=[g for g,a,b in regions]
    active=[span(a,b) for g,a,b in regions]
    tree=sh.STRtree(shapes)
    def runs(target,entry,national,assigned):
        for l,h,tags in bl.runs(target,entry):
            mask=outer=0
            for tag in tags:
                mask|=assigned[tag]
                outer|=national[tag]
            if outer&~mask:raise ValueError('Unclassified national line')
            yield h,outer,mask
    totals=Counter()
    differences=[]
    for j,p in enumerate(draft.pages):
        first=iter(runs(old,entries[j],n0,a0))
        second=iter(runs(new,updated[j],n1,a1))
        u,x,s=next(first)
        v,y,t=next(second)
        l=0
        source=None
        while True:
            h=min(u,v)
            if x!=y or s!=t:
                if source is None:
                    source=ed.bf.verify_page(draft.blob(j),p,roles=True)
                xy,ends,times,flags=source
                for m in range(l,h):
                    live=0
                    for k in range(int(ends[m-1]) if m else 0,int(ends[m])):
                        if flags[k]&1:live|=span(*map(int,times[k]))
                    change=((x^y)|(s^t))&live
                    if not change:continue
                    line=xy[m].reshape(2,2)
                    allowed=0
                    for i in tree.query(sh.Point(line.mean(axis=0)),predicate='dwithin',distance=1.5):
                        if sh.distance(sh.points(line),shapes[i]).max()<=1.5:
                            allowed|=active[i]
                    differences.append([j,m,line.tolist(),list(bl.intervals(change,dates)),list(bl.intervals(change&~allowed,dates)),bool(live&y&~x)])
                    if change&~allowed:
                        totals['spanning']+=1
                    totals['changed']+=1
                    if live&x&~y:totals['nationalRemoved']+=1
                    if live&y&~x:totals['nationalAdded']+=1
            l=h
            if l==p['count']:
                if next(first,None) or next(second,None):raise ValueError('Extra run')
                break
            if u==h:u,x,s=next(first)
            if v==h:v,y,t=next(second)
        totals['segments']+=l
    differences=json.loads(bp.encode(differences))
    accepted=reviewed_lines(folder,root,differences,regions)
    totals['separateReviews']=len(accepted)
    totals['requireNoding']=sum(bool(item.get('retain') or item.get('duplicate')) for item in accepted)
    (root/'line-proof.json').write_bytes(bp.encode(accepted))
    print('Line audit',dict(totals),flush=True)
    if not totals['changed']:raise ValueError('No display changes')
    return dict(totals,periods=len(dates)-1)

def verify(review,folder,candidate,revision):
    root=hs.job(folder)
    stage=hs.job(candidate)
    source=json.loads((root/'verified-source.json').read_bytes())
    rows,ledger,fixes=hs.load(hs.job(review))
    if source['review']!=fs.hash_bytes(bp.encode(ledger)):
        raise ValueError('Different review')
    with closing(fs.reader(stage)) as db,closing(fs.reader(pub.LIVE)) as current:
        files,prior=logical_files(db),logical_files(current)
        if (pub.head(db)!=revision or pub.revision(files)!=revision or files[EDGES]!=source['source']
            or pub.head(current)!=source['parent'] or db.execute('PRAGMA quick_check').fetchone()!=('ok',)):
            raise ValueError('Review expired')
        def target(db):
            inputs,_,path=cd.display_revision(db,cd.LINKS)
            cd.check_manifest(path,inputs)
            return path
        old,new=target(current),target(db)
    for k in (EDGES,'边界场/field.json','边界场/exterior.bin',boundary_arcs.KEY,
              '省份归属场/points.bin','省份归属场/points.json',bp.ADMIN,bp.SEG,
              bp.P+'world-units.bin',bp.P+'units.bin',bp.UNITS):
        if prior[k]!=files[k]:raise ValueError(('Unexpected change',k))
    initial=ed.mg.read(bp.PLAN)
    plan=json.loads(cache.point_object(files[bp.PLAN]).read_bytes())
    meta=ed.mg.read(POL+'.json')
    task=Transactions(rows,ledger,meta,initial)
    task.transactions()
    points=np.frombuffer((DATA/POINTS).read_bytes(),POINT_V2)
    task.bind(points,np.frombuffer((DATA/'省份归属场/points.bin').read_bytes(),POINT))
    spec=json.loads((root/(POL+'.json')).read_bytes())
    if files[POL+'.json']!=fs.filehash(root/(POL+'.json')) or spec['polities']!=meta['polities']:
        raise ValueError('Unexpected name or owner')
    count=meta['baseCount']
    revised=task.retime_points(points[:count])
    if len(revised)!=spec['baseCount']:raise ValueError('Source count')
    from north_america.colonies_corrections import point_ranges
    refs,delta=point_ranges(points,revised,points,count)
    original=bp.br.original(POINTS,prior[POINTS],points.nbytes)
    if (fs.hash_bytes(delta)!=fs.filehash(root/POINTS) or files[POINTS]!=spec['sha256']
            or bp.br.layout_id(bp.br.splice(original,refs,fs.hash_bytes(delta)))!=files[POINTS]):
        raise ValueError('Source point layout')
    revised=task.selections(prior)
    for key in (EARLY,WORLD):
        if key in revised:
            expected=b''.join(bp.pu.ROW.pack(*r) for r in revised[key][1])
            if Unit(key,files).read_bytes()!=expected:raise ValueError('Selection references')
        elif files[key]!=prior[key]:raise ValueError('Unexpected selection change')
    if initial['periods']!=plan['periods'] or plan['boundaryUpdate']['review']!=source['review']:
        raise ValueError('Changed period or evidence')
    seen=set()
    for a,b in zip(initial['history']['records'],plan['history']['records'],strict=True):
        addr=(a['fromDate'],meta['polities'][a['polityIndex']]['pointId'])
        if a==b:continue
        if addr not in task.operations or any(a[k]!=b[k] for k in a
                if k not in ('byteOffset','byteLength','bounds','area')):
            raise ValueError(('Unapproved geometry',addr))
        seen.add(addr)
    if seen!={k for k,ops in task.operations.items() if any(s for _,s in ops)}:
        raise ValueError('Incomplete geometry')
    regions=[(sh.Polygon(rows[i]['xy']).boundary,a,b) for i,a,b,*_ in task.details]
    result=compare(ed.active(),old,new,prior,files,regions,root,hs.job(review))
    result.update(revision=revision,parent=source['parent'],changedRecords=len(seen),
                  changedPeriods=len(fixes),review=source['review'])
    label='requires-noding.json' if result['requireNoding'] else 'verified-shells.json'
    (root/label).write_bytes(bp.encode(result))
    print(label,result,flush=True)
    if result['requireNoding']:raise ValueError('Split original lines before publication')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('review','folder','candidate','revision'):
        parser.add_argument(key)
    with cache.job_lease('boundary-local'):
        verify(**vars(parser.parse_args()))
