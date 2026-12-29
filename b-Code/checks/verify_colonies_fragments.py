"""DATA-HISTORICAL-FRAGMENTS-001. Compare dated national lines by exact source coordinates."""
import argparse
import json
from bisect import bisect_left,bisect_right
from contextlib import closing
from functools import lru_cache
import numpy as np
import shapely as sh
from storage import boundary_links as bl, compile_display as cd, boundary_arcs
from north_america import colonies_fragments as cf
from north_america.colonies_corrections import (bp,ed,fs,pub,cache,logical_files,DATA,
    day,stamp,POL,EDGES,REVOLUTION)


class Arcs:
    def __init__(self,root,files):
        self.root=root
        self.files=files

    def read_bytes(self):
        key=boundary_arcs.KEY
        header=(self.root/key).read_bytes()
        if len(header)!=boundary_arcs.HEADER.size:raise ValueError('Changed contacts')
        old=(DATA/key).read_bytes()
        with closing(fs.reader(pub.LIVE)) as db:identity=fs.stored(db,key)
        parts=bp.br.original(key,identity,len(old))
        refs=[[False,0,len(header)],[True,len(header),len(old)-len(header)]]
        if bp.br.layout_id(bp.br.splice(parts,refs,fs.hash_bytes(header)))!=self.files[key]:
            raise ValueError('Unexpected arc layout')
        return header+old[len(header):]


class Preview:
    """Read staged early units across their immutable ranges, with the staged incidence table."""
    def __init__(self,root,files):
        self.root=root
        self.files=files

    def __truediv__(self,key):
        if key==bp.ROWS:return self
        if key==boundary_arcs.KEY:return Arcs(self.root,self.files)
        return DATA/key

    def read_bytes(self):
        prefix=bp.br.extent_key(bp.ROWS.split('/')[0],self.files[bp.ROWS])
        parts=[]
        for k,v in self.files.items():
            if k.startswith(prefix):
                pos,off,n=map(int,k[len(prefix):].split('-'))
                parts.append((pos,v,off,n))
        if bp.br.layout_id(sorted(parts))!=self.files[bp.ROWS]:raise ValueError('Early unit identity')
        return b''.join(bp.br.piece(self.files,bp.ROWS,p,n) for p,_,_,n in sorted(parts))


def verify(folder,candidate,revision):
    workspace=cache.workspace(pub.LIVE)
    root=cache.require_staging(workspace/folder)
    stage=cache.require_staging(workspace/candidate)
    if root.parent!=workspace or stage.parent!=workspace:raise ValueError('Foreign stage')
    src=json.loads((root/'verified-source.json').read_bytes())
    with closing(fs.reader(stage)) as db,closing(fs.reader(pub.LIVE)) as current:
        files,prior=logical_files(db),logical_files(current)
        if (pub.head(db)!=revision or pub.revision(files)!=revision or files[EDGES]!=src['source']
            or pub.head(current)!=src['parent']):raise ValueError('Review expired')
        def target(db):
            inputs,_,path=cd.display_revision(db,cd.LINKS)
            cd.check_manifest(path,inputs)
            return path
        old,new=target(current),target(db)
    for k in ('边界场/exterior.bin','省份归属场/points.bin',bp.ADMIN,bp.SEG,
              bp.P+'world-units.idx',bp.P+'world-units.bin',bp.UNITS):
        if prior[k]!=files[k]:raise ValueError(('Unexpected change',k))
    initial=ed.mg.read(bp.PLAN)
    plan=json.loads(cache.point_object(files[bp.PLAN]).read_bytes())
    meta=ed.mg.read(POL+'.json')
    repair=cf.Repair(plan['boundaryUpdate']['fragmentAudit'],initial,meta)
    if initial['periods']!=plan['periods']:raise ValueError('Changed period')
    regions=[]
    spans=[]
    for a,b in zip(initial['history']['records'],plan['history']['records'],strict=True):
        pos=a['byteOffset']
        if pos not in repair.changes:
            if a!=b:raise ValueError('Unexpected transfer')
            continue
        start,end=day(a['fromDate']),day(a['untilDate'])
        if end>bp.pu.WORLD:raise ValueError('Modern change')
        drop,omit=repair.changes[pos]
        if isinstance(drop,dict):
            for token in drop.values():
                regions.append(repair.regions[token].boundary)
                spans.append((start,end))
    for pt,g in repair.montreal.items():
        regions.append(g.boundary)
        spans.append((cf.CROPS[pt],REVOLUTION))
    before=ed.active()
    after=ed.Draft.staged(root/'边界场',before)
    cuts=bl.source_dates(DATA,before,prior)
    ranges={}
    for geom,pair in zip(regions,spans):
        ranges.setdefault(geom,[]).append(pair)
    shapes=list(ranges)
    index=sh.STRtree(shapes)
    @lru_cache(None)
    def span(a,b):
        return (1<<bisect_left(dates,b))-(1<<max(0,bisect_right(dates,a)-1))

    def affected(draft,base,active,entries):
        result={}
        for j,p in enumerate(draft.pages):
            if p['start']>=bp.pu.WORLD:continue
            xy,ends,times,flags=ed.bf.verify_page(draft.blob(j),p,roles=True)
            for l,h,tags in bl.runs(base,entries[j]):
                mask=0
                for tag in tags:mask|=active[tag]
                if not mask:continue
                for m in range(l,h):
                    bits=0
                    for k in range(int(ends[m-1]) if m else 0,int(ends[m])):
                        if flags[k]&1:bits|=span(*map(int,times[k]))
                    if bits&mask:
                        key=xy[m].tobytes()
                        result[key]=result.get(key,0)|(bits&mask)
        return result
    dates,active,_,entries=bl.calendars(DATA,old,prior,cuts=cuts)
    dates2,new_active,_,updated=bl.calendars(Preview(root,files),new,files,cuts=cuts)
    if dates!=dates2:raise ValueError('Changed calendar')
    print('Periods',len(dates)-1,'regions',len(shapes),flush=True)
    prev=affected(before,old,active,entries)
    curr=affected(after,new,new_active,updated)
    changes=0
    for key in prev.keys()|curr.keys():
        a,b=prev.get(key,0),curr.get(key,0)
        if a==b:continue
        if b&~a:raise ValueError('New national boundary')
        xy=np.frombuffer(key,'<f8').reshape(2,2)
        allowed=0
        for i in index.query(sh.Point(xy.mean(axis=0)),predicate='dwithin',distance=1.5):
            if sh.distance(sh.points(xy),shapes[i]).max()>1.5:continue
            for start,end in ranges[shapes[i]]:allowed|=span(start,end)
        if (a^b)&~allowed:raise ValueError(('Lost boundary',xy,list(bl.intervals((a^b)&~allowed,dates))[:5]))
        changes+=1
    print('Verified changes',changes,'of',len(prev),'historical national segments',flush=True)
    if not changes:raise ValueError('No changes')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('review',nargs=3)
    verify(*parser.parse_args().review)
