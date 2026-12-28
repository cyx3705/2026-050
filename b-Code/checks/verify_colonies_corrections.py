"""DATA-ATLANTIC-005. Read back a sealed catalog against its live parent before promotion."""
import argparse
import json
from collections import defaultdict
from contextlib import closing
from functools import lru_cache

import numpy as np
import shapely as sh
from north_america import colonies_nodes as nodes, colonies_gulf as gulf, colonies_labrador as north
from north_america.colonies_corrections import (bp,cc,ed,fs,of,pub,cache,logical_files,DATA,
    day,stamp,POL,EDGES,JAN,CONFEDERATION,TREATY,REVOLUTION)


def shore(root):
    before=ed.active()
    after=ed.Draft.staged(root/'边界场',before)
    box=(-10500000,2700000,-6300000,8300000)
    a=before.query(JAN,CONFEDERATION,box)
    b=after.query(JAN,CONFEDERATION,box)
    fresh=np.unique(b['xy'][~np.isin(ed.keys(b['xy']),ed.keys(a['xy']))],axis=0)
    lines=ed.lines(fresh)
    tree=sh.STRtree(lines)
    hits=0
    max_gap=0
    for v in nodes.coastline(box):
        e=ed.lines(v)
        i,j=tree.query(e,predicate='intersects')
        if not len(i):continue
        hits+=len(i)
        xy=sh.intersection(e[i],lines[j])
        if sh.length(xy).sum():raise ValueError('Overlapping shore')
        dist=np.min(sh.distance(xy[:,None],sh.points(fresh[j].reshape(-1,2,2))),axis=1)
        max_gap=max(max_gap,dist.max())
        if max_gap>1e-7:raise ValueError(('Through shore',max_gap))
    print('New segments',len(fresh),'shore endpoint contacts',hits,'maximum gap',max_gap,flush=True)


# Independent parity samples for numeric QA. These are never sent to the renderer.
def project(n,coords):
    x,y=coords.view('<f4').reshape(-1,2).T
    xs=np.radians(np.arange(-100.975,-50,.05))*6378137
    ys=np.arcsinh(np.tan(np.radians(np.arange(20.025,63,.05))))*6378137
    end=np.cumsum(n,dtype=int)
    f=np.searchsorted(ys,y)
    g=np.roll(f,-1)
    g[end-1]=f[end-n]
    i=np.flatnonzero(f!=g)
    a=np.minimum(f[i],g[i])
    lengths=abs(f[i]-g[i])
    s=np.repeat(i,lengths)
    j=s+1
    r=np.searchsorted(end,s,side='right')
    q=j==end[r]
    j[q]-=n[r[q]].astype(int)
    rows=np.repeat(a-lengths.cumsum()+lengths,lengths)+np.arange(lengths.sum())
    cols=np.searchsorted(xs,x[s]+(x[j].astype(float)-x[s])*(ys[rows]-y[s])/(y[j].astype(float)-y[s]))
    out=np.zeros((len(ys),len(xs)+1),np.uint8)
    np.bitwise_xor.at(out,(rows,cols),1)
    return (np.cumsum(out[:,:-1],axis=1)%2).astype(bool)


def verify(folder,candidate,revision):
    workspace=cache.workspace(pub.LIVE)
    root=cache.require_staging(workspace/folder)
    stage=cache.require_staging(workspace/candidate)
    if root.parent!=workspace or stage.parent!=workspace:raise ValueError('Foreign task')
    src=json.loads((root/'verified-source.json').read_bytes())
    with closing(fs.reader(stage)) as db,closing(fs.reader(pub.LIVE)) as current:
        files=logical_files(db)
        prior=logical_files(current)
        if (pub.head(db)!=revision or pub.revision(files)!=revision or files[EDGES]!=src['source']
            or pub.head(current)!=src['parent']):raise ValueError('Review expired')
    for k in ('边界场/exterior.bin','省份归属场/points.bin',bp.ADMIN,bp.SEG):
        if prior[k]!=files[k]:raise ValueError(('Unexpected change',k))
    shore(root)

    def read(k):return json.loads(cache.point_object(files[k]).read_bytes())
    def block(k,off,n):
        if off<(DATA/k).stat().st_size:
            with (DATA/k).open('rb') as f:
                f.seek(off)
                return f.read(n)
        return bp.br.piece(files,k,off,n)

    plan=read(bp.PLAN)
    names=ed.mg.read(POL+'.json')['polities']
    levels=read(bp.LEVEL)
    rec=ed.mg.read(bp.PLAN)['history']['records']
    live=ed.mg.read(bp.LEVEL)
    owners={n['pointId']:n['id'] for n in names}
    def owner(r):return names[r['polityIndex']]['pointId']
    def source(r,w):
        if w and (r['byteOffset'],r['byteLength'])!=(w['offset'],w['length']):
            raise ValueError('Detached control index')
        return r['byteOffset'],r['byteLength'],w['index'] if w else 0,w['size'] if w else 0
    def grades(header,i,t):
        return next((w for w in header['windows'] if w['owner']==owners[i] and w['start']<=t<w['end']),None)
    def at(i,t):
        r,=[r for r in plan['history']['records'] if r['fromDate']<=stamp(t)<r['untilDate'] and owner(r)==i]
        return source(r,grades(levels,i,t))

    @lru_cache(64)
    def sample(off,n,pos,size):
        raw=block(bp.SHAPES,off,n)
        c,_,v=of.shape_rings(raw)
        land=project(c,v)
        if not size:return land.astype('u1')
        n,l,v=of.decode_index(raw,block(bp.INDEX,pos,size))
        result=np.zeros_like(land,dtype='u1')
        for k in np.unique(l):
            hit=project(n[l==k],v[np.repeat(l==k,n)])
            if np.any(hit&(result>0)):raise ValueError(('Repeated grade',off,pos,k,np.sum(hit&(result>0))))
            result[hit]=int(k)+1
        if not np.array_equal(result>0,land):raise ValueError(('Uncovered grade',off,pos))
        return result

    by=defaultdict(list)
    for r in rec:by[owner(r)].append(r)
    dates=defaultdict(dict)
    for r in plan['history']['records']:
        t=day(r['fromDate'])
        i=owner(r)
        old=next(z for z in by[i] if z['fromDate']<=r['fromDate']<z['untilDate'])
        if r['byteOffset']==old['byteOffset']:continue
        if not (JAN<=t<TREATY and i in (416,424) or JAN<=t<REVOLUTION and i in (417,425,432,477)
                or REVOLUTION<=t<CONFEDERATION and i==485):raise ValueError(('Unexpected transfer',i,t))
        dates[t][i]=(source(old,grades(live,i,t)),source(r,grades(levels,i,t)))
    seen=set()
    for t,batch in dates.items():
        key=tuple(batch.items())
        if key in seen:continue
        seen.add(key)
        loss=0
        for i,(a,b) in batch.items():
            was=sample(*a)
            now=sample(*b)
            if i in (477,485):
                if np.any((now>0)&(now!=was)):raise ValueError(('Expansion or changed grade',stamp(t),i))
                if i==485 and np.any((was>1)&(now==0)):raise ValueError('Lost administration')
            elif np.any((was>0)&(now==0)):raise ValueError(('Loss',stamp(t),i))
            loss=loss+(was>0).astype(int)-(now>0).astype(int)
        if t<REVOLUTION and np.any(loss):raise ValueError(('Unbalanced',stamp(t),np.sum(loss!=0)))
        if len(seen)%10==1:print('Sampled',len(seen),stamp(t),flush=True)
    if not dates:raise ValueError('No changes')
    print('Verified calendar periods',len(dates),'distinct',len(seen),flush=True)

    def presence(i,t,points):
        off,n,_,_=at(i,t)
        return cc.grades_at(of.shape_rings(block(bp.SHAPES,off,n)),points)[:,0]
    def color(i,t,points):
        off,n,pos,size=at(i,t)
        return cc.grades_at(of.decode_index(block(bp.SHAPES,off,n),block(bp.INDEX,pos,size)),points)
    ports=[gulf.center(p) for p in gulf.PORTS]
    for i,desired in ((416,[0,0,1]),(424,[1,1,0]),(477,[0,0,0])):
        for t in (JAN,TREATY-1):
            hits=color(i,t,ports)
            if not np.array_equal(hits[:,3],desired) or hits.sum()!=sum(desired):
                raise ValueError(('Before cession',i,t,hits))
    for j,p in enumerate(gulf.PORTS):
        for t in (TREATY,day(p[3])-1,day(p[3])):
            hit=color(477,t,ports)[j]
            if not hit[3 if t>=day(p[3]) else 1] or hit.sum()!=1:raise ValueError(('Port',p,t))
    check=0
    for a,b,w,c in cc.placements():
        if a<JAN:continue
        for t in {a,*(t for t in dates if a<t<b)}:
            state=color(477,t,[r[4:6] for r in c])
            if len(c)!=13 or not state[:,3].all() or state.sum()!=13:raise ValueError(('Province',t))
            check+=13
    transfer=day('1809-03-30')
    for i,t in ((477,REVOLUTION-1),(485,REVOLUTION),(485,transfer-1),(132,transfer),(132,CONFEDERATION)):
        if not presence(i,t,[north.RETAIN[-1]])[0]:raise ValueError(('Nain',i,stamp(t)))
    for t in (REVOLUTION,transfer-1,transfer,CONFEDERATION-1):
        if presence(485,t,[(-7900000.,7400000.)])[0]:raise ValueError(('North',stamp(t)))
    print('Province grades',check,'port dates and Nain passed',revision)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source')
    parser.add_argument('candidate')
    parser.add_argument('revision')
    args=parser.parse_args()
    verify(args.source,args.candidate,args.revision)
