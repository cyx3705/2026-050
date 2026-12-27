"""DATA-ATLANTIC-003. Dated province closures and full-control release."""
from north_america import colonies_control as cc
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import shapely as sh
from north_america.colonies_control import LO,HI,BOX,LAST,POL,PROV,POINT_V2,DATA,cache,pub,ed,bp,bf
from north_america.colonies_nodes import coastline
from north_america.atlantic_frontier import gps


def provinces():
    records=[]
    with (DATA/bp.SEG).open('rb') as f:
        for c in ed.mg.read(bp.ADMIN)['chunks']:
            if c['lod'] or c.get('iso')!='USA' or c['level']!=1 or c.get('fromDate','9999')>=LAST:continue
            f.seek(c['offset'])
            q=np.empty(c['count'],bf.ROLE_RAW)
            q['xy']=np.frombuffer(f.read(c['count']*32),'<f8').reshape(-1,4)
            q['start'],q['end'],q['flags']=*bf.interval(c),1
            records.append(q)
    return np.concatenate(records)


def active(xy,t):
    return xy['xy'][ed.dated(xy,t,t+1,1)]


def calendar(source,admin,extra=()):
    formal=source[source['flags']&1!=0]
    dates={LO,HI,*extra}
    for q in (formal,admin):
        dates.update(int(t) for t in np.unique(np.r_[q['start'],q['end']]) if LO<t<HI)
    for a,b in bp.spans(dates):
        current=active(admin,a)
        if not len(current):continue
        graph=active(formal,a)
        nodes=graph.reshape(-1,2).view('V16').ravel()
        u,n=np.unique(nodes,return_counts=True)
        tips=np.intersect1d(current.reshape(-1,2).view('V16').ravel(),u[n==1])
        yield a,b,graph,current,tips.view('<f8').reshape(-1,2)


class Shore:
    def __init__(self):
        ids=[]
        self.xy=np.vstack(list(coastline(BOX,ids)))
        self.rings=np.concatenate(ids)
        self.tree=sh.STRtree(ed.lines(self.xy))
        self.lines=self.tree.geometries
        self.cache={}

    def end(self,p):
        key=tuple(p)
        if key not in self.cache:
            point=sh.Point(p)
            i=self.tree.nearest(point)
            path=self.lines[i]
            self.cache[key]=path.distance(point),tuple(sh.get_coordinates(sh.shortest_line(point,path))[-1])
        return self.cache[key]


def ring_candidates(pt,cells):
    for r in cells:
        w,s,e,n=r[8:12]
        if not w-1<=pt[0]<=e+1 or not s-1<=pt[1]<=n+1:continue
        poly=cc.area(*r[-2:])
        for piece in sh.get_parts(poly):
            x,y,u,v=piece.bounds
            if not x-1<=pt[0]<=u+1 or not y-1<=pt[1]<=v+1:continue
            for ring in sh.get_rings(piece):
                p=sh.get_coordinates(ring)[:-1]
                at=np.flatnonzero(np.max(np.abs(p-pt),axis=1)<.01)
                for i in at:
                    yield np.vstack([p[i:],p[:i+1]])
                    yield np.vstack([p[i::-1],p[:i-1:-1]]) if i else np.vstack([p[0],p[:0:-1],p[0]])


def nearest(tree,point,dist,skip=()):
    ids=tree.query(point,predicate='dwithin',distance=dist)
    if len(skip):ids=ids[~np.isin(ids,skip)]
    if not len(ids):return None
    geometries=tree.geometries[ids]
    i=sh.distance(geometries,point).argmin()
    return tuple(sh.get_coordinates(sh.shortest_line(point,geometries[i]))[-1])


def hit(path,trees):
    p=sh.Point(path.coords[0])
    best=path.length+.1
    match=None
    for tree in trees:
        ids=tree.query(path,predicate='intersects')
        if not len(ids):continue
        intersections=sh.intersection(tree.geometries[ids],path)
        if sh.length(intersections).max()>0:return False
        for q in sh.get_coordinates(intersections):
            d=p.distance(sh.Point(q))
            if 1e-8<d<best:
                best=d
                match=tuple(q)
    return match


def route(tip,tree,shore,cells):
    d,q=shore.end(tip)
    if d<1e-7:return []
    pt=sh.Point(tip)
    ids=tree.query(pt,predicate='intersects')
    def outgoing(dest):
        v=np.subtract(dest,tip)
        for line in tree.geometries[ids]:
            p,q=line.coords
            u=np.subtract(q if p==tip else p,tip)
            if np.dot(u,v)>0 and abs(u[0]*v[1]-u[1]*v[0])<1e-7*max(np.linalg.norm(v),np.linalg.norm(u)):
                return False
        return True
    target=nearest(tree,pt,min(d,1.5),ids)
    if target is not None and outgoing(target):return [tip,target]
    if d<=650 and outgoing(q):
        contact=hit(sh.LineString([tip,q]),(tree,))
        if contact is not False:return [tip,contact or q]
    options=[]
    visited=set()
    for path in ring_candidates(tip,cells):
        if tuple(path[1]) in visited:continue
        visited.add(tuple(path[1]))
        if not outgoing(path[1]):continue
        if sh.distance(sh.Point((path[0]+path[1])/2),tree.geometries[ids]).min(initial=np.inf)<.01:continue
        length=0
        chain=[tip]
        for p in path[1:]:
            step=sh.LineString([chain[-1],p])
            stop=hit(step,(tree,shore.tree))
            if stop is False:break
            if stop is not None:
                chain.append(stop)
                options.append(chain)
                break
            length+=step.length
            if length>1800000:break
            chain.append(tuple(p))
            end=nearest(tree,sh.Point(p),1.5)
            if end is not None:
                if end!=chain[-1]:chain.append(end)
                options.append(chain)
                break
            dist,coast=shore.end(p)
            if dist<=650:
                if dist>1e-7:chain.append(coast)
                options.append(chain)
                break
    if not options:return None
    return min(options,key=lambda p:sh.LineString(p).length)


def fixes(source,admin,shore):
    cells={a:r for a,b,w,r in cc.placements()}
    previous={}
    unresolved=defaultdict(list)
    dates=sorted(cells)
    changes=defaultdict(list)
    longest={}
    for a,b,graph,current,tips in calendar(source,admin,dates):
        tree=sh.STRtree(ed.lines(graph))
        units=cells[dates[np.searchsorted(dates,a,side='right')-1]]
        paths=[]
        identity=sha256(graph.tobytes()).digest()
        # Reuse a route only when both its original anchors and the
        # adjacent administrative rings remain identical.
        for tip in map(tuple,tips):
            if shore.end(tip)[0]<1e-7:continue
            x,y=tip
            local=tuple(r[-2] for r in units if r[8]-1<=x<=r[10]+1 and r[9]-1<=y<=r[11]+1)
            refs=tuple(tree.query(sh.Point(tip),predicate='dwithin',distance=650))
            token=tip,local,graph[list(refs)].tobytes()
            if shore.end(tip)[0]>650:token+=identity,
            saved=previous.get(token)
            if not saved or (shore.end(saved[-1])[0]>1e-7 and nearest(tree,sh.Point(saved[-1]),1e-7) is None):
                previous[token]=route(tip,tree,shore,units)
            path=previous[token]
            if path is None:
                unresolved[tip].append((a,b))
                continue
            if path:
                g=sh.LineString(path)
                paths.append(g)
                longest[tip]=max(g.length,longest.get(tip,0))
        if paths:
            net=sh.node(sh.MultiLineString(paths))
            pts,ix=sh.get_coordinates(sh.get_parts(net),return_index=True)
            if np.linalg.norm(np.diff(pts,axis=0)[ix[1:]==ix[:-1]],axis=1).sum()>sum(g.length for g in paths)+1e-5:
                raise ValueError('Disjoint path connection')
            for edge in bf.canonical(np.column_stack([pts[:-1],pts[1:]])[ix[1:]==ix[:-1]]):
                changes[tuple(edge)].append((a,b))
    print('Repairs',len(previous),len(changes),'unresolved',len(unresolved),flush=True)
    for p,times in list(unresolved.items())[:24]:print(gps(np.array(p)).round(5),[(ed.stamp(a),ed.stamp(b))for a,b in bf.merged(times)][:3])
    for p,d in sorted(longest.items(),key=lambda x:-x[1])[:12]:print('path',gps(np.array(p)).round(5),round(d))
    return changes,unresolved


def channels(source,lines,shore):
    # A contact with a detached circuit is not a closure. Trace the other
    # side on the effective province ring, up to the next existing junction.
    periods=list(cc.placements())
    def trace(first,last,p,next_x,start,end):
        a,b=bf.day(first),bf.day(last)
        cells=next(c for lo,hi,w,c in periods if lo<=a<hi)
        paths=[r[start:end+1] for r in ring_candidates(p,cells) if r[1,0]==next_x]
        path,=paths
        tree=sh.STRtree(ed.lines(active(source,a)))
        anchor=nearest(tree,sh.Point(path[0]),1.5)
        if anchor is None:raise ValueError(('Unbound circuit',p))
        chain=[anchor]
        for q in path[1:]:
            dest=nearest(tree,sh.Point(q),1.5) or tuple(q)
            stop=hit(sh.LineString([chain[-1],dest]),(tree,shore.tree))
            if stop is False:raise ValueError(('Inherited path',p))
            chain.append(stop or dest)
            if stop:break
        lines[first,last].extend(np.column_stack([chain[:-1],chain[1:]]))
    for a,b in [('1664-12-01','1727-01-01'),('1734-01-01','1763-01-01'),('1769-01-01',LAST)]:
        trace(a,b,(-8451604,4376659),-8450108,0,9)
    trace('1664-12-01','1702-01-01',(-8458484,4376645),-8459552,0,5)
    trace('1677-01-01','1687-01-01',(-8575898,4691853),-8575872,5,12)
    trace('1682-12-07','1683-01-01',(-8433072,4756281),-8433086,9,14)


def closure(draft,root,shore):
    admin=provinces()
    saved=root/'forward-closures.json'
    if not saved.exists():
        changes,errors=fixes(draft.query(LO,HI,BOX),admin,shore)
        if errors:raise ValueError('Unanchored province')
        with cache.write_space(1<<20):
            saved.write_bytes(bp.encode(dict(parent=draft.parent,lines=[[xy,bf.merged(d)] for xy,d in changes.items()])))
    data=json.loads(saved.read_bytes())
    if data['parent']!=draft.parent:raise ValueError('Changed boundary source')
    lines=defaultdict(list)
    for xy,periods in data['lines']:
        for a,b in periods:lines[ed.stamp(a),ed.stamp(b)].append(xy)
    from north_america.colonies_nodes import insert
    channels(draft.query(LO,HI,BOX,1),lines,shore)
    jobs,edits=insert(draft,lines,coastal=False)
    updated=draft.query(LO,HI,BOX,1)
    extra=defaultdict(list)
    for a,b,cut,add,role in jobs:
        if role&1 and not len(cut):extra[ed.stamp(a),ed.stamp(b)].extend(add)
    from north_america.colonies_nodes import records
    new=records(extra)
    i,j=shore.tree.query(ed.lines(new['xy']),predicate='intersects')
    if len(i) and sh.length(sh.intersection(ed.lines(new['xy'][i]),shore.lines[j])).max()>0:
        raise ValueError('Coast duplication')
    errors=defaultdict(list)
    unique=np.unique(updated['xy'].reshape(-1,2).view('V16').ravel())
    coords=unique.view('<f8').reshape(-1,2)
    i,j=shore.tree.query(sh.points(coords),predicate='dwithin',distance=1e-7)
    anchors=dict(zip(unique[i].tolist(),shore.rings[j].tolist()))
    bridges=defaultdict(list)
    checked=0
    for a,b,graph,current,tips in calendar(updated,np.r_[admin,new]):
        checked+=1
        nodes=[anchors.get(u,u) for u in graph.reshape(-1,2).view('V16').ravel().tolist()]
        ids=list(bf.bridges(zip(nodes[::2],nodes[1::2])))
        focus=set(current.reshape(-1,2).view('V16').ravel().tolist())
        adjacent=graph[[k for k in ids if any(u in focus for u in graph[k].view('V16').tolist())]]
        if len(adjacent):
            mid=sh.line_interpolate_point(ed.lines(adjacent),.5,normalized=True)
            hit=sh.STRtree(ed.lines(current)).query(mid,predicate='dwithin',distance=1e-7)[0]
            for k in np.unique(hit):bridges[tuple(adjacent[k])].append((a,b))
        for point in tips:
            if shore.end(point)[0]>1e-7:errors[tuple(point)].append((a,b))
    print('Periods',checked,'open',len(errors),flush=True)
    for p,d in list(errors.items())[:8]:print(p,bf.merged(d)[:3],shore.end(p)[0],flush=True)
    print('Adjacent bridges',len(bridges),flush=True)
    for e,spans in list(bridges.items())[:6]:print(e,bf.merged(spans)[:3])
    if errors or bridges:raise ValueError('Open provincial contacts')
    return jobs,edits,checked


class Chartered:
    def __init__(self,draft,root):
        self.root=root
        self.parent=draft.parent
        self.jobs,self.edits,self.periods=closure(draft,root,Shore())
        self.summary=json.loads((root/'dissolved.json').read_bytes())
        if self.summary['issues'] or self.summary['parent']!=draft.parent:
            raise ValueError('Failed grade review or stale control data')

    def sources(self,root,files,edges,write):
        cached=json.loads((self.root/'witness.json').read_bytes())
        meta=ed.mg.read(POL+'.json')
        key=POL+'.bin'
        if cached['parent']!=self.parent or cached['original']!=files[key] or files[key]!=meta['sha256']:
            raise ValueError('Changed point base')
        delta=cached['delta']
        if write:
            buf=(self.root/'witness.bin').read_bytes()
            if sha256(buf).hexdigest()!=delta:raise ValueError('Changed witnesses')
            (root/key).write_bytes(buf)
        elif bp.fs.filehash(root/key)!=delta:raise ValueError('Point readback')
        prior=bp.br.original(key,files[key],meta['count']*POINT_V2.itemsize)
        parts=bp.br.splice(prior,cached['refs'],delta)
        bp.br.bind(files,key,parts,delta)
        meta['boundary']['edges']=edges
        self.counts=cached['summary']
        meta.update(sha256=files[key],levelMeta=cached['info'],count=self.counts['count'])
        if sum(p[3] for p in parts)!=meta['count']*POINT_V2.itemsize:raise ValueError('Invalid point count')
        if write:(root/(POL+'.json')).write_bytes(bp.encode(meta))
        return {POL.split('/')[0]:meta}

    def project(self,root,base,files,directories,adm,segments,source):
        self.sources(root,base,source,True)
        for a,b,cut,add,role in self.jobs:
            if not role&1 or len(cut) or not len(add):continue
            chunk=bp.split_chunk(dict(iso='USA',level=1,early=False,count=len(add),
                                      offset=segments.append(add.tobytes()),bounds=bp.boxes(add)),a,b)
            adm['chunks'].extend(dict(chunk,lod=i) for i in (0,1))
        return self

    def grades(self,files,levels):
        out=bp.Product(bp.INDEX,files)
        updates=defaultdict(list)
        dirty=set()
        for (a,b,w,cells),(start,end,idx,h,n) in zip(cc.placements(),self.summary['rows'],strict=True):
            if (start,end,idx)!=(a,b,w['index']):raise ValueError('Changed period')
            key=w['owner'],w['start']
            raw=(self.root/h).read_bytes()
            if sha256(raw).hexdigest()!=h:raise ValueError('Changed control payload')
            pos=w['index']
            if h!=w['hash']:
                pos=out.append(raw)
                dirty.add((w['owner'],a,b))
            entry=dict(w,start=a,end=b,index=pos,size=len(raw),hash=h)
            rows=updates[key]
            if rows and rows[-1]['end']!=a:raise ValueError('Gap in control windows')
            if rows and rows[-1]['hash']==h:rows[-1]['end']=b
            else:rows.append(entry)
        result=[]
        for w in levels['windows']:
            revised=updates.pop((w['owner'],w['start']),[w])
            if (revised[0]['start'],revised[-1]['end'])!=(w['start'],w['end']):
                raise ValueError('Changed control interval')
            result.extend(revised)
        if updates or not dirty:raise ValueError('Unmatched grade changes')
        self.dirty=dirty
        print('Updated',len(dirty),'control windows, new bytes',out.end-out.size,flush=True)
        levels.update(index=out.publish(files),size=out.end,windows=result)
        return dirty

    def imprints(self,root,files,meta,owners):
        # Province and polity names, outlines and label positions are unchanged.
        pass

    def verify(self,root,base,files):
        for key in [bp.ROWS,bp.UNITS,bp.SHAPES,'边界场/exterior.bin',PROV+'.bin',
                    bp.P+'world-units.idx',bp.P+'world-units.bin',bp.P+'region-perimeters.bin']:
            if files[key]!=base[key]:raise ValueError('Changed protected input '+key)
        current=json.loads(bp.cache.point_object(files[bp.LEVEL]).read_bytes())
        old=ed.mg.read(bp.LEVEL)
        for w in old['windows']:
            if not any(o==w['owner'] and a<w['end'] and w['start']<b for o,a,b in self.dirty):
                if w not in current['windows']:raise ValueError('Changed unrelated grade')
        checked=set()
        for w in current['windows']:
            if w['index']<old['size'] or w['index'] in checked:continue
            data=bp.br.piece(files,bp.INDEX,w['index'],w['size'])
            if sha256(data).hexdigest()!=w['hash']:raise ValueError('Changed dissolved grade')
            checked.add(w['index'])
        if not checked:raise ValueError('Missing grade extents')
        result=dict(parent=self.parent,review=self.summary['checks'],windows=len(self.dirty),
                    points=self.counts,gradeBlocks=len(checked),topologyPeriods=self.periods,openEnds=0,bridges=0)
        (root/'chartered-checks.json').write_bytes(bp.encode(result))
        print('Verified',result,flush=True)


def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('workspace')
    p.add_argument('--activate',action='store_true')
    p.add_argument('--topology-only',action='store_true')
    args=p.parse_args()
    root=cache.require_staging(cache.workspace(pub.LIVE)/args.workspace)
    if root.parent!=cache.workspace(pub.LIVE):raise ValueError('Unexpected workspace')
    draft=ed.active()
    if args.topology_only:
        jobs,_,_=closure(draft,root,Shore())
        print('Sealed only',ed.stage(draft,jobs=jobs)['folder'],flush=True)
        return
    batch=Chartered(draft,root)
    report=ed.stage(draft,jobs=batch.jobs)
    print('Sealed',report['folder'],flush=True)
    result=pub.publish(Path(report['folder']),install=args.activate,administration=batch)
    print('Complete',result['revision'],result['activated'],flush=True)


if __name__=='__main__':main()
