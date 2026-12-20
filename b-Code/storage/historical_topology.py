"""DATA-084. Offline, dated noding and attachment for historical North America."""
from collections import defaultdict
import numpy as np
import shapely as sh
from scipy.spatial import cKDTree
from storage import boundary_field as b

REACH = 14000.  # EPSG:3857 metres, only on unobstructed approaches
GAP = 3500.
PARALLEL = 700.
Y49 = 6378137*np.arcsinh(np.tan(np.radians(49.)))


def edge(a,c):
    return (a,c) if a<c else (c,a)


def dated(page):
    xy,ends,times=page
    dates,at=np.unique(times,return_inverse=True)
    masks=[]
    start=0
    runs=[(1<<int(hi))-(1<<int(lo)) for lo,hi in at.reshape(-1,2)]
    for end in ends:
        masks.append(sum(runs[start:end]))
        start=end
    return dates,{(tuple(x[:2]),tuple(x[2:])):m for x,m in zip(xy.tolist(),masks)}


def unpack(graph,dates):
    rows=[]
    for (p,q),mask in graph.items():
        while mask:
            lo=(mask&-mask).bit_length()-1
            hi=((mask+(1<<lo)) & ~mask).bit_length()-1
            rows.append((p+q,dates[lo],dates[hi]))
            mask-=(1<<hi)-(1<<lo)
    return np.array(rows,b.RAW)


def coordinates(graph):
    return np.ascontiguousarray(list(graph),dtype='<f8').reshape(-1,2,2)


def rewrite(graph,moves):
    # A junction moves as a unit, only during the dates the match exists.
    result=defaultdict(int)
    for (p,q),m in graph.items():
        parts=[(p,q,m)]
        for k,v in enumerate((p,q)):
            if v not in moves:continue
            replaced=[]
            for a,c,active in parts:
                for dest,period in moves[v]:
                    use=active&period
                    if use:replaced.append((a,dest,use) if k else (dest,c,use))
                    active &= ~period
                    if not active:break
                if active:replaced.append((a,c,active))
            parts=replaced
        for a,c,t in parts:
            if a!=c:result[edge(a,c)] |= t
    return result


def parallel(graph,stats):
    xy=coordinates(graph)
    v=xy[:,1]-xy[:,0]
    lens=np.linalg.norm(v,axis=1)
    keys=list(graph)
    # Survey copies of the 49th parallel can be hundreds of metres apart.
    # Keep the measured western terminus and the Lake of the Woods bend.
    straight=((xy[:,:,0].min(1)>-13668000)&(xy[:,:,0].max(1)<-10586500)&
              (np.abs(xy[:,:,1]-Y49).max(1)<1700.)&(np.abs(v[:,1])<.1*lens))
    moves=defaultdict(list)
    # Apply the constraint only to coexisting, overlapping surveys.
    candidates=np.flatnonzero(straight)
    order=candidates[np.argsort(xy[candidates,0,0])]
    for k,i in enumerate(order):
        for j in order[k+1:]:
            if xy[j,0,0]>=xy[i,1,0]:break
            t=graph[keys[i]]&graph[keys[j]]
            if not t:continue
            for p in (*keys[i],*keys[j]):
                if p[1]!=Y49:moves[p].append(((p[0],Y49),t))
    stats['latitudeVertices']=len(moves)
    graph=rewrite(graph,moves)
    xy=coordinates(graph)
    v=xy[:,1]-xy[:,0]
    lens=np.linalg.norm(v,axis=1)
    unit=v/lens[:,None]
    keys=list(graph)
    lines=sh.linestrings(xy)
    tree=sh.STRtree(lines)
    # The longer member is the reference. Require true longitudinal overlap
    # and small separation along the ENTIRE shorter edge, not just a crossing.
    anchors=np.flatnonzero(lens>800)
    anchors=anchors[np.argsort(-lens[anchors],kind='stable')]
    moves=defaultdict(list)
    fixed=defaultdict(int)
    edited=defaultdict(int)
    for batch in range(0,len(anchors),4096):
        ref=anchors[batch:batch+4096]
        left,j=tree.query(lines[ref],predicate='dwithin',distance=PARALLEL)
        i=ref[left]
        ok=((lens[i]>lens[j])|((lens[i]==lens[j])&(i<j))) & (np.abs((unit[i]*unit[j]).sum(1))>.995)
        i,j=i[ok],j[ok]
        delta=xy[j]-xy[i,0,None]
        t=np.einsum('ijk,ik->ij',delta,unit[i])
        d=np.abs(delta[:,:,0]*unit[i,1,None]-delta[:,:,1]*unit[i,0,None])
        tol=np.minimum(PARALLEL,np.maximum(8.,lens[i]*.075))
        ok=(t.min(1)>=-tol)&(t.max(1)<=lens[i]+tol)&(d.max(1)<=tol)&(d.max(1)>1.e-7)
        ok &= np.minimum(t.max(1),lens[i])-np.maximum(t.min(1),0)>.72*lens[j]
        for k in np.flatnonzero(ok):
            a,c=keys[i[k]]
            p,q=keys[j[k]]
            active=graph[(a,c)]&graph[(p,q)]&~(edited[a]|edited[c])
            if not active:continue
            targets=[]
            for point,along in zip((p,q),t[k]):
                dest=a if along<=.01 else c if along>=lens[i[k]]-.01 else tuple(xy[i[k],0]+along*unit[i[k]])
                if np.hypot(point[0]-dest[0],point[1]-dest[1])>.001:
                    active &= ~(fixed[point]|edited[point])
                    targets.append((point,dest))
            if not active or not targets:continue
            fixed[a]|=active
            fixed[c]|=active
            for point,dest in targets:
                edited[point]|=active
                moves[point].append((dest,active))
    stats['parallelVertices']=len(moves)
    return rewrite(graph,moves)


def node(graph):
    # Never node a crossing between lines that cannot coexist.
    # Preserve the mask of each contributing segment at a collinear overlap.
    keys=list(graph)
    xy=coordinates(graph)
    lines=sh.linestrings(xy)
    index=sh.STRtree(lines)
    cuts=defaultdict(set)
    for start in range(0,len(keys),12000):
        i,j=index.query(lines[start:start+12000],predicate='intersects')
        i+=start
        valid=i<j
        i,j=i[valid],j[valid]
        share=(xy[i,:,None,:]==xy[j,None,:,:]).all(-1).any((1,2))
        delta=xy[i,1]-xy[i,0];other=xy[j,1]-xy[j,0]
        diff=delta[:,0]*other[:,1]-delta[:,1]*other[:,0]
        valid=~share|(np.abs(diff)<1.e-5)
        i,j=i[valid],j[valid]
        overlap=np.fromiter((bool(graph[keys[a]]&graph[keys[c]]) for a,c in zip(i,j)),bool,count=len(i))
        i,j=i[overlap],j[overlap]
        points,parent=sh.get_coordinates(sh.intersection(lines[i],lines[j]),return_index=True)
        for pt,at in zip(points.tolist(),parent):
            p=tuple(pt)
            for idx in (i[at],j[at]):
                if p not in keys[idx]:cuts[idx].add(p)
    # Also node projected points whose roundoff puts them just off a segment.
    incident=defaultdict(int)
    for pair,mask in graph.items():
        for p in pair:incident[p]|=mask
    points=np.array(list(incident))
    for start in range(0,len(points),24000):
        pts=points[start:start+24000]
        i,j=index.query(sh.points(pts),predicate='dwithin',distance=1.e-5)
        valid=(xy[j]!=pts[i,None]).any(2).all(1)
        for pt,idx in zip(pts[i[valid]].tolist(),j[valid]):
            if incident[tuple(pt)]&graph[keys[idx]]:cuts[idx].add(tuple(pt))
    out=defaultdict(int)
    for idx,key in enumerate(keys):
        if idx not in cuts:
            out[key]|=graph[key]
            continue
        a,c=key
        axis=int(abs(c[1]-a[1])>abs(c[0]-a[0]))
        pts=sorted([a,*cuts[idx],c],key=lambda p:p[axis])
        for p,q in zip(pts,pts[1:]):
            if p!=q:out[edge(p,q)]|=graph[key]
    return out

def weld(graph):
    pts=np.unique(coordinates(graph).reshape(-1,2),axis=0)
    pairs=cKDTree(pts).query_pairs(.01,output_type='ndarray')
    if not len(pairs):return graph
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    m=coo_matrix((np.ones(len(pairs)),pairs.T),shape=(len(pts),)*2)
    _,ids=connected_components(m,directed=False)
    first=np.unique(ids,return_index=True)[1][ids]
    remap={tuple(pts[i]):tuple(pts[first[i]]) for i in np.flatnonzero(first!=np.arange(len(pts)))}
    out=defaultdict(int)
    for (a,c),span in graph.items():
        p,q=remap.get(a,a),remap.get(c,c)
        if p!=q:out[edge(p,q)]|=span
    return out


def free_tips(graph):
    occupied=defaultdict(int)
    joint=defaultdict(int)
    for key,t in graph.items():
        for p in key:
            joint[p]|=occupied[p]&t
            occupied[p]|=t
    return [(p,q,t&~joint[q]) for (a,c),t in graph.items()
            for p,q in ((a,c),(c,a)) if t&~joint[q]]


def join(graph,land,stats):
    tips=free_tips(graph)
    stats['openBeforeShore']=len(tips)
    if not tips:return graph
    rows=np.array([p+q for p,q,_ in tips])
    shores=land.shore_targets(rows,REACH)
    keys=list(graph)
    lines=sh.linestrings(coordinates(graph))
    index=sh.STRtree(lines)
    moves=defaultdict(list)
    added=defaultdict(int)
    candidates=[]
    for k,((p,q,t),(x,y,dist,gap)) in enumerate(zip(tips,shores.tolist())):
        if dist<=1.e-6:
            continue
        if dist<=REACH:
            # Reuse an actual OSM vertex, including for contacts previously
            # cut in a segment interior. Do not draw a sliver along the shore.
            candidates.append((k,(x,y),t,True,dist))
        if gap<1.e-5:continue
        origin=sh.Point(q)
        ux,uy=q[0]-p[0],q[1]-p[1]
        length=np.hypot(ux,uy)
        for j in index.query(origin,predicate='dwithin',distance=2*GAP):
            a,c=keys[j]
            if q in (a,c) or p in (a,c):continue
            mask=t&graph[(a,c)]
            if not mask:continue
            foot=sh.line_interpolate_point(lines[j],sh.line_locate_point(lines[j],origin))
            dx,dy=foot.x-q[0],foot.y-q[1]
            size=np.hypot(dx,dy)
            if size<1.e-5:continue
            forward=(dx*ux+dy*uy)/(length*size)
            if size>150 and forward<.2:continue
            if size>GAP and forward<.95:continue
            if size>1000 and forward<.65:continue
            candidates.append((k,(foot.x,foot.y),mask,False,size))
    if not candidates:return graph
    paths=np.array([tips[k][1]+point for k,point,_,_,_ in candidates])
    visible=land.visible_paths(paths)
    order=sorted(range(len(paths)),key=lambda i:(candidates[i][4],i))
    used=defaultdict(int)
    count=0
    for i in order:
        k,target,t,coast,d=candidates[i]
        a,p,_=tips[k]
        t &= ~used[p]
        if not t:continue
        if coast and d<500.:
            # The native selector checked the replacement from the land side.
            moves[p].append((target,t))
        else:
            if not visible[i]:continue
            path=sh.LineString([p,target])
            for j in index.query(path,predicate='crosses'):
                if not coast and lines[j].distance(sh.Point(target))<1.e-5:continue
                t &= ~graph[keys[j]]
            if not t:continue
            added[edge(p,target)] |= t
        used[p]|=t
        if coast:
            count+=1
    stats['shoreJoins']=count
    stats['existingShoreVertices']=int((shores[:,2]<=1.e-6).sum())
    stats['links']=len(added)
    for key,t in added.items():graph[key]|=t
    return node(weld(rewrite(graph,moves)))

def contact_points(graph,land):
    # Do not peel through a junction with a shoreline, even if at present
    # it has several neighbours and is not one of the original free tips.
    pts=np.unique(coordinates(graph).reshape(-1,2),axis=0)
    ids=land.near(np.tile(pts,(1,2)),1.e-5)
    if not len(ids):return set()
    arcs=sh.linestrings(land.coast[ids].reshape(-1,2,2))
    i,_=sh.STRtree(arcs).query(sh.points(pts),predicate='dwithin',distance=1.e-5)
    return set(map(tuple,pts[i].tolist()))


def repair_tips(graph,land,stats):
    from collections import deque
    from math import dist,hypot
    anchors=contact_points(graph,land)
    tips=[tip for tip in free_tips(graph) if tip[1] not in anchors]
    stats['danglingBeforeRepair']=len(tips)
    if not tips:return graph
    keys=list(graph)
    lines=sh.linestrings(coordinates(graph))
    tree=sh.STRtree(lines)
    neighbours=defaultdict(list)
    for (p,q),m in graph.items():
        neighbours[p].append((q,m))
        neighbours[q].append((p,m))
    # Collect only original OSM nodes near the remaining tips.
    ends=np.asarray([q for p,q,m in tips])
    ids=land.near(np.tile(ends,(1,2)),24000.)
    shore=land.coast[ids,:2]
    coast=cKDTree(shore)
    candidates=[]

    def alignment(p,q,r):
        return ((q[0]-p[0])*(r[0]-q[0])+(q[1]-p[1])*(r[1]-q[1]))/(dist(p,q)*dist(q,r))

    def branch(p,q,mask):
        # Which incident edges belong to this tail? Never close an isolated
        # fragment by connecting it to itself, even on a different date.
        own=defaultdict(int)
        todo=[(q,p,mask)]
        while todo:
            a,c,t=todo.pop()
            key=edge(a,c)
            t &= ~own[key]
            if not t:continue
            own[key]|=t
            if c in anchors:continue
            once=twice=0
            for x,m in neighbours[c]:
                if x!=a:
                    twice|=once&m
                    once|=m
            for x,m in neighbours[c]:
                if x!=a and m&t&~twice:
                    todo.append((c,x,m&t&~twice))
        return own

    for i,(p,q,mask) in enumerate(tips):
        origin=sh.Point(q)
        own=branch(p,q,mask)
        for j in tree.query(origin,predicate='dwithin',distance=36000.):
            key=keys[j]
            active=mask&graph[key]&~own.get(key,0)
            if not active or p in key or q in key:continue
            r=tuple(sh.shortest_line(origin,lines[j]).coords[-1])
            for v in key:
                if dist(v,r)<.01:r=v
            d=dist(q,r)
            if d<1.e-6:continue
            cos=alignment(p,q,r)
            if d>14000.:
                # Only close a long break on a shared straight alignment
                # with support on both sides. A rejected extension stays open.
                if cos<.9998 or r not in key:continue
                other=key[0] if r==key[1] else key[1]
                if alignment(q,r,other)<.9998:continue
            elif d>7500. and cos<.85:continue
            elif d>2000. and cos<-.2:continue
            elif d>500. and cos<-.5:continue
            if d>=dist(p,q) and cos<-.7:continue
            candidates.append((d*(1.6-.6*cos),i,r,active,j,False))
        ds,ix=coast.query(q,k=96,distance_upper_bound=24000.)
        for d,j in zip(ds,ix):
            if not np.isfinite(d):break
            r=tuple(shore[j])
            if r==p or r==q:continue
            cos=alignment(p,q,r)
            if d>14000 and cos<.4:continue
            if d>8000 and cos<-.25:continue
            # If the old terminal vertex overshoots the first shore, test
            # shortening the final edge back to a visible coastal vertex.
            if d<3500 and dist(p,r)<dist(p,q):
                candidates.append((d,i,r,mask,-1,True))
            if cos>-.8:
                candidates.append((d*(1.5-.5*cos),i,r,mask,-1,False))

    used=defaultdict(int)
    links=defaultdict(int)
    moves=defaultdict(list)
    splits=defaultdict(set)
    selected=[]
    candidates.sort(key=lambda v:(v[0],v[1],v[2]))
    paths=[tips[i][0 if move else 1]+r for _,i,r,_,_,move in candidates]
    visible=land.visible_paths(paths)
    for (_,i,r,t,j,move),path,clear in zip(candidates,paths,visible):
        p,q,active=tips[i]
        t &= ~used[q]
        if not clear or not t:continue
        line=sh.LineString([path[:2],r])
        for k in tree.query(line,predicate='crosses'):
            if k!=j:t &= ~graph[keys[k]]
        for prev,period in selected:
            if t&period and line.crosses(prev):t &= ~period
        if not t:continue
        if j>=0 and r not in keys[j]:
            splits[keys[j]].add(r)
        if move:
            moves[q].append((r,t))
        else:
            links[edge(q,r)]|=t
        selected.append((line,t))
        used[q]|=t
    # Split every target at the exact projected coordinate before merging
    # the connector. Keep the original period on both sides of each cut.
    for key,vertices in splits.items():
        a,c=key
        m=graph.pop(key)
        points=[a,*sorted(vertices,key=lambda v:dist(a,v)),c]
        for p,q in zip(points,points[1:]):
            if p!=q:graph[edge(p,q)]=graph.get(edge(p,q),0)|m
    graph=rewrite(graph,moves)
    for key,t in links.items():graph[key]|=t
    graph=weld(graph)
    stats['repairLinks']=len(links)
    stats['retractedToShore']=len(moves)
    anchors=contact_points(graph,land)
    free=[(p,q,t) for p,q,t in free_tips(graph) if q not in anchors]
    stats['danglingAfterJoins']=len(free)
    # Dated leaf peeling, not global bridge removal. A branch between two
    # already closed regions, or between any two shore anchors, survives.
    incident=defaultdict(list)
    for key in graph:
        for pt in key:incident[pt].append(key)
    queue=deque((q,t) for _,q,t in free)
    trimmed=set()
    removed=0
    while queue:
        q,scope=queue.popleft()
        if q in anchors:continue
        once=twice=0
        for key in incident[q]:
            mask=graph[key]&scope
            twice|=once&mask
            once|=mask
        only=once&~twice
        if not only:continue
        for key in incident[q]:
            mask=graph[key]&only
            if not mask:continue
            graph[key]&=~mask
            trimmed.add(key)
            removed+=mask.bit_count()
            queue.append((key[0] if key[1]==q else key[1],mask))
    stats['trimmedEdges']=len(trimmed)
    stats['trimmedEdgeSlices']=removed
    stats['onlyPartiallyTrimmed']=sum(bool(graph[key]) for key in trimmed)
    return {key:m for key,m in graph.items() if m}


def normalize(page,land,work,previous=None):
    dates,graph=dated(page)
    stats=dict(inputEdges=len(graph),before='1900-01-01',intervals=len(dates)-1)
    if previous is None:
        graph=weld(node(parallel(weld(graph),stats)))
        print('Noded',len(graph),stats,flush=True)
        graph=weld(join(graph,land,stats))
    else:
        stats.update(previous)
    graph=repair_tips(graph,land,stats)
    stats['unresolvedTips']=stats['shoreTips']=0
    print('Dated boundary repair',stats,flush=True)
    tips=free_tips(graph)
    if tips:
        contact=land.shore_targets(np.asarray([p+q for p,q,_ in tips]),REACH)
        stats['unresolvedTips']=int((contact[:,3]>1.e-5).sum())
        stats['shoreTips']=len(tips)-stats['unresolvedTips']
    stats['outputEdges']=len(graph)
    stats.update(cycle_coverage(graph,dates,land,work))
    print('Joins',stats,flush=True)
    return unpack(graph,dates),stats

def cycle_coverage(graph,dates,land,work):
    """Count actual bridge periods. Contract each contacted ocean cycle
    separately in the solver, never in the saved geometry."""
    import subprocess
    from storage.boundary_cycles import compile_tool
    xy=coordinates(graph)
    pts,ids=np.unique(xy.reshape(-1,2),axis=0,return_inverse=True)
    ids=ids.reshape(-1,2)
    candidates=land.near(np.tile(pts,(1,2)),1.e-5)
    links=np.arange(len(pts),dtype='i4')
    if len(candidates):
        arcs=sh.linestrings(land.coast[candidates].reshape(-1,2,2))
        i,j=sh.STRtree(arcs).query(sh.points(pts),predicate='dwithin',distance=1.e-5)
        rings=np.searchsorted(land.ringStarts,candidates[j],side='right')-1
        # Exterior contraction must not connect opposite banks of unrelated islands.
        _,compact=np.unique(rings,return_inverse=True)
        links[i]=len(pts)+compact
    mask=list(graph.values())
    records=[]
    for i,m in enumerate(mask):
        while m:
            lo=(m&-m).bit_length()-1
            hi=((m+(1<<lo))&~m).bit_length()-1
            records.append((i,lo,hi))
            m-=(1<<hi)-(1<<lo)
    idx,lo,hi=np.array(records,dtype='i4').T
    rows=np.column_stack((links[ids[idx]],idx,lo,hi)).astype('<i4')
    rows.tofile(work/'edges.raw')
    subprocess.run([compile_tool(work),'solve'],cwd=work,check=True)
    gaps=np.fromfile(work/'gaps.bin',dtype='<i4').reshape(-1,3)
    # Count edges across distinct active time slices, not just their first appearance.
    total=int((hi-lo).sum())
    missing=int((gaps[:,2]-gaps[:,1]).sum())
    return dict(activeEdgeSlices=total,closedEdgeSlices=total-missing,
                bridgePeriods=len(gaps),coastContactNodes=int((links>=len(pts)).sum()))
