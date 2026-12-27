"""NOMOS-BOUNDARY-HOT-005. Dissolve connected historical singleton districts in one transaction."""
from collections import Counter,defaultdict
import numpy as np
import shapely as sh
from storage import boundary_projection as bp
from storage.boundary_partition import point


def dissolve(edit,job,intent):
    a,b,remove,add=job[:4]
    w=edit.world
    if not isinstance(w,bp.Units):raise ValueError('Historical districts required')
    if len(add):
        connector=sh.line_merge(sh.multilinestrings(bp.ed.lines(add)))
        if connector.geom_type!='LineString' or not connector.is_simple:
            raise ValueError('Expected one administrative connector')
        for p in (connector.coords[0],connector.coords[-1]):
            if not np.any((remove.reshape(-1,2)==p).all(1)):raise ValueError('Unbound junction')
    mapping={}
    for members in intent['groups']:
        points=list(map(point,members))
        if len(points)<2:raise ValueError('Empty district merger')
        pieces=[]
        owner=None
        addresses=[]
        for xy in points:
            rows=[]
            for tier in (1,2):
                i,=edit.active(edit.lookup[tier,xy],a)
                r=w.rows[i]
                if (r[1]<b or r[6:8]!=xy or any(t<b and a<u for t,u in w.cuts[i])
                        or any(t<b and a<u for t,u in edit.claims[xy])):
                    raise ValueError('Split date or overlapping district')
                w.cuts[i].append((a,b))
                rows.append(r)
            edit.claims[xy].append((a,b))
            left,right=rows
            if left[3:]!=right[3:] or edit.province.get(xy,a,b) is not None:
                raise ValueError('District is not a singleton')
            if owner is None:owner=left[3]
            if owner!=left[3] or edit.polity.get(xy,a,b)!=owner:
                raise ValueError('Cannot dissolve a political frontier')
            raw=w.read(right)
            for poly in bp.gl.polygons(raw):
                # A doubled spur can collapse to a line at selection precision.
                # Keep all positive area and check every surviving contact below.
                geometry=poly if poly.is_valid else sh.make_valid(poly)
                polygons=[p for g in sh.get_parts(geometry) for p in sh.get_parts(g) if p.geom_type=='Polygon']
                if sum(p.area for p in polygons)!=poly.area:raise ValueError('Ambiguous district area')
                pieces.extend(polygons)
            addresses.append(right[-2])
            if xy!=points[0]:edit.polity.set(xy,a,b,None)
        merged=sh.union_all(pieces)
        if (merged.geom_type!='Polygon' or not merged.is_valid or merged.area!=sum(p.area for p in pieces)
                or not sh.contains_xy(merged,*np.array(points).T).all()):
            raise ValueError('Disconnected districts, overlap or lost witness')
        raw=bp.payload(sh.orient_polygons(merged,exterior_cw=not sh.is_ccw(pieces[0].exterior)))
        if not bp.geometry(raw).equals(merged):raise ValueError('Inexact district union')
        addr=w.data.append(raw)
        for old in addresses:mapping[old]=addr
        for tier in (1,2):
            w.insert[(tier,owner,*points[0],*points[0],*merged.bounds,addr,len(raw))].append((a,b))
    w.dissolves.append((a,b,mapping))
    return intent


def audit(units,rows,before,after):
    """Compare dated external half-edges vertex by vertex, independent of ring start."""
    from storage.boundary_arcs import calendars
    old,new=calendars(units.rows),calendars(rows)
    entries={r[-2]:r for r in [*units.rows,*rows] if r[2]==2}
    rings={}
    before=list(before)
    for a,b,rename in units.dissolves:
        events=Counter()
        for arcs,calendar,group,sign in ((before,old,set(rename),-1),(after,new,set(rename.values()),1)):
            for x,y,pos,n in arcs:
                if x not in group and y not in group:continue
                left,right=sorted((rename.get(x,x),rename.get(y,y)))
                if left==right:continue
                for t,u in calendar[x]:
                    for lo,hi in calendar[y]:
                        start,end=max(t,a,lo),min(u,b,hi)
                        if start>=end:continue
                        if x not in rings:
                            rings[x]=[sh.get_coordinates(r)[:-1] for p in bp.gl.polygons(units.read(entries[x]))
                                      for r in sh.get_rings(p)]
                        k=pos
                        for ring in rings[x]:
                            if k<len(ring):break
                            k-=len(ring)
                        else:raise ValueError('Invalid ring offset')
                        for j in range(k,k+n):
                            edge=tuple(sorted((tuple(ring[j%len(ring)]),tuple(ring[(j+1)%len(ring)]))))
                            events[start,left,right,edge]+=sign
                            events[end,left,right,edge]-=sign
        if any(events.values()):raise ValueError('Changed external half-edges during dissolution')


def covered(source,target):
    """A source edge can consist of multiple noded segments in the line catalogue."""
    tol=.00001
    lines=bp.ed.lines(source)
    tests=bp.ed.lines(target)
    i,j=sh.STRtree(lines).query(tests,predicate='dwithin',distance=tol)
    pieces=sh.intersection(tests[i],sh.buffer(lines[j],tol,quad_segs=2))
    spans=defaultdict(list)
    for k,part in zip(i,pieces):
        if part.length:
            spans[k].append(sorted(tests[k].project(sh.Point(p)) for p in (part.coords[0],part.coords[-1])))
    result=np.zeros(len(target),bool)
    for k,intervals in spans.items():
        end=0
        for lo,hi in sorted(intervals):
            if lo>end+tol:break
            end=max(end,hi)
        result[k]=end>=tests[k].length-tol
    return result


def revise_lines(index,segments,window,intent):
    a,b,remove,add=window[:4]
    bounds=sh.box(*bp.boxes(remove))
    def family(c):return tuple(c[k] for k in ('iso','level','early','fromDate','untilDate'))
    pending=[]
    nodes=defaultdict(set)
    for c in index['chunks']:
        lo,hi=bp.bf.interval(c)
        if hi<=a or lo>=b or not bounds.intersects(sh.box(*c['bounds'])):continue
        xy=np.frombuffer(segments.read(c['offset'],32*c['count']),'<f8').reshape(-1,4)
        mask=covered(remove,xy)
        pending.append((c,xy,mask))
        if not c['lod']:nodes[family(c)].update(map(tuple,xy[mask].reshape(-1,2)))
    changed={}
    for c,xy,mask in pending:
        ends=nodes[family(c)]
        if c['lod'] and ends:
            mask|=np.array([tuple(p[:2]) in ends and tuple(p[2:]) in ends for p in xy])
        if mask.any():changed[id(c)]=xy[~mask]
    result=[]
    for c in index['chunks']:
        if id(c) not in changed:
            result.append(c)
            continue
        lo,hi=bp.bf.interval(c)
        result.extend(bp.split_chunk(c,x,y) for x,y in bp.bf.subtract((lo,hi),[(a,b)]))
        xy=changed[id(c)]
        if len(xy):
            item=bp.split_chunk(c,max(a,lo),min(b,hi))
            item.update(offset=segments.append(xy.tobytes()),count=len(xy),bounds=bp.boxes(xy))
            result.append(item)
    if len(add):
        item=bp.split_chunk(dict(iso=intent['iso'],early=False,level=intent['level'],
                                 offset=segments.append(add.tobytes()),count=len(add),bounds=bp.boxes(add)),a,b)
        result.extend(dict(item,lod=lod) for lod in (0,1))
    index['chunks']=result
    return len(changed)
