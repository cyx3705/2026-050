"""NOMOS-BOUNDARY-HOT-005. Dissolve dated districts and preserve their exterior contacts."""
from collections import Counter,defaultdict
import numpy as np
import shapely as sh
from storage import boundary_projection as bp
from storage.boundary_partition import point
from shapely.ops import split


def attach(land,parts):
    """Replace one shared run, without re-polygonizing distant rings at float precision."""
    annex=sh.union_all(parts)
    if (annex.geom_type!='Polygon' or not annex.is_valid or len(annex.interiors)
            or annex.area!=sum(p.area for p in parts) or land.contains(sh.point_on_surface(annex))):
        raise ValueError('Expected one disjoint annex')
    common=sh.line_merge(land.exterior.intersection(annex.boundary))
    path=sh.line_merge(annex.boundary.difference(common))
    if (common.geom_type!='LineString' or path.geom_type!='LineString' or not path.is_simple
            or not sh.equals(path.intersection(land.boundary),common.boundary)):
        raise ValueError('Ambiguous shared run')
    ring=list(land.exterior.coords)[:-1]
    run=list(common.coords)
    doubled=ring+ring
    start,run=next(((i,r) for r in (run,run[::-1]) for i,v in enumerate(ring)
                    if v==r[0] and doubled[i:i+len(r)]==r),(None,None))
    if start is None:raise ValueError('Shared vertices changed')
    ring=ring[start:]+ring[:start]
    line=list(path.coords)
    if line[0]!=run[0]:line.reverse()
    if line[0]!=run[0] or line[-1]!=run[-1]:raise ValueError('Changed junction')
    merged=sh.Polygon(line+ring[len(run):],land.interiors)
    if merged.area!=land.area+annex.area or (land.is_valid and not merged.is_valid):
        raise ValueError('Area or topology changed outside annex')
    return merged



def dissolve(edit,job,intent):
    a,b,remove,add=job[:4]
    w=edit.world
    if a>=bp.pu.WORLD:return absorb(edit,job,intent)
    retain={point(item['point']):bp.ed.coordinates(item['seam']) for item in intent.get('retain',[])}
    if len(retain)!=len(intent.get('retain',[])):raise ValueError('Repeated retained point')
    nodes=job[5]['xy'][bp.ed.dated(job[5],a,b,1)].reshape(-1,2)
    for connector in sh.get_parts(sh.line_merge(sh.multilinestrings(bp.ed.lines(add)))) if len(add) else ():
        if connector.geom_type!='LineString' or not connector.is_simple or connector.is_ring:
            raise ValueError('Expected one administrative connector')
        for p in (connector.coords[0],connector.coords[-1]):
            if not np.any((nodes==p).all(1)):raise ValueError('Unbound junction')
    mapping={}
    for members in intent['groups']:
        points=list(map(point,members))
        if len(points)<2:raise ValueError('Empty district merger')
        pieces=[]
        owner=None
        addresses=[]
        land=None
        retained=[]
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
            # A named singleton may remain the parent. Never retire a province witness.
            if left[3:]!=right[3:] or (xy!=points[0] and edit.province.get(xy,a,b) is not None):
                raise ValueError('District is not a singleton')
            if owner is None:owner=left[3]
            if owner!=left[3] or edit.polity.get(xy,a,b)!=owner:
                raise ValueError('Cannot dissolve a political frontier')
            raw=w.read(right)
            addresses.append(right[-2])
            if points[0] in retain:raise ValueError('Retained point must be secondary')
            if xy==points[0] and any(p in retain for p in points):
                land,=bp.gl.polygons(raw)
                continue
            if xy in retain:
                seam=retain.pop(xy)
                if not np.isin(bp.ed.keys(seam),bp.ed.keys(add)).all():raise ValueError('Missing split seam')
                path=sh.line_merge(sh.multilinestrings(bp.ed.lines(seam.astype('<f4'))))
                whole,=bp.gl.polygons(raw)
                if not whole.is_valid:
                    # Only a zero-area out-and-back spur may disappear at the junction.
                    valid,=[p for p in sh.get_parts(sh.make_valid(whole)) if p.geom_type=='Polygon']
                    if valid.area!=whole.area:raise ValueError('Area changed at retained junction')
                    whole=valid
                if (path.geom_type!='LineString' or not whole.is_valid or
                        not whole.covers(path) or not sh.equals(path.boundary,path.intersection(whole.boundary))):
                    raise ValueError('Invalid retained seam')
                annex,part=sorted(split(whole,path).geoms,key=lambda p:sh.contains_xy(p,*xy))
                if (not part.contains(sh.Point(xy)) or not part.is_valid or not annex.is_valid
                        or not part.union(annex).equals(whole) or part.area+annex.area!=whole.area):
                    raise ValueError('Retained district lost area')
                pieces.append(annex)
                retained.append((xy,part))
                continue
            for poly in bp.gl.polygons(raw):
                # A doubled spur can collapse to a line at selection precision.
                # Keep all positive area and check every surviving contact below.
                geometry=poly if poly.is_valid else sh.make_valid(poly)
                polygons=[p for g in sh.get_parts(geometry) for p in sh.get_parts(g) if p.geom_type=='Polygon']
                if sum(p.area for p in polygons)!=poly.area:raise ValueError('Ambiguous district area')
                pieces.extend(polygons)
            if xy!=points[0]:edit.polity.set(xy,a,b,None)
        if retained:
            merged=attach(land,pieces)
        else:
            merged=sh.union_all(pieces)
            if merged.geom_type!='Polygon' or not merged.is_valid or merged.area!=sum(p.area for p in pieces):
                raise ValueError('Disconnected districts or overlap')
            merged=sh.orient_polygons(merged,exterior_cw=not sh.is_ccw(pieces[0].exterior))
        if not sh.contains_xy(merged,*np.array([xy for xy in points if xy not in dict(retained)]).T).all():
            raise ValueError('Lost witness')
        for xy,shape in [(points[0],merged),*retained]:
            raw=bp.payload(shape)
            restored,=bp.gl.polygons(raw)
            if not sh.equals_exact(restored,shape,0):raise ValueError('Inexact district union')
            addr=w.data.append(raw)
            if xy==points[0]:
                for old in addresses:mapping[old]=addr
                primary=addr
            else:mapping[addr]=primary
            for tier in (1,2):
                w.insert[(tier,owner,*xy,*xy,*shape.bounds,addr,len(raw))].append((a,b))
    if retain:raise ValueError('Unknown retained district')
    w.dissolves.append((a,b,mapping))
    return intent


def joined(polygons):
    """Cancel opposite sides without rounding a second time or dropping collinear nodes."""
    edges=Counter()
    for poly in polygons:
        if poly.interiors:raise ValueError('Expected a single ring per unit')
        coords=list(poly.exterior.coords)
        edges.update(zip(coords,coords[1:]))
    if any(n!=1 for n in edges.values()):raise ValueError('Repeated directed edge')
    outer=[edge for edge in edges if edge[::-1] not in edges]
    ring=sh.line_merge(sh.multilinestrings(outer),directed=True)
    if ring.geom_type!='LineString' or not ring.is_ring:raise ValueError('Incomplete district ring')
    result=sh.Polygon(ring)
    if not result.is_valid or result.area!=sum(p.area for p in polygons):
        raise ValueError('Area changed while cancelling shared edges')
    return result


def absorb(edit,job,intent):
    """Absorb complete subsidiary districts into adjacent children of one modern parent."""
    from storage.boundary_arcs import face
    a,b,remove,add=job[:4]
    if len(add) or intent.get('retain'):raise ValueError('Expected complete modern seams')
    w=edit.world
    def take(tier,p):
        i,=edit.active(edit.lookup[tier,p],a)
        r=w.rows[i]
        if r[1]<b or any(t<b and a<u for t,u in w.cuts[i]):
            raise ValueError('Split at the change of district')
        w.cuts[i].append((a,b))
        poly,=bp.gl.polygons(w.read(r))
        return r,poly
    def emit(r,poly):
        if not poly.contains(sh.Point(r[4:6])):raise ValueError('Lost interior witness')
        raw=bp.payload(poly)
        g,=bp.gl.polygons(raw)
        if not sh.equals_exact(g,poly,0):raise ValueError('Inexact ring')
        addr=w.data.append(raw)
        w.insert[(r[2]&3,*r[3:8],*poly.bounds,addr,len(raw))].append((a,b))
        return addr
    mapping={}
    parents=defaultdict(set)
    target=None
    transferred=0
    seams=[]
    for group in intent['groups']:
        if len(group)<2:raise ValueError('Empty merge')
        records,parts=zip(*(take(2,point(p)) for p in group))
        first=records[0]
        if target is None:target=first[6:8]
        if first[6:8]!=target or any(r[3]!=first[3] for r in records):
            raise ValueError('Mixed destination or owner')
        merged=joined(parts)
        if not sh.contains_xy(merged,*np.array(group).T).all():raise ValueError('Witness outside merge')
        addr=emit(first,merged)
        for r in records:mapping[face(r[-2],bool(r[2]&8))]=addr
        for r,p in zip(records[1:],parts[1:]):
            parents[r[6:8]].add(r[4:6])
            transferred+=p.area
            edit.province.set(r[4:6],a,b,None)
        sides=Counter()
        for poly in parts:
            path=list(poly.exterior.coords)
            sides.update(tuple(sorted(pair)) for pair in zip(path,path[1:]))
        seams.extend(edge for edge,n in sides.items() if n==2)
    # The source is float64 and the rings are float32. Verify both directions
    # at the error bound for one rounded vertex, including noded subsegments.
    xy=np.array(seams).reshape(-1,4)
    radius=np.linalg.norm(np.spacing(np.abs(xy.astype('<f4').reshape(-1,2))).max(axis=0))/2
    for x,y in ((xy,remove),(remove,xy)):
        if not sh.covers(sh.buffer(sh.multilinestrings(bp.ed.lines(x)),float(radius)+1e-6,quad_segs=16),
                         bp.ed.lines(y)).all():raise ValueError('Source and selection seams disagree')
    dest,base=take(1,target)
    if dest[3]!=first[3] or edit.polity.get(target,a,b)!=dest[3] or target in parents:
        raise ValueError('Incorrect receiving province')
    annex=[]
    for xy,points in parents.items():
        r,poly=take(1,xy)
        children={w.rows[i][4:6] for i in edit.active(edit.children[xy],a)}
        if r[3]!=dest[3] or edit.polity.get(xy,a,b)!=dest[3] or children!=points:
            raise ValueError('Partial province or sovereignty change')
        group=edit.province.get(xy,a,b)
        if group is not None and {tuple(f['xy']) for f in edit.province.group_members(group,a,b)}!=points:
            raise ValueError('Remaining province witnesses')
        edit.polity.set(xy,a,b,None)
        annex.append(poly)
    if sum(g.area for g in annex)!=transferred:raise ValueError('Parent and children areas differ')
    emit(dest,joined([base,*annex]))
    w.dissolves.append((a,b,mapping))
    return intent


def inherited(units,rows,arcs,changed):
    """Re-address the old directed edges. Only internal contacts disappear."""
    from storage.boundary_arcs import calendars,face
    from itertools import groupby
    if changed!={v for _,_,rename in units.dissolves for v in rename.values()}:
        raise ValueError('Separate district dissolves from geometry edits')
    old=calendars(units.rows)
    records={face(r[-2],bool(r[2]&8)):r for r in [*units.rows,*rows] if r[2]&3==2}
    paths={}
    positions={}
    def edges(x):
        if x not in paths:
            poly,=bp.gl.polygons(units.read(records[x]))
            if poly.interiors:raise ValueError('Expected one exterior')
            xy=list(poly.exterior.coords)
            paths[x]=list(zip(xy,xy[1:]))
        return paths[x]
    touched={x for _,_,rename in units.dissolves for x in rename}
    arcs=[r for r in arcs if r[0] in touched or r[1] in touched]
    for a,b,rename in units.dissolves:
        for x,y,k,n in arcs:
            if x not in rename and y not in rename:continue
            left,right=rename.get(x,x),rename.get(y,y)
            if left==right or not any(max(a,t,l)<min(b,u,h) for t,u in old[x] for l,h in old[y]):continue
            if left==x:
                yield x,right,k,n
                continue
            if left not in positions:positions[left]={edge:i for i,edge in enumerate(edges(left))}
            prior=edges(x)
            indices=[positions[left][prior[i%len(prior)]] for i in range(k,k+n)]
            for _,run in groupby(enumerate(indices),key=lambda item:item[1]-item[0]):
                values=list(run)
                yield left,right,values[0][1],len(values)


def audit(units,rows,before,after):
    """Compare dated external half-edges vertex by vertex, independent of ring start."""
    from storage.boundary_arcs import calendars,face
    old,new=calendars(units.rows),calendars(rows)
    entries={face(r[-2],bool(r[2]&8)):r for r in [*units.rows,*rows] if r[2]&3==2}
    rings={}
    before=list(before)
    for a,b,rename in units.dissolves:
        events=Counter()
        for arcs,calendar,group,sign in ((before,old,set(rename),-1),(after,new,set(rename.values())|set(rename),1)):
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
    # Repeated time slices reuse offsets. Test each immutable chunk once per cut.
    if not hasattr(segments,'coverage'):segments.coverage={}
    token=bp.sha256(np.sort(bp.ed.keys(remove)).tobytes()).digest()
    nodes=defaultdict(set)
    for c in index['chunks']:
        lo,hi=bp.bf.interval(c)
        if hi<=a or lo>=b or not bounds.intersects(sh.box(*c['bounds'])):continue
        key=token,c['offset'],c['count']
        if key not in segments.coverage:
            xy=np.frombuffer(segments.read(c['offset'],32*c['count']),'<f8').reshape(-1,4)
            segments.coverage[key]=xy,covered(remove,xy)
        xy,covered_mask=segments.coverage[key]
        mask=covered_mask.copy()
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
