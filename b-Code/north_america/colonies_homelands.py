"""Dated restoration of Indigenous land outside the thirteen chartered provinces.

The 1762 face is a historical witness, not an unqualified replacement outline.
Intersect its missing portion with contemporary British land and subtract
every dated provincial selection. Never copy a coast from a rendered ring.
"""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256

import numpy as np
import shapely as sh

from north_america import colonies_control as cc, colonies_nodes as nodes
from storage import boundary_projection as bp, boundary_edit as ed, boundary_field as bf
from storage.point_migration import POINT_V2

FIRST = '1763-01-01'
LAST = '1775-01-01'
START, END = map(bf.day, (FIRST,LAST))
DATES = [FIRST,'1763-02-10','1763-06-15','1763-07-04','1763-07-06','1763-07-07',
         '1763-07-11','1763-07-21','1763-08-06','1763-10-07','1763-10-20','1764-07-20',
         '1765-10-10','1769-01-01',
         '1769-04-10','1769-07-29','1772-01-01','1772-03-12',LAST]
GB = 477
NATIONS = {425:'Haudenosaunee',449:'Choctaw',432:'Muscogee',422:'Wolastoqiyik',
           415:'Mi’kmaq',421:'Penobscot',433:'Abenaki',562:'Cherokee',417:'Catawba'}


def segments(g):
    v, part = sh.get_coordinates(sh.get_rings(sh.get_parts(g)),return_index=True)
    keep = part[1:] == part[:-1]
    return np.column_stack((v[:-1][keep],v[1:][keep]))


def local_mask(polygons,land):
    """Take only sides of the other ring meeting land, including parity walks."""
    xy = segments(polygons)
    xy = bf.canonical(xy)
    xy = xy[ed.window(xy,land.bounds)]
    line = ed.lines(xy)
    return xy[sh.intersects(land,line)]


def members(polygons,xy):
    inside = np.zeros(len(xy),bool)
    if not len(xy):return inside
    for p in polygons:
        w,s,e,n=p.bounds
        mask=(xy[:,0]>=w)&(xy[:,0]<=e)&(xy[:,1]>=s)&(xy[:,1]<=n)
        if mask.any():inside[mask] |= sh.contains_xy(p,*xy[mask].T)
    return inside


def clipped(land,mask,xy,keep):
    """Classify bounded cells against the uncut original, with no box seals."""
    if len(xy):
        net=sh.node(sh.GeometryCollection([land.boundary,*ed.lines(xy)]))
        faces=sh.get_parts(sh.polygonize(sh.get_parts(net)))
    else:faces=sh.get_parts(land)
    pt=sh.get_coordinates(sh.point_on_surface(faces))
    use=sh.contains_xy(land,*pt.T)&(members(mask,pt)==keep)
    # Exclude slivers narrower than the one-metre lattice of the provincial
    # selections. Adjacent genuine cells merge before the precision test.
    g=sh.coverage_union_all(faces[use])
    parts=sh.get_parts(g)
    return sh.union_all(parts[sh.area(parts)>sh.length(parts)])


def packed_polys(key,ref):
    return bp.gl.polygons(cc.packed(key,*ref))


@lru_cache(64)
def unit(ref):
    return packed_polys(bp.UNITS,ref)


def shape_ref(r):
    return r['byteOffset'],r['byteLength']


def freeze(g):
    return sha256(sh.to_wkb(sh.normalize(g))).digest()


# The active mainland ring contains the exact headlands, including the
# nearest shoreline node to the provincial cut at the mouth of the St Croix.
HEADLANDS={415:((-7204442.5,5872075.5),(-7242378.5,6123571.5)),
           422:((-7489829.5,5651611.),(-7399074.5,5647469.5))}


def mainland_arc(shell,i):
    a,b=HEADLANDS[i]
    left,=np.flatnonzero((shell[:,0]==a[0])&(shell[:,1]==a[1]))
    right,=np.flatnonzero((shell[:,0]==b[0])&(shell[:,1]==b[1]))
    path=shell[left:right+1][::-1].copy()
    if i==415:
        # A half-metre backtrack crosses the preceding segment after float32
        # quantization. The British subtraction consumes the identical arc.
        j,=np.flatnonzero((path[:,0]==-7228005.5)&(path[:,1]==5896510.5))
        if not np.array_equal(path[[j-1,j+1]],[[-7227998.5,5896508.5],[-7228005.,5896510.5]]):
            raise ValueError('Unexpected mainland turn')
        path=np.delete(path,j,axis=0)
    if not len(path) or not sh.LineString(path).is_simple:
        raise ValueError('Invalid original shoreline')
    return path


def restore_coast(data,draft,i,q,k,arc):
    # Only the inland run is recovered from the old homeland. Its two ends
    # join consecutive vertices of the contemporary British exterior walk.
    old=draft.query(START-1,START,q.bounds,1)['xy']
    sides=coast_sides(q,old,data.outer[k],i)
    path=max(ed.chains(sides),key=lambda p:p.length)
    inland=sh.get_coordinates(path)
    if np.linalg.norm(inland[0]-arc[0])<1:inland=inland[::-1]
    for tip,point in zip(inland[[0,-1]],arc[[-1,0]]):
        if np.linalg.norm(point-tip)>1:raise ValueError('Unresolved coastal junction')
        vertices=sides.reshape(-1,2)
        vertices[(vertices==tip).all(axis=1)]=point
    g=sh.Polygon(np.vstack([inland[1:-1],arc]),q.interiors)
    if not g.is_valid or abs(g.area-q.area)>q.length*4:
        raise ValueError('Changed inland footprint')
    return g,sides


class Restoration:
    def __init__(self,nations=NATIONS):
        names=ed.mg.read(cc.POL+'.json')['polities']
        owners={i:o['pointId'] for i,o in enumerate(names)}
        if any(m!=next(o['id'] for o in names if o['pointId']==i) for i,m in nations.items()):
            raise ValueError('Changed homeland identities')
        rows=ed.mg.read(bp.PLAN)['history']['records']
        by_owner=defaultdict(list)
        for r in rows:
            if r['fromDate']<LAST and r['untilDate']>=FIRST:
                by_owner[owners[r['polityIndex']]].append(r)
        def ref(i,date):
            r,=[r for r in by_owner[i] if r['fromDate']<=date<r['untilDate']]
            return shape_ref(r)
        self.old={}
        for i in nations:
            past=bp.geometry(cc.packed(bp.SHAPES,*ref(i,'1762-12-31')))
            now=bp.geometry(cc.packed(bp.SHAPES,*ref(i,FIRST)))
            g=bp.gl.poly(past.difference(now))
            sh.prepare(g)
            self.old[i]=g
        self.epochs=[]
        self.ground={}
        self.keys={}
        areas={}
        effective={}
        original={}
        self.outer={}
        self.inland={}
        coasts={}
        draft=ed.active()
        calendar=[(a,b,c) for a,b,w,c in cc.placements() if a>=START]
        days={*map(bf.day,DATES),*(a for a,b,c in calendar)}
        days.update(bf.day(r['fromDate']) for r in by_owner[GB] if r['fromDate']>=FIRST)
        for a,b in bp.spans(days):
            date=ed.stamp(a)
            cells=next(c for t,u,c in calendar if t<=a<u)
            british=ref(GB,date)
            if british not in original:
                parts=packed_polys(bp.SHAPES,british)
                shell=sh.get_coordinates(parts[0].exterior)
                for i in HEADLANDS.keys() & self.old.keys():
                    arc=mainland_arc(shell,i)
                    if i in coasts and not np.array_equal(coasts[i],arc):
                        raise ValueError(('Shoreline changed during handover',date,i))
                    coasts[i]=arc
                del shell
                original[british]={}
                allxy=bf.canonical(segments(parts))
                for i,g in self.old.items():
                    v=allxy[ed.window(allxy,g.bounds)]
                    v=v[sh.intersects(g,ed.lines(v))]
                    k=i,sha256(v.tobytes()).digest()
                    if k not in areas:
                        q=clipped(g,parts,v,True)
                        sh.prepare(q)
                        areas[k]=q
                    original[british][i]=k
                    self.outer[k]=v
                del allxy,parts
            pieces={}
            for i,g in self.old.items():
                k=original[british][i]
                refs=tuple(r[-2:] for r in cells if sh.box(*r[8:12]).intersects(g))
                query=k,refs
                if query not in effective:
                    q=areas[k]
                    for item in refs:
                        mask=unit(item)
                        v=local_mask(mask,q)
                        q=clipped(q,mask,v,False)
                        sh.prepare(q)
                    q=supported(i,q)
                    if i in coasts:
                        q,sides=restore_coast(self,draft,i,q,k,coasts[i])
                    token=i,freeze(q)
                    if i in coasts:self.inland[token]=sides
                    effective[query]=token
                    self.ground[token]=q
                    self.keys[token]=k
                pieces[i]=effective[query]
            if self.epochs and self.epochs[-1][2]==pieces:
                self.epochs[-1]=(self.epochs[-1][0],b,pieces)
                continue
            if date not in DATES:raise ValueError(('New homeland change date',date))
            self.epochs.append((a,b,pieces))
            print('Homelands',date,[round(self.ground[t].area/1e6) for t in pieces.values()],flush=True)


@lru_cache(1)
def restoration():
    return Restoration()


def patches(day):
    if not START<=day<END:return []
    return patches_for(restoration(),day)


def patches_for(data,day):
    return batch(data,next(a for a,b,v in data.epochs if a<=day<b))


@lru_cache(32)
def batch(data,day):
    tokens=next(v for a,b,v in data.epochs if a==day)
    result=[(i,data.ground[k],sh.Polygon()) for i,k in tokens.items() if data.ground[k].area]
    lost=sh.union_all([g for _,g,_ in result])
    if abs(lost.area-sum(g.area for _,g,_ in result))>1:
        raise ValueError('Overlapping historical homelands')
    return [*result,(GB,sh.Polygon(),lost)]

def supported(i,q):
    # The historic and the current coast have different samplings.  Do not
    # convert isolated coastal remnants (including a selected British island)
    # into inferred jurisdiction. These three mainland areas have a single
    # inland circuit each at all epochs.
    if i in (415,421,422):
        main=max(sh.get_parts(q),key=lambda p:p.area)
        if main.area<q.area*.99:raise ValueError('Unresolved coastal components')
        return main
    return q


def coast_sides(g,old,original,owner):
    xy=bf.canonical(segments(g))
    samples=sh.line_interpolate_point(ed.lines(xy),.5,normalized=True)
    inland=np.zeros(len(xy),bool)
    inland[sh.STRtree(ed.lines(old)).query(samples,predicate='dwithin',distance=.71)[0]]=True
    if owner==422:
        # The dated Massachusetts (Maine) side runs from the Penobscot
        # junction to the tide line. Keep just this one continuous chain.
        other=~inland
        outer=ed.lines(original)
        other[sh.STRtree(outer).query(samples,predicate='dwithin',distance=1e-6)[0]]=False
        paths=[p for p in ed.chains(xy[other]) if p.length>10000]
        path,=paths
        v=sh.get_coordinates(path)
        xy=np.vstack([xy[inland],np.column_stack([v[:-1],v[1:]])])
    else:xy=xy[inland]
    if len(ed.degrees(xy))!=2:raise ValueError('Non-contiguous tidewater boundary')
    return bf.canonical(xy)


def bind(xy,source):
    """Bind rounded selection vertices back to the original double precision."""
    if not len(source):return xy
    vertices=source.reshape(-1,2)
    z=xy.reshape(-1,2)
    tree=sh.STRtree(sh.points(vertices))
    k=tree.nearest(sh.points(z))
    exact=np.max(np.abs(vertices[k]-z),axis=1)<=.51
    z[exact]=vertices[k[exact]]
    # Provincial cuts may terminate in the interior of an unchanged edge.
    idx=np.flatnonzero(~exact)
    if len(idx):
        tree=sh.STRtree(ed.lines(source))
        pts=sh.points(z[idx])
        sides=tree.geometries[tree.nearest(pts)]
        close=sh.distance(pts,sides)<=.71
        z[idx[close]]=sh.get_coordinates(sh.shortest_line(pts[close],sides[close]))[1::2]
    return xy


def candidates(data,draft):
    old={}
    by_side=defaultdict(list)
    for t,g in data.ground.items():
        source=draft.query(START-1,START,g.bounds,1)['xy']
        xy=data.inland[t].copy() if t in data.inland else bf.canonical(segments(g))
        old[t]=bind(xy,source)
    for a,b,group in data.epochs:
        xy=np.vstack([old[k] for k in group.values()])
        current=draft.query(a,a+1,nodes.bp_window(xy),1)['xy']
        xy=bf.canonical(bind(xy,current))
        xy=np.unique(xy,axis=0)
        # Use the same underlying edge even if another side has extra nodes.
        existing=sh.STRtree(ed.lines(current))
        hit=existing.query(ed.lines(xy),predicate='intersects')[1]
        graph=sh.node(sh.multilinestrings(ed.lines(np.vstack([xy,current[np.unique(hit)]]))))
        xy=bf.canonical(sh.get_coordinates(graph).reshape(-1,4))
        mid=sh.line_interpolate_point(ed.lines(xy),.5,normalized=True)
        xy=np.delete(xy,existing.query(mid,predicate='dwithin',distance=1e-7)[0],axis=0)
        for side in xy:by_side[tuple(side)].append((a,b))
    groups=defaultdict(list)
    for xy,periods in by_side.items():
        for a,b in bf.merged(periods):groups[ed.stamp(a),ed.stamp(b)].append(xy)
    return groups


def retime_boundaries(draft):
    groups=candidates(restoration(),draft)
    snapped=defaultdict(list)
    for r in nodes.attach_shore(nodes.records(groups)):
        snapped[ed.stamp(r['start']),ed.stamp(r['end'])].append(r['xy'])
    jobs,_=nodes.insert(draft,snapped,coastal=False)
    audit_connections(draft,jobs)
    return jobs

@lru_cache(1)
def transfers():
    return transfers_for(restoration())


@lru_cache(2)
def transfers_for(data):
    spans=defaultdict(list)
    for a,b,group in data.epochs:
        for token in group.values():
            for part in sh.get_parts(data.ground[token]):
                raw=bp.payload(bp.pu.merged_unit_polygon(part))
                spans[token[0],raw].append((a,b))
    out=[]
    for (i,raw),intervals in spans.items():
        geom=bp.geometry(raw)
        # The canonical witness identifies both selection tiers. Preserve
        # the older provincial records clipped away by the mask above.
        pt=max(sh.get_parts(geom),key=lambda p:p.area).representative_point()
        if not geom.contains(pt):raise ValueError('No inland witness')
        for a,b in bf.merged(intervals):
            out.append((a,b,i,(pt.x,pt.y),geom.bounds,raw))
    return out


def retime_points(base):
    return points_for(restoration(),base)


def points_for(data,base):
    for a,b,group in data.epochs:
        active=base[(base['start']<b)&(base['end']>a)]
        for t in group.values():
            g=data.ground[t]
            sh.prepare(g)
            conflict=active[sh.contains_xy(g,*active['xy'].T)]
            if len(conflict):raise ValueError(('Occupied homeland',ed.stamp(a),t[0],conflict[:1]))
    records=transfers_for(data)
    out=np.zeros(len(records),POINT_V2)
    for p,(a,b,i,xy,_,_) in zip(out,records):
        p['start'],p['end'],p['id'],p['flags'],p['xy']=a,b,i,1,xy
    return np.concatenate((base,out))


def adjacent(rows,a,b,g):
    w,s,e,n=g.bounds
    seen=set()
    for r in rows:
        if (r[1]<=a or r[0]>=b or r[10]<=w or r[11]<=s or r[8]>=e or r[9]>=n
                or r[-2:] in seen):continue
        seen.add(r[-2:])
        for p in unit(r[-2:]):
            if not p.area or not g.intersects(p):continue
            if not p.is_valid:p=sh.make_valid(p,method='structure',keep_collapsed=False)
            yield r[3],p


def fit(rows,a,b,i,g,earlier):
    """Resolve sub-metre selection rounding, keeping all existing units frozen."""
    w,s,e,n=g.bounds
    first=[]
    others=[]
    sh.prepare(g)
    for owner,p in adjacent(rows,a,b,g):
        if owner==i:first.append(p)
        else:
            q=sh.clip_by_rect(p,w-3,s-3,e+3,n+3)
            if q.is_empty:continue
            if not q.is_valid:q=sh.make_valid(q,method='structure',keep_collapsed=False)
            others.append(q)
    for x,y,other in earlier:
        if x<b and y>a and g.intersects(other):others.append(other)
    # Fit native contacts, then the dated charter lattice. A rounded charter
    # junction can meet a previously disjoint native neighbour.
    for sides in (first,others):
        if any(g.intersection(p).area for p in sides):
            g=bp.pu.clip_selection_face(g,sides)
    touch=[p for owner,p in adjacent(rows,a,b,g) if owner==i and g.intersection(p).area]
    if touch:g=bp.pu.clip_selection_face(g,touch)
    return g


def retime_units(rows,append):
    return units_for(restoration(),rows,append)


def units_for(data,rows,append):
    result=list(rows)
    references=[r for r in result if r[0]<END and r[1]>START]
    offsets={}
    earlier=[]
    checked=0
    for a,b,i,xy,bounds,raw in transfers_for(data):
        original=bp.geometry(raw)
        g=fit(references,a,b,i,original,earlier)
        if g.symmetric_difference(original).area>original.length:
            raise ValueError('Unexpected revised selection footprint')
        raw=bp.payload(g)
        stored=bp.geometry(raw)
        if not sh.contains_xy(stored,*xy):raise ValueError('Lost homeland witness')
        sh.prepare(stored)
        for owner,other in adjacent(references,a,b,stored):
            checked+=1
            if stored.intersection(other).area:
                raise ValueError(('Existing selection overlap',ed.stamp(a),i,owner))
        for x,y,other in earlier:
            if x<b and y>a and stored.intersects(other):
                checked+=1
                if stored.intersection(other).area:
                    raise ValueError(('New selection overlap',ed.stamp(a),i))
        earlier.append((a,b,stored))
        if raw not in offsets:offsets[raw]=append(raw)
        for tier in (1,2):
            result.append((a,b,tier,i,*xy,*xy,*stored.bounds,offsets[raw],len(raw)))
    print('Verified selections',len(earlier),'contacts',checked,'overlaps',0,flush=True)
    return result

def audit_connections(draft,jobs):
    """Check all new dated endpoints and bridges against actual ocean rings."""
    added=np.vstack([n for _,_,c,n,r in jobs if r&1 and not len(c)])
    box=np.array(nodes.bp_window(added))+np.array([-500000,-750000,500000,400000])
    source=draft.query(START,END,box,1)
    dates={START,END}
    dates.update(int(t) for t in np.unique(np.r_[source['start'],source['end']]) if START<t<END)
    ends=set()
    focus=set(added.reshape(-1,2).view('V16').ravel().tolist())
    for a,b in bp.spans(dates):
        active=source['xy'][ed.dated(source,a,b,1)]
        ends.update(ed.degrees(active))
    coords=np.asarray(sorted(ends))
    tree=sh.STRtree(sh.points(coords))
    anchors={}
    rings=[]
    for v in nodes.coastline(box,rings):
        i,j=tree.query(ed.lines(v),predicate='dwithin',distance=1e-7)
        for x,y in zip(i,j):
            anchors[coords[y].tobytes()]=int(rings[-1][x])
        rings.clear()
    for v in coords:
        if v.tobytes() in focus and v.tobytes() not in anchors:
            raise ValueError(('New open endpoint',v))
    for a,b in bp.spans(dates):
        active=source['xy'][ed.dated(source,a,b,1)]
        vertices=active.reshape(-1,2).view('V16').ravel().tolist()
        keys=[anchors.get(v,v) for v in vertices]
        links=list(bf.bridges(zip(keys[::2],keys[1::2])))
        hit=np.isin(ed.keys(active[links]),ed.keys(added))
        if hit.any():raise ValueError(('New bridge',ed.stamp(a),active[links][hit][:2]))
    print('Verified homeland topology',len(dates)-1,'epochs, no new bridges or open ends',flush=True)
