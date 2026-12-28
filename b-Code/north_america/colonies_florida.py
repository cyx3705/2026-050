"""DATA-ATLANTIC-005. Restore the Gulf before the Paris cession, 10 Feb 1763.

Articles VII and XX distinguish Mobile from Pensacola and St Augustine.
https://avalon.law.yale.edu/18th_Century/paris763.asp
Military reception after the treaty is dated separately in colonies_gulf.
"""
from functools import lru_cache

import numpy as np
import shapely as sh

from north_america import colonies_control as cc, colonies_homelands as hm
from north_america import colonies_nodes as nodes, colonies_gulf as gulf
from north_america.atlantic_frontier import bf, bp, ed, fw
from storage.point_migration import POINT_V2

START, END = bf.day('1763-01-01'), gulf.TREATY
DATES = [ed.stamp(START),ed.stamp(END)]
FR, ES, GB = 416,424,477
SEEDS={FR:tuple(gulf.center(gulf.PORTS[2])),ES:(-9084766.965339232,3317476.7739917957)}
# Junctions of the early British parity walk, in the source's projected metres.
MUSCOGEE=(-9197332.,3617935.)
PERDIDO=(-9739495.,3634677.5)
BAY=(-9724318.,3561660.)
ATLANTIC=(-9076724.,3601446.)
MUSCOGEE_FRONT=((-9344312.,3593009.),(-9391653.,3597402.5))


def _shape(owner,stamp):
    names=ed.mg.read(cc.POL+'.json')['polities']
    r,=(r for r in ed.mg.read(bp.PLAN)['history']['records']
        if r['fromDate']<=stamp<r['untilDate'] and names[r['polityIndex']]['pointId']==owner)
    return hm.packed_polys(bp.SHAPES,hm.shape_ref(r))


def _vertices(g):
    return sh.get_coordinates(g.exterior)[:-1]


def _at(path,xy):
    i,=np.flatnonzero((path==xy).all(axis=1))
    return int(i)


@lru_cache(1)
def _districts():
    """Splice the original Franco-Spanish divide into the 1763 mainland arc.

    Keep the Choctaw side intact and the full contemporary coast. The 1762
    Spanish charter extends into dated Georgia. Follow the old control front
    to the nearest unobstructed coast junction south of those selections.
    """
    main,*other=_shape(GB,DATES[0])
    french,=(g for g in _shape(FR,'1762-12-31') if sh.contains_xy(g,*SEEDS[FR]))
    a,f=_vertices(main),_vertices(french)
    i,j,k,l=(_at(a,t) for t in (MUSCOGEE,PERDIDO,BAY,ATLANTIC))
    divide=f[_at(f,BAY):_at(f,PERDIDO)+1]
    if not i<j<k<l or len(divide)!=21:
        raise ValueError('Changed Gulf perimeter')
    # One former Muscogee component is separated by the 1763 survey chord.
    # Keep its exact old seam. Its dated transfer belongs to the eastern batch.
    old,=(g for g in _shape(ES,'1762-12-31') if sh.contains_xy(g,*SEEDS[ES]))
    previous=_vertices(old)
    left,right=(_at(a,t) for t in MUSCOGEE_FRONT)
    u,v=(_at(previous,t) for t in MUSCOGEE_FRONT)
    native=sh.Polygon(np.vstack([a[left:right],previous[v:u:-1]]))
    if not native.is_valid or native.area!=99122629:
        raise ValueError('Unexpected Muscogee seam')
    land={FR:sh.Polygon(np.vstack([a[j:k],divide[:-1]])),
          ES:sh.Polygon(np.vstack([a[i:left],previous[u:v],a[right:j],divide[:0:-1],a[k:l+1]]))}
    for owner,p in land.items():
        g=sh.make_valid(p,method='structure',keep_collapsed=False)
        if g.geom_type!='Polygon' or abs(p.area-g.area)>1 or not sh.contains_xy(g,*SEEDS[owner]):
            raise ValueError(('Incomplete Gulf ring',owner))
        land[owner]=sh.orient_polygons(g)
    remnant=sh.Polygon(np.vstack([a[:i+1],a[l:]]),main.interiors)
    if abs(main.area-remnant.area-land[FR].area-land[ES].area-native.area)>1:
        raise ValueError('Gulf area conservation')
    islands={FR:[],ES:[]}
    # Keys and the Gulf barrier island. Exclude Bimini in the Bahamas.
    for owner,box in ((FR,(-88.1,30.2,-87.5,30.32)),(ES,(-82.2,24.5,-81.1,25.8))):
        w,s,e,n=box
        region=sh.box(*fw(w,s),*fw(e,n))
        islands[owner]=[g for g in other if region.contains(g)]
    if [len(islands[o]) for o in (FR,ES)]!=[1,9]:
        raise ValueError('Unexpected pre-treaty islands')
    gains={o:sh.MultiPolygon([land[o],*islands[o]]) for o in land}
    for g in gains.values():
        if not g.is_valid:raise ValueError(sh.is_valid_reason(g))
        sh.prepare(g)
    return main,native,land,islands,gains


def patches(day):
    if not START<=day<END:return []
    gains=_districts()[-1]
    loss=sh.coverage_union_all(list(gains.values()))
    if not loss.is_valid:raise ValueError(sh.is_valid_reason(loss))
    return [(FR,1,gains[FR]),(ES,1,gains[ES]),(GB,-1,loss)]


def revise(raw,ownerId,day):
    """Splice only the southern walk, keeping earlier edits outside it."""
    if not START<=day<END or ownerId not in (GB,FR,ES):return raw
    main,native,land,islands,_=_districts()
    parts=bp.gl.polygons(raw)
    if ownerId==GB:
        path=_vertices(parts[0])
        path=np.roll(path,-_at(path,MUSCOGEE),axis=0)
        coast=_at(path,ATLANTIC)
        remnant=sh.Polygon(np.vstack([path[0],path[coast:]]),parts[0].interiors)
        standalone=sh.equals_exact(parts[0],main,0)
        if standalone:
            parts.append(native)
        delta=parts[0].area-remnant.area-land[FR].area-land[ES].area
        if abs(delta-(native.area if standalone else 0))>1:
            raise ValueError(('Unexpected eastern adjustments',delta))
        parts[0]=remnant
        for group in islands.values():
            for g in group:parts.remove(g)
    else:parts.extend([land[ownerId],*islands[ownerId]])
    return bp.payload(sh.GeometryCollection(parts))


def _owners(xy):
    out=np.zeros(len(xy),int)
    for owner,g in _districts()[-1].items():
        selected=sh.contains_xy(g,*xy.T)
        if out[selected].any():raise ValueError('Overlapping Gulf districts')
        out[selected]=owner
    return out


def retime_points(base):
    out=base.copy()
    ids=np.flatnonzero((base['id']==GB)&(base['start']==START)&(base['level']==0))
    owners=_owners(base['xy'][ids])
    keep=owners!=0
    ids,owners=ids[keep],owners[keep]
    if len(ids)!=20:raise ValueError(('Gulf witnesses',len(ids)))
    later=base['end'][ids]>END
    extra=base[ids[later]].copy()
    out['start'][ids[later]]=END
    out['id'][ids[~later]]=owners[~later]
    extra['end'],extra['id']=END,owners[later]
    # A mainland witness does not extend an occupation inland. The old
    # Spanish anchor is unchanged, the French anchor is at Mobile.
    seeds=np.zeros(2,POINT_V2)
    for p,(owner,xy) in zip(seeds,SEEDS.items()):
        p['xy'],p['start'],p['end'],p['id'],p['flags']=xy,START,END,owner,1
    return np.concatenate([out,extra,seeds])


def retime_units(rows,append):
    result=list(rows)
    ids=[i for i,r in enumerate(rows) if r[3]==GB and r[0]==START]
    owners=_owners(np.array([rows[i][4:6] for i in ids]))
    if np.count_nonzero(owners)!=38:raise ValueError('Changed Gulf selections')
    for i,o in zip(ids,owners):
        if not o:continue
        r=rows[i]
        moved=(START,END,r[2],int(o),*r[4:])
        if r[1]==END:result[i]=moved
        else:
            result[i]=(END,*r[1:])
            result.append(moved)
    size=(cc.DATA/bp.UNITS).stat().st_size
    references=[r for r in result if r[0]<END and r[1]>START and r[-2]<size]
    pending={r[-2:] for r in result if r[0]<END and r[1]>START and r[-2]>=size}
    for o,land in _districts()[2].items():
        earlier=[]
        for ref in pending:
            target=bp.geometry(append.__self__.read(*ref))
            if land.intersects(target):earlier.append((START,END,target))
        g=hm.fit(references,START,END,o,bp.pu.merged_unit_polygon(land),earlier)
        raw=bp.payload(g)
        stored=bp.geometry(raw)
        if not sh.contains_xy(stored,*SEEDS[o]):raise ValueError('Missing mainland selection')
        sh.prepare(stored)
        for other,p in hm.adjacent(references,START,END,stored):
            if stored.intersection(p).area:raise ValueError(('Gulf selection overlap',o,other))
        if any(stored.intersection(p).area for _,_,p in earlier):
            raise ValueError('Gulf overlap with revised inland selections')
        pos=append(raw)
        for tier in (1,2):
            result.append((START,END,tier,o,*SEEDS[o],*SEEDS[o],*stored.bounds,pos,len(raw)))
    return result


def _front(draft):
    source=draft.query(START-1,START,(*fw(-87.55,30.42),*fw(-87.30,31.016)),1)
    chain,=(p for p in ed.chains(source['xy'])
            if set(map(tuple,sh.get_coordinates(p)[[0,-1]].astype('f4')))=={PERDIDO,BAY})
    west=sh.get_coordinates(chain)
    old=draft.query(START-1,START,(*fw(-82.7,30.4),*fw(-81.3,31.65)),2)
    trace,=(p for p in ed.chains(old['xy']) if p.length>150000)
    # Bind both ends of the old claim front to the existing field, not to
    # rounded projection vertices. No new vertex is placed on the shore.
    def local(pt):
        return (*np.subtract(pt,1),*np.add(pt,1))
    contact=draft.query(START,END,local(MUSCOGEE),1)['xy'].reshape(-1,2)
    shore=np.vstack(list(nodes.coastline(local(ATLANTIC)))).reshape(-1,2)
    def vertex(points,key):
        v,=np.unique(points[(points.astype('<f4')==key).all(axis=1)],axis=0)
        return v
    east=np.array([vertex(contact,MUSCOGEE),vertex(shore,ATLANTIC)])
    if sh.distance(trace,sh.points(east)).max()>4000:
        raise ValueError('Changed Florida control front')
    return ed.coordinates([*(np.c_[west[:-1],west[1:]]),east.ravel()])


def _grade_edges(draft,owner,land):
    """Use the previous source lines only where the two sides differ in grade."""
    names=ed.mg.read(cc.POL+'.json')['polities']
    name,=(r['id'] for r in names if r['pointId']==owner)
    window,=(w for w in ed.mg.read(bp.LEVEL)['windows'] if w['owner']==name and w['end']==START)
    grade=cc.original(window)[-1]
    counts,labels,words=grade
    ends=counts.cumsum(dtype=int)
    a=words.view('<f4').reshape(-1,2)
    b=np.roll(a,-1,axis=0)
    b[ends-1]=a[ends-counts]
    edges=np.c_[a,b]
    nearby=edges[(np.repeat(labels,counts)>=2)&ed.window(edges,land.bounds)]
    tree=sh.STRtree(ed.lines(nearby))
    old=draft.query(START-1,START,land.bounds,2)
    source=old['xy'][(old['flags']==2)&(old['end']==START)]
    mid=source.reshape(-1,2,2).mean(axis=1)
    ids=np.unique(tree.query(sh.points(mid),predicate='dwithin',distance=1.5)[0])
    # Atlas control sources originally include many coastal strokes. Test
    # actual parity on either side before reusing any one of them.
    xy=source[ids]
    v=xy[:,2:]-xy[:,:2]
    normal=np.c_[-v[:,1],v[:,0]]*1.25/np.linalg.norm(v,axis=1)[:,None]
    probes=np.stack([mid[ids]+normal,mid[ids]-normal],axis=1).reshape(-1,2)
    occupied=sh.contains_xy(land,*probes.T).reshape(-1,2).all(axis=1)
    marks=cc.grades_at(grade,probes).reshape(-1,2,4)[:,:,1:]
    both=(marks.sum(axis=2)==1).all(axis=1)
    changed=(marks[:,0]!=marks[:,1]).any(axis=1)
    return xy[occupied&both&changed]


def _port_lines(draft):
    """Clip at the original double-precision shore and active land contacts."""
    land=_districts()[-1]
    xy=np.vstack([_grade_edges(draft,o,g) for o,g in land.items()])
    lines=ed.lines(xy)
    tree=sh.STRtree(lines)
    cuts=[[] for _ in lines]
    box=nodes.bp_window(xy)
    def split_at(sides):
        other=ed.lines(sides)
        j,i=tree.query(other,predicate='intersects')
        for k,p in zip(i,sh.intersection(lines[i],other[j])):
            if p.geom_type!='Point':raise ValueError('Coincident Gulf edge')
            cuts[k].append(p.coords[0])
    for block in nodes.coastline(box):split_at(block)
    split_at(draft.query(START,END,box)['xy'])
    pieces=np.vstack([nodes.parts(line,pts) for line,pts in zip(xy,cuts)])
    mid=pieces.reshape(-1,2,2).mean(axis=1)
    return ed.coordinates(pieces[_owners(mid)!=0])


def retime_boundaries(draft):
    front=_front(draft)
    # Perform a single noding pass for the two territorial seams and all
    # internal port edges. Inherited junctions retain their original roles.
    ports=_port_lines(draft)
    jobs,_=nodes.insert(draft,{tuple(DATES):np.vstack([front,ports])},coastal=False)
    a,b,cut,inserted,role=jobs.pop()
    if len(cut) or role!=1 or len(inserted)!=len(front)+len(ports):
        raise ValueError('Unexpected split within a port control line')
    records=draft.changed[len(draft.pages)]
    hit=np.isin(ed.keys(records['xy']),ed.keys(ports))
    if hit.sum()!=len(ports):raise ValueError('Missing inherited control line')
    records['flags'][hit]=2
    is_port=np.isin(ed.keys(inserted),ed.keys(ports))
    if is_port.sum()!=len(ports):raise ValueError('Missing inserted grade edge')
    jobs.extend([(a,b,cut,inserted[~is_port],1),(a,b,cut,inserted[is_port],2)])
    return jobs
