"""Read-only overview lake polygons for Canadian map previews."""
from contextlib import closing
import json
import math
import numpy as np
import shapely as sh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from storage.field_sources import DATA
from storage.field_store import reader, stored, chunks, CHUNK

R=6378137.
SITES=(
    ('Superior',-87,47.5,(-94,44,-82,52)),
    ('Michigan',-87,44.5,(-91,39,-82,50)),
    ('Huron',-82.5,45,(-88,40,-76,50)),
    ('Erie',-81.2,42.1,(-87,39,-75,46)),
    ('Ontario',-77.7,43.7,(-83,40,-72,47)),
    ('Winnipeg',-97.5,52.5,(-102,47,-93,58)),
    ('Great Bear',-121,66,(-129,61,-113,70)),
    ('Great Slave',-114,61.6,(-123,57,-103,66)),
    ('Athabasca',-109.5,59.3,(-116,55,-101,63)),
)

def project(lon,lat):
    return R*math.radians(lon),R*math.asinh(math.tan(math.radians(lat)))

def _tiles(data,windows,layer="overviewLakeTiles"):
    with closing(reader(data)) as db:
        desc=stored(db,'内水场/water-lines.json')
        meta=json.loads(b''.join(chunks(db,data,desc,layer='内水场')))
        if meta['version']!=3 or meta['crs']!='EPSG:3857':
            raise ValueError('Expected EPSG:3857 water v3')
        obj=stored(db,'内水场/water-lakes.bin')
        size,=db.execute('SELECT size FROM objects WHERE hash=?',(obj,)).fetchone()
        last,raw=None,None
        for tile in sorted(meta[layer],key=lambda t:t['offset']):
            x,y,u,v=tile['mercatorBounds']
            hits=[b for b in windows if x<=b[2] and u>=b[0] and y<=b[3] and v>=b[1]]
            if not hits: continue
            pos,end=tile['offset']*24,(tile['offset']+tile['count'])*24
            if not 0<=pos<=end<=size: raise ValueError('Invalid water tile range')
            parts=[]
            while pos<end:
                key=pos//CHUNK*CHUNK
                stop=min(size,key+CHUNK)
                if key!=last:
                    raw=b''.join(chunks(db,data,obj,key,stop,layer='内水场'))
                    last=key
                take=min(stop,end)
                parts.append(raw[pos-key:take-key])
                pos=take
            tri=np.frombuffer(b''.join(parts),'<f4').reshape(-1,3,2).astype('f8')+tile['origin']
            keep=np.zeros(len(tri),bool)
            low,high=tri.min(axis=1),tri.max(axis=1)
            for w,s,e,n in hits:
                keep|=(low[:,0]<=e)&(high[:,0]>=w)&(low[:,1]<=n)&(high[:,1]>=s)
            yield tri[keep]


def detail(windows, data=DATA):
    """Small audit windows in native Mercator, from full-resolution lake triangles."""
    groups = [[] for _ in windows]
    for tri in _tiles(data,windows,"lakeTiles"):
        lo,hi = tri.min(axis=1),tri.max(axis=1)
        for group,(x,y,u,v) in zip(groups,windows,strict=True):
            keep = (lo[:,0]<=u)&(hi[:,0]>=x)&(lo[:,1]<=v)&(hi[:,1]>=y)
            if keep.any():
                group.extend(sh.polygons(tri[keep]))
    for group,box in zip(groups,windows,strict=True):
        if not group:
            raise ValueError("Missing water contact")
        view = sh.intersection(sh.union_all(group,grid_size=.01),sh.box(*box))
        yield [p for p in sh.get_parts(view) if p.geom_type=="Polygon"]

def _parts(tri):
    if not len(tri): return []
    pts,idx=np.unique(tri.reshape(-1,2),axis=0,return_inverse=True)
    idx=idx.reshape(-1,3)
    a,b,c=idx.T
    graph=coo_matrix((np.ones(len(a)*2),(np.r_[a,b],np.r_[b,c])),shape=(len(pts),len(pts)))
    _,labels=connected_components(graph,directed=False)
    groups=labels[a]
    v=tri[:,1]-tri[:,0]
    w=tri[:,2]-tri[:,0]
    area=np.abs(v[:,0]*w[:,1]-v[:,1]*w[:,0])*.5
    sums=np.bincount(groups,weights=area)
    result=[]
    for group in np.flatnonzero(sums>=1e8):
        t=idx[groups==group]
        edges=np.sort(t[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1)
        unique,count=np.unique(edges,axis=0,return_counts=True)
        outline=pts[unique[count%2==1]]
        if not len(outline): continue
        lines=sh.multilinestrings(outline)
        try:
            geom=sh.build_area(lines)
        except sh.errors.GEOSException:
            geom=sh.build_area(sh.node(lines))
        # An imperfectly noded internal seam may hide the entire exterior.
        # Only dissolve the affected connected component, never a whole tile.
        if geom.is_empty or abs(geom.area-sums[group])>sums[group]*.01:
            points = pts[t].reshape(-1,2)
            west,south = points.min(axis=0)
            east,north = points.max(axis=0)
            if any(west<=x<=east and south<=y<=north
                   for _,lon,lat,_ in SITES for x,y in [project(lon,lat)]):
                geom=sh.union_all(sh.polygons(pts[t]),grid_size=.1)
        result.extend(p for p in sh.get_parts(geom) if p.geom_type=='Polygon' and p.area>=1e8)
    return result

def lakes(data=DATA):
    """Return large named lake polygons in absolute EPSG:3857 metres."""
    windows=[(*project(*b[:2]),*project(*b[2:])) for _,_,_,b in SITES]
    pieces=[]
    for tri in _tiles(data,windows):
        pieces.extend(_parts(tri))
    if not pieces: return []
    tree=sh.STRtree(pieces)
    result=[]
    seen=set()
    for _,lon,lat,_ in SITES:
        point=sh.Point(project(lon,lat))
        chosen=set(map(int,tree.query(point,predicate='dwithin',distance=2.)))
        frontier=set(chosen)
        while frontier:
            ids=list(frontier)
            hits=tree.query([pieces[i] for i in ids],predicate='dwithin',distance=2.)
            found=set(map(int,hits[1]))
            frontier=found-chosen
            chosen.update(frontier)
        if not chosen: continue
        key=frozenset(chosen)
        if key in seen: continue
        seen.add(key)
        # Keep disconnected pieces at tile seams. Buffering the entire lake
        # to force one polygon changes islands and introduces false channels.
        geom=sh.union_all([pieces[i] for i in sorted(chosen)],grid_size=1.)
        result.extend(p for p in sh.get_parts(geom) if p.geom_type=='Polygon' and not p.is_empty)
    for name,lon,lat,_ in SITES:
        if not any(p.covers(sh.Point(project(lon,lat))) for p in result):
            raise ValueError("Missing overview lake: "+name)
    return result
