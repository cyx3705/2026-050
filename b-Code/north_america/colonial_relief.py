"""DATA-071. Offline generalization within the uncertainty of regional outlines."""
from functools import lru_cache

import numpy as np
import shapely as sh
from shapely.geometry import shape
from scipy.ndimage import gaussian_filter1d
from pyproj import Transformer

from north_america.historical_na_union import PROJECT
from north_america.new_france import area, reader


class Divides:
    """Attract sparse, generalized chords toward nearby drainage divides.

    Treat each shared edge once in a canonical direction. Endpoints stay fixed.
    A bounded, smoothed normal displacement preserves the ordering along each
    chord. Only the external coastline clips the resulting influence areas.
    """
    LIMIT = 6500.  # cap in projected metres, less on the ground

    def __init__(self):
        with reader('divides') as source:
            features = [shape(s.__geo_interface__) for s in
                        source.iterShapes(bbox=(-119,26,-52,65))]
        edges = sh.boundary(sh.simplify(features,.003,preserve_topology=False))
        self.edges = sh.transform(edges,PROJECT,interleaved=False)
        self.index = sh.STRtree(self.edges)
        self.chords = {}
        self.max_shift = 0.

    def fit(self,a,b):
        if a>b:
            return self.fit(b,a)[::-1]
        key = a,b
        if key in self.chords:
            return self.chords[key]
        dx,dy = b[0]-a[0],b[1]-a[1]
        length = np.hypot(dx,dy)
        if length<9000:
            return np.array([a,b])
        normal = np.array([-dy,dx])/length
        steps = int(np.ceil(length/1300))
        points = np.linspace(a,b,steps+1)
        probes = sh.points(points)
        nearest = self.index.nearest(probes)
        targets = sh.get_coordinates(sh.get_point(sh.shortest_line(probes,self.edges[nearest]),-1))
        shift = (targets-points)@normal
        # Constrain displacement near junctions and exclude remote basins.
        cap = min(self.LIMIT,length*.12)
        shift = gaussian_filter1d(np.clip(shift,-cap,cap),1.25)
        distance = np.minimum(np.arange(steps+1),np.arange(steps,-1,-1))*length/steps
        shift *= np.minimum(1.,distance/(2*cap))
        self.max_shift = max(self.max_shift,float(abs(shift).max()))
        fitted = sh.LineString(points+shift[:,None]*normal).simplify(200)
        self.chords[key] = sh.get_coordinates(fitted)
        return self.chords[key]

    def ring(self,r):
        xy=list(r.coords)
        return np.vstack([self.fit(a,b)[:-1] for a,b in zip(xy,xy[1:])])

    def refine(self,g):
        parts=[sh.Polygon(self.ring(p.exterior),[self.ring(r) for r in p.interiors])
               for p in sh.get_parts(g) if p.geom_type=='Polygon']
        corrected=area(sh.multipolygons(parts))
        if abs(corrected.area-g.area)>g.area*.04:
            raise ValueError('Unexpected change to the area of an influence region')
        return corrected

    def set_contacts(self,units,coast):
        from north_america.historical_na_union import window
        self.scope=window(-99,29,-62,55)
        self.coast=coast
        sh.prepare(coast)
        self.native=sh.STRtree([unit[4] for unit in units])

    def contact(self,p):
        """Reuse exactly the same float32 contour for a colony and its neighbours.

        Only consider long generalized inland diagonals in the study area.
        Retain meridians, parallels, water edges and small fort symbols.
        """
        q=post(p)
        if not p.equals_exact(q,0) or p.area<5e9 or not self.scope.intersects(p.envelope):
            return q
        xy=sh.get_coordinates(p.exterior)
        diff=np.abs(np.diff(xy,axis=0))
        candidates=np.nonzero((np.hypot(*diff.T)>18000)&(diff.min(axis=1)>10))[0]
        if not len(candidates):
            return p
        edits={}
        for i in candidates:
            line=sh.LineString(xy[i:i+2])
            if not self.scope.covers(line) or not self.coast.covers(line):
                continue
            if not len(self.native.query(line,predicate='intersects')):
                continue
            arc=self.fit(tuple(xy[i]),tuple(xy[i+1])).astype('<f4')
            if len(arc)>2 and self.coast.covers(sh.LineString(arc)):
                edits[i]=arc[1:-1]
        if not edits:
            return p
        starts=np.asarray(list(edits))+1
        parts=np.split(xy,starts)
        contour=np.vstack([piece for pair in zip(parts,edits.values()) for piece in pair]+[parts[-1]])
        fitted=sh.Polygon(contour,p.interiors)
        if not fitted.is_valid and p.is_valid:
            return p
        return fitted

# Reviewed components of the colonial atlas, indexed by their projected
# centroid rounded to .01 degrees. Never classify a polygon just by shape.
# Coordinates below identify the legacy symbols, not excavated fort walls.
MARKERS = {
    (-81.32,36.90),(-79.64,39.03),(-79.54,40.38),(-78.95,40.13),(-77.51,40.97),(-72.01,44.35),
    (-100.93,53.42),(-99.57,53.16),(-99.32,51.54),(-98.34,50.21),(-96.98,50.08),
    (-96.39,50.51),(-95.03,49.28),(-93.08,48.35),(-92.10,44.62),(-90.95,43.25),
    (-90.95,46.63),(-90.11,48.08),(-89.24,48.59),(-87.08,52.08),(-84.98,47.98),
    (-79.18,47.56),(-94.64,39.49),(-91.72,33.79),(-89.56,37.08),(-89.02,41.55),
    (-86.61,32.78),(-83.30,34.84),(-79.80,41.10),(-75.46,43.18),(-74.09,42.57),
    (-99.82,30.72),(-98.49,29.31),(-94.77,31.69),(-94.13,31.62),(-93.37,31.82),
    (-93.22,31.85),(-93.09,31.88),(-93.08,31.88),(-91.47,31.44),(-90.53,38.13),
    (-88.33,32.65),(-84.48,46.45),(-84.45,45.59),(-80.00,41.98),(-79.75,43.72),
    (-78.92,43.06),(-84.71,45.67),(-84.73,46.38),(-88.04,44.54),
}
# Local anchor where the site can be distinguished from the whole symbol.
# A small, land-clipped footprint retains its original dated presence.
ANCHORS = {
    (-79.91,40.32):(-80.01,40.44),   # Ohio forks
    (-86.90,40.38):(-86.963,40.406), # Ouiatenon
    (-87.75,38.71):(-87.53,38.68),   # Vincennes
    (-85.28,41.10):(-85.15,41.08),   # Fort Miami
    (-86.21,41.97):(-86.25,41.81),   # St Joseph
    (-89.75,40.84):(-89.59,40.70),   # Peoria
    (-86.48,32.39):(-86.25,32.51),   # Toulouse
    (-76.39,43.39):(-76.51,43.46),   # Oswego
    (-78.79,43.05):(-79.06,43.26),   # Niagara
    (-83.16,42.44):(-83.05,42.33),(-83.06,42.35):(-83.05,42.33), # Detroit
}
INVERSE = Transformer.from_crs(3857,4326,always_xy=True).transform


# DATA-074. These centroids identify old atlas symbols only. The polygons
# formerly drawn west of Cahokia grew and merged across several vintages.
# Remove them before clipping adjacent peoples, including the small detached
# fragments of composite symbols. Do not repurpose the old centroid as a city.
LEGACY = {
    (-90.49,38.63),(-90.53,38.13),(-90.57,38.44),(-90.59,38.31),
    (-89.02,41.55),(-89.75,40.84),(-89.56,37.08),(-89.38,37.16),
    (-86.90,40.38),(-87.75,38.71),(-85.28,41.10),(-88.33,32.65),
    (-86.61,32.78),(-86.48,32.39),(-86.21,41.97),(-86.54,42.14),
    (-83.16,42.44),(-83.06,42.35),(-84.71,45.67),(-88.04,44.54),
    (-90.95,46.63),(-78.79,43.05),(-79.75,43.72),(-79.91,40.32),
    (-80.00,41.98),(-80.41,42.01),(-79.80,41.10),(-79.18,47.56),
    (-79.51,47.70),(-93.09,31.88),(-93.08,31.88),(-91.72,33.79),
}


def obsolete(owner,p):
    if p.interiors or len(p.exterior.coords)>22 or not 5e7<p.area<1.3e10:
        return False
    key=tuple(round(c,2) for c in INVERSE(p.centroid.x,p.centroid.y))
    if owner=='New France':
        # Unsupported centroids cannot by themselves establish occupation.
        return key in LEGACY or (key in MARKERS and 3e8<p.area<5e9)
    if owner=='First French colonial empire':
        return key in {(-90.66,38.38),(-93.08,31.88),(-91.72,33.79)}
    if owner in {'British Colonial Empire','(British Empire)'}:
        return key==(-90.50,38.42)
    return owner=='Spanish Empire' and key in {(-90.83,38.45),(-91.72,33.79)}


@lru_cache(maxsize=1024)
def post(p):
    if not (3e8<p.area<5e9 and len(p.exterior.coords)<=22 and not p.interiors):
        return p
    key = tuple(round(x,2) for x in INVERSE(p.centroid.x,p.centroid.y))
    if key not in MARKERS and key not in ANCHORS:
        return p
    center = sh.Point(PROJECT(*ANCHORS[key])) if key in ANCHORS else p.centroid
    # Keep all geometry strictly within the inherited component, even where
    # the old generalized shoreline misses the more accurate place location.
    inner = p.buffer(-1300)
    if inner.is_empty:
        return p
    if not inner.covers(center):
        center = sh.get_point(sh.shortest_line(center,inner),1)
    return center.buffer(1250,quad_segs=4)


def fort_components(stream, record, terrain):
    """Apply reviewed replacements before a colony's transfer is partitioned."""
    from history.historical_hre import iter_shape_parts
    from history.historical_global_counties import valid_polygons
    return valid_polygons(sh.multipolygons([terrain.contact(p) for p in iter_shape_parts(stream,record)
                                            if not obsolete('New France',p)]))


def refine_posts(records,names,stream,out,terrain):
    """Retain every other packed ring verbatim, including overseas components."""
    import struct
    from history.historical_hre import read_shape_rings
    from north_america.historical_north_america import area as surface
    from north_america.historical_na_union import window
    extent=window(-103,28,-62,55)
    updated={}
    sites=set()
    removed=set()
    for i,r in enumerate(records):
        if r['fromYear']<1590 or r['toYear']>=1775 or names[r['polityIndex']]['id']=='Haudenosaunee':
            continue
        if not extent.intersects(sh.box(*r['bounds'])):
            continue
        owner=names[r['polityIndex']]['id']
        offset=(r['byteOffset'],r['toYear']<1763,owner)
        if offset not in updated:
            views,rings=read_shape_rings(stream,r)
            dropped=set()
            delta=0.
            changed=False
            for j,(x,y,e,n,first,count) in enumerate(views):
                if not extent.intersects(sh.box(x,y,e,n)) or (e-x)*(n-y)<5e7:
                    continue
                p=sh.Polygon(rings[first],rings[first+1:first+count])
                if obsolete(owner,p):
                    dropped.add(j)
                    delta-=surface([p])
                    changed=True
                    continue
                q=terrain.contact(p) if r['toYear']<1763 else post(p)
                if p.equals_exact(q,0):
                    continue
                if q.area<5e6:
                    assert q.is_valid and p.covers(q)
                    sites.add(tuple(round(c,2) for c in INVERSE(p.centroid.x,p.centroid.y)))
                pts=sh.get_coordinates(q.exterior)[:-1].astype('<f4')
                rings[first]=pts
                views[j]=(*pts.min(axis=0),*pts.max(axis=0),first,count)
                delta+=surface([q])-surface([p])
                changed=True
            updated[offset]=None
            if changed:
                if dropped:
                    kept=[]
                    new_rings=[]
                    for j,(x,y,e,n,first,count) in enumerate(views):
                        if j not in dropped:
                            kept.append((x,y,e,n,len(new_rings),count))
                            new_rings.extend(rings[first:first+count])
                    views,rings=kept,new_rings
                    if not views:
                        updated[offset]='empty'
                if views:
                    bounds=[float(fn(v[k] for v in views)) for k,fn in enumerate((min,min,max,max))]
                    lengths=np.asarray([len(a) for a in rings],dtype='<u4')
                    blob=(struct.pack('<4dI',*bounds,len(views))+
                          b''.join(struct.pack('<4f2I',*v) for v in views)+
                          struct.pack('<2I',len(rings),int(lengths.sum()))+
                          lengths.tobytes()+np.vstack(rings).astype('<f4',copy=False).tobytes())
                    updated[offset]=dict(bounds=bounds,byteLength=len(blob),byteOffset=out.tell(),
                                         area=round(r['area']+delta,2))
                    out.write(blob)
        if updated[offset]=='empty':
            removed.add(i)
        elif updated[offset]:
            records[i]=dict(r,**updated[offset])
    records[:]=[r for i,r in enumerate(records) if i not in removed]
    print('Reduced colonial symbols:',len(sites),'distinct atlas locations',flush=True)
    return dict(id='DATA-071',locations=sorted(MARKERS.union(ANCHORS)),symbolRadiusProjected=1250,
                maxAdjustmentProjected=Divides.LIMIT,hydrology='HydroBASINS NA level 10 v1c')


def validate_relief(atlas,stream,meta):
    """Query actual dated NMHR polygons, including interior rings."""
    from history.historical_hre import iter_shape_parts
    from north_america.historical_na_union import window
    assert meta['relief']['id']=='DATA-071'
    from north_america.colonial_posts import validate_stations
    validate_stations(atlas,stream,meta['relief'])
    assert set(map(tuple,meta['relief']['locations']))==MARKERS.union(ANCHORS)
    who=meta['indigenous']['records']
    bounds=window(-108,26,-60,54)
    points={(-86.76,40.384):'Miami',(-89.87,40.838):'Illinois Confederation',
            (-86.475,32.393):'Muscogee',(-86.963,40.406):'New France'}
    probes={xy:sh.Point(PROJECT(*xy)) for xy in points}
    hits={xy:[] for xy in points}
    long_edges=0
    for record in atlas['records']:
        if not record['fromYear']<=1750<=record['toYear']:
            continue
        name=atlas['polities'][record['polityIndex']]['id']
        if name not in who and name!='New France':
            continue
        for poly in iter_shape_parts(stream,record,bounds.bounds):
            for xy,pt in probes.items():
                if poly.covers(pt):
                    hits[xy].append(name)
            if name not in who or not bounds.covers(poly.centroid):
                continue
            for ring in poly.interiors:
                if len(ring.coords)<=10:
                    assert not 5e8<sh.Polygon(ring).area<3e9,(name,'oversize marker')
            delta=np.diff(sh.get_coordinates(poly.exterior),axis=0)
            long_edges+=np.count_nonzero(np.hypot(*delta.T)>50000)
    assert hits=={p:[n] for p,n in points.items()},hits
    assert long_edges<50,long_edges
    print('1750 verified post and surrounding influence, projected chords over 50 km:',long_edges,flush=True)
