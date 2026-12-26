"""Local dated county and province replacements on the world point directory."""
from collections import defaultdict
import numpy as np
import shapely as sh
from storage import boundary_projection as bp, point_units as pu, boundary_field as bf
from storage.field_sources import DATA

KEY=bp.P+'world-units.idx'
BODY=bp.P+'world-units.bin'


def replace(raw,old,new,delta):
    """Rewire the shared run in one packed ring, preserving islands and holes."""
    from storage.ownership_faces import xy_of
    points=xy_of(raw)
    if not np.any((points==old[0]).all(1)):return None
    parts=bp.gl.polygons(raw)
    hit=None
    for j,poly in enumerate(parts):
        rings=sh.get_rings(poly)
        for k,ring in enumerate(rings):
            xy=sh.get_coordinates(ring)[:-1]
            if len(xy)<len(old):continue
            for start in np.flatnonzero((xy==old[0]).all(1)):
                for step in (1,-1):
                    loc=(start+step*np.arange(len(old)))%len(xy)
                    if not np.array_equal(xy[loc],old):continue
                    if hit is not None:raise ValueError('Ambiguous shared chain')
                    run=np.roll(xy,-int(loc[0 if step==1 else -1]),axis=0)
                    revised=np.vstack([new[::step],run[len(old):]])
                    remainder=sh.LineString(np.vstack([run[len(old)-1:],run[0]]))
                    replacement=sh.LineString(new)
                    if not sh.relate_pattern(replacement,remainder,'FF*F*****'):
                        raise ValueError('Replacement intersects an inherited shore or boundary')
                    others=[r for a,p in enumerate(parts) for b,r in enumerate(sh.get_rings(p))
                            if (a,b)!=(j,k)]
                    if others and np.any(sh.intersects(others,sh.union_all([replacement,*delta]))):
                        raise ValueError('Replacement crosses or encloses an unchanged ring')
                    coords=[sh.get_coordinates(r) for r in rings]
                    coords[k]=revised
                    updated=sh.Polygon(coords[0],coords[1:])
                    probes=sh.point_on_surface(delta)
                    gained=sh.contains(updated,probes)
                    if np.any(gained==sh.contains(poly,probes)):
                        raise ValueError('Invalid change of administrative side')
                    if not np.isclose(updated.area-poly.area,np.sum(sh.area(delta)*np.where(gained,1,-1)),
                                      rtol=1e-7,atol=0.1):
                        raise ValueError('Unexpected area outside shared chain')
                    hit=j,poly,updated,gained
    if hit is None:return None
    j,poly,updated,gained=hit
    parts[j]=updated
    return bp.payload(sh.GeometryCollection(parts)),poly,gained


class World:
    def __init__(self,files):
        self.rows=list(pu.ROW.iter_unpack((DATA/KEY).read_bytes()))
        self.bounds=np.array([r[8:12] for r in self.rows])
        self.dates=np.array([r[:2] for r in self.rows])
        self.data=bp.Product(BODY,files)
        self.transfers=[]
        self.partition_checks=[]
        self.cuts=defaultdict(list)
        self.insert=defaultdict(list)

    def read(self,row):
        if not row[2]&8:return self.data.read(*row[-2:])
        with (DATA/(bp.P+'units.bin')).open('rb') as f:
            f.seek(row[-2])
            return f.read(row[-1])

    def change(self,job):
        a,b,removed,added=job[:4]
        old,new=bp.ed.replacement(removed,added)
        old,new=[p.astype('<f4').astype('<f8') for p in (old,new)]
        path=sh.LineString(new)
        if not path.is_simple:raise ValueError('Replacement crosses itself at selection precision')
        # A chain can meander across its previous position more than once.
        delta=sh.get_parts(sh.polygonize(sh.get_parts(sh.union(sh.LineString(old),path))))
        x,y=old.min(0)
        u,v=old.max(0)
        w,s,e,n=self.bounds.T
        dates=self.dates
        ids=np.flatnonzero((w<=x)&(s<=y)&(e>=u)&(n>=v)&(dates[:,0]<b)&(dates[:,1]>a))
        edits={}
        for i in ids:
            row=self.rows[i]
            key=row[2]&8,row[-2],row[-1]
            if key not in edits:
                edits[key]=replace(self.read(row),old,new,delta)
        touched=[i for i in ids if edits[self.rows[i][2]&8,*self.rows[i][-2:]] is not None]
        for t,u in bp.spans({a,b}|{d for i in touched for d in self.rows[i][:2] if a<d<b}):
            active=[i for i in touched if self.rows[i][0]<=t<self.rows[i][1]]
            children=[self.rows[i] for i in active if self.rows[i][2]&3==2]
            parents=[self.rows[i] for i in active if self.rows[i][2]&3==1]
            expected={r[6:8] for r in children}
            if (len(children)!=2 or len({r[3] for r in children})!=1 or
                (len(expected)==1 and parents) or
                (len(expected)==2 and (len(parents)!=2 or {r[4:6] for r in parents}!=expected))):
                raise ValueError(('Expected shared modern interior edge',bp.ed.stamp(t),len(children),len(parents)))
            hits={1:np.zeros(len(delta),int),2:np.zeros(len(delta),int)}
            for i in active:
                row=self.rows[i]
                if any(l<u and h>t for l,h in self.cuts[i]):raise ValueError('Overlapping unit edits')
                level=row[2]&3
                raw,component,gained=edits[row[2]&8,*row[-2:]]
                hits[level]+=gained
                if sh.intersects_xy(path,*row[4:6]) or sh.contains_xy(delta,*row[4:6]).any():
                    raise ValueError('Moved past an administrative witness')
                self.cuts[i].append((t,u))
                offset=self.data.append(raw)
                bounds=np.frombuffer(raw,'<f8',4)
                self.insert[(level,*row[3:8],*bounds,offset,len(raw))].append((t,u))
                if level==1 and gained.any():
                    self.transfers.append((t,u,row[3],component,sh.union_all(delta[gained])))
            if (hits[2]!=1).any() or parents and (hits[1]!=1).any():
                raise ValueError('Modern selection gap or overlap')

    def finish(self):
        rows=[]
        origins=[]
        for i,row in enumerate(self.rows):
            for a,b in bf.subtract(row[:2],bf.merged(self.cuts.get(i,()))):
                rows.append((a,b,*row[2:]))
                origins.append(i)
        for key,periods in self.insert.items():
            for a,b in bf.merged(periods):
                rows.append((a,b,*key))
                origins.append(-1)
        return rows,origins
