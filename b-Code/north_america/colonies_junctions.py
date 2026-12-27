"""Reconcile island contacts and partition the inherited New Haven district."""
from uuid import uuid4
from hashlib import sha256
import json
import shapely as sh
from storage.field_sources import cache
from north_america.colonies import atlas,bp,pub,fw,clean
from north_america.colonies_review import _overlap


def join(a,b,limit):
    # Re-node both banks together. The union is invariant on the selection grid.
    full=clean(sh.union(a,b,grid_size=1))
    sh.prepare(full)
    sh.prepare(limit)
    network=sh.union(full.boundary,limit.boundary,grid_size=1)
    faces=sh.get_parts(sh.polygonize(sh.get_parts(network)))
    pts=sh.point_on_surface(faces)
    inside=sh.contains(full,pts)
    chosen=sh.contains(limit,pts)
    left=clean(sh.coverage_union_all(faces[inside&chosen]))
    right=clean(sh.coverage_union_all(faces[inside&~chosen]))
    if not left.area or not right.area:raise ValueError(('Unrepresented area',left.area,right.area,full.area,limit.area))
    if left.intersection(right).area>0:raise ValueError('Unresolved split')
    return left,right


def balance(source):
    spec=json.loads((source/'calendar.json').read_bytes())
    target=cache.require_staging(cache.workspace(pub.LIVE)/('boundary-edit-'+uuid4().hex))
    print(target,flush=True)
    dates,outlines=atlas()
    memo={}
    with cache.write_space(512<<20):
        target.mkdir()
        def write(raw):
            key=sha256(raw).hexdigest()
            if not (target/key).exists():(target/key).write_bytes(raw)
            return key
        for start,end,owner,cells in spec['rows']:
            def pair(l,r,mask=None):
                if r not in cells:return
                if l not in cells:
                    if mask is None:return
                    cells[l]=[None,list(outlines(start)[1][l])]
                left,right=cells[l],cells[r]
                key=left[0],right[0],mask.wkb if mask is not None else None
                if key not in memo:
                    def load(d):
                        if not d:return sh.Polygon()
                        path=target/d if (target/d).exists() else source/d
                        raw=path.read_bytes()
                        if sha256(raw).hexdigest()!=d:raise ValueError('Bad unit hash')
                        return sh.MultiPolygon(bp.gl.polygons(raw))
                    a,b=load(left[0]),load(right[0])
                    if mask is None and not _overlap(a,b):
                        memo[key]=key[:2]
                    else:
                        x,y=join(a,b,a if mask is None else mask)
                        memo[key]=tuple(write(bp.payload(sh.orient_polygons(p))) if p.area else None for p in (x,y))
                left[0],right[0]=memo[key]
                if not left[0]:del cells[l]
                if not right[0]:del cells[r]
            if '1640-01-01'<=start<'1665-01-01':
                g=outlines(start)[0]['newhaven']
                pair('newhaven','ct',sh.transform(g,fw,interleaved=False))
            if '1664-09-08'<=start<'1664-10-12' or '1673-08-09'<=start<'1674-11-10':pair('ma','ct')
            if '1669-02-16'<=start<'1670-01-01':pair('md','ny')
            if '1763-01-01'<=start<'1769-01-01':pair('va','nc')
            if '1673-08-09'<=start<'1673-08-18':pair('ny','nj')
        for key in {d for a,b,o,c in spec['rows'] for d,n in c.values()}:
            if not (target/key).exists() and write((source/key).read_bytes())!=key:raise ValueError('Bad inherited unit hash')
        (target/'calendar.json').write_bytes(bp.encode(spec))
    print('Junctions',len(memo),flush=True)
    return target


if __name__=='__main__':
    import sys
    balance(cache.require_staging(cache.workspace(pub.LIVE)/sys.argv[1]))
