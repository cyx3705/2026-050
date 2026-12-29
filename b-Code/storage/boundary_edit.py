"""NOMOS-BOUNDARY-EDIT-001. Transactional editing of dated v2 source pages."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np
import shapely as sh

from storage import boundary_field as bf, modern_gaps as mg
from storage.field_sources import DATA, cache


def keys(xy):
    return np.ascontiguousarray(xy, '<f8').view('V32').ravel()


def coordinates(edges):
    source = np.asarray(edges, '<f8').reshape(-1, 4)
    xy = bf.canonical(source)
    if len(xy) != len(source) or len(np.unique(keys(xy))) != len(xy):
        raise ValueError('Duplicate or zero-length edge')
    return xy


def lines(xy):
    return sh.linestrings(xy.reshape(-1, 2, 2))


def dated(rows, a, b, role):
    return (rows['start'] < b) & (rows['end'] > a) & ((rows['flags'] & role) != 0)


def window(xy, bounds):
    w, s, e, n = bounds
    x, y, u, v = xy.T
    return ((x <= e) & (u >= w) & (np.minimum(y,v) <= n) & (np.maximum(y,v) >= s)
            & (np.abs((u-x)*(s+n-2*y)-(v-y)*(w+e-2*x)) <=
               (u-x)*(n-s)+np.abs(v-y)*(e-w)))


def remove_roles(rows, hit, a, b, role):
    old = rows[hit]
    parts = [rows[~hit]]
    for name, bound, mask in [('end', a, old['start'] < a), ('start', b, old['end'] > b)]:
        part = old[mask]
        part[name] = bound
        parts.append(part)
    middle = old[(old['flags'] & (3 ^ role)) != 0]
    middle['flags'] &= 3 ^ role
    middle['start'] = np.maximum(middle['start'], a)
    middle['end'] = np.minimum(middle['end'], b)
    return np.concatenate([*parts, middle])


def encode_pages(rows):
    if not len(rows):
        return
    (xy, ends, times, flags), skipped = bf.role_compact(rows)
    if skipped:
        raise ValueError('Degenerate geometry')
    for i in range(0, len(xy), 65536):
        j = min(len(xy), i+65536)
        lo, hi = int(ends[i-1]) if i else 0, int(ends[j-1])
        blob, item = bf.packed_page(xy[i:j], ends[i:j]-lo, times[lo:hi], flags[lo:hi])
        bf.verify_page(blob, item, roles=True)
        yield blob, item


def stamp(day):
    return str(np.datetime64(int(day), 'D'))


def trace(rows, point, radius, chain=True):
    geom = lines(rows['xy'])
    distance = sh.distance(geom, sh.Point(point))
    if not len(rows) or distance.min() > radius:
        return []
    k = int(distance.argmin())
    links = defaultdict(list)
    for i, edge in enumerate(rows['xy'].reshape(-1, 2, 2)):
        for node in edge:
            links[tuple(node)].append(i)
    picked = {k}
    if chain:
        for tip in rows['xy'][k].reshape(2,2):
            node = tuple(tip)
            while len(links[node]) == 2:
                candidates = set(links[node])-picked
                if len(candidates) != 1:
                    break
                i, = candidates
                if any(rows[name][i] != rows[name][k] for name in ('flags','start','end')):
                    break
                picked.add(i)
                a, b = map(tuple, rows['xy'][i].reshape(2,2))
                node = b if a == node else a
    return rows[sorted(picked)]


def chains(xy):
    return sh.get_parts(sh.line_merge(sh.multilinestrings(lines(xy))))


def arc(paths,a,b,via=None):
    """Resolve two exact source vertices on an unbranched chain."""
    a,b = tuple(a),tuple(b)
    choices = []
    for line in paths:
        if not line.intersects(sh.Point(a)) or not line.intersects(sh.Point(b)):
            continue
        vertices = list(line.coords)
        if a not in vertices or b not in vertices:
            continue
        i,j = vertices.index(a),vertices.index(b)
        if i == j:
            continue
        lo,hi = sorted((i,j))
        options = [vertices[lo:hi+1]]
        if line.is_ring:
            options.append(vertices[hi:]+vertices[1:lo+1])
        for chosen in options:
            if via is None or tuple(via) in chosen:
                choices.append(np.array(chosen if chosen[0]==a else chosen[::-1]))
    if len(choices) != 1:
        raise ValueError('Expected a unique path. Specify a waypoint or split at a junction')
    return choices[0]


def segments(coords):
    return coordinates(np.c_[coords[:-1],coords[1:]])


class Draft:
    """Page offsets belong to one parent. Undo restores page references, never disk files."""
    def __init__(self, folder, parent):
        self.folder, self.parent = folder, parent
        self.meta = json.loads((folder/'field.json').read_bytes())
        bf.check_encoding(self.meta)
        if self.meta['version'] != 2:
            raise ValueError('Expected role-aware boundary source')
        self.pages = self.meta['pages']
        if any(p['version'] != 2 for p in self.pages):
            raise ValueError('Invalid source page version')
        self.decoded, self.changed, self.undo_stack = {}, {}, []
        self.point_layers = {}
        self.sealed = None
        self.baseline = None

    def select(self, a, b, bounds, role=3):
        w, s, e, n = bounds
        if not (w < e and s < n and bf.MIN_DAY <= a < b <= bf.POLITICAL_END and role in (1,2,3)):
            raise ValueError('Invalid window, time interval or role')
        for i, p in enumerate(self.pages):
                x,y,u,v = p['bounds']
                if (p['start'] >= b or p['end'] <= a or not p['roles'] & role
                        or x > e or u < w or y > n or v < s):
                    continue
                if i not in self.decoded:
                    page = bf.verify_page(self.blob(i), p, roles=True)
                    self.decoded[i] = bf.expand_periods(page)
                yield i, self.changed.get(i, self.decoded[i])
        for i in sorted(self.changed):
            if i >= len(self.pages):
                yield i, self.changed[i]

    def query(self, a, b, bounds, role=3):
        parts = [np.empty(0, bf.ROLE_RAW)]
        for _, rows in self.select(a, b, bounds, role):
            active = rows[dated(rows, a, b, role)]
            parts.append(active[window(active['xy'], bounds)])
        return np.concatenate(parts)

    def replace(self, a, b, role, remove, add, bounds, witnesses=(), protected=(), partition=None, *, frontier=False):
        old, new = coordinates(remove), coordinates(add)
        if not len(old)+len(new) or a < bf.HISTORICAL_END < b:
            raise ValueError('Empty operation or interval crosses the historical cutover')
        if np.isin(keys(new), keys(old)).any():
            raise ValueError('Unchanged edge in both lists')
        w,s,e,n = bounds
        nodes = np.vstack([old,new]).reshape(-1,2)
        if not ((nodes > [w,s]) & (nodes < [e,n])).all():
            raise ValueError('Expand the window to include the edited nodes and their neighbours')
        before = self.query(a,b,bounds)
        changed = self.changed.copy()
        covered = defaultdict(list)
        for i,rows in self.select(a,b,bounds,role):
            hit = dated(rows,a,b,role) & np.isin(keys(rows['xy']),keys(old))
            if not hit.any():
                continue
            for row in rows[hit]:
                if row['flags'] & role != role:
                    raise ValueError('Missing source role')
                covered[tuple(row['xy'])].append((max(a,int(row['start'])),min(b,int(row['end']))))
            changed[i] = remove_roles(rows,hit,a,b,role)
        if any(list(bf.merged(covered[tuple(xy)])) != [(a,b)] for xy in old):
            raise ValueError('Stale selection or incomplete dates')
        if len(new):
            if np.isin(keys(new),keys(before['xy'])).any():
                raise ValueError('Reuse existing geometry')
            rows = np.empty(len(new),bf.ROLE_RAW)
            rows['xy'],rows['start'],rows['end'],rows['flags'] = new,a,b,role
            # New records are kept outside the original spatial directories until sealing.
            i = len(self.pages) + int(a >= bf.HISTORICAL_END)
            changed[i] = np.concatenate([changed[i],rows]) if i in changed else rows
        previous, self.changed = self.changed, changed
        try:
            after = self.query(a,b,bounds)
            report = validate(before,after,old,new,role,a,b,bounds,witnesses,protected,partition,frontier=frontier)
        except Exception:
            self.changed = previous
            raise
        self.sealed = None
        self.undo_stack.append((previous,report))
        return report

    def undo(self):
        self.changed,_ = self.undo_stack.pop()
        self.sealed = None

    def blob(self,i):
        p=self.pages[i]
        pos=p['offset']
        if self.baseline is not None:
            inherited,pos,n=self.refs[i]
            if inherited:return self.baseline.blob(pos)
        with (self.folder/'edges.bin').open('rb') as stream:
            stream.seek(pos)
            return stream.read(p['size'])

    @classmethod
    def staged(cls,folder,base):
        from storage.boundary_ranges import splice,layout_id
        draft=cls(folder,base.parent)
        draft.baseline=base
        draft.refs=json.loads((folder/'pages.json').read_bytes())
        delta=sha256()
        at=0
        with (folder/'edges.bin').open('rb') as f:
            for p,(inherited,pos,n) in zip(draft.pages,draft.refs,strict=True):
                if n!=p['size']:raise ValueError('Incorrect source page size')
                if inherited:
                    if pos<0 or dict(base.pages[pos],offset=p['offset'])!=p:raise ValueError('Changed inherited page')
                else:
                    if pos!=at:raise ValueError('Bad delta offset')
                    raw=f.read(n)
                    if sha256(raw).hexdigest()!=p['sha256']:raise ValueError('Bad delta page')
                    delta.update(raw)
                    at+=n
            if f.read(1):raise ValueError('Unexpected delta tail')
        draft.delta=delta.hexdigest()
        draft.parts=splice(base.extents(),base.offsets(draft.refs),draft.delta)
        if layout_id(draft.parts)!=draft.meta['sha256']:raise ValueError('Incorrect source layout')
        return draft

    def extents(self):
        from storage.boundary_ranges import original
        n=sum(p['size'] for p in self.pages)
        if self.folder==DATA/'边界场':
            return original('边界场/edges.bin',self.meta['sha256'],n)
        return [(0,self.meta['sha256'],0,n)]

    def offsets(self,refs):
        return [(prior,self.pages[pos]['offset'] if prior else pos,n) for prior,pos,n in refs]

    def seal(self, target):
        from storage.boundary_ranges import splice,layout_id
        if not self.undo_stack:raise ValueError('No edit to seal')
        target.mkdir(parents=True,exist_ok=False)
        digest,pages,refs=sha256(),[],[]
        size=0
        with (target/'edges.bin').open('xb') as dst:
            for i in sorted(set(range(len(self.pages))) | self.changed.keys()):
                if i in self.changed:
                    for blob,item in encode_pages(self.changed[i]):
                        refs.append((False,dst.tell(),len(blob)))
                        pages.append(dict(item,offset=size))
                        size+=len(blob)
                        digest.update(blob)
                        dst.write(blob)
                else:
                    p=self.pages[i]
                    refs.append((True,i,p['size']))
                    pages.append(dict(p,offset=size))
                    size+=p['size']
        (target/'pages.json').write_text(json.dumps(refs),encoding='utf8')
        parts=splice(self.extents(),self.offsets(refs),digest.hexdigest())
        historic = [p for p in pages if p['end'] <= bf.HISTORICAL_END]
        meta = dict(self.meta,pages=pages,sha256=layout_id(parts),
                    count=sum(p['count'] for p in pages),periods=sum(p['periods'] for p in pages),
                    historicalCount=sum(p['count'] for p in historic))
        (target/'field.json').write_text(json.dumps(meta,ensure_ascii=False,separators=(',',':')),encoding='utf8')
        return meta

def degrees(xy):
    pts, counts = np.unique(xy.reshape(-1,2),axis=0,return_counts=True)
    return {tuple(pt) for pt in pts[counts == 1]}


def audit_geometry(before, after, new):
    if degrees(after)-degrees(before):
        raise ValueError('New dangling endpoint')
    if not len(new):
        return
    geom = lines(after)
    additions = lines(new)
    i,j = sh.STRtree(geom).query(additions, predicate='intersects')
    other = np.any(new[i] != after[j],axis=1)
    if np.any(~sh.relate_pattern(additions[i[other]],geom[j[other]],'FF*F*****')):
        raise ValueError('Crossing, overlap or unsplit junction')


def faces(xy):
    # Never close cells along the query rectangle. This must match the selection compiler.
    polygons = sh.get_parts(sh.polygonize(lines(xy)))
    if not sh.is_valid(polygons).all():
        raise ValueError('Invalid face')
    return polygons


def groups(polygons,points):
    if not len(points):
        return {}
    i,j = sh.STRtree(polygons).query(sh.points(points['xy']),predicate='within')
    result = defaultdict(list)
    for point,face in zip(i,j):
        result[int(face)].append(int(point))
    return {key:tuple(sorted(v)) for key,v in result.items()}


def replacement(old,new):
    def chain(xy):
        paths=chains(xy)
        if len(paths)!=1 or paths[0].is_ring:raise ValueError('Expected one open shared chain')
        return sh.get_coordinates(paths[0])
    x,y=chain(old),chain(new)
    if np.array_equal(x[0],y[-1]):y=y[::-1]
    if not np.array_equal(x[[0,-1]],y[[0,-1]]):raise ValueError('Changed shared endpoints')
    return x,y


def validate(before,after,old,new,role,a,b,bounds,witnesses,protected,partition=None,*,frontier=False):
    if partition:
        action=partition['action']
        dissolve=action=='dissolve' and len(old)>0 and bool(partition['groups'])
        if (not bf.MIN_DAY<=a<b<=bf.POLITICAL_END or a<bf.HISTORICAL_END<b or role!=1 or partition['level'] not in (1,2)
                or not dissolve and (action,bool(len(old)),bool(len(new))) not in (('split',False,True),('merge',True,False))):
            raise ValueError('Expected a dated administrative split or merge')
    dates = {a,b}
    for r in (before,after,*witnesses):
        dates.update(int(t) for t in np.unique(np.r_[r['start'],r['end']]) if a < t < b)
    periods = []
    if frontier:
        if partition or role!=1 or not len(old) or not len(new) or not np.isin(keys(old),keys(protected)).all():
            raise ValueError('Expected a protected shared political chain')
        replacement(old,new)
    elif role & 1 and len(old) and len(protected):
        left,right = lines(old),lines(protected)
        i,j = sh.STRtree(right).query(left,predicate='intersects')
        if sh.relate_pattern(left[i],right[j],'1********').any():
            raise ValueError('Protected political perimeter')
    for t,u in zip(sorted(dates),sorted(dates)[1:]):
        for mask in (1,3) if role & 1 else (3,):
            prior = before['xy'][dated(before,t,u,mask)]
            current = after['xy'][dated(after,t,u,mask)]
            if mask == 3 and role & 1 and len(prior) == len(formal) and len(current) == len(edited):
                continue
            audit_geometry(prior,current,new)
            if mask == 1:
                formal,edited = prior,current
        if not role & 1:
            formal,edited=prior,current
        f0,f1 = faces(formal),faces(edited)
        if frontier:
            for cells,chain in ((f0,old),(f1,new)):
                i,j=sh.STRtree(sh.get_rings(cells)).query(lines(chain),predicate='covered_by')
                if len(np.unique(j))!=2 or not (np.bincount(i,minlength=len(chain))==2).all():
                    raise ValueError('Expected two closed sides of the frontier')
        if len(new):
            # A bridge can have two shared ends and still fail to bound any cell.
            rings = sh.get_rings(f1)
            i,j = sh.STRtree(rings).query(lines(new),predicate='covered_by')
            if len(set(i)) != len(new) and not partition:
                if a>=bf.HISTORICAL_END and role&1 and len(old):
                    # The original unit rings close at the coast outside the source
                    # window. Publication checks both sides against their actual rings.
                    replacement(old,new)
                else:raise ValueError('New edge outside a closed face. Expand the window or reconnect')
        if len(old) and not partition:
            # A previously closed face can merge with its neighbour but must not leak out.
            inside = sh.point_on_surface(f0)
            found,_ = sh.STRtree(f1).query(inside,predicate='intersects')
            if len(set(found)) != len(f0):
                raise ValueError('Lost closed face. Expand the window or reconnect the boundary')
        stats = dict(start=stamp(t),until=stamp(u),before=len(f0),after=len(f1),points=[])
        stats['closedAreaDelta3857'] = float(sh.area(f1).sum()-sh.area(f0).sum())
        for layer,r in enumerate(witnesses if role&1 else ()):
            points = r[(r['start']<=t)&(t<r['end'])]
            g0,g1 = groups(f0,points),groups(f1,points)
            if len(new) and len(points) and len(sh.STRtree(lines(new)).query(
                    sh.points(points['xy']),predicate='intersects')[0]):
                raise ValueError('Witness on new edge')
            if not partition and set().union(*g0.values()) - set().union(*g1.values()):
                raise ValueError('Witness on an edited edge')
            if frontier and set(g0.values())!=set(g1.values()):
                raise ValueError('Frontier moved across a point')
            prior_groups = set(g0.values())
            for indices in g1.values():
                if not partition and indices not in prior_groups and (len(set(points['id'][list(indices)]))>1 or
                                                   (layer == 1 and len(indices)>1)):
                    raise ValueError(f'Conflicting ownership or administrative points on {stamp(t)}')
            stats['points'].append(len(points))
        periods.append(stats)
    return dict(remove=len(old),add=len(new),role=role,start=stamp(a),until=stamp(b),
                bounds=list(bounds),periods=periods,partition=partition,**({'frontier':True} if frontier else {}))


def load_points(layers):
    from storage.point_migration import POINT_V2,point_records
    for name in ('政权归属场','省份归属场'):
        if name not in layers:
            meta = mg.read(name+'/points.json')
            from nomos_fields import catalog,files
            path=DATA/name/'points.bin'
            db,key=catalog(path)
            if files(db)[key][0]!=meta['sha256']:raise ValueError('Point source changed')
            # The base witnesses are a contiguous prefix. Grade groups have
            # their own directory and are read only for affected owners.
            if name=='政权归属场':
                with path.open('rb') as f:
                    count=meta['baseCount']
                    rows=np.frombuffer(f.read(count*POINT_V2.itemsize),POINT_V2,count=count)
                    if (rows['level'].any() or not (rows['flags']&1).all()):
                        raise ValueError('Invalid base witness prefix')
            else:rows=point_records(meta,path.read_bytes())
            layers[name,'base']=rows
            for era,mask in [(False,rows['start'] < bf.HISTORICAL_END),
                             (True,rows['end'] > bf.HISTORICAL_END)]:
                layers[name,era] = rows[mask]
            layers[name] = meta

def context(a,b,bounds,layers):
    load_points(layers)
    w,s,e,n=bounds
    points=[]
    for name in ('政权归属场','省份归属场'):
        rows = layers[name,a >= bf.HISTORICAL_END]
        x,y = rows['xy'].T
        points.append(rows[(rows['start']<b)&(rows['end']>a)&(x>w)&(x<e)&(y>s)&(y<n)])
    # Derive protected contacts from the same dated sources used by the operator.
    # A previous version's display links are never evidence for this revision.
    from storage.boundary_partition import protected
    return points,protected(active().query(a,b,bounds,1),points,layers,a,b)


def active():
    return Draft(DATA/'边界场',mg.parent())


def stage(draft,*,jobs=None):
    if mg.parent() != draft.parent:
        raise ValueError('Parent changed')
    if draft.sealed is not None:
        return draft.sealed
    root = cache.require_staging(cache.workspace(Path(DATA).resolve())/('boundary-edit-'+uuid4().hex))
    with cache.job_lease('boundary-edit'), cache.write_space(sum(r.nbytes for r in draft.changed.values())+(32<<20)):
        folder = root/'边界场'
        meta = draft.seal(folder)
        check = Draft.staged(folder,draft)
        if jobs is not None:
            from storage.boundary_projection import verify_source
            verify_source(active(),check,jobs)
        for _,r in draft.undo_stack if jobs is None else ():
            a,b = bf.day(r['start']),bf.day(r['until'])
            before = draft.query(a,b,r['bounds'])
            after = check.query(a,b,r['bounds'])
            for t in np.unique(np.r_[a,before['start'],before['end'],after['start'],after['end']]):
                if a <= t < b:
                    def signature(rows):
                        v = rows[dated(rows,t,t+1,3)]
                        return sorted(zip(keys(v['xy']).tolist(),v['flags'].tolist()))
                    if signature(before) != signature(after):
                        raise ValueError('Candidate readback mismatch')
        if mg.parent() != draft.parent:
            raise ValueError('Parent changed')
        for name in ('政权归属场','省份归属场'):
            header = mg.read(name+'/points.json')
            if header['boundary']['edges'] != draft.meta['sha256']:
                raise ValueError('Stale point binding')
            header['boundary']['edges'] = meta['sha256']
            (root/name).mkdir()
            (root/name/'points.json').write_text(json.dumps(header,ensure_ascii=False,separators=(',',':')),encoding='utf8')
        if mg.parent() != draft.parent:
            raise ValueError('Parent changed during point rebind')
        report = dict(parent=draft.parent,source=meta['sha256'],base=draft.meta['sha256'],
                      pagesRead=sorted(draft.decoded),pagesWritten=sorted(draft.changed),
                      reused=len(draft.pages)-len(set(draft.changed).intersection(range(len(draft.pages)))),
                      edits=[r for _,r in draft.undo_stack])
        if any(r.get('partition') for r in report['edits']):
            from storage.boundary_partition import stage_points
            stage_points(root,check,report,draft.point_layers)
        (root/'verified-source.json').write_text(json.dumps(report,ensure_ascii=False),encoding='utf8')
    draft.sealed = dict(folder=str(root),**report)
    return draft.sealed


def command(draft,op):
    if draft.parent != mg.parent():
        raise ValueError('Changed catalog. Reopen the draft')
    kind = op['action']
    if kind == 'reassign':
        from storage.boundary_partition import stage_reassignment
        return stage_reassignment(draft,op)
    if kind == 'undo':
        draft.undo()
        return dict(depth=len(draft.undo_stack))
    if kind == 'stage':
        return stage(draft)
    a,b = bf.day(op['start']),bf.day(op['until'])
    bounds = op['bounds']
    if kind in ('replace','frontier','split','merge','dissolve'):
        if op['source'] != draft.meta['sha256'] or op['parent'] != draft.parent:
            raise ValueError('Stale source')
        inputs = context(a,b,bounds,draft.point_layers)
        if any(draft.point_layers[name]['boundary']['edges'] != draft.meta['sha256']
               for name in ('政权归属场','省份归属场')):
            raise ValueError('Point source and boundary disagree')
        if kind=='frontier':
            return draft.replace(a,b,1,op['remove'],op['add'],bounds,*inputs,frontier=True)
        if kind=='dissolve':
            intent=dict(action=kind,level=op['level'],iso=op['iso'],groups=op['groups'],retain=op.get('retain',[]))
            return draft.replace(a,b,1,op['remove'],op['add'],bounds,*inputs,partition=intent)
        if kind!='replace':
            intent=dict(action=kind,level=op['level'],point=op['point'],other=op['other'])
            remove,add=([],op['add']) if kind=='split' else (op['remove'],[])
            return draft.replace(a,b,1,remove,add,bounds,*inputs,partition=intent)
        return draft.replace(a,b,op['role'],op['remove'],op['add'],bounds,*inputs)
    if kind not in ('pick','query','arc'):
        raise ValueError('Unknown boundary action')
    rows = draft.query(a,b,bounds)
    if kind == 'arc':
        rows = rows[dated(rows,a,a+1,3)]
        path = arc(chains(rows['xy']),op['first'],op['last'],op.get('via'))
        rows = rows[np.isin(keys(rows['xy']),keys(segments(path)))]
    if kind == 'pick':
        rows = trace(rows[dated(rows,a,a+1,3)],op['point'],op['radius'],op.get('chain',True))
    return dict(parent=draft.parent,source=draft.meta['sha256'],read=sorted(draft.decoded),
                records=[dict(xy=r['xy'].tolist(),start=stamp(r['start']),until=stamp(r['end']),
                              role=int(r['flags'])) for r in rows])


def main():
    if sys.argv[1:] in (['-h'],['--help']):
        print('Boundary v2 JSON lines on stdin: query, pick, arc, replace, frontier, split, merge, dissolve, reassign (stage point changes), undo, stage. EPSG:3857.')
        return
    draft = active()
    for line in sys.stdin:
        try:
            result = command(draft,json.loads(line))
        except (ValueError,KeyError,IndexError,TypeError) as exc:
            result = dict(error=str(exc))
        print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
