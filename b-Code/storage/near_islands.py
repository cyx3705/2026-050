"""DATA-095. Delete whole small ocean rings within reach of an original large shore."""
from pathlib import Path
import json
import struct
import numpy as np
from storage.field_sources import DATA, BUILD, cache, logical_keys
from storage import boundary_field as boundary
from storage.point_names import encode, PROVINCE, MEMBERSHIP, COMPOSITION
from storage.modern_gaps import parent, read, R

EARTH = 6371.00718  # authalic sphere, km
SMALL, LARGE, LIMIT = 10., 500., 100.
U32 = struct.Struct('<I')


def index(raw):
    """Offsets of closed EPSG:3857 rings. Preserve original serialization."""
    count, = U32.unpack_from(raw)
    offsets = np.empty(count+1,'i8')
    pos = 4
    for i in range(count):
        offsets[i] = pos
        n, = U32.unpack_from(raw,pos)
        end = pos+4+16*n
        if n<4 or raw[pos+4:pos+20]!=raw[end-16:end]:
            raise ValueError('Open ocean ring')
        pos = end
    offsets[-1] = pos
    if pos!=len(raw):
        raise ValueError('Invalid exterior length')
    return offsets


def ring(raw, offsets, i):
    pos = int(offsets[i])
    return np.frombuffer(raw,'<f8',2*U32.unpack_from(raw,pos)[0],pos+4).reshape(-1,2)


def integral(points):
    # Exact integral of -sin(latitude) d(longitude) along straight Mercator edges.
    x,y = points.T
    m = np.tanh((y[1:]+y[:-1])/(2*R))
    dy = np.diff(y)/(2*R)
    use = abs(dy)>1e-6
    m[use] = np.arctanh(m[use]*np.tanh(dy[use]))/dy[use]
    return np.dot(x[:-1]-x[1:],m)*(EARTH**2/R)


def inspect(raw, offsets):
    rows = np.empty((len(offsets)-1,7))
    # Batch small rings, bound transient memory even for continental shores.
    i = 0
    while i<len(rows):
        end = max(i+1,min(len(rows),np.searchsorted(offsets,offsets[i]+8000000)-1))
        if end==i+1:
            xy = ring(raw,offsets,i)
            total = sum(integral(xy[k:k+400001]) for k in range(0,len(xy)-1,400000))
            rows[i] = [total,*xy[0],*xy.min(0),*xy.max(0)]
        else:
            parts = [ring(raw,offsets,j) for j in range(i,end)]
            xy = np.concatenate(parts)
            starts = np.r_[0,np.cumsum([len(p) for p in parts])[:-1]]
            x,y = xy.T
            m = np.tanh((y[1:]+y[:-1])/(2*R))
            dy = np.diff(y)/(2*R)
            use = abs(dy)>1e-6
            m[use] = np.arctanh(m[use]*np.tanh(dy[use]))/dy[use]
            terms = np.r_[(x[:-1]-x[1:])*m,0.]
            terms[starts[1:]-1] = 0.
            rows[i:end,0] = np.add.reduceat(terms,starts)*(EARTH**2/R)
            rows[i:end,1:3] = xy[starts]
            rows[i:end,3:5] = np.minimum.reduceat(xy,starts,axis=0)
            rows[i:end,5:] = np.maximum.reduceat(xy,starts,axis=0)
        i = end
    return rows


def inventory(work):
    cache.require_workspace(work)
    work.mkdir(parents=True)
    rev = parent()
    meta = read('边界场/field.json')
    raw = boundary.read_exterior(DATA/'边界场',meta)
    offsets = index(raw)
    rows = inspect(raw, offsets)
    if parent()!=rev or not np.isfinite(rows).all():
        raise ValueError('Unstable inventory')
    np.save(work/'rings.npy',rows)
    (work/'parent').write_text(rev,encoding='ascii')
    (work/'source.json').write_bytes(encode(meta['exterior']))
    print('Inventory',len(rows),'rings',flush=True)

def globe(xy):
    # Euclidean chord distance handles longitude wrap and polar coasts.
    x,y = xy.T/R
    c = EARTH/np.cosh(y)
    return np.column_stack((c*np.cos(x),c*np.sin(x),EARTH*np.tanh(y)))


CHORD = 2*EARTH*np.sin(LIMIT/(2*EARTH))


def ocean_candidates(raw, offsets, rows, *, limit=SMALL):
    """Water holes and islands inside inland seas never qualify."""
    import shapely as sh
    ids = (rows[:,0]>0)&(rows[:,0]<limit)
    for i in np.flatnonzero(rows[:,0]<0):
        box = rows[i,3:]
        p = np.flatnonzero(ids & (rows[:,3]<=box[2]) & (rows[:,4]<=box[3])
                           & (rows[:,5]>=box[0]) & (rows[:,6]>=box[1]))
        if len(p):
            hole = sh.Polygon(ring(raw,offsets,i))
            sh.prepare(hole)
            ids[p[sh.intersects_xy(hole,*rows[p,1:3].T)]] = False
            # A negative cutout touching the island would invert if orphaned.
            for j in p[(rows[p,3]<=box[0])&(rows[p,4]<=box[1])
                       &(rows[p,5]>=box[2])&(rows[p,6]>=box[3])]:
                if sh.intersects(hole,sh.Polygon(ring(raw,offsets,j))):
                    ids[j] = False
    return np.flatnonzero(ids)


def shores(raw, offsets, rows):
    # Break coasts into short runs. The path length in Mercator is an
    # upper bound for surface distance. Bucket by run length for tight queries.
    for i in np.flatnonzero(rows[:,0]>=LARGE):
        p = ring(raw,offsets,i)
        for s in range(0,len(p)-1,480000):
            q = p[s:s+480001]
            delta = np.diff(q,axis=0)
            artificial = ((abs(abs(q[:-1,0])-np.pi*R)<1e-4)&(delta[:,0]==0)) | (
                (q[:-1,1]<-7e7)&(q[1:,1]<-7e7))
            for a,b in np.flatnonzero(np.diff(np.r_[False,~artificial,False])).reshape(-1,2):
                lengths = np.hypot(*delta[a:b].T)
                cuts = np.unique(np.r_[0, np.arange(48,b-a,48), np.flatnonzero(lengths>1500),
                                       np.flatnonzero(lengths>1500)+1, b-a])
                starts = a+cuts[:-1]
                yield (q[starts], np.add.reduceat(lengths,cuts[:-1])/1000,
                       np.column_stack((np.full(len(starts),i),s+starts,np.diff(cuts))))


def close_runs(island, runs):
    """Refine both polylines until a witness or a strict separation is proved."""
    from scipy.spatial import cKDTree
    a = island[:-1]
    b = island[1:]
    c = np.concatenate([r[:-1] for r in runs])
    d = np.concatenate([r[1:] for r in runs])
    for _ in range(32):
        # One endpoint is always within half the segment length. Refine
        # only intervals that could straddle the threshold.
        da = np.hypot(*(a-b).T)/2000
        dc = np.hypot(*(c-d).T)/2000
        ta = cKDTree(globe(np.vstack((a,b))))
        tc = cKDTree(globe(np.vstack((c,d))))
        ac = tc.query(ta.data)[0].reshape(2,-1).min(0)
        if ac.min()<=CHORD:
            return True
        ka = ac<=CHORD+da+dc.max()
        if not ka.any():
            return False
        ca = ta.query(tc.data)[0].reshape(2,-1).min(0)
        kc = ca<=CHORD+dc+da.max()
        if not kc.any():
            return False
        def refine(x,y,keep):
            x,y = x[keep], y[keep]
            mid = (x+y)/2
            return np.vstack((x,mid)),np.vstack((mid,y))
        if da.max()>=dc.max():
            a,b = refine(a,b,ka)
            c,d = c[kc],d[kc]
        else:
            c,d = refine(c,d,kc)
            a,b = a[ka],b[ka]
    raise ValueError('Unresolved shore distance')


def joined_areas(raw,offsets,rows):
    """Join paired world-seam intervals before testing either area threshold."""
    half = np.pi*R
    left,right = [],[]
    for i in np.flatnonzero((abs(rows[:,3]+half)<1e-4)|(abs(rows[:,5]-half)<1e-4)):
        p = ring(raw,offsets,i)
        for sign,bank in ((-1,left),(1,right)):
            at = abs(p[:,0]-sign*half)<1e-4
            for j in np.flatnonzero(at[:-1]&at[1:]):
                bank.append((i,*sorted(p[j:j+2,1])))
    groups = {}
    for i,a,b in left:
        for j,c,d in right:
            if i!=j and min(b,d)>max(a,c)+1e-6:
                group = groups.get(i,{i})|groups.get(j,{j})
                for k in group:
                    groups[k] = group
    parts = sorted(set(tuple(sorted(g)) for g in groups.values()))
    result = rows.copy()
    for group in parts:
        result[list(group),0] = rows[list(group),0].sum()
    return result,parts


def select(raw,offsets,rows, *, limit=SMALL):
    from scipy.spatial import cKDTree
    rows,parts = joined_areas(raw,offsets,rows)
    candidates = ocean_candidates(raw,offsets,rows,limit=limit)
    pieces = list(shores(raw,offsets,rows))
    xyz, radius, runs = (np.concatenate(v) for v in zip(*pieces))
    xyz = globe(xyz)
    pts = globe(rows[candidates,1:3])
    diameter = np.hypot(*(rows[candidates,5:]-rows[candidates,3:5]).T)/1000
    remove = np.zeros(len(rows),bool)
    # A shore vertex pair is a sufficient positive test, never a veto.
    dist = cKDTree(xyz).query(pts,workers=4,distance_upper_bound=CHORD+1e-8)[0]
    remove[candidates[dist<=CHORD]]=True
    todo = np.flatnonzero(dist>CHORD)
    print('Small ocean rings',len(candidates),'vertex hits',int(remove.sum()),flush=True)
    groups = np.ceil(np.log2(np.maximum(1.,radius))).astype(int)
    for power in np.unique(groups):
        idx = np.flatnonzero(groups==power)
        tree = cKDTree(xyz[idx])
        todo = todo[~remove[candidates[todo]]]
        hits = tree.query_ball_point(pts[todo],CHORD+diameter[todo]+radius[idx].max(),workers=4)
        for j,near in zip(todo,hits):
            if not near:
                continue
            k = idx[near]
            k = k[np.linalg.norm(xyz[k]-pts[j],axis=1)<=CHORD+diameter[j]+radius[k]]
            if len(k):
                i = candidates[j]
                lines = [ring(raw,offsets,u)[v:v+n+1] for u,v,n in runs[k]]
                remove[i] = close_runs(ring(raw,offsets,i),lines)
    for group in parts:
        remove[list(group)] = remove[list(group)].any()
    return remove


def load(work):
    cache.require_workspace(work)
    if parent()!=(work/'parent').read_text('ascii'):
        raise ValueError('Source revision changed')
    meta = read('边界场/field.json')
    if meta['exterior']!=json.loads((work/'source.json').read_bytes()):
        raise ValueError('Source coastline changed')
    raw = boundary.read_exterior(DATA/'边界场',meta)
    return raw,index(raw),np.load(work/'rings.npy')


def plan(work, *, limit=SMALL):
    raw,offsets,rows = load(work)
    remove = select(raw,offsets,rows,limit=limit)
    np.save(work/'near.npy',remove)
    print('Selected',int(remove.sum()),'area km2',rows[remove,0].sum(),flush=True)


class Deleted:
    """Spatial lookup over original ocean rings, independent of ownership."""
    def __init__(self,work,selection='remove'):
        import shapely as sh
        self.raw,self.offsets,self.rows = load(work)
        self.drop = np.load(work/(selection+'.npy'))
        self.ids = np.flatnonzero(self.drop)
        self.tree = sh.STRtree(sh.box(*self.rows[self.ids,3:].T))

    def hits(self,xy,protect=None,*,labels=False):
        import shapely as sh
        out = np.zeros(len(xy),'<i4' if labels else bool)
        for start in range(0,len(xy),100000):
            p = xy[start:start+100000]
            a,b = self.tree.query(sh.points(p))
            if len(a):
                ids,k = np.unique(self.ids[b],return_inverse=True)
                for z in range(0,len(ids),8000):
                    selected = (k>=z)&(k<z+8000)
                    geom = [ring(self.raw,self.offsets,i) for i in ids[z:z+8000]]
                    polys = sh.polygons(sh.linearrings(np.concatenate(geom),
                                      indices=np.repeat(np.arange(len(geom)),list(map(len,geom)))))
                    sh.prepare(polys)
                    hits = sh.intersects_xy(polys[k[selected]-z],*p[a[selected]].T)
                    out[start+a[selected][hits]] = ids[k[selected][hits]]+1 if labels else True
                    if protect is not None:
                        protect[ids[k[selected][hits]]] = True
        return out


def protect_assigned(work):
    from storage.modern_gaps import calendar,states
    from storage.point_migration import POINT
    from cache_jobs import read_job
    prior = cache.require_workspace(Path(BUILD)/'modern-gaps-02')
    receipt = read_job(cache.require_staging(prior.with_name(prior.name+'-candidate')))
    if receipt['status']!='promoted' or receipt['rev']!=parent():
        raise ValueError('Expected the second confirmed ownership snapshot')
    graph = prior/'topology'
    mask = Deleted(work,'near')
    protected = np.zeros_like(mask.drop)
    # Protect the entire island even when only a subregion is assigned,
    # or its owner point lives on a different member of the province.
    seeds = np.fromfile(graph/'seeds.bin','<f8').reshape(-1,2)
    dated = states(graph,'states.bin',calendar())
    assigned = np.zeros(len(seeds),bool)
    for day in dated:
        assigned |= day[:,2]!=0
    mask.hits(seeds[assigned],protected)
    modern = int(protected.sum())
    members = np.frombuffer((DATA/MEMBERSHIP.replace('.json','.bin')).read_bytes(),POINT)
    mask.hits(np.unique(members['xy'],axis=0),protected)
    _,parts = joined_areas(mask.raw,mask.offsets,mask.rows)
    for group in parts:
        protected[list(group)] = protected[list(group)].any()
    remove = mask.drop&~protected
    np.save(work/'remove.npy',remove)
    print('Modern protected',modern,'all epochs',int(protected.sum()),
          'remove',int(remove.sum()),'area',mask.rows[remove,0].sum(),flush=True)


def clean(work,*,expanded=False):
    from storage.field_store import filehash
    from storage.point_migration import POINT
    from storage.modern_gaps import START
    mask = Deleted(work)
    release = work/'release'
    folder = release/'边界场'
    folder.mkdir(parents=True,exist_ok=True)
    meta = read('边界场/field.json')
    face = meta['exterior']
    old = dict(edges=meta['sha256'],exterior=face['sha256'])
    ids = np.flatnonzero(~mask.drop)
    with (folder/'exterior.bin').open('wb') as f:
        f.write(U32.pack(len(ids)))
        for i in ids:
            f.write(memoryview(mask.raw)[mask.offsets[i]:mask.offsets[i+1]])
    face.update(components=len(ids),size=(folder/'exterior.bin').stat().st_size,
                segments=int(((np.diff(mask.offsets)[ids]-4)//16-1).sum()),
                sha256=filehash(folder/'exterior.bin'))
    pages = []
    counts = dict(historical=0,modern=0)
    dropped = dict(historical=0,modern=0)
    with (DATA/'边界场/edges.bin').open('rb') as src, (folder/'edges.bin').open('wb') as dst:
        for page in meta['pages']:
            if src.tell()!=page['offset']:
                raise ValueError('Non-contiguous source')
            blob = src.read(page['size'])
            xy,ends,times = boundary.verify_page(blob,page)
            epoch = 'modern' if page['start']>=START else 'historical'
            if epoch=='historical' and page['end']>START:
                raise ValueError('Mixed epochs')
            cut = mask.hits((xy[:,:2]+xy[:,2:])*.5)
            if cut.any():
                dropped[epoch] += int(cut.sum())
                if cut.all():
                    continue
                n = np.diff(np.r_[0,ends])
                blob,page = boundary.packed_page(xy[~cut],np.cumsum(n[~cut],dtype='<u4'),
                                                 times[np.repeat(~cut,n)])
            counts[epoch] += page['count']
            pages.append(dict(page,offset=dst.tell()))
            dst.write(blob)
    if dropped['historical']:
        raise ValueError('Historical boundary affected')
    from storage.coastal_territories import LIMIT as expanded_limit
    stats = dict(source=old,smallBelowKm2=expanded_limit if expanded else SMALL,largeAtLeastKm2=LARGE,maxKm=LIMIT,
                 preserveAssigned=not expanded,
                 removed=int(mask.drop.sum()),km2=float(mask.rows[mask.drop,0].sum()),removedEdges=dropped)
    if expanded:
        stats.update(preserveLastTerritory=True,previous=meta['islandCleanup'])
    meta.update(pages=pages,count=sum(counts.values()),counts=counts,
                periods=sum(p['periods'] for p in pages),sha256=filehash(folder/'edges.bin'),
                islandCleanup=stats)
    print('Filtered',stats,flush=True)
    (folder/'field.json').write_bytes(encode(meta))
    for key in (PROVINCE,MEMBERSHIP):
        desc = read(key)
        if desc['boundary']!=old:
            raise ValueError('Point source mismatch')
        binary = key.replace('.json','.bin')
        src = np.frombuffer((DATA/binary).read_bytes(),POINT)
        xy,inv = np.unique(src['xy'],axis=0,return_inverse=True)
        cut = mask.hits(xy)[inv]
        if ((not expanded and key==MEMBERSHIP and cut.any()) or
                (key==PROVINCE and np.any(cut&(src['start']<START)))):
            raise ValueError('Political witness in removal set')
        print(key,'removed points by epoch',int(sum(cut&(src['start']<START))),
              int(sum(cut&(src['start']>=START))),flush=True)
        target = release/binary
        target.parent.mkdir(parents=True,exist_ok=True)
        src[~cut].tofile(target)
        desc.update(count=int((~cut).sum()),sha256=filehash(target),
                    boundary=dict(edges=meta['sha256'],exterior=face['sha256']))
        (release/key).write_bytes(encode(desc))
    boundary.verify(folder)


def modern(work,*,expanded=False):
    """Reduce the certified graph to surviving components, keeping witness IDs."""
    from storage.modern_gaps import calendar,states,replay
    from storage.point_migration import POINT
    from cache_jobs import read_job
    import shutil
    if expanded:
        from storage.coastal_territories import previous,verify_sources
        verify_sources(work)
        old = previous()
    else:
        old = cache.require_workspace(Path(BUILD)/'modern-gaps-02')
        receipt = read_job(cache.require_staging(old.with_name(old.name+'-candidate')))
        if (receipt['status']!='promoted' or receipt['rev']!=parent()
                or receipt['rev']!=(work/'parent').read_text('ascii')):
            raise ValueError('Graph and live data have diverged')
    src = old/'topology'
    g = work/'topology'
    g.mkdir(exist_ok=True)
    dates = calendar()
    mask = Deleted(work)
    seeds = np.fromfile(src/'seeds.bin','<f8').reshape(-1,2)
    land = np.fromfile(src/'estimated.bin','i1')==1
    cut = mask.hits(seeds)&land
    del mask
    adj = np.fromfile(src/'adj.bin','<i4').reshape(-1,5)
    if np.any(cut[adj[:,0]]!=cut[adj[:,1]]):
        raise ValueError('Cut crosses a land border')
    ids = np.flatnonzero(~cut)
    lookup = np.zeros(len(land),'<u4')
    lookup[ids] = np.arange(len(ids))
    adj = adj[~cut[adj[:,0]]]
    adj[:,:2] = lookup[adj[:,:2]]
    adj.tofile(g/'adj.bin')
    land[ids].astype('i1').tofile(g/'estimated.bin')
    seeds[ids].tofile(g/'seeds.bin')
    np.fromfile(src/'scores.bin','<f8')[ids].tofile(g/'scores.bin')
    dates.tofile(g/'dates.bin')
    ids.tofile(g/'survivors.bin')
    before = states(src,'states.bin',dates)
    points = [np.fromfile(work/'release'/key.replace('.json','.bin'),POINT)
              for key in (PROVINCE,MEMBERSHIP)]
    points = [p[p['start']>=dates[0]] for p in points]
    replay(g,dates,points,g/'states.bin')
    after = states(g,'states.bin',dates)
    for x,y in zip(before,after,strict=True):
        if not expanded and x[cut,2].any():
            raise ValueError('Assigned island in removal set')
        if not np.array_equal(x[ids,1:],y[:,1:]):
            raise ValueError('Removed an anchor of a surviving unit')
    print('Verified surviving points',len(ids),'dates',len(dates)-1,flush=True)
    sides = np.memmap(src/'sides.bin',mode='r',dtype='<u4').reshape(-1,2)
    links = np.memmap(src/'links.bin',mode='r',dtype='<u4').reshape(-1,2)
    with (g/'sides.bin').open('wb') as sf,(g/'links.bin').open('wb') as lf:
        for start in range(0,len(sides),500000):
            side = sides[start:start+500000]
            keep = ~cut[side].any(1)
            if (land[side[~keep]]&~cut[side[~keep]]).any():
                raise ValueError('Deleted ring shares a segment with retained land')
            lookup[side[keep]].tofile(sf)
            links[start:start+len(side)][keep].tofile(lf)
    shutil.copyfile(src/'nodes.bin',g/'nodes.bin')
    print('Retained links',(g/'links.bin').stat().st_size//8,flush=True)


def project(work):
    from storage.gap_projection import project as generate
    owners = {p['pointId']:p['id'] for p in read(MEMBERSHIP)['polities']}
    generate(work,['']+[owners[k] for k in range(1,len(owners)+1)])


def compare(work):
    """Require the full timeline to retain its polygons and all membership points."""
    from storage.field_store import filehash
    release = work/'release'
    stats = json.loads((release/'边界场/field.json').read_bytes())['islandCleanup']
    if stats.get('preserveLastTerritory'):
        from storage.coastal_territories import compare as compare_territories
        return compare_territories(work)
    old = read(COMPOSITION)
    current = json.loads((release/COMPOSITION).read_bytes())
    if old['periods']!=current['periods']:
        raise ValueError('Political calendar changed')
    for name in (MEMBERSHIP.replace('.json','.bin'),'内点政权场/shapes.bin'):
        if filehash(release/name)!=logical_keys(old['inputs'])[name]:
            raise ValueError('Political geometry or points changed: '+name)
    if old['history']['records']!=current['history']['records']:
        raise ValueError('Political record changed')
    print('Identical ownership',len(old['periods']),'periods',len(old['history']['records']),'records',flush=True)


def candidate(work):
    from storage.gap_candidate import build
    from storage import compile_display
    from storage.field_store import reader
    from contextlib import closing
    from storage import field_store as fs
    fs.check_pack_only(Path(DATA))
    compare(work)
    report = build(work)
    stage = cache.require_staging(work.with_name(work.name+'-candidate'))
    print('Candidate',report['rev'],flush=True)
    with closing(reader(stage)) as db:
        compile_display.build(db,compile_display.COAST,False,root=stage)
        compile_display.build(db,compile_display.POLITY,False,root=stage)
        compile_display.build(db,'global',False,boundary_root=stage)
        for product in compile_display.TOPOLOGY:
            compile_display.build(db,product,False,root=stage if product!='city-index-v1' else Path(DATA))


def verify(work):
    from contextlib import closing
    from cache_jobs import read_job
    from storage import compile_display, field_store as fs, pack_gc
    stage = cache.require_staging(work.with_name(work.name+'-candidate'))
    receipt = read_job(stage)
    root = Path(DATA).resolve()
    promoted = receipt['status']=='promoted'
    if (receipt['parent']!=(work/'parent').read_text('ascii')
            or receipt['candidate']!=pack_gc.state(stage)):
        raise ValueError('Staged file signature changed')
    if promoted:
        if parent()!=receipt['rev'] or any(fs.filehash(root/k)!=v for k,v in receipt['digests'].items()):
            raise ValueError('Active release differs from verified files')
    elif (receipt['status']!='finished' or parent()!=receipt['parent']
          or receipt['source']!=pack_gc.state(root)):
        raise ValueError('Stale candidate')
    with closing(fs.reader(stage)) as db:
        release = work/'release'
        for path in release.rglob('*'):
            if not path.is_file():
                continue
            key = path.relative_to(release).as_posix()
            if fs.stored(db,key)!=fs.filehash(path):
                raise ValueError('Payload mismatch '+key)
        plan = json.loads((release/COMPOSITION).read_bytes())
        if any(fs.stored(db,k)!=v for k,v in plan['inputs'].items()):
            raise ValueError('Stale projections')
        compile_display.build(db,compile_display.COAST,True,root=stage)
        compile_display.build(db,compile_display.POLITY,True,root=stage)
        compile_display.build(db,'global',True,boundary_root=stage)
        for product in compile_display.TOPOLOGY:
            compile_display.build(db,product,True,root=stage)
    compare(work)
    meta = json.loads((release/'边界场/field.json').read_bytes())
    mask = np.load(work/'remove.npy')
    rows = np.load(work/'rings.npy')
    near = np.load(work/'near.npy')
    from storage.coastal_territories import LIMIT as expanded_limit
    limit = expanded_limit if meta['islandCleanup'].get('preserveLastTerritory') else SMALL
    if (not mask.any() or (mask&~near).any() or (rows[mask,0]>=limit).any()
            or (rows[mask,0]<=0).any() or meta['exterior']['components']!=(~mask).sum()
            or meta['islandCleanup']['removed']!=mask.sum()):
        raise ValueError('Island selection mismatch')
    if not promoted:
        raw,offsets,_ = load(work)
        with (release/'边界场/exterior.bin').open('rb') as f:
            if U32.unpack(f.read(4))[0]!=(~mask).sum():
                raise ValueError('Ring count mismatch')
            for i in np.flatnonzero(~mask):
                a,b = offsets[i:i+2]
                if f.read(b-a)!=memoryview(raw)[a:b]:
                    raise ValueError('Changed retained shore')
            if f.read(1):
                raise ValueError('Unexpected extra coastline')
    print('Verified',receipt['rev'],'removed',int(mask.sum()),'protected',int((near&~mask).sum()),flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true')
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--activate',action='store_true')
    parser.add_argument('--expanded',action='store_true')
    parser.add_argument('--job')
    args = parser.parse_args()
    if not args.job:
        args.job = 'near-islands-02' if args.expanded else 'near-islands-01'
    if not args.job.startswith('near-islands-') or not args.job.removeprefix('near-islands-').isdigit():
        raise ValueError('Expected near-islands- followed by a job number')
    work = cache.require_workspace(Path(BUILD)/args.job)
    stage = work.with_name(work.name+'-candidate')
    if args.prepare:
        if work.exists() or stage.exists():
            raise FileExistsError('Use a fresh job')
        inventory(work)
        if args.expanded:
            from storage import coastal_territories as territories
            plan(work,limit=territories.LIMIT)
            territories.protect(work)
            clean(work,expanded=True)
            modern(work,expanded=True)
            territories.project(work)
        else:
            plan(work)
            protect_assigned(work)
            clean(work)
            modern(work)
            project(work)
        candidate(work)
    verify(work)
    if args.activate:
        from storage.migrate_point_names import activate
        activate(Path(DATA).resolve(),stage,include_boundary=True)


if __name__=='__main__':
    main()
