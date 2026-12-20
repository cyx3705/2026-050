"""DATA-078. Extract date-qualified undirected edges from the active source catalogs."""
import argparse
import base64
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import struct
from time import perf_counter

import numpy as np

from storage.field_store import DATA, chunks, hash_bytes, reader

COAST = '海岸场/water-coast.bin'
ADMIN = '区域场/region-field.json'
PERIMETER = '政权场/region-perimeters.json'
HISTORY = '政权场/history-regions.json'
FRONTIERS = '政权场/westward-frontiers.json'
TREATIES = '区域场/treaty-history-CAN.json'
RAW = np.dtype([('xy','<f8',4), ('start','<i4'), ('end','<i4')])
# Proleptic Gregorian days from 1970-01-01, matching fieldDay, including year zero.
MIN_DAY = -719528
MAX_DAY = 2932897  # 10000-01-01
COAST_TAG = -2147483648


def day(text):
    value = np.datetime64(text,'D')
    if str(value)!=text or not MIN_DAY<=int(value.astype(int))<=MAX_DAY:
        raise ValueError(f'Invalid field day {text}')
    return int(value.astype(int))


def interval(row, bounds=(MIN_DAY,MAX_DAY)):
    start,end = bounds
    if 'fromYear' in row:
        start = max(start,day(f"{row['fromYear']:04d}-01-01"))
        end = min(end,day(f"{row['toYear']+1:04d}-01-01"))
    for key in ('fromDate','start','first'):
        if isinstance(row.get(key),str):
            start = max(start,day(row[key]))
    for key in ('untilDate','until'):
        if row.get(key):
            end = min(end,day(row[key]))
    return start,end


def merged(spans):
    result = []
    for a,b in sorted(spans):
        if b<=a:
            continue
        if result and a<=result[-1][1]:
            result[-1] = (result[-1][0],max(result[-1][1],b))
        else:
            result.append((a,b))
    return result


def subtract(span, gaps):
    a,b = span
    for lo,hi in merged(gaps):
        if a<min(lo,b):
            yield a,min(lo,b)
        a = max(a,hi)
    if a<b:
        yield a,b


def history_periods(meta):
    # Match HistoricalRegions.selectRecords. Resolve alternate versions BEFORE
    # discarding names, including a temporary supersession inside a longer reign.
    groups = defaultdict(list)
    for i,r in enumerate(meta['records']):
        label = meta['polities'][r['polityIndex']]['id']
        wrapper = label.startswith('(') and label.endswith(')')
        groups[label[1:-1] if wrapper else label].append(
            (wrapper,r['toYear']-r['fromYear'],-r['area'],i))
    shapes = defaultdict(list)
    for group in groups.values():
        taken = []
        for *_,i in sorted(group):
            r = meta['records'][i]
            span = interval(r)
            if span[0]>=span[1]:
                raise ValueError('Empty atlas range')
            shapes[(r['byteOffset'],r['byteLength'])].extend(subtract(span,taken))
            taken = merged([*taken,span])
    for (offset,size),spans in sorted(shapes.items()):
        if spans:
            yield offset,size,merged(spans)


def ring_edges(points, sizes):
    if not len(sizes) or sizes.min()<3 or int(sizes.sum())!=len(points):
        raise ValueError('Invalid rings')
    ends = np.cumsum(sizes,dtype=np.int64)
    edges = np.empty((len(points),4),'<f8')
    edges[:,:2] = points
    edges[:-1,2:] = points[1:]
    edges[ends-1,2:] = points[ends-sizes]
    return edges


def ring_perimeters(points,sizes):
    """Cancel full and partial reversals only inside the same cyclic ring."""
    edges = ring_edges(points,sizes)
    ends = np.cumsum(sizes,dtype=np.int64)
    while len(edges):
        # A repeated vertex is a zero edge. Removing it preserves both
        # neighbouring endpoints, including at the first/last vertex.
        live = (edges[:,0]!=edges[:,2]) | (edges[:,1]!=edges[:,3])
        if not live.all():
            ends = np.cumsum(live)[ends-1]
            edges = edges[live]
            if not len(edges):
                break
            ends = np.unique(ends[ends>0])
        prev = np.arange(-1,len(edges)-1)
        prev[np.r_[0,ends[:-1]]] = ends-1
        dx = edges[:,2]-edges[:,0]
        dy = edges[:,3]-edges[:,1]
        ux,uy = dx[prev],dy[prev]
        # Exact collinearity plus opposite direction. No angle or distance
        # threshold; retain forward collinear junctions and narrow wedges.
        back = (ux*dy==uy*dx) & ((ux*dx+uy*dy)<0)
        if not back.any():
            break
        # Skip the turning vertex. A run of adjacent reversals lies on
        # the same line. A ring with <3 remaining vertices encloses no area.
        starts = np.r_[0,ends[:-1]]
        keep = ~back
        count = np.add.reduceat(keep,starts)
        if np.any(count<3):
            keep &= np.repeat(count>=3,ends-starts)
        sizes = count[count>=3]
        if not len(sizes):
            return edges[:0]
        edges = ring_edges(edges[keep,:2],sizes)
        ends = np.cumsum(sizes)
    return edges


def atlas_edges(data):
    pos = 36+24*struct.unpack_from('<I',data,32)[0]
    rings,n = struct.unpack_from('<II',data,pos)
    if pos+8+4*rings+8*n!=len(data):
        raise ValueError('Invalid NMHR record length')
    counts = np.frombuffer(data,'<u4',rings,pos+8)
    xy = np.frombuffer(data,'<f4',2*n,pos+8+4*rings).reshape(-1,2)
    return ring_perimeters(xy,counts)


def canonical(edges):
    xy = np.asarray(edges,dtype='<f8').reshape(-1,4).copy()
    if not np.isfinite(xy).all():
        raise ValueError('Nonfinite boundary')
    xy[xy==0] = 0.0
    backward = (xy[:,0]>xy[:,2]) | ((xy[:,0]==xy[:,2]) & (xy[:,1]>xy[:,3]))
    xy[backward] = xy[backward][:,[2,3,0,1]]
    return xy[(xy[:,0]!=xy[:,2]) | (xy[:,1]!=xy[:,3])]


def outline(triangles):
    # Pair only WITHIN a single span. Cancelling across neighboring polygons
    # would erase the very shared border we need to preserve.
    triangles = triangles.reshape(-1,3,2)
    edges = canonical(triangles[:,[0,1,1,2,2,0],:].reshape(-1,4))
    _,index,count = np.unique(edges.view('V32').ravel(),return_counts=True,return_index=True)
    return edges[index[count%2==1]]


def coast_edges(raw):
    count, = struct.unpack_from('<I',raw)
    pos = 4
    rings = []
    for _ in range(count):
        n, = struct.unpack_from('<I',raw,pos)
        xy = np.frombuffer(raw,'<f8',2*n,pos+4).reshape(-1,2)
        pos += 4+16*n
        if n>=3:
            rings.append(xy)
    if pos!=len(raw):
        raise ValueError('Damaged coast')
    return ring_edges(np.vstack(rings),np.array(list(map(len,rings))))


def geo_edges(geo):
    kind = geo['type']
    if kind=='Point':
        return
    paths = geo['coordinates']
    if kind=='MultiPolygon':
        paths = [r for p in paths for r in p]
    elif kind=='LineString':
        paths = [paths]
    elif kind not in ('Polygon','MultiLineString'):
        raise ValueError(kind)
    for path in paths:
        lon,lat = np.radians(np.asarray(path)[:,:2]).T
        xy = np.column_stack((lon,np.arcsinh(np.tan(lat))))*6378137
        if kind.endswith('Polygon') and not np.array_equal(xy[0],xy[-1]):
            xy = np.vstack((xy,xy[0]))
        yield np.column_stack((xy[:-1],xy[1:]))


class Spool:
    """External spatial partition. RAM is bounded by a batch or one partition."""
    def __init__(self,folder):
        self.folder = folder
        self.pending = []
        self.size = 0
        self.stats = Counter()

    def add(self,edges,spans,kind):
        if not len(edges) or not spans:
            return
        for a,b in spans:
            if a>=b:
                raise ValueError((a,b,kind))
            raw = np.empty(len(edges),RAW)
            raw['xy'],raw['start'],raw['end'] = edges,a,b
            self.pending.append(raw)
            self.stats[kind] += len(edges)
            self.size += len(edges)
            if self.size>=1500000:
                self.flush()

    def flush(self):
        if self.pending:
            data = np.concatenate(self.pending)
            self.pending.clear()
            self.size = 0
            self.write(data)

    def write(self,data):
        xy = data['xy']
        # Identical or reversed edges must always route to the same partition.
        x = np.floor((xy[:,0]+xy[:,2])/2e6).astype('i4')
        y = np.floor((xy[:,1]+xy[:,3])/2e6).astype('i4')
        key = (x+64)*256 + y+128
        order = np.argsort(key,kind='stable')
        ordered = key[order]
        data = data[order]
        for ids in np.split(np.arange(len(data)),np.flatnonzero(np.diff(ordered))+1):
            with (self.folder/f'{ordered[ids[0]]}.raw').open('ab') as stream:
                data[ids[0]:ids[-1]+1].tofile(stream)


def inputs(files):
    names = {ADMIN,PERIMETER,HISTORY,COAST,FRONTIERS,TREATIES}
    names.update(f for f in files if f.endswith('.json') and
                 f.startswith(('区域场/province-history','政权场/polity-subdivision')))
    return sorted(names)


def paint_only(doc):
    # Contact underlays are overlapping claim, control and settlement masks.
    # Their clipping corridors and charter envelopes are not partition lines.
    return 'contactLand' in doc or bool(doc.get('contact') and doc.get('underlay'))


def extract(data,work):
    work.mkdir(parents=True,exist_ok=False)
    start = perf_counter()
    spool = Spool(work)
    with closing(reader(data)) as db:
        db.execute('BEGIN')
        files = dict(db.execute('SELECT path,object FROM files JOIN active USING(rev)'))
        sources = {}

        def read(path):
            sources[path] = files[path]
            raw = b''.join(chunks(db,data,files[path],layer=path.split('/')[0]))
            if hash_bytes(raw)!=files[path]:
                raise ValueError(path)
            return raw

        def binary(path,expected):
            if files[path]!=expected:
                raise ValueError('Mismatched geometry '+path)
            sources[path] = expected
            from hashlib import sha256
            h = sha256()
            target = work/'source.tmp'
            with target.open('xb') as f:
                for raw in chunks(db,data,expected,layer=path.split('/')[0]):
                    f.write(raw)
                    h.update(raw)
            if h.hexdigest()!=expected:
                raise ValueError(path)
            return target

        docs = {p:json.loads(read(p)) for p in inputs(files) if p!=COAST}
        replaced = defaultdict(list)
        origins = set()
        for path,m in docs.items():
            if path.startswith('区域场/province-history'):
                scope = interval(m)
                replaced[m['countryCode']].append(scope)
                origins.add(tuple(m['origin']))
                for r in m.get('administrations',[])+m['records']:
                    period = interval(r,scope)
                    for s in [r,*r.get('releases',[]),*r.get('temporary',[])]:
                        span = interval(s,period)
                        if span[0]<span[1]:
                            xy = np.frombuffer(base64.b64decode(s['edges'],validate=True),'<f4').reshape(-1,4)
                            spool.add(xy+np.tile(m['origin'],2),[span],'province')
            elif path.startswith('政权场/polity-subdivision'):
                if m.get('coastSha256') and m['coastSha256']!=files[COAST]:
                    raise ValueError('Mismatched coast '+path)
                if paint_only(m):
                    continue
                origins.add(tuple(m['origin']))
                vertices = base64.b64decode(m['vertices'],validate=True)
                if hash_bytes(vertices)!=m['sha256']:
                    raise ValueError(path)
                xy = np.frombuffer(vertices,'<f4').reshape(-1,2)
                scope = interval(m)
                if not m.get('first') and not m.get('until') and not m.get('palette'):
                    # Legacy undated cessions start when the owning polity first exists.
                    atlas = docs[HISTORY]
                    periods = [interval(r) for r in atlas['records']
                               if atlas['polities'][r['polityIndex']]['id']==m['owner']]
                    scope = (min(a for a,_ in periods),max(b for _,b in periods))
                for s in m['spans']:
                    a,n = s['first'],s['count']
                    if a<0 or n<=0 or a%3 or n%3 or a+n>len(xy):
                        raise ValueError(path)
                    span = interval(s,scope)
                    if span[0]<span[1]:
                        spool.add(outline(xy[a:a+n])+np.tile(m['origin'],2),[span],'subdivision')
            elif path in (FRONTIERS,TREATIES):
                for feature in m['features']:
                    for edges in geo_edges(feature['geometry']):
                        spool.add(edges,[interval(feature)],'datedLines')
        print('Dated lines and partitions',dict(spool.stats),flush=True)
        # Mark coast matches at original precision and at both native f32 encodings.
        coast = coast_edges(read(COAST))
        for origin in sorted({(0,0),*origins}):
            shift = np.tile(origin,2)
            spool.add((coast-shift).astype('<f4')+shift,[(COAST_TAG,0)],'coastProbe')
        spool.add(coast,[(COAST_TAG,0)],'coastProbe')
        del coast
        for path in (ADMIN,PERIMETER):
            meta = docs[path]
            temp = binary(path.split('/')[0]+'/'+meta['segments'],meta['segmentSha256'])
            with temp.open('rb') as f:
                for c in meta['chunks']:
                    if c['lod']!=0:
                        continue
                    f.seek(c['offset'])
                    b = f.read(c['count']*32)
                    if len(b)!=c['count']*32:
                        raise ValueError('Short segment chunk')
                    gaps = replaced[c['iso']] if path==ADMIN and c['level']==1 else []
                    spool.add(np.frombuffer(b,'<f8').reshape(-1,4),list(subtract(interval(c),gaps)),
                              'admin' if path==ADMIN else 'perimeter')
            temp.unlink()
            print(path,dict(spool.stats),round(perf_counter()-start,1),flush=True)
        meta = docs[HISTORY]
        temp = binary('政权场/'+meta['binFile'],meta['binSha256'])
        with temp.open('rb') as f:
            if f.read(8)!=b'NMHR\x01\x00\x00\x00':
                raise ValueError('Unknown atlas format')
            for i,(pos,size,spans) in enumerate(history_periods(meta)):
                f.seek(pos)
                spool.add(atlas_edges(f.read(size)),spans,'atlas')
                if i%2000==0:
                    print('Atlas',i,spool.stats['atlas'],round(perf_counter()-start,1),flush=True)
        temp.unlink()
        spool.flush()
        (work/'inputs.json').write_text(json.dumps(dict(inputs=sources,counts=spool.stats),
                                                   ensure_ascii=False,sort_keys=True),'utf8')
        print('Extracted',dict(spool.stats),round(perf_counter()-start,1),flush=True)


def compact(raw):
    """One canonical segment, one sorted list of disjoint half-open periods."""
    data = raw.copy()
    xy = data['xy']
    if not np.isfinite(xy).all():
        raise ValueError('Nonfinite coordinates')
    xy[xy==0] = 0
    rev = (xy[:,0]>xy[:,2]) | ((xy[:,0]==xy[:,2]) & (xy[:,1]>xy[:,3]))
    xy[rev] = xy[rev][:,[2,3,0,1]]
    # Include start in the ordering so an expanding running maximum suffices.
    data = data[np.lexsort((data['start'],xy[:,3],xy[:,2],xy[:,1],xy[:,0]))]
    xy = data['xy']
    first = np.r_[True,np.any(xy[1:]!=xy[:-1],axis=1)]
    groups = np.cumsum(first,dtype=np.int64)-1
    edges = xy[first]
    keep = (data['start'][first]!=COAST_TAG) & np.any(edges[:,:2]!=edges[:,2:],axis=1)
    uses = data['start']!=COAST_TAG
    skipped = int(np.count_nonzero(uses & ~keep[groups]))
    retain = keep[groups]
    if not retain.any():
        return None,skipped
    span = data[retain]
    edges = edges[keep]
    first = first[retain]
    groups = np.cumsum(first,dtype=np.int64)-1
    offset = groups << 32
    furthest = np.maximum.accumulate(offset+span['end'])-offset
    cuts = first.copy()
    cuts[1:] |= span['start'][1:]>furthest[:-1]
    times = np.column_stack((span['start'][cuts],furthest[np.r_[cuts[1:],True]])).astype('<i4')
    ends = np.cumsum(np.bincount(groups[cuts]),dtype='<u4')
    return (edges,ends,times),skipped


def batches(raw,limit=400000):
    # Split dense partitions spatially. A run of identical (including reversed)
    # segments can never straddle the split plane.
    if len(raw)<=limit:
        yield raw
        return
    xy = raw['xy']
    for axis in (0,1):
        key = xy[:,axis]+xy[:,axis+2]
        pivot = np.partition(key,len(key)//2)[len(key)//2]
        left = key<pivot
        if left.sum()<len(raw)//10:
            left = key<=pivot
        if len(raw)//10<=left.sum()<=len(raw)*9//10:
            del key
            yield from batches(raw[left],limit)
            yield from batches(raw[~left],limit)
            return
    yield raw


def joined_rows(page,restore):
    """Restore exact coast vertices before final deduplication, including single-sided rings."""
    xy,ends,times = page
    fixed = restore(xy)
    moved = np.any(fixed.reshape(-1,2)!=xy.reshape(-1,2),axis=1)
    rows = np.empty(len(times),RAW)
    rows['xy'] = np.repeat(fixed,np.diff(np.r_[0,ends]),axis=0)
    rows['start'],rows['end'] = times.T
    return rows,int(moved.sum())


def join_coasts(data,raw,work):
    """DATA-078. Normalise *before* final spatial routing. Never infer owners from incidence."""
    from storage.field_store import FieldPath
    from storage.operator_library import operators
    from concurrent.futures import ThreadPoolExecutor
    import shapely as sh
    meta = json.loads((raw/'inputs.json').read_bytes())
    root = FieldPath(data)
    def source(path):
        blob = (root/path).read_bytes()
        if hash_bytes(blob)!=meta['inputs'][path]:
            raise ValueError('Changed boundary input '+path)
        return blob
    origins = {(0,0)}
    for path in meta['inputs']:
        if path.startswith(('区域场/province-history','政权场/polity-subdivision')):
            doc = json.loads(source(path))
            if not paint_only(doc):
                origins.add(tuple(doc['origin']))
    coast = coast_edges(source(COAST))
    # The operator reads vertices only. Use all rings together so encoding
    # collisions across pages or islands never resolve to an arbitrary point.
    points = coast[:,:2]
    extent = (*points.min(axis=0),*points.max(axis=0))
    restore = operators().vector('coastEncoding',[sh.LineString(points)],origins,extent)
    work.mkdir(parents=True,exist_ok=False)
    spool = Spool(work)
    spool.add(coast,[(COAST_TAG,0)],'coastProbe')
    spool.flush()
    moved = skipped = total = 0
    def process(chunk):
        page,omit = compact(chunk)
        if page is None:
            return None,0,omit
        rows,count = joined_rows(page,restore)
        return rows,count,omit
    def sections():
        for p in sorted(raw.glob('*.raw')):
            yield from batches(np.memmap(p,mode='r',dtype=RAW))
    # Bounded queue: do not hold all historical geometries in RAM.
    from itertools import islice
    chunks_iter = sections()
    with ThreadPoolExecutor(4) as pool:
        while batch:=list(islice(chunks_iter,8)):
            total += sum(map(len,batch))
            for rows,count,omit in pool.map(process,batch):
                skipped += omit
                moved += count
                if rows is not None:
                    spool.write(rows)
                    spool.stats['joined'] += len(rows)
    if total!=sum(meta['counts'].values()):
        raise ValueError('Incomplete boundary extraction')
    meta.update(joinedEndpoints=moved,omitted=skipped,stagedCount=sum(spool.stats.values()))
    (work/'inputs.json').write_text(json.dumps(meta,ensure_ascii=False,sort_keys=True),'utf8')
    print('Exact coast endpoint restorations',moved,flush=True)


def encode(page):
    # Byte planes make repeated high bytes and float32-origin vertices cheap
    # without introducing a new grid, tolerance or quantization.
    import zlib
    edges,ends,times = page
    def packed(a):
        return np.ascontiguousarray(a).view('u1').reshape(len(a),-1).T.tobytes()
    return zlib.compress(packed(edges)+packed(ends)+packed(times),1)


def decode(buf,n,k):
    import zlib
    raw = zlib.decompress(buf)
    if len(raw)!=36*n+8*k:
        raise ValueError('Invalid boundary page size')
    def read(pos,count,width,dt):
        plane = np.frombuffer(raw,'u1',count*width,pos).reshape(width,count)
        return np.ascontiguousarray(plane.T).view(dt)
    return (read(0,n,32,'<f8'),read(n*32,n,4,'<u4').ravel(),read(n*36,k,8,'<i4'))


SHORE_BAND = 1500.  # EPSG:3857 metres, not ground distance
SHORE_ADVANCE = .75


def shore_filter(coast):
    """Conservative shortlist only. Include inland continuations at either end."""
    from scipy.spatial import cKDTree
    delta = coast[:,2:]-coast[:,:2]
    n = np.maximum(1,np.ceil(np.linalg.norm(delta,axis=1)/SHORE_BAND).astype(int))
    i = np.repeat(np.arange(len(n)),n)
    fraction = (np.arange(len(i))-np.repeat(np.cumsum(n)-n,n)+.5)/n[i]
    tree = cKDTree(coast[i,:2]+fraction[:,None]*delta[i])
    def shortlist(xy):
        # Every point of a coast segment is within half a step of a sample.
        dist = tree.query(xy.reshape(-1,2),distance_upper_bound=1.51*SHORE_BAND)[0]
        return np.flatnonzero(np.isfinite(dist.reshape(-1,2)).any(axis=1))
    return shortlist


def follows_arc(coast,edge,along,s,xy,near):
    """Both projections and the intervening ordered shore must fit the chord's buffer."""
    breaks = np.r_[0,1+np.flatnonzero(np.any(coast[1:,:2]!=coast[:-1,2:],axis=1)),len(coast)]
    ring = np.searchsorted(breaks,edge,side='right')-1
    arc = np.abs(along[:,1]-along[:,0])
    a,b = np.sort(edge,axis=1).T
    start,stop = breaks[ring[:,0]],breaks[ring[:,0]+1]
    perimeter = s[stop]-s[start]
    wrap = 2*arc>perimeter
    arc = np.minimum(arc,perimeter-arc)
    count = np.where(wrap,stop-start-b+a,b-a)
    # Never take a shortcut around a large inlet or across unrelated islands.
    ok = near & (ring[:,0]==ring[:,1]) & (count<=512)
    ok &= arc<=4*np.linalg.norm(xy[:,2:]-xy[:,:2],axis=1)+1.
    rows = np.flatnonzero(ok & (count>0))
    for j in range(0,len(rows),2048):
        r = rows[j:j+2048]
        ix = np.repeat(r,count[r])
        base = np.cumsum(count[r])-count[r]
        offset = np.arange(len(ix))-np.repeat(base,count[r])+1
        vertex = start[ix]+(np.where(wrap[ix],b[ix],a[ix])-start[ix]+offset)%(stop[ix]-start[ix])
        delta = xy[ix,2:]-xy[ix,:2]
        v = coast[vertex,:2]-xy[ix,:2]
        ratio = np.clip((v*delta).sum(1)/np.square(delta).sum(1),0.,1.)
        d2 = np.square(v-ratio[:,None]*delta).sum(1)
        ok[r] = np.maximum.reduceat(d2,base)<=SHORE_BAND**2
    return ok


def edge_groups(ix,joint):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    row,col = np.nonzero(joint[ix])
    graph = coo_matrix((np.ones(len(row),'u1'),(row,ix[row,col]+len(ix))),
                       shape=(len(ix)+len(joint),)*2)
    return connected_components(graph,directed=False)[1][:len(ix)]


def coastal_chains(ix,pts,feet,dist,ok,contact):
    """Classify simultaneous chains. Use rounded contacts for direction only."""
    degree = np.bincount(ix.ravel())
    joint = ~contact & (degree>1)
    ok = ok & ~((degree[ix]>2)&~contact[ix]).any(axis=1)
    group = edge_groups(ix,joint)
    terminal = ~joint[ix]
    end = ix[terminal]
    group_end = np.repeat(group,terminal.sum(axis=1))
    counts = np.bincount(group_end,minlength=group.max()+1)
    valid = (counts==2) & ~np.bincount(group,weights=~ok).astype(bool)
    # A transverse crossing has little net advance along the coast, unlike
    # a parallel line that crosses the shore at every other vertex.
    ends = end[np.argsort(group_end,kind='stable')]
    offset = (np.cumsum(counts)-counts)[valid]
    left,right = ends[offset],ends[offset+1]
    u = pts[right]-pts[left]
    v = feet[right]-feet[left]
    length = np.bincount(group,weights=np.linalg.norm(pts[ix[:,1]]-pts[ix[:,0]],axis=1))
    d2 = np.square(u).sum(1)
    valid[valid] = ((u*v).sum(1)>=SHORE_ADVANCE*d2) & (d2>=(.5*length[valid])**2)
    # A rounding tolerance cannot close a face. Keep the entire component
    # if removing a trace could strand an incident line away from the shore.
    component = edge_groups(ix,(dist>1e-8)&(dist<=SHORE_BAND)&(degree>1))
    return ~np.bincount(component,weights=~valid[group]).astype(bool)[component]


def shore_duplicates(xy,coast,sizes,times):
    """Return a removal mask and replacement schedules for partially removed edges."""
    import shapely as sh
    drop = np.zeros(len(xy),bool)
    if not len(xy) or not len(coast):
        return drop,{}
    pts,ix = np.unique(xy.reshape(-1,2),axis=0,return_inverse=True)
    ix = ix.reshape(-1,2)
    lines = sh.linestrings(coast.reshape(-1,2,2))
    index = sh.STRtree(lines)
    p = sh.points(pts)
    edge = index.nearest(p)
    feet = sh.get_coordinates(sh.shortest_line(p,lines[edge]))[1::2]
    dist = np.linalg.norm(pts-feet,axis=1)
    lengths = np.r_[0.,np.cumsum(sh.length(lines))]
    along = lengths[edge]+sh.line_locate_point(lines[edge],p)
    ok = follows_arc(coast,edge[ix],along[ix],lengths,xy,(dist[ix]<=SHORE_BAND).all(axis=1))

    # Split only at dates in the same local component. Interior vertices
    # beyond the band can veto deletion but need not join unrelated coasts.
    component = edge_groups(ix,(dist>1e-8)&(dist<=SHORE_BAND)&(np.bincount(ix.ravel())>1))
    span = np.repeat(np.arange(len(ix)),sizes)
    keys = (component[span].astype('i8')<<32)[:,None]+times
    dates,limits = np.unique(keys,return_inverse=True)
    begin,end = limits.reshape(-1,2).T
    n = end-begin
    # Leave exceptionally complex components intact rather than truncating their time axis.
    limit = np.bincount(component[span],weights=n)
    n[limit[component[span]]>100000] = 0
    occurrence = np.repeat(np.arange(len(span)),n)
    if not len(occurrence):
        return drop,{}
    at = begin[occurrence]+np.arange(len(occurrence))-np.repeat(np.cumsum(n)-n,n)
    row = span[occurrence]
    # An endpoint in two different windows must not connect them.
    node,links = np.unique(at[:,None]*len(pts)+ix[row],return_inverse=True)
    pos = node%len(pts)
    links = links.reshape(-1,2)
    distance = dist[pos]
    # Check both straight runs between rounded contacts and chains including
    # tiny bends at those contacts. Both must pass the exact connectivity veto.
    def classify(contact):
        return coastal_chains(links,pts[pos],feet[pos],distance,ok[row],contact)
    remove = classify(distance<=1.)
    remove |= classify((distance<=1e-8)|((distance<=1.)&(np.bincount(links.ravel())!=2)))
    total = np.bincount(row,minlength=len(ix))
    deleted = np.bincount(row[remove],minlength=len(ix))
    drop = (deleted>0)&(deleted==total)
    partial = (deleted>0)&~drop
    changes = defaultdict(list)
    remaining = partial[row]&~remove
    days = dates.astype('i4')
    for i,k in zip(row[remaining],at[remaining]):
        changes[i].append((int(days[k]),int(days[k+1])))
    return drop,{i:merged(spans) for i,spans in changes.items()}


def packed_page(xy,ends,times):
    blob = encode((xy,ends,times))
    points = xy.reshape(-1,2)
    return blob,dict(count=len(xy),periods=len(times),size=len(blob),
                     bounds=[*points.min(axis=0),*points.max(axis=0)],
                     start=int(times[:,0].min()),end=int(times[:,1].max()),sha256=hash_bytes(blob))


def clean_coastal(source,folder,coast_blob,workers=6):
    """DATA-078. Filter the global line network once, then repack changed pages only."""
    from concurrent.futures import ThreadPoolExecutor
    from hashlib import sha256
    from itertools import islice
    from storage.field_store import filehash
    meta = json.loads((source/'field.json').read_bytes())
    if hash_bytes(coast_blob)!=meta['inputs'][COAST] or 'coastalCleanup' in meta:
        raise ValueError('Expected original boundary pages and their matching coastline')
    coast = coast_edges(coast_blob)
    coast = coast[np.any(coast[:,:2]!=coast[:,2:],axis=1)]
    shortlist = shore_filter(coast)

    def collect(pair):
        item,blob = pair
        xy,ends,times = verify_page(blob,item)
        ids = shortlist(xy)
        sizes = np.diff(np.r_[0,ends])
        mask = np.zeros(len(xy),bool)
        mask[ids] = True
        return ids,xy[ids],sizes[ids],times[np.repeat(mask,sizes)]

    def filter_page(pair):
        (item,blob),(remove,edits) = pair
        if not len(remove) and not edits:
            return blob,item
        xy,ends,times = verify_page(blob,item)
        keep = np.ones(len(xy),bool)
        keep[remove] = False
        if not keep.any():
            return None,None
        sizes = np.diff(np.r_[0,ends])
        chunks = []
        start = 0
        for i,spans in sorted(edits.items()):
            chunks.extend([times[start:ends[i]-sizes[i]],np.asarray(spans,dtype='<i4')])
            start = ends[i]
            sizes[i] = len(spans)
        times = np.concatenate([*chunks,times[start:]])
        return packed_page(xy[keep],np.cumsum(sizes[keep],dtype='<u4'),times[np.repeat(keep,sizes)])

    def pages():
        h = sha256()
        with (source/'edges.bin').open('rb') as fp:
            for item in meta['pages']:
                if fp.tell()!=item['offset']:
                    raise ValueError('Non-contiguous pages')
                blob = fp.read(item['size'])
                h.update(blob)
                yield item,blob
            if fp.read(1) or h.hexdigest()!=meta['sha256']:
                raise ValueError('Boundary file checksum')

    def stream(pool,fn,items):
        while batch:=list(islice(items,workers*3)):
            yield from pool.map(fn,batch)

    with ThreadPoolExecutor(workers) as pool:
        ids,rows,sizes,periods = zip(*stream(pool,collect,pages()))
        print('Coastal candidates',sum(map(len,ids)),flush=True)
        drop,edits = shore_duplicates(np.concatenate(rows),coast,np.concatenate(sizes),np.concatenate(periods))
        limits = np.cumsum(list(map(len,ids)))
        removed = [(i[mask],{}) for i,mask in zip(ids,np.split(drop,limits[:-1]))]
        for i,spans in edits.items():
            page = np.searchsorted(limits,i,side='right')
            local = i-(limits[page-1] if page else 0)
            removed[page][1][ids[page][local]] = spans
        print('Coastal duplicates',int(drop.sum()),'rescheduled',len(edits),flush=True)
        folder.mkdir(parents=True,exist_ok=False)
        index = []
        with (folder/'edges.bin').open('xb') as out:
            for blob,item in stream(pool,filter_page,zip(pages(),removed,strict=True)):
                if blob is not None:
                    index.append(dict(item,offset=out.tell()))
                    out.write(blob)
    count = sum(p['count'] for p in index)
    k = sum(p['periods'] for p in index)
    if meta['count']-count!=drop.sum():
        raise ValueError('Invalid coastal reduction')
    summary = dict(band=SHORE_BAND,minAdvance=SHORE_ADVANCE,removed=meta['count']-count,
                   rescheduled=len(edits),netPeriodsRemoved=meta['periods']-k)
    meta.update(coastalCleanup=summary,count=count,periods=k,pages=index,
                sha256=filehash(folder/'edges.bin'),omitted=meta['omitted']+summary['netPeriodsRemoved'])
    (folder/'field.json').write_bytes(json.dumps(meta,ensure_ascii=False,separators=(',',':')).encode())
    print('Coastal cleanup',summary,flush=True)


def tile_job(path,folder):
    index = []
    omitted = 0
    with (folder/path.name).open('xb') as out:
        for chunk in batches(np.memmap(path,mode='r',dtype=RAW)):
            page,skip = compact(chunk)
            omitted += skip
            if page is None:
                continue
            xy,ends,periods = page
            for i in range(0,len(xy),65536):
                end = min(i+65536,len(xy))
                start_t = int(ends[i-1]) if i else 0
                coords = xy[i:end]
                limits = ends[i:end]-start_t
                t = periods[start_t:ends[end-1]]
                blob,item = packed_page(coords,limits,t)
                index.append(item)
                out.write(blob)
    return index,omitted


def compile_pages(work,folder,workers=4):
    from concurrent.futures import ThreadPoolExecutor
    import shutil
    from tempfile import TemporaryDirectory
    from storage.field_store import filehash
    start = perf_counter()
    meta = json.loads((work/'inputs.json').read_bytes())
    files = sorted(work.glob('*.raw'))
    expected = meta.pop('stagedCount',sum(meta['counts'].values()))
    if sum(p.stat().st_size for p in files)!=expected*RAW.itemsize:
        raise ValueError('Incomplete extraction')
    folder.mkdir(parents=True,exist_ok=False)
    index = []
    skipped = meta.get('omitted',0)
    with TemporaryDirectory(dir=folder) as tmp, ThreadPoolExecutor(workers) as pool:
        jobs = {p:pool.submit(tile_job,p,Path(tmp)) for p in sorted(files,key=lambda p:-p.stat().st_size)}
        with (folder/'edges.bin').open('xb') as out:
            for i,p in enumerate(files):
                pages,n = jobs[p].result()
                skipped += n
                pos = out.tell()
                for page in pages:
                    index.append(dict(page,offset=pos))
                    pos += page['size']
                with (Path(tmp)/p.name).open('rb') as data:
                    shutil.copyfileobj(data,out)
                if pos!=out.tell():
                    raise ValueError(p)
                if i%100==0:
                    print('Partitions',i,len(files),out.tell(),round(perf_counter()-start,1),flush=True)
    meta.update(version=1,crs='EPSG:3857',encoding='f64-u32-i32le-shuffle-zlib',
                epoch='1970-01-01',unit='day',interval='[start,end)',coast=COAST,
                count=sum(p['count'] for p in index),periods=sum(p['periods'] for p in index),
                omitted=skipped,sha256=filehash(folder/'edges.bin'),pages=index)
    (folder/'field.json').write_bytes(json.dumps(meta,ensure_ascii=False,separators=(',',':')).encode())
    print('Compiled',meta['count'],meta['periods'],skipped,len(index),meta['sha256'],
          round(perf_counter()-start,1),flush=True)


def active_edges(page,t):
    """Random access by absolute day, including gaps and repeat visits."""
    xy,ends,times = page
    match = (times[:,0]<=t) & (t<times[:,1])
    return xy[np.logical_or.reduceat(match,np.r_[0,ends[:-1]].astype(np.intp))]


def verify_page(blob,item):
    if len(blob)!=item['size'] or hash_bytes(blob)!=item['sha256']:
        raise ValueError('Corrupt boundary page')
    xy,ends,times = decode(blob,item['count'],item['periods'])
    if (not len(ends) or not np.isfinite(xy).all() or not ends[0] or
            ends[-1]!=len(times) or np.any(ends[1:]<=ends[:-1]) or
            not np.all((xy[:,0]<xy[:,2]) | ((xy[:,0]==xy[:,2]) & (xy[:,1]<xy[:,3])))):
        raise ValueError('Invalid boundary endpoints')
    separated = times[:-1,1]<times[1:,0]
    separated[ends[:-1]-1] = True
    points = xy.reshape(-1,2)
    if (not separated.all() or np.any(times[:,0]>=times[:,1]) or
            item['bounds']!=[*points.min(axis=0),*points.max(axis=0)] or
            not MIN_DAY<=item['start']==times[:,0].min() or
            not times[:,1].max()==item['end']<=MAX_DAY):
        raise ValueError('Invalid boundary period or index')
    return xy,ends,times


def verify(folder):
    from hashlib import sha256
    meta = json.loads((folder/'field.json').read_bytes())
    h = sha256()
    n = k = 0
    with (folder/'edges.bin').open('rb') as stream:
        for item in meta['pages']:
            if item['offset']!=stream.tell():
                raise ValueError('Non-contiguous pages')
            blob = stream.read(item['size'])
            h.update(blob)
            xy,_,times = verify_page(blob,item)
            n += len(xy)
            k += len(times)
        if (stream.read(1) or not n or meta['count']!=n or meta['periods']!=k or
                meta['sha256']!=h.hexdigest()):
            raise ValueError('Boundary file checksum or counts')
    print('Verified boundary segments',n,'periods',k,'pages',len(meta['pages']),flush=True)
    return meta


def query(folder,date,bounds):
    """Return active segments intersecting a Mercator rectangle, unclipped."""
    t = day(date)
    west,south,east,north = bounds
    if not west<east or not south<north:
        raise ValueError('Invalid boundary window')
    meta = json.loads((folder/'field.json').read_bytes())
    with (folder/'edges.bin').open('rb') as stream:
        for item in meta['pages']:
            x0,y0,x1,y1 = item['bounds']
            if (not item['start']<=t<item['end'] or x0>east or x1<west or y0>north or y1<south):
                continue
            stream.seek(item['offset'])
            xy = active_edges(verify_page(stream.read(item['size']),item),t)
            # Separating axes of the rectangle and segment. Include endpoints on its border.
            a,b,c,d = xy.T
            u,v = c-a,d-b
            cross = u*(south+north-2*b)-v*(west+east-2*a)
            hit = ((a<=east)&(c>=west)&(np.minimum(b,d)<=north)&(np.maximum(b,d)>=south)&
                   (np.abs(cross)<=np.abs(u)*(north-south)+np.abs(v)*(east-west)))
            if hit.any():
                yield xy[hit]


# DATA-078. The dated colonial atlas was clipped to a simplified version of
# the ocean rings. Resolve those shortcuts before noding the political edges.
def coastal_contacts(xy,coast,bounds):
    import shapely as sh
    x,y,u,v = coast.T
    w,s,e,n = bounds
    subset = np.flatnonzero((x>w-1e5)&(x<e+1e5)&(y>s-1e5)&(y<n+1e5)&((x!=u)|(y!=v)))
    shore = sh.linestrings(coast[subset].reshape(-1,2,2))
    tree = sh.STRtree(shore)
    pts,ix = np.unique(xy.reshape(-1,2),axis=0,return_inverse=True)
    ix = ix.reshape(-1,2)
    p = sh.points(pts)
    nearest = tree.nearest(p)
    edge = subset[nearest]
    # A stored Float32 vertex can be an intersection in the middle of an
    # original shore segment. Require the segment to enter its rounding cell.
    a = coast[edge,:2]
    delta = coast[edge,2:]-a
    half = np.abs(np.spacing(pts.astype('f4')).astype('f8'))/2
    tol = np.where(pts==pts.astype('f4'),half,0.)
    safe = np.where(delta==0,1.,delta)
    lo,hi = (pts-a-tol)/safe,(pts-a+tol)/safe
    enter = np.where(delta==0,0.,np.minimum(lo,hi)).max(axis=1)
    leave = np.where(delta==0,1.,np.maximum(lo,hi)).min(axis=1)
    touch = (np.maximum(0.,enter)<=np.minimum(1.,leave)) & np.all(
        (delta!=0)|(np.abs(pts-a)<=tol),axis=1)
    # Exact original vertices take precedence over arithmetic at t=1.
    exact = np.all(pts==a,axis=1)|np.all(pts==coast[edge,2:],axis=1)
    touch |= exact
    breaks = np.r_[0,1+np.flatnonzero(np.any(coast[1:,:2]!=coast[:-1,2:],axis=1)),len(coast)]
    ring = np.searchsorted(breaks,edge,side='right')-1
    vertex = edge+(np.linalg.norm(pts-a,axis=1)>np.linalg.norm(pts-coast[edge,2:],axis=1))
    vertex = np.where(vertex==breaks[ring+1],breaks[ring],vertex)
    # Only classify chords that follow the same ordered coast arc inside
    # both simplification budgets from prepare_historical_regions (300 + 350 m).
    budget = 650.
    same = touch[ix].all(axis=1)&(ring[ix[:,0]]==ring[ix[:,1]])
    drop = np.zeros(len(xy),bool)
    ids = np.flatnonzero(same)
    left,right = np.sort(vertex[ix[ids]],axis=1).T
    start,stop = breaks[ring[ix[ids,0]]],breaks[ring[ix[ids,0]]+1]
    flip = (right-left)*2>stop-start
    size = np.where(flip,stop-start-right+left,right-left)
    # Sample every intermediate coast vertex, including the cyclic seam.
    for batch in np.array_split(np.arange(len(ids)),max(1,len(ids)//4096)):
        k = ids[batch]
        count = size[batch]+1
        off = np.repeat(batch,count)
        pos = np.arange(len(off))-np.repeat(np.cumsum(count)-count,count)
        at = start[off]+(np.where(flip[off],right[off],left[off])-start[off]+pos)%(stop[off]-start[off])
        l = xy[ids[off],:2]
        step = xy[ids[off],2:]-l
        diff = coast[at,:2]-l
        frac = np.clip((step*diff).sum(1)/(step*step).sum(1),0.,1.)
        dist2 = np.square(diff-frac[:,None]*step).sum(1)
        drop[k] = np.maximum.reduceat(dist2,np.cumsum(count)-count)<=budget**2
    # Retain real contacts at original shore vertices. A segment-internal
    # contact can use an endpoint of that segment within the same budget.
    move = touch & ~exact & (np.linalg.norm(pts-coast[vertex,:2],axis=1)<=budget)
    pts[move] = coast[vertex[move],:2]
    out = pts[ix].reshape(-1,4)
    keep = ~drop & np.any(out[:,:2]!=out[:,2:],axis=1)
    return out,keep,tree,shore,subset


def shore_trim(xy,coast,bounds,land):
    """Keep land approaches to the first shore hit, never the open sea."""
    import shapely as sh
    changed,keep,tree,shore,index = coastal_contacts(xy,coast,bounds)
    rows = np.flatnonzero(keep)
    links = changed[rows]
    parts = sh.linestrings(links.reshape(-1,2,2))
    i,j = tree.query(parts,predicate='crosses')
    cut = np.unique(i)
    whole = np.ones(len(parts),bool)
    whole[cut] = False
    mid = (links[:,:2]+links[:,2:])/2
    whole &= sh.contains_xy(land,*mid.T)
    paths = [links[whole]]
    sources = [rows[whole]]
    if not len(i):
        return links[whole],rows[whole]
    contacts = sh.get_coordinates(sh.intersection(parts[i],shore[j]))
    for side in (0,2):
        a = links[i,side:side+2]
        order = np.lexsort((j,np.linalg.norm(contacts-a,axis=1),i))
        first = order[np.r_[True,np.diff(i[order])!=0]]
        ends = a[first]
        edge = coast[index[j[first]]].reshape(-1,2,2)
        q = contacts[first]
        active = sh.contains_xy(land,*ends.T)
        # Do not invent vertices along the original ocean ring. Reuse a
        # visible endpoint of the intersected segment, nearest witness first.
        rank = np.argsort(np.linalg.norm(edge-q[:,None,:],axis=2),axis=1)
        for choice in rank.T:
            target = edge[np.arange(len(edge)),choice]
            sample = (ends+target)/2
            good = active & sh.contains_xy(land,*sample.T)
            which = np.flatnonzero(good)
            if not len(which):
                continue
            pair = np.stack((ends[which],target[which]),axis=1)
            crossing,_ = tree.query(sh.linestrings(pair),predicate='crosses')
            good[which[crossing]] = False
            paths.append(np.column_stack((ends[good],target[good])))
            sources.append(rows[i[first[good]]])
            active[good] = False
    return np.concatenate(paths),np.concatenate(sources)


def bridges(edges):
    """Iterative low-link traversal of an undirected multigraph, by edge ID."""
    adjacency = defaultdict(list)
    for i,(a,b) in enumerate(edges):
        if a!=b:
            adjacency[a].append((b,i))
            adjacency[b].append((a,i))
    seen,low = {},{}
    for root in adjacency:
        if root in seen:
            continue
        seen[root] = low[root] = len(seen)
        stack = [(root,None,iter(adjacency[root]))]
        while stack:
            v,parent,children = stack[-1]
            child = next(children,None)
            if child is None:
                stack.pop()
                if stack:
                    u = stack[-1][0]
                    if low[v]>seen[u]:
                        yield parent
                    low[u] = min(low[u],low[v])
                continue
            w,i = child
            if i==parent:
                continue
            if w in seen:
                low[v] = min(low[v],seen[w])
            else:
                seen[w] = low[w] = len(seen)
                stack.append((w,i,iter(adjacency[w])))


def partition_edges(xy,anchors):
    """Node only simultaneous edges. Contract each actual shore ring for the
    cycle test. Never write those virtual connections to the boundary field."""
    import shapely as sh
    if not len(xy):
        return np.empty((0,4))
    graph = sh.node(sh.multilinestrings(xy.reshape(-1,2,2)))
    vertices,feature = sh.get_coordinates(sh.get_parts(graph),return_index=True)
    same = feature[1:]==feature[:-1]
    coords = np.column_stack((vertices[:-1][same],vertices[1:][same]))
    keys = coords.reshape(-1,2).view('V16').ravel().tolist()
    ids = [anchors.get(k,k) for k in keys]
    cuts = list(bridges(zip(ids[::2],ids[1::2])))
    return np.delete(coords,cuts,axis=0)


def colonial_partitions(records,coast,bounds,land):
    import shapely as sh
    sh.prepare(land)
    page,_ = compact(records)
    xy,ends,periods = page
    # One coast lookup per geometry, however often it reappears.
    paths,source = shore_trim(xy,coast,bounds,land)
    x,y = coast[:,:2].T
    w,s,e,n = bounds
    nearby = (x>w-1e5)&(x<e+1e5)&(y>s-1e5)&(y<n+1e5)
    rings = np.cumsum(np.r_[True,np.any(coast[1:,:2]!=coast[:-1,2:],axis=1)])
    anchors = dict(zip(coast[nearby,:2].copy().view('V16').ravel().tolist(),rings[nearby].tolist()))
    dates = np.unique(periods)
    for a,b in zip(dates,dates[1:]):
        hit = (periods[:,0]<=a)&(a<periods[:,1])
        active = np.logical_or.reduceat(hit,np.r_[0,ends[:-1]].astype(np.intp))
        yield int(a),int(b),partition_edges(paths[active[source]],anchors)


def interior(xy,bounds):
    """Do not sever a feature on the limit of the reviewed area, even across dates."""
    w,s,e,n = bounds
    pts,ix = np.unique(xy.reshape(-1,2),axis=0,return_inverse=True)
    a,c = ix.reshape(-1,2).T
    x,y = pts.T
    outer = (x<w)|(x>e)|(y<s)|(y>n)
    while True:
        cut = outer[a]^outer[c]
        if not cut.any():
            return ~outer[a]
        outer[a[cut]] = True
        outer[c[cut]] = True


def refine_frontiers(xy,land):
    """Apply the existing DATA-071 divide fit once per generalized inland
    diagonal. Preserve axial surveys and every existing junction."""
    import shapely as sh
    from north_america.colonial_relief import Divides
    from north_america.historical_na_union import window
    extent = window(-85,31,-67,45)
    relief = Divides()
    delta = abs(xy[:,2:]-xy[:,:2])
    ids = np.flatnonzero((np.hypot(*delta.T)>18000)&(delta.min(axis=1)>10))
    parts = sh.linestrings(xy.reshape(-1,2,2))
    tree = sh.STRtree(parts)
    accepted = {}
    for i in ids:
        line = parts[i]
        if not extent.covers(line) or not land.contains_properly(line):
            continue
        arc = relief.fit(tuple(xy[i,:2]),tuple(xy[i,2:]))
        if len(arc)<=2:
            continue
        candidate = sh.LineString(arc)
        if not land.contains_properly(candidate):
            continue
        # Also protect a junction present only in a different year. The
        # swept polygon must enclose no other line, fort or island.
        sweep = sh.convex_hull(candidate)
        others = tree.query(sweep,predicate='intersects')
        if any(not sweep.touches(parts[j]) for j in others if j!=i):
            continue
        if any(not candidate.disjoint(old) and not candidate.touches(old) for old in accepted.values()):
            continue
        accepted[i] = candidate
    return accepted


def clean_colonial(work,folder):
    """Splice only the reviewed time and space window into a separate spool."""
    import shutil
    import shapely as sh
    from north_america.new_france import continental_land
    from north_america.historical_na_union import window
    from storage.field_store import FieldPath
    meta = json.loads((work/'inputs.json').read_bytes())
    bounds = window(-115,24,-52,65).bounds
    lo,hi = day('1590-01-01'),day('1775-01-01')
    folder.mkdir()
    spool = Spool(folder)
    rows = []
    written = 0
    for path in sorted(work.glob('*.raw')):
        x,y = divmod(int(path.stem),256)
        # Include the adjacent bucket on all sides for through-lines.
        if not (-15<=x-64<=-5 and 1<=y-128<=11):
            shutil.copyfile(path,folder/path.name)
            continue
        batch = np.memmap(path,dtype=RAW,mode='r')
        pick = (batch['start']!=COAST_TAG)&(batch['start']<hi)&(batch['end']>lo)
        if not pick.all():
            with (folder/path.name).open('xb') as stream:
                batch[~pick].tofile(stream)
        if pick.any():
            rows.append(batch[pick])
    raw = np.concatenate(rows)
    del rows
    local = interior(raw['xy'],bounds)
    spool.write(raw[~local])
    raw = raw[local]
    for side,limit in [('start',lo),('end',hi)]:
        other = 'end' if side=='start' else 'start'
        save = raw[raw[side]<lo if side=='start' else raw[side]>hi]
        save[other] = limit
        if len(save):
            spool.write(save)
            written += len(save)
        raw[side] = (np.maximum if side=='start' else np.minimum)(raw[side],limit)
    land,digest = continental_land()
    coast = (FieldPath(DATA)/COAST).read_bytes()
    if digest!=meta['inputs'][COAST] or hash_bytes(coast)!=digest:
        raise ValueError('Changed colonial coastline')
    # Collapse consecutive appearances before partitioning the spatial pages.
    periods = defaultdict(list)
    steps = 0
    for a,c,xy in colonial_partitions(raw,coast_edges(coast),bounds,land):
        steps += 1
        for key in canonical(xy).view('V32').ravel().tolist():
            spans = periods[key]
            if spans and spans[-1][1]==a:
                spans[-1] = (spans[-1][0],c)
            else:
                spans.append((a,c))
        if steps%20==0:
            print('Colonial windows',steps,len(periods),flush=True)
    xy = np.frombuffer(b''.join(periods),'<f8').reshape(-1,4)
    fitted = refine_frontiers(xy,land)
    for i,spans in enumerate(periods.values()):
        if i in fitted:
            arc = sh.get_coordinates(fitted[i])
            edges = np.column_stack((arc[:-1],arc[1:]))
        else:
            edges = xy[i:i+1]
        spool.add(edges,spans,'partition')
    spool.flush()
    written += spool.stats['partition']
    meta['stagedCount'] += written-len(raw)
    meta['colonialTopology'] = dict(start=lo,end=hi,bounds=bounds,windows=steps,
                                    sourceIntervals=len(raw),outputIntervals=written,refined=len(fitted))
    (folder/'inputs.json').write_text(json.dumps(meta,ensure_ascii=False,sort_keys=True),'utf8')
    print('Cleaned',meta['colonialTopology'],flush=True)


def closure_report(edges,coast,bounds):
    """Audit a clipped planar graph. Frame closes through-runs only, never inland ends."""
    import shapely as sh
    w,s,e,n = bounds
    if not w<e or not s<n:
        raise ValueError('Invalid audit window')
    def lines(xy):
        xy = np.asarray(xy,dtype='f8').reshape(-1,4)
        a,b,c,d = xy.T
        mask = ((np.minimum(a,c)<=e)&(np.maximum(a,c)>=w)&
                (np.minimum(b,d)<=n)&(np.maximum(b,d)>=s)&((a!=c)|(b!=d)))
        return sh.linestrings(xy[mask].reshape(-1,2,2))
    frame = sh.box(*bounds)
    parts = lines(edges)
    shore = lines(coast)
    index = sh.STRtree(parts)
    i,j = index.query(parts,predicate='crosses')
    use = i<j
    crosses = sh.intersection(parts[i[use]],parts[j[use]])
    i,j = index.query(shore,predicate='crosses')
    contacts = sh.intersection(shore[i],parts[j])
    # Node on the original coordinates first, including intersections with the
    # frame, to avoid point-wise clipping drift at its four sides.
    rim = sh.get_coordinates(frame)
    network = sh.node(sh.multilinestrings(np.concatenate((
        parts,shore,sh.linestrings(np.stack([rim[:-1],rim[1:]],axis=1))))))
    runs = sh.get_parts(network)
    runs = runs[sh.contains(frame,sh.line_interpolate_point(runs,.5,normalized=True)) |
                sh.covered_by(runs,frame.boundary)]
    faces,cuts,dangles,invalid = sh.polygonize_full(runs)
    def faults(g):
        paths = sh.get_parts(sh.line_merge(g))
        return [dict(length=round(p.length,3),bounds=list(p.bounds))
                for p in sorted(paths,key=lambda p:-p.length)]
    return dict(segments=len(parts),crossings=int(sh.contains(frame,crosses).sum()),
                coastCrossings=int(sh.contains(frame,contacts).sum()),faces=int(sh.get_num_geometries(faces)),
                cuts=faults(cuts),dangles=faults(dangles),invalid=faults(invalid))


def audit(folder,coast,date,bounds):
    rows = list(query(folder,date,bounds))
    return closure_report(np.concatenate(rows) if rows else [],coast,bounds)


def main():
    from storage.field_store import sync,FieldPath
    from tempfile import TemporaryDirectory
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest='mode',required=True)
    build = actions.add_parser('build')
    build.add_argument('--output',type=Path,required=True)
    actions.add_parser('install').add_argument('--input',type=Path,required=True)
    actions.add_parser('check')
    probe = actions.add_parser('query')
    probe.add_argument('--date',required=True)
    probe.add_argument('--bounds',nargs=4,type=float,required=True)
    report = actions.add_parser('audit')
    report.add_argument('--date',nargs='+',required=True)
    report.add_argument('--bounds',nargs=4,type=float,required=True)
    args = cli.parse_args()
    active = FieldPath(DATA)/'边界场'
    if args.mode=='build':
        out = args.output.resolve()
        if out.is_relative_to(DATA.resolve()) or out.exists():
            raise ValueError('Use a fresh work directory outside the live library')
        out.mkdir(parents=True)
        with TemporaryDirectory(dir=out) as tmp:
            stage = Path(tmp)/'raw'
            extract(Path(DATA),stage)
            joined = Path(tmp)/'joined'
            join_coasts(Path(DATA),stage,joined)
            cleaned = Path(tmp)/'cleaned'
            clean_colonial(joined,cleaned)
            base = Path(tmp)/'unfiltered'
            compile_pages(cleaned,base)
            clean_coastal(base,out/'边界场',(FieldPath(DATA)/COAST).read_bytes())
        verify(out/'边界场')
    elif args.mode=='install':
        folder = args.input.resolve()/'边界场'
        verify(folder)
        sync(DATA,boundaries=folder)
    elif args.mode=='audit':
        coast = coast_edges((FieldPath(DATA)/COAST).read_bytes())
        for date in args.date:
            print(json.dumps(dict(date=date,**audit(active,coast,date,args.bounds))),flush=True)
    elif args.mode=='check':
        verify(active)
    else:
        from hashlib import sha256
        h = sha256()
        n = 0
        for xy in query(active,args.date,args.bounds):
            h.update(xy.tobytes())
            n += len(xy)
        print(args.date,n,h.hexdigest())


if __name__=='__main__':
    main()
