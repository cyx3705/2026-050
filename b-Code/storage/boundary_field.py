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
                if 'contactLand' in m:
                    continue  # A precompiled coastal stencil has no political edges.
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
            if 'contactLand' not in doc:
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
                blob = encode((coords,limits,t))
                bounds = coords.reshape(-1,2)
                index.append(dict(count=len(coords),periods=len(t),size=len(blob),
                    bounds=[*bounds.min(axis=0),*bounds.max(axis=0)],
                    start=int(t[:,0].min()),end=int(t[:,1].max()),sha256=hash_bytes(blob)))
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
            compile_pages(joined,out/'边界场')
        verify(out/'边界场')
    elif args.mode=='install':
        folder = args.input.resolve()/'边界场'
        verify(folder)
        sync(DATA,boundaries=folder)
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
