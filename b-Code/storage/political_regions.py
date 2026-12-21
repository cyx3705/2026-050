"""DATA-076. Read a pinned source revision and prepare isolated migration candidates."""
import argparse
import base64
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import struct
from time import perf_counter

import numpy as np
import shapely as sh

from storage import boundary_field as edges
from storage.field_sources import require_staging
from storage.field_store import physical_layer, DATA, SCHEMA, catalog, reader, chunks, write_blocks
from storage.operator_library import operators

DATES = ('1590-01-01','1755-01-01','1763-02-09','1763-02-10','1867-06-30','1867-07-01','2000-01-01')
LAYERS = {'membership':'政权归属场','control':'控制等级场','attributes':'政权属性场'}
MODERN = edges.day('2000-01-01')
END = edges.day('2001-01-01')
WINDOW = (-9700000.,4600000.,-7600000.,6100000.)
PROBES = {'Detroit':(-83.0458,42.3314),'Ontario':(-77.8,43.65),'Niagara':(-79.061,43.26),
          'Montreal':(-73.56,45.5),'Frontenac':(-76.48,44.23),'York':(-79.38,43.65),
          'Erie':(-81.6,42.1),'Michilimackinac':(-84.73,45.79),'Ohio':(-80.01,40.44)}


def encode(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def intersects(a,b):
    return a[0]<=b[2] and a[2]>=b[0] and a[1]<=b[3] and a[3]>=b[1]


def selected(h):
    # Same tie-breakers as HistoricalRegions.selectRecords, including wrapper names.
    groups = defaultdict(list)
    for i,r in enumerate(h['records']):
        name = h['polities'][r['polityIndex']]['id']
        wrapper = name.startswith('(') and name.endswith(')')
        groups[name[1:-1] if wrapper else name].append((wrapper,r['toYear']-r['fromYear'],-r['area'],i))
    for group in groups.values():
        taken = []
        for *_,i in sorted(group):
            r = h['records'][i]
            span = edges.interval(r,(edges.MIN_DAY,MODERN))
            for start,end in edges.subtract(span,taken):
                yield i,start,end
            taken = edges.merged([*taken,span])


def shape(data,pos,extent):
    n, = struct.unpack_from('<I',data,pos)
    pos += 4
    comps = np.frombuffer(data,'<4f4,2u4',n,pos)
    pos += 24*n
    count,total = struct.unpack_from('<II',data,pos)
    pos += 8
    sizes = np.frombuffer(data,'<u4',count,pos)
    offsets = np.r_[0,sizes.cumsum(dtype=np.int64)]
    pos += 4*count
    points = np.frombuffer(data,'<f4',2*total,pos).reshape(-1,2)
    if offsets[-1]!=total:
        raise ValueError('Invalid ring length')
    polygons = []
    for bounds,(first,k) in comps:
        if not intersects(bounds,extent):
            continue
        paths = [points[offsets[i]:offsets[i+1]] for i in range(int(first),int(first+k))]
        if not paths or any(len(path)<3 for path in paths):
            raise ValueError('Invalid component')
        polygons.append(sh.Polygon(paths[0],paths[1:]))
    return sh.MultiPolygon(polygons),pos+8*total


def modern(data,extent,*,with_ref=False):
    if data[:4]!=b'NMCC':
        raise ValueError('Missing NMCC')
    n,_,codes,aliases = struct.unpack_from('<4I',data,8)
    pos = 56

    def text():
        nonlocal pos
        size, = struct.unpack_from('<H',data,pos)
        pos += 2+size
        return data[pos-size:pos].decode('utf8')

    for _ in range(codes+aliases):
        text()
        text()
    for _ in range(n):
        owner,name = text(),text()
        pos = ((pos+3)&~3)+32
        neighbors, = struct.unpack_from('<I',data,pos)
        start = pos+4+4*neighbors
        geom,pos = shape(data,start,extent)
        if with_ref:
            yield owner,name,sha256(data[start:pos]).hexdigest()
        else:
            yield owner,name,geom


def coast_rings(data,extent):
    pos = 4
    for _ in range(struct.unpack_from('<I',data)[0]):
        n, = struct.unpack_from('<I',data,pos)
        xy = np.frombuffer(data,'<f8',2*n,pos+4).reshape(-1,2)
        pos += 4+16*n
        if n>=3 and intersects((*xy.min(axis=0),*xy.max(axis=0)),extent):
            yield sh.Polygon(xy)
    if pos!=len(data):
        raise ValueError('Truncated coastline')


class Sources:
    def __init__(self,db,*,geometry_origins=None,root=DATA,pending_files=None):
        self.db = db
        self.rev, = db.execute('SELECT rev FROM active').fetchone()
        self.root = root
        self.files = (dict(db.execute('SELECT path,object FROM files JOIN active USING(rev)'))
                      if pending_files is None else pending_files)
        self.meta = json.loads(self.read('边界场/field.json'))
        self.cache = {}
        if geometry_origins is not None:
            # Replay reads just the pinned coast, boundary pages and independent
            # candidate tables. Atlas geometry is used only by the comparator.
            self.origins = set(map(tuple,geometry_origins))
            if (self.meta['exterior']['sha256']!=self.files[edges.COAST] or
                    self.meta['sha256']!=self.files['边界场/edges.bin']):
                raise ValueError('Geometry revision mismatch')
            return
        required = self.meta['inputs']
        if (self.meta['exterior']['sha256']!=self.files[edges.COAST] or
                not set(edges.inputs(self.files))<=set(required) or
                any(self.files.get(k)!=v for k,v in required.items()) or
                self.meta['sha256']!=self.files['边界场/edges.bin']):
            raise ValueError('Boundary sources changed, rebuild DATA-078')
        self.h = json.loads(self.read(edges.HISTORY))
        if self.h.get('schemaVersion')==4:
            points = json.loads(self.read('政权归属场/points.json'))
            self.h.update(polities=points['polities'],countryCodes=points['codes'],countryAliases=points['aliases'])
        self.binary = '省份归属场/cache/'+self.h['binFile']
        if self.files[self.binary]!=self.h['binSha256']:
            raise ValueError('Mismatched historical geometry')
        self.epochs = list(selected(self.h))
        self.partitions = {}
        for path in required:
            if not path.startswith('控制等级场/polity-subdivision'):
                continue
            doc = json.loads(self.read(path))
            if 'contactLand' in doc:
                continue
            vertices = base64.b64decode(doc.pop('vertices'),validate=True)
            if sha256(vertices).hexdigest()!=doc['sha256']:
                raise ValueError(path)
            self.partitions[path] = doc,np.frombuffer(vertices,'<f4').reshape(-1,2)
        self.origins = {(0,0),*(tuple(doc['origin']) for doc,_ in self.partitions.values())}
        self.origins.update(tuple(json.loads(self.read(path))['origin']) for path in required
                            if path.startswith('省份归属场/province-history'))

    def read(self,path,start=0,end=None):
        raw = b''.join(chunks(self.db,self.root,self.files[path],start,end,layer=physical_layer(self.db,path)))
        if start==0 and end is None and sha256(raw).hexdigest()!=self.files[path]:
            raise ValueError(path)
        return raw

    def record(self,r):
        a = r['byteOffset']
        return self.read(self.binary,a,a+r['byteLength'])

    def boundaries(self,t,extent):
        lo,hi = edges.MIN_DAY,edges.MAX_DAY
        for page in self.meta['pages']:
            if not intersects(page['bounds'],extent):
                continue
            if t<page['start']:
                hi = min(hi,page['start'])
                continue
            if t>=page['end']:
                lo = max(lo,page['end'])
                continue
            start = page['offset']
            raw = self.read('边界场/edges.bin',start,start+page['size'])
            decoded = edges.verify_page(raw,page)
            times = decoded[2]
            lo = max(lo,int(times.max(initial=edges.MIN_DAY,where=times<=t)))
            hi = min(hi,int(times.min(initial=edges.MAX_DAY,where=times>t)))
            xy = edges.active_edges(decoded,t)
            a,b,c,d = xy.T
            x,y,u,v = extent
            yield xy[(a<=u)&(c>=x)&(np.maximum(b,d)>=y)&(np.minimum(b,d)<=v)]
        self.pending = lo,hi,extent

    def partition(self,t,extent):
        if hasattr(self,'epoch'):
            lo,hi,prior = self.epoch
            if prior==extent and lo<=t<hi:
                return self.faces,self.last,True
        surface = self.files[edges.COAST]
        cache_key = extent,surface
        if cache_key not in self.cache:
            if len(self.cache)>=3:
                self.cache.pop(next(iter(self.cache)))
            self.cache[cache_key] = list(coast_rings(self.read(edges.COAST),extent))
        rings = self.cache[cache_key]
        groups = list(self.boundaries(t,extent))
        xy = np.vstack(groups) if groups else np.empty((0,4))
        key = sha256(encode([surface,extent,operators().vector_graph()['landRegions']]))
        key.update(xy.tobytes())
        digest = key.hexdigest()
        if getattr(self,'last',None)==digest:
            self.epoch = self.pending
            return self.faces,digest,True
        self.faces = operators().evaluate_vector('landRegions',{'boundaries':dict(exterior=rings,edges=xy)},
                                                  day=t,extent=extent)
        self.last = digest
        self.epoch = self.pending
        return self.faces,digest,False

    def evidence(self,t,extent):
        if MODERN<=t<END:
            for owner,name,geom in modern(self.record(self.h['modernSnapshot']),extent):
                if not geom.is_empty:
                    yield geom,dict(owner=owner,relation='atlas',source='NMCC/'+owner,name=name)
        else:
            for i,start,end in self.epochs:
                if not start<=t<end:
                    continue
                r = self.h['records'][i]
                if not intersects(r['bounds'],extent):
                    continue
                raw = self.record(r)
                geom,last = shape(raw,32,extent)
                if last!=len(raw):
                    raise ValueError('Invalid NMHR record')
                p = self.h['polities'][r['polityIndex']]
                if not geom.is_empty:
                    yield geom,dict(owner=p['id'],relation='atlas',source='NMHR/'+str(i),name=p.get('zhName',p['name']))
        for path,doc,xy,row,i,a,b in self.spans():
            if not a<=t<b or not intersects((*xy.min(axis=0),*xy.max(axis=0)),extent):
                continue
            tris = sh.polygons(xy.reshape(-1,3,2))
            tris = tris[sh.area(tris)>0]
            geom = sh.union_all(tris)
            yield geom,dict(owner=doc['owner'],source=path+'#'+str(i),level=row['ink'],
                             relation=role(row),evidence=row.get('evidence'),code=row.get('code'))

    def spans(self):
        for path,(doc,vertices) in self.partitions.items():
            scope = edges.interval(doc)
            if not doc.get('first') and not doc.get('until') and not doc.get('palette'):
                spans = [edges.interval(r) for r in self.h['records']
                         if self.h['polities'][r['polityIndex']]['id']==doc['owner']]
                scope = (min(a for a,_ in spans),max(b for _,b in spans))
            for i,row in enumerate(doc['spans']):
                a,b = edges.interval(row,scope)
                if a>=b:
                    continue
                xy = vertices[row['first']:row['first']+row['count']]+np.asarray(doc['origin'],dtype='f8')
                if len(xy)!=row['count'] or len(xy)%3 or not np.isfinite(xy).all():
                    raise ValueError('Invalid partition '+path)
                yield path,doc,xy,row,i,a,b


def role(row):
    return 'claim' if row['ink']=='claimed' else 'observation'


def global_tables(src):
    """Migrate all source semantics before spatial reconciliation. A source
    footprint digest is NOT a face ID. Join it to complete faces only after
    overlay validation, and keep the crosswalk outside all three packs."""
    result = {key:[] for key in LAYERS}
    membership = result['membership']
    names,attributes = {},defaultdict(list)
    shapes = {}
    # Visit shapes in disk order, never materialise the 1.6 GB archive in RAM.
    for i,a,b in sorted(src.epochs,key=lambda item:src.h['records'][item[0]]['byteOffset']):
        r = src.h['records'][i]
        p = src.h['polities'][r['polityIndex']]
        owner = p['id']
        geom = (r['byteOffset'],r['byteLength'])
        if geom not in shapes:
            data = src.record(r)
            if shape(data,32,(float('inf'),)*4)[1]!=len(data):
                raise ValueError('Invalid atlas shape length')
            shapes[geom] = sha256(data[32:]).hexdigest()
        membership.append(dict(region=shapes[geom],owner=owner,start=a,end=b,relation='atlas',
                               order=[-r['area'],r['polityIndex']],
                               source='NMHR/'+str(i)))
        names[owner] = p.get('zhName',p.get('name',owner))
        attributes[owner,names[owner]].append((a,b))
    raw = src.record(src.h['modernSnapshot'])
    for i,(owner,name,ref) in enumerate(modern(raw,(float('inf'),)*4,with_ref=True)):
        membership.append(dict(region=ref,owner=owner,start=MODERN,end=END,relation='atlas',order=[i],source='NMCC/'+owner))
        attributes[owner,name].append((MODERN,END))
    palettes = defaultdict(list)
    for path,(doc,_) in src.partitions.items():
        if 'palette' in doc:
            a,b = edges.interval(doc)
            palettes[doc['owner']].append(dict(start=a,end=b,colors=doc['palette']))
    for path,doc,xy,row,i,a,b in src.spans():
        # Geometry may be shared by several independent claims.
        ref = sha256(xy.astype('<f8',copy=False).tobytes()).hexdigest()
        owner = doc['owner']
        common = dict(region=ref,owner=owner,start=a,end=b,source=path+'#'+str(i))
        membership.append(dict(common,relation=role(row),evidence=row.get('evidence'),code=row.get('code')))
        result['control'].append(dict(common,level=row['ink'],priority=row.get('priority',0)))
        if a<MODERN:
            attributes[owner,names.get(owner,owner)].append((a,min(b,MODERN)))
        if b>MODERN:
            spans = [span for (k,_),values in attributes.items() if k==owner for span in values]
            attributes[owner,names.get(owner,owner)].extend(edges.subtract((max(a,MODERN),b),spans))
    for (owner,name),spans in attributes.items():
        for start,end in edges.merged(spans):
            result['attributes'].append(dict(owner=owner,start=start,end=end,name=name,
                palettes=[p for p in palettes[owner] if p['start']<end and start<p['end']]))
    return result


def materialize(tables,accepted,t):
    # Source IDs refer to a pinned revision, never to a page or a triangle in
    # the derived display. Materialised tables contain only verified face IDs.
    links = defaultdict(set)
    for row in accepted:
        links[row['source']].add(row['face'])
    out = {}
    for key in ('membership','control'):
        out[key] = [dict(r,face=face,start=t,end=t+1) for r in tables[key]
                    if r['start']<=t<r['end'] for face in sorted(links.get(r['source'],()))]
    if len(out['membership'])!=len(accepted):
        raise ValueError('Unmatched source semantics')
    owners = {r['owner'] for r in out['membership']}
    out['attributes'] = [dict(r,start=t,end=t+1) for r in tables['attributes']
                         if r['owner'] in owners and r['start']<=t<r['end']]
    return out


def check_semantics(rows):
    """Coverage is evidence, never a default flag for political control."""
    spans = defaultdict(list)
    for r in rows['attributes']:
        if r['start']>=r['end']:
            raise ValueError('Empty attribute period')
        spans[r['owner']].append((r['start'],r['end']))
    for owner,periods in spans.items():
        periods.sort()
        if any(b>c for (_,b),(c,_) in zip(periods,periods[1:])):
            raise ValueError('Overlapping properties '+str(owner))
    indexed = set()
    assigned = []
    for r in rows['membership']:
        span = r['start'],r['end']
        if span[0]>=span[1] or list(edges.subtract(span,spans[r['owner']])):
            raise ValueError('Missing attributes '+r['source'])
        indexed.add((r['owner'],r['region'],r['source'],span))
        if r['relation'] in ('atlas','assignment'):
            assigned.append(span)
    for r in rows['control']:
        if (r['owner'],r['region'],r['source'],(r['start'],r['end'])) not in indexed:
            raise ValueError('Orphan level '+r['source'])
    return dict(assignmentRecords=len(assigned),assignmentPeriods=edges.merged(assigned))



def point(lon,lat):
    return (float(np.radians(lon)*6378137),float(np.arcsinh(np.tan(np.radians(lat)))*6378137))


def clean_evidence(source,t,extent):
    for geom,record in source.evidence(t,extent):
        if not geom.is_valid:
            geom = sh.make_valid(geom)
        sh.prepare(geom)
        yield geom,record


def evaluate(source,date,extent,probes,global_rows,whole=False):
    started = perf_counter()
    t = edges.day(date)
    if t>=END:
        raise ValueError('Atlas coverage ends at 2000-12-31')
    faces,key,hit = source.partition(t,extent)
    xy = {k:point(*p) for k,p in probes.items() if sh.box(*extent).contains(sh.Point(point(*p)))}
    # Expand across pages when a component encloses the requested area.
    # The search perimeter is never added to the graph.
    requested = extent
    if not whole and any(faces.locate(p)[1]=='unresolved' for p in xy.values()):
        radius = 800000. if t>=edges.day('1900-01-01') else 1500000.
        extent = (extent[0]-radius,extent[1]-radius,extent[2]+radius,extent[3]+radius)
        faces,key,hit = source.partition(t,extent)
    topology = perf_counter()-started
    selection = None if whole else {faces.locate(p)[0] for p in xy.values()}
    if not whole and not xy:
        raise ValueError('No probes inside extent, supply --probe or --whole')
    roi = extent
    if selection and None not in selection:
        roi = tuple(sh.total_bounds([g for k,g in zip(faces.ids,faces.polygons) if k in selection]))
    evidence = list(clean_evidence(source,t,roi))
    diagnostics = Counter()
    restore = source.cache[extent][1]
    projected = ((sh.transform(g,restore),r) for g,r in evidence)
    accepted,partial = operators().vector('overlayEvidence',faces,projected,selected=selection,diagnostics=diagnostics)
    # A sampled snapshot is never extrapolated to the next requested date.
    tables = materialize(global_rows,accepted,t)
    result = operators().evaluate_vector('polities',tables,day=t,partition=faces)
    replay_start = perf_counter()
    replay,digest,cached = source.partition(t,extent)
    if not cached or replay is not faces or digest!=key:
        raise AssertionError('Geometry cache miss on unchanged input')
    replay_time = perf_counter()-replay_start
    samples = {}
    for name,p in xy.items():
        old = sorted({r['owner'] for geom,r in evidence if r['relation']=='atlas' and geom.covers(sh.Point(p))})
        new = result.point(p)
        atlas = sorted({r['owner'] for r in new.get('records',[]) if r['relation']=='atlas'})
        samples[name] = dict(xy=p,face=new['face'],state=new['state'],old=old,atlas=atlas,shade=new.get('shade'),
                             owner=new.get('owner'),claims=new.get('claims',[]),levels=new.get('levels',{}),
                             partial=[r['source'] for r in partial if r['face']==new['face']])
    metrics = dict(date=date,geometry=key,hit=hit,topologySeconds=round(topology,4),extent=extent,
                   numeric=dict(diagnostics),expanded=extent!=requested,repeatSeconds=round(replay_time,4),
                   faces=len(faces.ids),segments=len(faces.neighbors[0]),diagnostics=faces.diagnostics,
                   accepted=len(accepted),partial=len(partial),probes=samples,
                   differences=sum(r['old']!=r['atlas'] for r in samples.values()),
                   states=dict(Counter(r['state'] for r in samples.values())),
                   seconds=round(perf_counter()-started,4))
    return metrics,tables,partial


def pack(folder,tables,parent):
    import io
    payloads = {key:encode(sorted(rows,key=encode)) for key,rows in tables.items()}
    digests = {key:sha256(raw).hexdigest() for key,raw in payloads.items()}
    revision = sha256(encode([parent,digests])).hexdigest()
    with closing(sqlite3.connect(catalog(folder))) as db,db:
        db.executescript(SCHEMA)
        db.execute('INSERT INTO revisions VALUES(?,?,?,?)',(revision,parent,1,'{}'))
        for key,layer in LAYERS.items():
            path = folder/(layer+'.pack')
            with path.open('xb') as stream:
                obj = write_blocks(db,stream,io.BytesIO(payloads[key]))
            db.execute('INSERT INTO files VALUES(?,?,?)',(revision,layer+'/records.json',obj))
            if obj!=digests[key]:
                raise ValueError('Candidate hash mismatch')
        db.execute('INSERT INTO active VALUES(1,?)',(revision,))
    for key,rows in unpack(folder).items():
        if encode(rows)!=payloads[key]:
            raise ValueError('Candidate verification failed')
    return digests


def unpack(folder):
    data = {}
    with closing(reader(folder)) as db:
        for key,layer in LAYERS.items():
            obj, = db.execute('SELECT object FROM files JOIN active USING(rev) WHERE path=?',
                              (layer+'/records.json',)).fetchone()
            row = db.execute('SELECT size FROM objects WHERE hash=?',(obj,)).fetchone()
            raw = bytearray()
            with (folder/(layer+'.pack')).open('rb') as stream:
                for pos,offset,size in db.execute(
                    'SELECT p.pos,b.pos,b.size FROM pieces p JOIN blocks b ON b.hash=p.block '
                    'WHERE p.object=? AND b.layer=? ORDER BY p.pos',(obj,layer)):
                    if pos!=len(raw):
                        raise ValueError('Non-contiguous pack')
                    stream.seek(offset)
                    raw.extend(stream.read(size))
            if len(raw)!=row[0] or sha256(raw).hexdigest()!=obj:
                raise ValueError('Damaged '+layer)
            data[key] = json.loads(raw)
    return data


def audit(source):
    hist = Counter()
    for page in source.meta['pages']:
        pos = page['offset']
        raw = source.read('边界场/edges.bin',pos,pos+page['size'])
        _,_,periods = edges.verify_page(raw,page)
        days,counts = np.unique(periods.ravel(),return_counts=True)
        hist.update(dict(zip(days.tolist(),counts.tolist())))
    levels = Counter()
    for doc,_ in source.partitions.values():
        levels.update(row['ink'] for row in doc['spans'])
    snap = source.record(source.h['modernSnapshot'])
    modern_count = sum(1 for _ in modern(snap,(0,0,0,0)))
    return dict(pages=len(source.meta['pages']),edges=source.meta['count'],changes=len(hist),
                periods=source.meta['periods'],inputs=len(source.meta['inputs']),
                records=len(source.h['records']),effectiveIntervals=len(source.epochs),
                modernCountries=modern_count,levels=dict(levels),
                atlasExplicitControl=sum('control' in r for r in source.h['records']),
                atlasExplicitUnowned=sum(source.h['polities'][r['polityIndex']]['id']==0
                                         for r in source.h['records']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--date',action='append')
    parser.add_argument('--probe',action='append',nargs=2,type=float,metavar=('LON','LAT'))
    parser.add_argument('--extent',nargs=4,type=float,default=WINDOW)
    parser.add_argument('--whole',action='store_true',help='Compare every certified face in the extent')
    parser.add_argument('--audit',action='store_true',help='Also verify all global edge pages and source periods')
    args = parser.parse_args()
    out = require_staging(args.output)
    if out.is_relative_to(Path(DATA).resolve()):
        raise ValueError('Candidates must be outside active Data')
    x,y,u,v = args.extent
    if not x<u or not y<v or not np.isfinite(args.extent).all():
        raise ValueError('Invalid extent')
    dates = args.date or DATES
    probes = {str(i):p for i,p in enumerate(args.probe)} if args.probe else PROBES
    if len(set(dates))!=len(dates):
        raise ValueError('Duplicate day')
    out.mkdir(parents=True,exist_ok=False)
    with closing(reader(DATA)) as db:
        db.execute('BEGIN')
        src = Sources(db)
        report = dict(parent=src.rev,origins=sorted(src.origins),extent=args.extent,scope='faces' if args.whole else 'probes',
                      dates=[],installable=False)
        if args.audit:
            report['global'] = audit(src)
            print(report['global'],flush=True)
        pending = out/'sources'
        pending.mkdir()
        raw = global_tables(src)
        report['sourceDigests'] = pack(pending,raw,src.rev)
        global_rows = unpack(pending)
        report['semantics'] = check_semantics(global_rows)
        report['sourceRecords'] = {k:len(rows) for k,rows in global_rows.items()}
        print(report['sourceRecords'],flush=True)
        tables = {k:[] for k in LAYERS}
        for date in dates:
            metrics,batch,issues = evaluate(src,date,tuple(args.extent),probes,global_rows,args.whole)
            for k in tables:
                tables[k].extend(batch[k])
            (out/(date+'.partial.json')).write_bytes(encode(issues))
            report['dates'].append(metrics)
            print({k:v for k,v in metrics.items() if k not in ('probes','diagnostics','geometry')},flush=True)
            (out/'report.json').write_bytes(encode(report))
        report['digests'] = pack(out,tables,src.rev)
        report['sizes'] = {k:(out/(name+'.pack')).stat().st_size for k,name in LAYERS.items()}
        with closing(reader(DATA)) as live:
            if live.execute('SELECT rev FROM active').fetchone()!=(src.rev,):
                raise ValueError('Active generation changed during run')
        (out/'report.json').write_bytes(encode(report))
        print(out,report['sizes'],flush=True)


if __name__=='__main__':
    main()
