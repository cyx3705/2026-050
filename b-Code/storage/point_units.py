"""NOMOS-POINT-002. Bind dated witnesses before dropping the graph's unit labels.

The published directory is little-endian. Bit 3 selects the original units.bin.
Other records refer to the corresponding era's deduplicated changes only.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess

import numpy as np

from storage.field_sources import CORE, DATA, POINT_PREFIX, BuildPath, cache
from storage.operator_library import operators
from storage.field_store import filehash, read_bound
from nomos_fields import PROTOCOL, SOURCE_FOLDERS

ROW = struct.Struct('<iiII4d4fII')
MEMBERS = frozenset(POINT_PREFIX + name for name in (
    'world-units.idx', 'world-units.bin', 'early-units.idx', 'early-units.bin', 'islands.idx'))
WORLD = int(np.datetime64(PROTOCOL['history']['worldStart'], 'D').astype(int))
LAYERS = (SOURCE_FOLDERS['provincePoints'], SOURCE_FOLDERS['membership'])

def digest(buf):
    return hashlib.sha256(buf).digest()

def calendar(periods):
    dates=[]
    for row in periods:
        a,b=row['start'],row['end']
        if type(a)!=int or type(b)!=int or b<=a or (dates and a!=dates[-1]):
            raise ValueError('invalid composition calendar')
        if not dates:dates.append(a)
        dates.append(b)
    if WORLD not in dates[:-1]:raise ValueError('missing world calendar')
    return dates


def face_witnesses(faces, points, pts, units, administrative):
    """NOMOS-POINT-006. One county key per closed face, independent of point order."""
    incidence = np.bincount(points)
    counts = np.bincount(faces)
    chosen = (incidence[points] == 1) & (counts[faces] == 1)
    covered = set(points[chosen].tolist())
    # A sovereign witness can outlive the boundary it used to identify.
    # Only a unique administrative witness can name the merged unit.
    for face in np.flatnonzero(counts > 1):
        positions = np.flatnonzero(faces == face)
        hits = points[positions]
        if np.any(incidence[hits] != 1):
            continue
        owners = {units[pts[i]][0] for i in hits}
        keys = [j for j in positions if pts[points[j]] in administrative]
        if len(owners) == 1 and len(keys) == 1:
            chosen[keys[0]] = True
            covered.update(hits.tolist())
    return chosen, covered


def merged_unit_polygon(poly):
    """Close a multi-witness face on the actual float32 selection grid."""
    import shapely as sh
    def rounded(g):
        return sh.transform(g,lambda xy:xy.astype('<f4').astype('<f8'))
    result=rounded(poly)
    if not result.is_valid:
        result=sh.remove_repeated_points(rounded(sh.make_valid(result,method='structure',keep_collapsed=False)))
    if not result.is_valid or result.is_empty:
        raise ValueError('Invalid rounded selection face')
    return result


def clip_selection_face(face, adjacent):
    """Reuse dated adjacent outlines. Constrain new crossings to the float32 grid."""
    import shapely as sh
    occupied = sh.union_all(adjacent)

    def ring(path):
        xy = sh.get_coordinates(path)[:-1]
        nearest = xy.astype('<f4')
        mask = np.any(xy != nearest, axis=1)
        if not mask.any():
            return xy
        # Four corners of each intersection's storage cell. Minimize intrusion
        # by both incident segments, then distance to the exact intersection.
        target = xy[mask]
        a = nearest[mask]
        b = np.nextafter(a, np.where(target > a, np.inf, -np.inf).astype('<f4'))
        corners = np.stack([a, np.c_[b[:,0], a[:,1]], np.c_[a[:,0], b[:,1]], b], axis=1).astype('f8')
        distance = np.linalg.norm(corners - target[:,None], axis=2)
        intrusion = np.zeros_like(distance)
        for direction in (-1, 1):
            end = np.roll(nearest, direction, axis=0)[mask]
            lines = sh.linestrings(np.stack([corners, np.broadcast_to(end[:,None], corners.shape)], axis=2))
            intrusion += sh.length(sh.intersection(lines, occupied))
        intrusion[sh.contains_xy(occupied, corners[:,:,0], corners[:,:,1])] = np.inf
        choice = np.lexsort((distance, intrusion), axis=1)[:,0]
        xy[mask] = corners[np.arange(len(choice)), choice]
        return xy

    parts = [sh.Polygon(ring(p.exterior), [ring(r) for r in p.interiors])
             for p in sh.get_parts(face.difference(occupied)) if p.geom_type == 'Polygon']
    result = merged_unit_polygon(sh.union_all(parts))
    if result.intersection(occupied).area:
        raise ValueError('Overlapping selection faces on the storage grid')
    return result


class PointUnits:
    def __init__(self, release, plan):
        self.release = cache.require_workspace(Path(release))
        self.data = BuildPath(release, stage=self.release, live=Path(DATA))
        self.base = self.data / POINT_PREFIX
        self.plan = plan
        self.dates=calendar(self.plan['periods'])
        inputs=self.plan['inputs']
        self.points=[]
        from storage.point_migration import point_records
        for name in LAYERS:
            header=(self.data/name/'points.json').read_bytes()
            meta=json.loads(header)
            raw=read_bound(self.data/name/'points.bin',meta['sha256'])
            if (meta['coverage']!=[self.dates[0],self.dates[-1]] or
                meta['interval']!='[start,end)' or
                meta['crs']!='EPSG:3857' or
                digest(header).hex()!=inputs[name+'/points.json'] or
                meta['sha256']!=inputs[name+'/points.bin']):
                raise ValueError('inconsistent points '+name)
            selected=point_records(meta,raw,ownership=True)
            self.points.append(np.frombuffer(selected,[('x','<f8'),('y','<f8'),('id','<u4'),('a','<i4'),('b','<i4')]))
        self.owners=[p['pointId'] for p in meta['polities']]
        self.names={p['pointId']:p['id'] for p in meta['polities']}
        self.codes={name:code for code,name in reversed(list(meta['codes'].items()))}
        self.rows={}
        self.body=io.BytesIO()
        self.shapes={}

    def emit(self,raw):
        key=digest(raw)
        if key not in self.shapes:
            self.shapes[key]=(self.body.tell(),len(raw),*struct.unpack_from('<4d',raw))
            self.body.write(raw)
        return self.shapes[key]

    def period(self,day,end,rows):
        for key,entry in rows:
            if entry is None:continue
            identity=(*key,*entry)
            runs=self.rows.setdefault(identity,[])
            if runs and runs[-1][0]==end:runs[-1][0]=day
            else:runs.append([day,end])

    def save(self, era):
        out = io.BytesIO()
        base_size = (self.base/'units.bin').stat().st_size
        delta_size = self.body.tell()
        ranges = {}
        for (tier,owner,x,y,u,v,offset,size,*bounds),periods in self.rows.items():
            limit = base_size if tier & 8 else delta_size
            if (tier not in ((1,2) if era=='early' else (1,2,9,10)) or
                    owner not in self.names or size<36 or offset+size>limit):
                raise ValueError('Invalid unit reference')
            intervals = ranges.setdefault((tier & 3,x,y),[])
            for start,end in periods:
                intervals.append((start,end))
                out.write(ROW.pack(start,end,tier,owner,x,y,u,v,*bounds,offset,size))
        for intervals in ranges.values():
            if len(intervals)>1:
                intervals.sort()
                if any(a[1]>b[0] for a,b in zip(intervals,intervals[1:])):
                    raise ValueError('Overlapping point intervals')
        if not out.tell():
            raise ValueError('Empty point directory '+era)
        from storage import boundary_arcs as ba
        rows=list(ROW.iter_unpack(out.getbuffer()))
        if era=='early':
            raw=self.body.getbuffer()
            self.early_arcs=ba.encode(ba.emitted_faces(rows,lambda r:raw[r[-2]:r[-2]+r[-1]]))
        else:
            ba.calendars(rows)
        self.write(era+'-units.idx',out.getbuffer())
        self.write(era+'-units.bin',self.body.getbuffer())
        self.rows.clear()
        self.shapes.clear()
        self.body = io.BytesIO()

    def write(self, name, raw):
        key = POINT_PREFIX+name
        if key not in MEMBERS:
            raise ValueError(key)
        path = self.release/key
        cache.require_staging(path)
        with cache.write_space(len(raw)):
            path.write_bytes(raw)
        self.plan['inputs'][key] = digest(raw).hex()

    def groups(self,day):
        def valid(a):
            return a[(a['a']<=day)&(day<a['b'])].tolist()
        province={(x,y):v for x,y,v,_,_ in valid(self.points[0])}
        parents={}
        groups={}
        for x,y,v,_,_ in valid(self.points[1]):
            group=province.get((x,y))
            members=[] if group else [(x,y)]
            if group:
                if group in parents:raise ValueError('duplicate province witness')
                parents[group]=members
            groups[x,y]=(v,members)
        for xy,k in province.items():
            if k in parents:parents[k].append(xy)
        return groups

    def modern(self, g, directory, incidence):
        dates = np.fromfile(g/'dates.bin','<i4').tolist()
        if dates != self.dates[self.dates.index(WORLD):]:
            raise ValueError('Graph calendar differs from composition')
        if not directory or not incidence.final:
            raise ValueError('The ring writer must retain the original boundary incidence')
        final = {}
        cursor = 0
        expected = iter((self.base/'units.idx').read_bytes().decode('ascii').splitlines())
        for level,owner,label,pos,size in directory:
            code = self.codes.get(self.names[owner])
            if level not in (0,1,2) or pos!=cursor or size<36 or (
                    code and next(expected,None)!=f'{level} {code} {pos} {size}'):
                raise ValueError('Invalid topology unit directory')
            cursor += size
            if level:
                key = (level,(owner<<32)|label)
                if key in final:raise ValueError('Duplicate topology key')
                final[key] = pos,size
        if next(expected,None) is not None or cursor!=(self.base/'units.bin').stat().st_size:
            raise ValueError('Incomplete topology unit directory')
        nodes=np.fromfile(g/'seeds.bin','<f8').reshape(-1,2)
        positions={tuple(xy):i for i,xy in enumerate(nodes)}
        if len(positions)!=len(nodes):
            raise ValueError('Non-unique topology witness')
        states=np.memmap(g/'states.bin',mode='r',dtype='<u4').reshape(len(dates)-1,len(nodes),3)
        # Bind the final period to the exact offsets of the released artwork.
        references={}
        formal=set()

        with (self.base/'units.bin').open('rb') as stream:
            for i,level,catalog,new in operators().vector('jurisdictionLines',g,unit_history=True,incidence=incidence):
                start,end=dates[i:i+2]
                if level==1:
                    groups=self.groups(start)
                    row=states[i].tolist()
                if i==len(states)-1:
                    for k,seq in catalog.items():
                        ref=final.pop((level,k),None)
                        if ref is None:continue  # Degenerate float32 shell.
                        offset,size=ref
                        formal.add(seq)
                        stream.seek(offset)
                        references[seq]=(offset,size,*struct.unpack('<4d',stream.read(32)))
                for sequence,raw in new.items():references[sequence]=self.emit(raw)
                def rows():
                    for parent,(owner,children) in groups.items():
                        for xy in ([parent] if level==1 else children):
                            face,group,who=row[positions[xy]]
                            if who!=owner:raise ValueError(('wrong point owner',start,xy,owner,who))
                            label=group if level==1 and group else face+len(nodes)
                            seq=catalog.get((owner<<32)|label)
                            if level==2 and seq in references:
                                incidence.bind(seq,references[seq][0],seq in formal,i)
                            yield (level+(8 if seq in formal else 0),owner,*xy,*parent),references.get(seq)
                self.period(start,end,rows())
                if level==2:print('world',i,len(self.rows),self.body.tell(),flush=True)

        if final:raise ValueError('Unbound final-period geometry')

    def earlier(self,first,last):
        """Decode the existing historical projection without using any modern
        underlay. Internal edges have float64 endpoints, coast rings float32."""
        import shapely as sh
        from collections import defaultdict
        from functools import lru_cache
        def day(value):return int(np.datetime64(value).astype(int))
        def key(xy):return np.ascontiguousarray(xy,dtype='<f4').view('u8').ravel()
        def load(name):
            index=json.loads((self.base/(name+'.json')).read_bytes())
            chunks=[r for r in index['chunks'] if not r['lod'] and r['fromYear']<1900]
            # Earlier chunks can be interleaved with gigabytes of modern data.
            # Read nearby spans together, retaining the original directory order.
            items=[None]*len(chunks)
            with (self.base/index['segments']).open('rb') as f:
                start=end=0
                for i,r in sorted(enumerate(chunks),key=lambda pair:pair[1]['offset']):
                    pos,size=r['offset'],r['count']*32
                    if pos+size>end:
                        start=pos
                        f.seek(start)
                        blob=f.read(max(1<<20,size))
                        end=start+len(blob)
                    items[i]=np.frombuffer(blob,'<f8',r['count']*4,pos-start).reshape(-1,2,2)
            periods=np.repeat([(day(r['fromDate']),day(r['untilDate'])) for r in chunks],list(map(len,items)),axis=0)
            return np.vstack(items),periods
        admin,calendar=load('region-field')
        boundary,terms=load('region-perimeters')
        nodes=np.unique(np.r_[key(admin),key(boundary)])
        history=self.plan['history']
        refs=[(day(r['fromDate']),day(r['untilDate']),r['byteOffset'],r['byteLength'],self.owners[r['polityIndex']])
              for r in history['records'] if r['fromYear']<1900 and r['byteLength']]

        @lru_cache(maxsize=120)
        def shore(offset,length):
            stream.seek(offset)
            raw=stream.read(length)
            n=struct.unpack_from('<I',raw,32)[0]
            header=36+24*n
            nr=struct.unpack_from('<I',raw,header)[0]
            counts=np.frombuffer(raw,'<u4',nr,header+8)
            xy=np.frombuffer(raw,'<f4',offset=header+8+4*nr).reshape(-1,2)
            keys=key(xy)
            ix=np.searchsorted(nodes,keys).clip(max=len(nodes)-1)
            joints=np.flatnonzero(nodes[ix]==keys)
            # Keep uncut coastal chains; political edges are restored from
            # the high precision dated perimeter, exactly once.
            segments=[];rings=[];off=0
            for size in counts.tolist():
                left,right=np.searchsorted(joints,[off,off+size])
                anchors=joints[left:right]
                if not len(anchors):
                    rings.append(sh.LineString(np.r_[xy[off:off+size],xy[off:off+1]]))
                else:
                    for a,b in zip(anchors.tolist(),np.roll(anchors,-1).tolist()):
                        path=xy[a:b+1] if b>a else np.r_[xy[a:off+size],xy[off:b+1]]
                        segments.append((int(keys[a]),int(keys[b]),path))
                off+=size
            return rings,segments

        @lru_cache(maxsize=12)
        def masks(ref,pages):
            edges=boundary[np.frombuffer(pages,'i4')]
            pairs=key(edges).reshape(-1,2).tolist()
            remove={tuple(sorted(pair)) for pair in pairs}
            paths=[]
            for pos,size in ref:
                rings,chains=shore(pos,size)
                paths.extend(rings)
                for a,b,xy in chains:
                    if len(xy)==2 and (min(a,b),max(a,b)) in remove:continue
                    paths.append((a,b,xy))
            return paths

        @lru_cache(maxsize=128)
        def original(offset,length):
            stream.seek(offset)
            raw=stream.read(length)
            n=struct.unpack_from('<I',raw,32)[0]
            header=36+24*n
            nr=struct.unpack_from('<I',raw,header)[0]
            counts=np.frombuffer(raw,'<u4',nr,header+8)
            xy=np.frombuffer(raw,'<f4',offset=header+8+4*nr).reshape(-1,2)
            rings=np.split(xy,counts.cumsum()[:-1])
            pieces=[]
            for i in range(n):
                first,count=struct.unpack_from('<II',raw,52+24*i)
                pieces.append(sh.Polygon(rings[first],rings[first+1:first+count]))
            return sh.STRtree(pieces)

        def standalone(units,missing,start):
            by_owner=defaultdict(list)
            for p,(owner,_) in units.items():by_owner[owner].append(p)
            candidates={units[p][0] for p in missing}
            for a,b,pos,size,owner in refs:
                if owner not in candidates or not a<=start<b:continue
                tree=original(pos,size)
                available=by_owner[owner]
                v,u=sh.STRtree(sh.points(available)).query(tree.geometries,predicate='contains')
                unique=(np.bincount(u)[u]==1)&(np.bincount(v)[v]==1)
                for i,j in zip(u[unique],v[unique]):
                    if available[i] in missing:yield available[i],tree.geometries[j]

        def encode(poly):
            parts=[p for p in sh.get_parts(poly) if p.geom_type=='Polygon' and p.area>0]
            if not parts:return
            rings=[];out=io.BytesIO()
            out.write(struct.pack('<4dI',*sh.total_bounds(parts),len(parts)))
            for p in parts:
                shell=sh.get_rings(p)
                out.write(struct.pack('<4fII',*p.bounds,len(rings),len(shell)))
                rings.extend(sh.get_coordinates(r)[:-1].astype('<f4') for r in shell)
            counts=np.array([len(r) for r in rings],'<u4')
            out.write(struct.pack('<II',len(counts),counts.sum()))
            out.write(counts.tobytes())
            out.write(np.concatenate(rings).tobytes())
            return self.emit(out.getvalue())

        counties={};provinces={}
        with (self.base/history['binFile']).open('rb') as stream:
            for index,period in reversed(list(enumerate(self.plan['periods']))):
                start,end=period['start'],period['end']
                if start>=WORLD or not first<=index<last:continue
                pick=(calendar[:,0]<=start)&(start<calendar[:,1])
                use=np.flatnonzero((terms[:,0]<=start)&(start<terms[:,1])).astype('i4')
                arcs=np.vstack([boundary[use],admin[pick]])
                v=arcs.reshape(-1,2)
                _,i,n=np.unique(v.view('V16'),return_index=True,return_counts=True)
                tips=v[i[n==1]]
                junctions=dict(zip(key(tips).tolist(),tips))
                ref=tuple((o,l) for a,b,o,l,_ in refs if a<=start<b)
                lines=[]
                for chain in masks(ref,use.tobytes()):
                    if isinstance(chain,tuple):
                        a,b,path=chain
                        if a in junctions or b in junctions:
                            path=path.astype('<f8')
                            if a in junctions:path[0]=junctions[a]
                            if b in junctions:path[-1]=junctions[b]
                        lines.append(sh.LineString(path))
                    else:lines.append(chain)
                # GEOS only assembles pre-noded linework. It never decides
                # ownership. Holes remain attached to their original shell.
                polygons=sh.get_parts(sh.polygonize(np.r_[sh.linestrings(arcs),lines]))
                groups=self.groups(start)
                units={p:(owner,parent) for parent,(owner,children) in groups.items() for p in children}
                pts=list(units)
                b,a=sh.STRtree(sh.points(pts)).query(polygons,predicate='contains')
                province=self.points[0]
                admin_points={(x,y) for x,y,*_ in province[(province['a']<=start)&(start<province['b'])].tolist()}
                valid,covered=face_witnesses(b,a,pts,units,admin_points)
                # Shared political witnesses still name just one administrative ring.
                # Polygonization is double precision, the selectable record is float32.
                multiplicity=np.bincount(b)
                shared=b[valid & (multiplicity[b]>1)]
                missing=set(pts).difference(pts[j] for j in covered)
                present={units[pts[j]][1] for j in a[valid]}
                isolated=[(p,poly) for p,poly in standalone(units,missing,start)
                          if units[p][1] not in present and len(groups[units[p][1]][1])==1]
                if len(shared):
                    assigned=[*polygons[b[valid & (multiplicity[b]==1)]],*(poly for _,poly in isolated)]
                    tree=sh.STRtree(assigned)
                    for face in shared:
                        shape=merged_unit_polygon(polygons[face])
                        candidates=tree.geometries[tree.query(shape)]
                        adjacent=sh.transform(candidates,lambda xy:xy.astype('<f4').astype('<f8'))
                        broken=~sh.is_valid(adjacent)
                        adjacent[broken]=sh.make_valid(adjacent[broken],method='structure',keep_collapsed=False)
                        overlaps=adjacent[sh.relate_pattern(adjacent,shape,'T********')]
                        polygons[face]=clip_selection_face(shape,overlaps) if len(overlaps) else shape
                rows=[];parents=defaultdict(list)
                for j,k,buf in zip(a[valid],b[valid],sh.to_wkb(polygons[b[valid]])):
                    p=pts[j]
                    owner,parent=units[p]
                    token=digest(buf)
                    if token not in counties:counties[token]=encode(polygons[k])
                    item=counties[token]
                    if not item:continue
                    rows.append(((2,owner,*p,*parent),item))
                    parents[parent].append((k,item))
                # Some isolated coasts have no administrative arc at all.
                # Bind only a unique covered witness of the same official owner.
                for p,poly in isolated:
                    owner,parent=units[p]
                    token=digest(sh.to_wkb(poly))
                    if token not in counties:counties[token]=encode(poly)
                    item=counties[token]
                    if item:
                        rows.append(((2,owner,*p,*parent),item))
                        parents[parent].append((-1,item))
                for parent,pieces in parents.items():
                    owner,children=groups[parent]
                    if len(pieces)==1:item=pieces[0][1]
                    else:
                        signature=tuple(sorted(r[0] for _,r in pieces))
                        if signature not in provinces:
                            shapes=polygons[[k for k,_ in pieces]]
                            try:merged=sh.coverage_union_all(shapes)
                            except sh.GEOSException:merged=sh.union_all(sh.make_valid(shapes))
                            provinces[signature]=encode(merged)
                        item=provinces[signature]
                    rows.append(((1,owner,*parent,*parent),item))
                self.period(start,end,rows)
                if index%10==0:print('early',index,start,len(rows)-len(parents),len(units),len(self.rows),self.body.tell(),flush=True)

    def prior_periods(self,workers=4):
        # Pass the pending plan once per process. Never read a previous release's
        # composition while combining freshly generated segments and shapes.
        from concurrent.futures import ProcessPoolExecutor
        end=self.dates.index(WORLD)
        windows=[(max(0,i-16),i) for i in range(end,0,-16)]
        with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1,workers,len(windows)),
                                 initializer=init_worker,initargs=(self.release,self.plan)) as pool:
            for batch,(rows,blob) in enumerate(pool.map(compile_window,windows,buffersize=workers)):
                mapping={}
                for key,runs in rows.items():
                    pos,size=key[6:8]
                    if pos not in mapping:mapping[pos]=self.emit(blob[pos:pos+size])
                    periods=self.rows.setdefault((*key[:6],*mapping[pos]),[])
                    for a,b in runs:
                        if periods and periods[-1][0]==b:periods[-1][0]=a
                        else:periods.append([a,b])
                print('merged',batch+1,len(windows),self.body.tell(),flush=True)

    def islands(self):
        info=json.loads((self.data/'边界场/field.json').read_bytes())['exterior']
        with (self.data/'边界场/exterior.bin').open('rb') as stream:
            stream.seek(info['offset'])
            raw=stream.read(info['size'])
        if not digest(raw).hex()==info['sha256']==self.plan['inputs']['边界场/exterior.bin']:raise ValueError('Invalid coast')
        script="""import {build} from 'esbuild';import {readFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
const {islandDirectory}=await import(pathToFileURL(process.argv[1]));
const contents=\"export {EARTH_R} from './b-code-图引擎/contracts/globe.ts';export {BoundsIndex} from './b-code-图引擎/src/spatial-index.ts';\";
const {outputFiles:[js]}=await build({stdin:{contents,resolveDir:process.cwd()},platform:'node',format:'esm',bundle:true,write:false});
const {EARTH_R,BoundsIndex}=await import('data:text/javascript;base64,'+Buffer.from(js.contents).toString('base64'));
const data=readFileSync(0);
process.stdout.write(JSON.stringify(islandDirectory(data.buffer.slice(data.byteOffset,data.byteOffset+data.byteLength),EARTH_R,BoundsIndex)));"""
        table=subprocess.check_output(['node','--input-type=module','-e',script,Path(__file__).with_name('island-directory.ts')],cwd=CORE,input=raw)
        items=json.loads(table)
        if not items:raise ValueError('Empty coast')
        for item in items:
            offset,size=item['rings'][0]
            if tuple(item['sample'][:2])!=struct.unpack_from('<dd',raw,offset):raise ValueError('Invalid coast anchor')
            if any(o<0 or n<64 or n%16 or o+n>len(raw) for o,n in item['rings']):raise ValueError('Invalid coast range')
        self.write('islands.idx',table)


def init_worker(release, plan):
    global _worker
    _worker=PointUnits(release, plan)


def compile_window(window):
    _worker.earlier(*window)
    rows,blob=_worker.rows,_worker.body.getvalue()
    _worker.rows={}
    _worker.shapes.clear()
    _worker.body=io.BytesIO()
    return rows,blob


def prefix_hash(path,size):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while size>0:
            block=f.read(min(size,4<<20))
            if not block:raise ValueError('truncated selection input '+path.name)
            size-=len(block)
            h.update(block)
    return h.hexdigest()


def early_source(atlas):
    """Hash only the exact inputs read by earlier(), including shared prefixes."""
    inputs=atlas.plan['inputs']
    def metadata(key):
        raw=(atlas.data/key).read_bytes()
        if digest(raw).hex()!=inputs[key]:raise ValueError('stale '+key)
        return json.loads(raw)
    early=['one-administrative-witness-v3',atlas.dates[:atlas.dates.index(WORLD)+1],atlas.owners]
    early.extend(digest(a[a['a']<WORLD]).hex() for a in atlas.points)
    for name,binary in [('region-field','region-segments.bin'),('region-perimeters','region-perimeters.bin')]:
        index=metadata(POINT_PREFIX+name+'.json')
        if index['segments']!=binary or index['segmentSha256']!=inputs[POINT_PREFIX+binary]:
            raise ValueError('unverified '+name)
        rows=[r for r in index['chunks'] if not r['lod'] and r['fromYear']<1900]
        end=max(r['offset']+r['count']*32 for r in rows)
        early.extend([rows,prefix_hash(atlas.base/binary,end)])
    history=atlas.plan['history']
    if history['binFile']!='shapes.bin' or history['binSha256']!=inputs[POINT_PREFIX+'shapes.bin']:
        raise ValueError('unverified historical shapes')
    rows=[r for r in history['records'] if r['fromYear']<1900 and r['byteLength']]
    end=max(r['byteOffset']+r['byteLength'] for r in rows)
    early.extend([rows,prefix_hash(atlas.base/'shapes.bin',end)])

    return digest(json.dumps(early,sort_keys=True).encode()).hex()


def compile_units(release,graph,plan,directory,previous,files,incidence):
    """Reuse a parent's immutable early/coast objects only for identical inputs."""
    from storage import boundary_arcs as ba
    atlas=PointUnits(release,plan)
    coast=plan['inputs']['边界场/exterior.bin']
    early=early_source(atlas)
    def reusable(field,value,names):
        if previous.get('version')!=1 or previous.get(field)!=value:
            return False
        for name in names:
            key = POINT_PREFIX+name
            if (release/key).exists() or key not in files or files[key]!=plan['inputs'].get(key):
                return False
            if filehash(DATA/key)!=files[key]:
                raise ValueError('Unverified inherited outline '+key)
        return True

    # Release scratch blocks from the line pass before budgeting the second pass.
    import cupy as cp
    pool=cp.get_default_memory_pool()
    pool.free_all_blocks()
    original=pool.get_limit()
    free,_=cp.cuda.runtime.memGetInfo()
    budget=min(11*2**29,free-3*2**30,original or free)
    if budget < 2**30:
        raise RuntimeError('内点政权场地块编译的空闲显存不足')
    try:
        pool.set_limit(size=budget)
        atlas.modern(graph,directory,incidence)
    finally:
        pool.free_all_blocks()
        pool.set_limit(size=original)
    atlas.save('world')
    if not reusable('earlySource',early,['early-units.idx','early-units.bin']):
        atlas.prior_periods()
        atlas.save('early')
    else:
        _,atlas.early_arcs=ba.sections((DATA/ba.KEY).read_bytes(),files)
    world=ba.encode(incidence.arcs())
    ba.write(release,plan['inputs'],world,atlas.early_arcs)
    if not reusable('coastSource',coast,['islands.idx']):
        atlas.islands()
    plan['pointUnits']=dict(version=1,worldStart=WORLD,earlySource=early,coastSource=coast)
    validate_mapping(plan,plan['inputs'])


def validate_mapping(plan, files):
    spec = plan.get('pointUnits', {})
    inputs = plan['inputs']
    if (spec.get('version') != 1 or spec.get('worldStart') != WORLD
            or len(spec.get('earlySource','')) != 64
            or spec.get('coastSource') != files['边界场/exterior.bin']
            or any(k not in inputs or inputs[k]!=files.get(k)
                   for k in MEMBERS | {POINT_PREFIX+'units.bin',POINT_PREFIX+'units.idx'})):
        raise ValueError('Incomplete or stale point mapping')


IMPRINTS = frozenset(layer+'/name-ink.json' for layer in LAYERS)


def rebind_imprints(old, new, read, before, composition):
    """Only the point directory changed. Keep the existing glyphs and placement."""
    from storage.point_names import COMPOSITION
    from storage.admin_imprint import encode
    def artwork(plan):
        return {**{k:v for k,v in plan.items() if k not in ('inputs','pointUnits')},
                'inputs':{k:v for k,v in plan['inputs'].items() if k not in MEMBERS}}
    if artwork(old)!=artwork(new):
        raise ValueError('Changed artwork requires baking administrative imprints')
    for key in sorted(IMPRINTS):
        meta = read(key)
        if (meta['sources'].get(COMPOSITION)!=before[COMPOSITION] or
                any(before.get(k)!=v for k,v in meta['sources'].items())):
            raise ValueError('Stale administrative imprint '+key)
        yield key, encode({**meta,'sources':{**meta['sources'],COMPOSITION:composition}})


def validate_release(before, after, plan):
    from storage.point_names import COMPOSITION
    changed = {k for k in after if before.get(k) != after[k]}
    if (before.keys()-after.keys() or changed - MEMBERS - IMPRINTS - {COMPOSITION} or
            not IMPRINTS <= changed or
            COMPOSITION not in changed or any(after.get(k)!=v for k,v in plan['inputs'].items())):
        raise ValueError('Unexpected changes in point mapping release')
    validate_mapping(plan, after)
