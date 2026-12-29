"""NOMOS-BOUNDARY-HOT-001. Local compilation of closed, dated source edits."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import struct
import numpy as np
import shapely as sh
from storage import boundary_edit as ed, boundary_field as bf, point_units as pu
from storage import modern_gaps as mg, great_lakes as gl, field_store as fs
from storage.point_names import encode
from storage import boundary_ranges as br
from storage.field_sources import cache, DATA, POINT_PREFIX as P

PLAN=P+'composition.json'
LEVEL=P+'membership-levels.json'
INDEX=P+'ownership.idx'
SHAPES=P+'shapes.bin'
ADMIN=P+'region-field.json'
SEG=P+'region-segments.bin'
UNITS=P+'early-units.bin'
ROWS=P+'early-units.idx'


def spans(items):
    dates=sorted(set(items))
    return zip(dates,dates[1:])


def segment_ranges(rows,t,role=1):
    return rows['xy'][ed.dated(rows,t,t+1,role)]


def windows(live,draft,report,layers):
    # Reconstruct the delta from the canonical source, never replay a saved command.
    for job in report['edits']:
        a,b=map(bf.day,(job['start'],job['until']))
        box=job['bounds']
        role=job['role']
        if a<pu.WORLD<b:raise ValueError('Split edit at 1900')
        before,after=[d.query(a,b,box) for d in (live,draft)]
        points,locked=ed.context(a,b,box,layers)
        base,cur=segment_ranges(before,a,role),segment_ranges(after,a,role)
        removed=base[~np.isin(ed.keys(base),ed.keys(cur))]
        added=cur[~np.isin(ed.keys(cur),ed.keys(base))]
        if (len(removed),len(added))!=(job['remove'],job['add']):
            raise ValueError('Edits must describe disjoint source windows')
        checked=ed.validate(before,after,removed,added,role,a,b,box,points,locked,job.get('partition'))
        yield a,b,removed,added,checked['periods'],before,after,points,role


def verify_source(live,draft,jobs):
    """Prove that every changed page contains exactly the authorized dated delta."""
    from collections import Counter
    def header(d):
        return {k:v for k,v in d.meta.items() if k not in
                ('count','historicalCount','pages','periods','sha256')}
    if header(live)!=header(draft):raise ValueError('Non-geometric metadata changed')
    def key(p):
        return json.dumps(dict(p,offset=0),sort_keys=True)
    common=Counter(map(key,live.pages))&Counter(map(key,draft.pages))
    def changed(d):
        known=common.copy()
        out=[]
        end=0
        for i,p in enumerate(d.pages):
            if p['offset']!=end:raise ValueError('Non-contiguous page')
            end+=p['size']
            k=key(p)
            if known[k]:
                known[k]-=1
                continue
            out.append(bf.expand_periods(bf.verify_page(d.blob(i),p,roles=True)))
        return np.concatenate(out) if out else np.empty(0,bf.ROLE_RAW)
    expected=changed(live)
    actual=changed(draft)
    # Save rows that are never removed for the final, exact event comparison.
    # A long dated edit can otherwise rescan millions of unrelated edges per cut.
    cuts=[job[2] for job in jobs if len(job[2])]
    untouched=[]
    if cuts:
        targets=np.unique(ed.keys(np.vstack(cuts)))
        touched=np.isin(ed.keys(expected['xy']),targets)
        untouched.append(expected[~touched])
        expected=expected[touched]
    # Concurrent inserts have no predecessor in the changed pages.
    additions=[]
    for a,b,cut,add,*_ in jobs:
        role=_[-1] if _ else 1
        if len(cut):
            if additions:
                expected=np.concatenate([expected,*additions])
                additions.clear()
            hit=ed.dated(expected,a,b,role)&np.isin(ed.keys(expected['xy']),ed.keys(cut))
            expected=ed.remove_roles(expected,hit,a,b,role)
        extra=np.empty(len(add),bf.ROLE_RAW)
        extra['xy'],extra['start'],extra['end'],extra['flags']=add,a,b,role
        if cuts and len(extra):
            needed=np.isin(ed.keys(add),targets)
            untouched.append(extra[~needed])
            extra=extra[needed]
        if len(extra):additions.append(extra)
    if additions or untouched:expected=np.concatenate([expected,*additions,*untouched])
    dtype='V'+str(bf.ROLE_RAW.itemsize)
    # Sealing coalesces adjacent jobs on the same segment. Compare the merged
    # events, preserving multiplicity, exact coordinates, flags and every date.
    def events(rows):
        rows=rows.copy()
        rows=rows[np.lexsort((rows['start'],rows['flags'],ed.keys(rows['xy'])))]
        if not len(rows):return rows.view(dtype)
        same=(ed.keys(rows['xy'][:-1])==ed.keys(rows['xy'][1:]))&(rows['flags'][:-1]==rows['flags'][1:])
        if np.any(same & (rows['end'][:-1]>rows['start'][1:])):raise ValueError('Duplicate dated source edge')
        join=same & (rows['end'][:-1]==rows['start'][1:])
        out=rows[np.r_[True,~join]]
        out['end']=rows['end'][np.r_[~join,True]]
        return out.view(dtype)
    if not np.array_equal(events(expected),events(actual)):
        raise ValueError('Changes outside the verified intervals')


def boxes(xy):
    v=xy.reshape(-1,2)/6378137.
    v[:,1]=np.arctan(np.sinh(v[:,1]))
    return np.degrees([*v.min(0),*v.max(0)]).tolist()


def split_chunk(c,a,b):
    return dict(c,fromDate=ed.stamp(a),untilDate=ed.stamp(b),
                fromYear=int(ed.stamp(a)[:4]),toYear=int(ed.stamp(b-1)[:4]))


class Product:
    """Append new ranges after an immutable payload, preserving every inherited offset."""
    def __init__(self,key,files):
        self.key=key
        self.base=DATA/key
        self.size=self.base.stat().st_size
        self.parts={}
        self.end=self.size

    def append(self,raw):
        token=sha256(raw).digest()
        if token not in self.parts:
            self.parts[token]=self.end,raw
            self.end+=len(raw)
        return self.parts[token][0]

    def publish(self,files):
        if not self.parts:return files[self.key]
        return br.tail(files,self.key,self.size,[raw for _,raw in self.parts.values()])

    def read(self,offset,size):
        if offset>=self.size:
            for off,data in self.parts.values():
                if off==offset and len(data)==size:return data
            raise ValueError('Unknown pending range')
        with self.base.open('rb') as f:
            f.seek(offset)
            return f.read(size)


def seam_origin(index,segments,a,b,add):
    """An endpoint on a political perimeter may have no administrative line."""
    ends=ed.degrees(add)
    if len(ends)!=2:raise ValueError('Expected two administrative junctions')
    locations={p:boxes(np.array([p]))[:2] for p in ends}
    hits=defaultdict(list)
    for c in index['chunks']:
        if c['lod']:continue
        lo,hi=bf.interval(c)
        if lo>=b or hi<=a:continue
        w,s,e,n=c['bounds']
        nearby=[p for p,(x,y) in locations.items() if w-1e-9<=x<=e+1e-9 and s-1e-9<=y<=n+1e-9]
        if not nearby:continue
        xy=np.frombuffer(segments.read(c['offset'],c['count']*32),'<f8').reshape(-1,2)
        for p in nearby:
            if np.any((xy==p).all(axis=1)):
                hits[c['iso'],c['early']].append((max(lo,a),min(hi,b)))
    if len(hits)!=1 or bf.merged(next(iter(hits.values())))!=[(a,b)]:
        raise ValueError('Ambiguous historical administrative origin')
    return next(iter(hits))


def admin(index,segments,window,kind=None):
    a,b,remove,add,*_=window
    if isinstance(kind,dict):
        from storage.boundary_dissolve import revise_lines
        return revise_lines(index,segments,window,kind)
    if not len(remove):
        if not kind:raise ValueError('An administrative edit needs its original shared chain')
        iso,level=kind
        iso,early=seam_origin(index,segments,a,b,add) if a<pu.WORLD else (iso,False)
        chunk=split_chunk(dict(iso=iso,level=level,early=early,count=len(add),
                               offset=segments.append(add.tobytes()),bounds=boxes(add)),a,b)
        index['chunks'].extend(dict(chunk,lod=i) for i in (0,1))
        return 1
    cut=sh.line_merge(sh.multilinestrings(ed.lines(remove)))
    zone=sh.buffer(cut,.00001,quad_segs=2)
    sh.prepare(zone)
    # Search with the same tolerance as the exact coverage test, including
    # parallels whose inverse Mercator latitude rounds by one ULP.
    w,s,e,n=boxes(np.asarray(zone.bounds).reshape(1,4))
    pending=[]
    coverage=defaultdict(float)
    for c in index['chunks']:
        lo,hi=bf.interval(c)
        x,y,u,v=c['bounds']
        if lo>=b or hi<=a or w>u or s>v or e<x or n<y:continue
        pending.append(c)
    def group(c):
        return tuple(c[k] for k in ('iso','level','early','fromDate','untilDate'))
    touched={}
    mask={}
    for c in pending:
        if c['lod']:continue
        x=np.frombuffer(segments.read(c['offset'],c['count']*32),'<f8').reshape(-1,4)
        ls=ed.lines(x)
        hit=sh.covers(zone,ls)
        if not hit.any():continue
        mask[id(c)]=x[~hit]
        touched[group(c)]=c
        lo,hi=bf.interval(c)
        length=float(sh.length(ls[hit]).sum())
        coverage[max(lo,a)]+=length
        coverage[min(hi,b)]-=length
    length=0
    for t in sorted({a,b,*coverage}):
        length+=coverage[t]
        if t<b and not np.isclose(length,cut.length,atol=.002,rtol=1e-10):
            raise ValueError(('Ambiguous administrative coverage',ed.stamp(t),length,cut.length))
    kinds={(k[0],k[1],k[2]) for k in touched}
    if len(kinds)!=1:raise ValueError(('Unresolved administrative lineage',kinds))
    iso,level,_=next(iter(kinds))
    if kind and (kind[1]!=level or a>=pu.WORLD and kind[0]!=iso):raise ValueError(('Wrong administrative seam',kind,kinds))
    if kind:
        # A simplified administrative arc skips raw vertices but preserves its
        # junctions. Remove only the matching run, never change neighbouring LODs.
        vertices=list(cut.coords)
        rank={xy:i for i,xy in enumerate(vertices)}
        if len(rank)!=len(vertices):raise ValueError('Expected an open seam')
        spans_by_lod=defaultdict(list)
        for c in pending:
            if group(c) not in touched or not c['lod']:continue
            xy=np.frombuffer(segments.read(c['offset'],c['count']*32),'<f8').reshape(-1,4)
            hits=[]
            for i,(x,y,u,v) in enumerate(xy):
                if (x,y) in rank and (u,v) in rank:
                    hits.append(i)
                    spans_by_lod[group(c),c['lod']].append(sorted((rank[x,y],rank[u,v])))
            if hits:mask[id(c)]=np.delete(xy,hits,axis=0)
        for key in {(group(c),c['lod']) for c in index['chunks'] if c['lod'] and group(c) in touched}:
            pos=0
            for first,last in sorted(spans_by_lod[key]):
                if first!=pos:raise ValueError('Discontinuous simplified seam')
                pos=last
            if pos!=len(vertices)-1:raise ValueError('Incomplete simplified seam')
        result=[]
        for c in index['chunks']:
            if id(c) not in mask:
                result.append(c)
                continue
            lo,hi=bf.interval(c)
            for x,y in bf.subtract((lo,hi),[(a,b)]):result.append(split_chunk(c,x,y))
            xy=mask[id(c)]
            if not len(xy):continue
            target=split_chunk(c,max(lo,a),min(hi,b))
            target.update(count=len(xy),offset=segments.append(xy.tobytes()),bounds=boxes(xy))
            result.append(target)
        index['chunks']=result
        return len(mask)
    # The simplified chunks need not have a one-to-one correspondence with
    # raw segments. Regroup only the dated slices whose linework was edited.
    result=[]
    for c in index['chunks']:
        if group(c) not in touched:
            result.append(c)
            continue
        lo,hi=bf.interval(c)
        for x,y in bf.subtract((lo,hi),[(a,b)]):result.append(split_chunk(c,x,y))
        if c['lod']:continue
        target=split_chunk(c,max(lo,a),min(hi,b))
        if id(c) in mask:
            xy=mask[id(c)]
            if not len(xy):continue
            target.update(count=len(xy),offset=segments.append(xy.tobytes()),bounds=boxes(xy))
        result.extend(dict(target,lod=level) for level in (0,1))
    if len(add):
        c=split_chunk(next(iter(touched.values())),a,b)
        c.update(count=len(add),offset=segments.append(add.tobytes()),bounds=boxes(add))
        result.extend(dict(c,lod=level) for level in (0,1))
    index['chunks']=result
    return len(mask)


def payload(geom):
    parts=[p for p in sh.get_parts(geom) if p.geom_type=='Polygon' and p.area>0]
    if not parts:raise ValueError('Empty unit')
    out=bytearray(struct.pack('<4dI',*sh.total_bounds(parts),len(parts)))
    rings=[]
    for part in parts:
        paths=sh.get_rings(part)
        out.extend(struct.pack('<4fII',*part.bounds,len(rings),len(paths)))
        rings.extend(sh.get_coordinates(r)[:-1].astype('<f4') for r in paths)
    counts=np.array(list(map(len,rings)),'<u4')
    out.extend(struct.pack('<II',len(rings),int(counts.sum())))
    out.extend(counts.tobytes())
    out.extend(np.vstack(rings).tobytes())
    return bytes(out)


def changed_faces(left,right):
    a,b=ed.faces(left),ed.faces(right)
    ka,kb=[sh.to_wkb(sh.normalize(v)) for v in (a,b)]
    return a[~np.isin(ka,kb)],b[~np.isin(kb,ka)]


def local_faces(job):
    _,_,_,_,dates,left,right,witnesses,role=job
    for q in dates:
        t,u=bf.day(q['start']),bf.day(q['until'])
        before,after=changed_faces(segment_ranges(left,t),segment_ranges(right,t))
        if not len(before) or not len(after):raise ValueError('Open graph in source window')
        owners,province=[r[(r['start']<=t)&(r['end']>t)] for r in witnesses]
        pts=sh.points(owners['xy'])
        idx=sh.STRtree(pts)
        def label(face):
            hits=owners[idx.query(face,predicate='contains')]
            ids=set(map(int,hits['id']))
            if len(ids)>1:raise ValueError(('Mixed source face',ed.stamp(t),ids))
            return (next(iter(ids)) if ids else None),[tuple(xy) for xy in hits['xy']]
        old=[(p,*label(p)) for p in before]
        new=[(p,*label(p)) for p in after]
        yield t,u,old,new,set(map(tuple,province['xy']))


def geometry(raw):
    return sh.union_all([gl.poly(g) for g in gl.polygons(raw)])


class UnitDirectory:
    """Both eras use row-specific intervals and immutable packed rings."""
    def __init__(self,files,key,body):
        self.data=Product(body,files)
        self.rows=list(pu.ROW.iter_unpack((DATA/key).read_bytes()))
        self.contacts=None
        self.partition_checks=[]
        self.dissolves=[]
        self.cuts=defaultdict(list)
        self.insert=defaultdict(list)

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


class Units(UnitDirectory):
    def __init__(self,files):
        super().__init__(files,ROWS,UNITS)
        self.by_point=defaultdict(list)
        for i,r in enumerate(self.rows):
            self.by_point[r[4:6]].append(i)

    def read(self,row):
        return self.data.read(*row[-2:])

    def change(self,t,u,prior,after,administrative):
        known={}
        for _,_,points in prior+after:
            for point in points:
                for i in self.by_point.get(point,()):
                    r=self.rows[i]
                    if r[0]>=u or r[1]<=t:continue
                    if r[4:6]!=r[6:8]:raise ValueError('Edit intersects a grouped administrative unit')
                    if r[2]==2:known[point]=r
                    self.cuts[i].append((t,u))
        for face,owner,points in after:
            if not owner:continue
            parents=administrative.intersection(points)
            if len(parents)>1:raise ValueError('Two administrative parents')
            if parents:point=next(iter(parents))
            else:
                # Stable original witness of the largest contributing cell.
                point=max(points,key=lambda pt:(known[pt][-1] if pt in known else 0,pt))
            geom=pu.merged_unit_polygon(face)
            # A predecessor unit can have a piece closed by the outer coast.
            # Preserve that piece if it lies outside the re-polygonized cells.
            if len(points)>1:
                for pt in points:
                    if pt not in known or any(pt in pts for _,_,pts in prior):continue
                    pos,size=known[pt][-2:]
                    original=geometry(self.data.read(pos,size))
                    geom=pu.merged_unit_polygon(gl.poly(sh.union(geom,original)))
            if not all(sh.contains_xy(geom,*pt) for pt in points):
                raise ValueError('Lost unit witness after rounding')
            raw=payload(geom)
            off=self.data.append(raw)
            identity=(owner,*point,*point,*geom.bounds,off,len(raw))
            for level in (1,2):
                self.insert[(level,*identity)].append((t,u))

    def finish(self):
        result,origins=super().finish()
        seen=defaultdict(list)
        for row in result:seen[row[2:6]].append(row[:2])
        for periods in seen.values():
            periods.sort()
            if any(a[1]>b[0] for a,b in zip(periods,periods[1:])):
                raise ValueError('Conflicting selected units')
        return result,origins

def history_change(prior,after):
    # Only the portions whose owner changes contribute new political geometry.
    def partition(rows):
        return {owner:sh.coverage_union_all([f for f,o,_ in rows if o==owner])
                for owner in {o for _,o,_ in rows if o}}
    old,new=partition(prior),partition(after)
    for owner in old.keys()|new.keys():
        a=old.get(owner,sh.Polygon())
        b=new.get(owner,sh.Polygon())
        # An internal seam can move on a day within the same polity interval.
        # Its dissolved footprint still uses the original political record.
        if a.equals(b):continue
        yield owner,gl.poly(b.difference(a)),gl.poly(a.difference(b))


def update_shapes(plan,files,changes,owners,levels,tiles):
    history=plan['history']
    body=Product(SHAPES,files)
    memo={}
    changed=set()
    with body.base.open('rb') as stream:
        for row in history['records']:
            owner=owners[row['polityIndex']]
            if owner['pointId'] not in changes:continue
            a,b=bf.day(row['fromDate']),bf.day(row['untilDate'])
            runs=[(t,u,gain,loss) for t,u,gain,loss in changes[owner['pointId']] if t<b and u>a]
            if not runs:continue
            if bf.merged((max(t,a),min(u,b)) for t,u,_,_ in runs)!=[(a,b)]:
                raise ValueError('Political edit must follow the composition calendar')
            offset,size=row['byteOffset'],row['byteLength']
            _,_,gain,loss=runs[0]
            if any(not (gain.equals(g) and loss.equals(l)) for _,_,g,l in runs[1:]):
                raise ValueError('Multiple political shapes during a single owner interval')
            key=offset,size,gain.wkb,loss.wkb
            if key not in memo:
                stream.seek(offset)
                parts=gl.polygons(stream.read(size))
                footprint=sh.union_all([gain,loss])
                touching=[p for p in parts if sh.box(*p.bounds).intersects(footprint)]
                untouched=[p for p in parts if not sh.box(*p.bounds).intersects(footprint)]
                x,y,r,s=footprint.bounds
                # Clip invalid, self-touching outline rings only after resolving
                # their winding. clip_by_rect on a raw ring can invert the lake.
                clips=[]
                for p in touching:
                    if sh.get_num_coordinates(p)<50000:
                        clips.append(gl.poly(p))
                    else:
                        clipped=gl.poly(sh.clip_by_rect(p,x-10,y-10,r+10,s+10))
                        checks=sh.point_on_surface(sh.get_parts(footprint))
                        if np.any(sh.contains(p,checks)!=sh.contains(clipped,checks)):
                            clipped=gl.poly(p).intersection(sh.box(x-10,y-10,r+10,s+10))
                        clips.append(clipped)
                local=sh.union_all(clips)
                # Original NMCC can already cover an administrative hole. Preserve
                # its exact bytes, including the indices used by control levels.
                delta=gain.difference(local).area+loss.intersection(local).area
                if delta<=max(1.,footprint.length*0.55):
                    memo[key]=None
                else:
                    local=sh.union_all([gl.poly(p) for p in touching])
                    patch=gl.poly(local.difference(loss).union(gain))
                    patch=pu.merged_unit_polygon(patch)
                    if patch.symmetric_difference(local).area>delta+2*(local.length+patch.length):
                        raise ValueError('Unexpected change beyond source footprint')
                    final=sh.GeometryCollection([*untouched,*sh.get_parts(patch)])
                    encoded=payload(final)
                    chunk=body.append(encoded)
                    meta=dict(byteOffset=chunk,byteLength=len(encoded),
                              bounds=list(struct.unpack_from('<4d',encoded)),
                              area=row['area']+2*(patch.area-local.area))
                    memo[key]=meta
                    # Test the serialized polygon, not just the double precision draft.
                    actual=geometry(encoded)
                    for tile in tiles[owner['pointId'],runs[0][0]]:
                        if not actual.covers(tile.representative_point()):
                            raise ValueError('Political witness missing after serialization')
            if memo[key]:
                row.update(memo[key])
                changed.add((row['fromDate'],owner['id']))
    history['binSha256']=body.publish(files)
    return changed


def cache_json(key,data,files):
    raw=encode(data)
    files[key]=fs.hash_bytes(raw)
    cache.publish_point([raw],files[key])


def label_children(meta,plan,owners,files):
    # An appended shape has its own bilingual province anchor membership.
    first=len(meta['children'])
    if first==len(meta['rows']):return
    by_date={(r['fromDate'],owners[r['polityIndex']]['id']):r for r in plan['history']['records']}
    province=mg.read('省份归属场/name-ink.json')['rows']
    anchors=np.array([[(entry[1]['x'],entry[1]['y']) for entry in row[2:]] for row in province])
    periods={i:day for day,ids in meta['periods'] for i in ids if i>=first}
    for i in range(first,len(meta['rows'])):
        rec=by_date[periods[i],meta['rows'][i][0]]
        geom=geometry(br.piece(files,SHAPES,rec['byteOffset'],rec['byteLength']))
        sh.prepare(geom)
        hits=sh.contains_xy(geom,anchors[:,:,0],anchors[:,:,1])
        meta['children'].append([np.flatnonzero(lang).tolist() for lang in hits.T])


def check_labels(root,files):
    # Paths and text runs are immutable. Only bindings and changed parent rows move.
    from storage import admin_imprint as ai
    province=json.loads((root/ai.PROVINCE/'points.json').read_bytes())
    sources=ai.sources(files,province)
    for layer in ai.LAYERS:
        key=layer+'/'+ai.META
        meta=json.loads((root/key).read_bytes())
        if meta['sources']!=sources or meta['sha256']!=files[layer+'/'+ai.INK]:
            raise ValueError('Stale name source '+key)
        if layer==ai.PROVINCE:
            count=len(meta['rows'])
        else:
            first=len(mg.read(key)['rows'])
            if len(meta['children'])!=len(meta['rows']) or any(
                not 0<=i<count for group in meta['children'][first:] for lang in group for i in lang):
                raise ValueError('Invalid changed label children')


def rebase_edits(release,previous,current,revisions):
    """The point sources are unchanged. Only dated county addresses may move."""
    if release['version']!=1 or release['base']!=previous:
        raise ValueError('归属增量与边界修改基线不一致')
    for key,(units,rows,_) in revisions.items():
        edits=[edit for period in release['periods'] if (period['start']<pu.WORLD)==(key==ROWS)
               for edit in period['edits']]
        if not edits:continue
        def groups(edit):
            return (release['blocks'][edit['block']] if 'block' in edit else edit)['groups']
        touched={tuple(p) for edit in edits for g in groups(edit) for p in g['members']}
        def counties(records):
            result=defaultdict(list)
            for i,row in enumerate(records):
                if row[2]&3==2 and row[4:6] in touched:
                    result[row[4:6]].append((row[0],row[1],row[3:8],i*pu.ROW.size))
            for spans in result.values():spans.sort()
            return result
        old,new=counties(units.rows),counties(rows)
        for edit in edits:
            a,b=edit['start'],edit['end']
            members={tuple(p) for g in groups(edit) for p in g['members']}
            owners={}
            for tile in edit['paint']:
                i,rem=divmod(tile['offset'],pu.ROW.size)
                if rem or not 0<=i<len(units.rows):raise ValueError('无效的归属增量偏移')
                r=units.rows[i]
                point=r[4:6]
                if r[2]&3!=2 or point not in members or r[0]>=b or r[1]<=a:
                    raise ValueError('归属增量引用已失效')
                owners[point]=tile['owner']
            paint=[]
            for point in sorted(members):
                before=[r for r in old[point] if r[0]<b and a<r[1]]
                after=[r for r in new[point] if r[0]<b and a<r[1]]
                if not before and not after:continue  # No outline for this subpixel point.
                cursor=a
                for start,end,identity,offset in after:
                    if max(start,a)!=cursor or not before or identity!=before[0][2]:
                        raise ValueError('历史边界与已发布归属点冲突')
                    if point in owners:paint.append(dict(offset=offset,owner=owners[point]))
                    cursor=min(end,b)
                if cursor!=b:raise ValueError('历史边界遗漏已发布归属点')
            edit['paint']=paint
    release['base']=current
    return release


def directory_for(directories,files,day):
    from storage import boundary_modern as modern
    key=ROWS if day<pu.WORLD else modern.KEY
    if key not in directories:directories[key]=(Units if key==ROWS else modern.World)(files)
    return directories[key]


def compile_local(root,files,*,incidence=None,refinement=None,administration=None):
    report=json.loads((root/'verified-source.json').read_bytes())
    live=ed.active()
    draft=ed.Draft.staged(root/'边界场',live)
    if report['parent']!=live.parent or report['base']!=live.meta['sha256'] or report['source']!=draft.meta['sha256']:
        raise ValueError('Stale source candidate')
    plan=mg.read(PLAN)
    plan['boundaryUpdate']=dict(previous=files[PLAN],source=report['source'],priorEdges=report['base'])
    if any(files[k]!=v for k,v in plan['inputs'].items()):raise ValueError('Stale composition')
    owners=mg.read('政权归属场/points.json')['polities']
    levels=mg.read(LEVEL)
    adm=mg.read(ADMIN)
    segments=Product(SEG,files)
    from storage import boundary_modern as modern, boundary_grades, boundary_arcs
    source=files.copy()
    directories={}
    changes=defaultdict(list)
    tiles=defaultdict(list)
    stats=[]
    layers={}
    if administration:
        jobs=administration.jobs
        if report['edits']!=administration.edits:raise ValueError('Dated partitions changed')
        for a,b,cut,add,role in jobs:
            stats.append(dict(start=a,end=b,bounds=boxes(np.vstack([cut,add])),
                              administrative=True,chunks=int(role&1 and not len(cut)),periods=1,
                              remove=len(cut),add=len(add)))
    elif refinement:
        jobs,binding=refinement
        if len(jobs)!=len(report['edits']):raise ValueError('Missing refinement window')
        for (a,b,cut,add,role),record in zip(jobs,report['edits']):
            if not record.get('refinement') or (a,b,role)!=(bf.day(record['start']),bf.day(record['until']),record['role']):
                raise ValueError('Wrong refinement window')
            stats.append(dict(start=a,end=b,bounds=boxes(np.vstack([cut,add])),administrative=False,
                              chunks=0,periods=1,remove=len(cut),add=len(add)))
    else:
        if any(e.get('refinement') for e in report['edits']):raise ValueError('Missing dated ring bindings')
        jobs=list(windows(live,draft,report,layers))
    verify_source(live,draft,jobs)
    from storage.boundary_partition import Partition
    partition=None
    contour_jobs=[]
    if administration:
        partition=administration.project(root,source.copy(),files,directories,adm,segments,report['source'])
    for job,edit in (() if refinement or administration else zip(jobs,report['edits'],strict=True)):
        a,b,removed,added,periods,*_=job
        formal=job[-1]&1
        key=ROWS if a<pu.WORLD else modern.KEY
        if formal:directory_for(directories,files,a)
        kind=None
        if edit.get('partition'):
            if not partition:partition=Partition(directories[key],layers)
            partition.bind(directories[key])
            kind=partition.apply(job,edit['partition'])
        else:
            contour_jobs.append(job)
            if formal and key==modern.KEY:directories[key].change(job)
        count=admin(adm,segments,job,kind) if formal else 0
        for t,u,prior,after,witnesses in local_faces(job) if formal and key==ROWS and not kind else ():
            units=directories[key]
            units.change(t,u,prior,after,witnesses)
            for owner,gain,loss in history_change(prior,after):
                changes[owner].append((t,u,gain,loss))
                tiles[owner,t]=[f for f,o,_ in after if o==owner]
        stats.append(dict(start=a,end=b,bounds=boxes(np.vstack([removed,added])),
                          administrative=bool(kind or a>=pu.WORLD and formal),chunks=count,periods=len(periods),remove=len(removed),add=len(added)))
    revisions={}
    for key,units in directories.items():
        idx,origins=units.finish()
        revisions[key]=units,idx,origins
        br.directory(files,key,units.rows,idx,origins)
        units.data.publish(files)
    print('Local topology',len(stats) if refinement or administration else stats,flush=True)
    changed=update_shapes(plan,files,changes,owners,levels,tiles) if changes else set()
    if not refinement:print('Changed political windows',len(changed),flush=True)
    if directories or administration:
        adm['segmentSha256']=segments.publish(files)
        cache_json(ADMIN,adm,files)
    grade_changes=boundary_grades.update(plan,files,levels,contour_jobs,layers,directories.get(modern.KEY)) if contour_jobs else set()
    if administration:grade_changes=administration.grades(files,levels)
    if refinement:
        from storage import boundary_refinement
        changed,grade_changes=boundary_refinement.project(plan,files,levels,adm,segments,owners,binding)
        print('Refined political and control windows',len(changed),len(grade_changes),flush=True)
    plan['boundaryUpdate']['grades']=sorted(grade_changes)
    sources=['边界场/edges.bin','边界场/field.json',*(layer+'/points.json' for layer in pu.LAYERS)]
    br.bind(files,sources[0],draft.parts,draft.delta)
    for k in sources[1:]:files[k]=fs.filehash(root/k)
    if files[sources[0]]!=report['source']:raise ValueError('Invalid source digest')
    sections=boundary_arcs.revise(root,files,source,revisions)
    if incidence is not None:incidence.update(sections=sections,draft=draft,revisions=revisions,
                                               province=partition.province if isinstance(partition,Partition) else None)
    revised=partition.sources(root,files,report['source'],write=False) if partition else {}
    for layer in pu.LAYERS:
        p=layer+'/points.json'
        base=revised[layer] if layer in revised else mg.read(p)
        base['boundary']['edges']=files[sources[0]]
        if base!=json.loads((root/p).read_bytes()):raise ValueError('Unexpected point change')
    levels['edges']=files[sources[0]]
    levels['points']=files['政权归属场/points.bin']
    cache_json(LEVEL,levels,files)
    plan['inputs']={k:files[k] for k in plan['inputs']}
    # A touched early period invalidates the offline reuse key. Never scan binary prefixes here.
    if any(j[0]<pu.WORLD and j[-1]&1 for j in jobs):
        spec=plan['pointUnits']
        spec['earlySource']=fs.hash_bytes(encode([spec['earlySource'],files[ROWS],files[SEG],files[SHAPES]]))
    pu.validate_mapping(plan,files)
    from storage.ownership_faces import validate_header
    validate_header(levels,files,plan,json.loads((root/'政权归属场/points.json').read_bytes()))
    plan['boundaryUpdate']['windows']=stats
    cache_json(PLAN,plan,files)
    from storage.publish_point_delta import KEY as edits_key
    if edits_key in source:
        release=rebase_edits(mg.read(edits_key),source[PLAN],files[PLAN],revisions)
        cache_json(edits_key,release,files)
    for key in pu.IMPRINTS:
        meta=mg.read(key)
        meta['sources']={k:files[k] for k in meta['sources']}
        if 'periods' in meta:
            by_date={(r['fromDate'],owners[r['polityIndex']]['id']):r for r in plan['history']['records']}
            memo={}
            for date,rows in meta['periods']:
                for i,j in enumerate(rows):
                    entry=meta['rows'][j]
                    if (date,entry[0]) not in changed:continue
                    r=by_date[date,entry[0]]
                    token=j,r['byteOffset']
                    if token not in memo:
                        memo[token]=len(meta['rows'])
                        meta['rows'].append([entry[0],r['area'],*entry[2:]])
                        if refinement:
                            # No anchor intersects the swept hull of a revised side.
                            meta['children'].append(meta['children'][j])
                    rows[i]=memo[token]
            label_children(meta,plan,owners,files)
        if administration:administration.imprints(root,files,meta,owners)
        raw=encode(meta)
        files[key]=fs.hash_bytes(raw)
        with cache.write_space(len(raw)):(root/key).write_bytes(raw)
    check_labels(root,files)
    return stats
