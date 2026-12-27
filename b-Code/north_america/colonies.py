"""DATA-ATLANTIC-002. Dated provincial partitions on the existing British footprint."""
from collections import defaultdict, Counter
from datetime import date,timedelta
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from base64 import b64encode
import argparse
import numpy as np
import shapely as sh
from north_america import colonies_middle, colonies_south, colonies_new_england
from north_america.atlantic_frontier import bf,bp,ed,fw,DATA
from storage import boundary_partition as part, boundary_publish as pub

REGIONS=(colonies_new_england,colonies_middle,colonies_south)
FIRST='1607-05-13'
LAST='1775-01-01'
BOX=(*fw(-85,29),*fw(-66,48))
HISTORY='省份归属场/province-history.json'
OWNERS={33:419,38:477}


def atlas():
    from north_america import colonial_america as ca
    from zipfile import ZipFile
    from io import BytesIO
    from collections import Counter
    import shapefile
    z=ZipFile(ca.nf.CACHE/ca.AHCB)
    base=next(n[:-4] for n in z.namelist() if n.endswith('.shp'))
    src=shapefile.Reader(encoding='latin1',**{k:BytesIO(z.read(base+'.'+k)) for k in ('dbf','shx','shp')})
    rs=[r for r in src.iterRecords() if r.START_N<17750101 or r.ID=='pas_washington']

    for r in rs:r.START_DATE,r.END_DATE=str(r.START_DATE),str(r.END_DATE)
    @lru_cache(None)
    def active(t):
        return [r for r in rs if r.START_DATE<=t<=r.END_DATE]
    @lru_cache(None)
    def shape(i):
        return sh.geometry.shape(src.shape(i).__geo_interface__).buffer(0)
    @lru_cache(None)
    def dissolve(ids):
        return sh.union_all([shape(i) for i in ids])
    dates={FIRST,LAST}
    for r in rs:
        dates.add(r.START_DATE)
        if r.END_DATE<LAST:dates.add(str(date.fromisoformat(r.END_DATE)+timedelta(days=1)))
    for region in REGIONS:dates.update(region.DATES)
    def outlines(day):
        def take(pred,at=None):
            return dissolve(tuple(r.oid for r in active(at or day) if pred(r)))
        out={}
        names={}
        for region in REGIONS:
            names.update(region.names(day))
            for code,g in region.districts(day,active(day),take).items():
                if g.is_empty:continue
                if code in out or code not in names:raise ValueError((day,code))
                out[code]=g
        return out,names
    return dates,outlines


def clean(g):
    if not g.is_valid:g=g.buffer(0)
    if g.geom_type=='Polygon':return g
    return sh.MultiPolygon([p for p in sh.get_parts(g) if p.geom_type=='Polygon'])


def stamp(g):
    return sha256(sh.to_wkb(g)).digest()


def polity(f,r):
    f.seek(r['byteOffset'])
    shapes=list(bp.gl.polygons(f.read(r['byteLength'])))
    return [p for p in sh.clip_by_rect(shapes,*BOX) if not p.is_empty]


def existing():
    groups=defaultdict(list)
    with (DATA/bp.UNITS).open('rb') as stream:
        for r in bp.pu.ROW.iter_unpack((DATA/bp.ROWS).read_bytes()):
            if r[2]!=2 or r[3] not in OWNERS.values() or r[0]>=bf.day(LAST) or r[1]<=bf.day(FIRST):continue
            if not sh.intersects(sh.box(*BOX),sh.box(*r[8:12])):continue
            stream.seek(r[-2])
            groups[r[3]].append((r[0],r[1],sh.union_all([p.buffer(0) for p in bp.gl.polygons(stream.read(r[-1]))])))
    return groups


def clip(g,block,holes):
    land=sh.union_all([clean(p) for p in block])
    q=g.intersection(land)
    if holes:q=q.difference(sh.union_all(holes))
    if q.area==0:return
    if q.geom_type not in ('Polygon','MultiPolygon'):q=clean(q)
    # Use a common 1 m lattice (the ULP in western districts) for the
    # selection index. No coordinate on the source coast is rewritten.
    q=sh.set_precision(q,1.)
    if not q.area:return
    q=bp.pu.merged_unit_polygon(q)
    return bp.payload(sh.orient_polygons(q))


def pieces(pool):
    dates,outlines=atlas()
    old=existing()
    rulers=[r for r in ed.mg.read(bp.PLAN)['history']['records'] if r['polityIndex'] in OWNERS
            and r['fromDate']<LAST and r['untilDate']>FIRST]
    for r in rulers:dates.update((r['fromDate'],r['untilDate']))
    dates=sorted(x for x in dates if FIRST<=x<=LAST)
    print('Calendar',len(dates),len(rulers),flush=True)
    projected={}
    last={}
    mask={}
    current=None
    with (DATA/bp.SHAPES).open('rb') as f:
        for i,(a,b) in enumerate(zip(dates,dates[1:])):
            rows=[r for r in rulers if r['fromDate']<=a<r['untilDate']]
            if not rows:continue
            r,=rows
            owner=OWNERS[r['polityIndex']]
            if r['byteOffset']!=current:
                coast=polity(f,r)
                current=r['byteOffset']
                mask={}
            district,names=outlines(a)
            out={}
            t=bf.day(a)
            inherited=[g for x,y,g in old[owner] if x<=t<y]
            for code,g in district.items():
                # Resolve overlapping grant masks before projecting either side.
                for prev in district:
                    if prev==code:break
                    h=district[prev]
                    if g.intersects(h) and g.relate_pattern(h,'2********'):g=g.difference(h)
                if g.is_empty:continue
                key=stamp(g)
                if key not in projected:
                    projected[key]=clean(sh.transform(g,fw,interleaved=False))
                g=projected[key]
                bb=g.bounds
                if bb not in mask:
                    block=[p for p in sh.clip_by_rect(coast,*bb) if not p.is_empty]
                    mask[bb]=(tuple(map(stamp,block)),block)
                token,block=mask[bb]
                holes=[h for h in inherited if h.intersects(g)]
                signature=(key,token,tuple(map(stamp,holes)))
                if code not in last or last[code][0]!=signature:
                    last[code]=(signature,pool.submit(clip,g,block,holes))
                q=last[code][1]
                out[code]=q
            yield a,b,owner,out,names



def prepare():
    from concurrent.futures import ThreadPoolExecutor
    from collections import deque
    from uuid import uuid4
    from storage.field_sources import cache
    parent=ed.active().parent
    root=cache.require_staging(cache.workspace(pub.LIVE)/('boundary-edit-'+uuid4().hex))
    print(root,flush=True)
    rows=[]
    queue=deque()
    with cache.write_space(1400<<20),ThreadPoolExecutor(8) as pool:
        root.mkdir()
        seen=set()
        def emit():
            a,b,owner,out,names=queue.popleft()
            cells={}
            for code,job in out.items():
                raw=job.result()
                if not raw:continue
                digest=sha256(raw).hexdigest()
                if digest not in seen:
                    (root/digest).write_bytes(raw)
                    seen.add(digest)
                cells[code]=[digest,names[code]]
            rows.append([a,b,owner,cells])
            if len(rows)%25==0 or b==LAST:print(a,len(seen),list(cells),flush=True)
        for item in pieces(pool):
            queue.append(item)
            if len(queue)>10:emit()
        while queue:emit()
        (root/'calendar.json').write_bytes(bp.encode(dict(parent=parent,rows=rows)))
    return root


def label(g):
    w,s,e,n=g.bounds
    center=np.array([(w+e)/2,(s+n)/2])
    span=max(e-w,n-s)
    rings=[]
    simple=g.simplify(span/140,preserve_topology=False)
    if simple.is_empty:simple=g.simplify(span/140)
    for ring in sh.get_rings(max(sh.get_parts(simple),key=lambda p:p.area)):
        pts=np.clip(np.rint(255*((sh.get_coordinates(ring)[:-1]-center)/span+.5)),0,255).astype('u1')
        if len(np.unique(pts,axis=0))>=3:rings.append(b64encode(pts.tobytes()).decode('ascii'))
    if not rings:raise ValueError('Missing province footprint')
    return [*map(round,center),round(span),'.'.join(rings)]


def detail(raw):
    polygons=bp.gl.polygons(raw)
    g=max(polygons,key=lambda p:p.area)
    p=g.representative_point()
    if not g.contains(p):raise ValueError('Bad administrative witness')
    return (p.x,p.y),label(g),tuple(map(float,np.frombuffer(raw,'<f8',4)))


class Provinces:
    def __init__(self,root,draft):
        import json
        from north_america.colonies_contacts import stored
        spec=json.loads((root/'calendar.json').read_bytes())
        if spec['parent']!=draft.parent:raise ValueError('Stale province input')
        self.root=root
        self.rows=spec['rows']
        self.calendar=sha256((root/'calendar.json').read_bytes()).hexdigest()
        self.superseded=spec['superseded']
        if set(self.rows[-1][-1])!=set('nh ma ri ct ny nj pa de md va nc sc ga'.split()):
            raise ValueError('Missing province at the handover')
        self.arcs,lines=stored(root,self.rows)
        print('Shared contacts',len(self.arcs),len(lines),sum(map(len,lines.values())),flush=True)
        from north_america.colonies_nodes import insert
        self.jobs,self.edits=insert(draft,lines)

    def project(self,root,base,files,directories,adm,segments,source):
        layers={}
        (points,prov),_=ed.context(bf.day(FIRST),bf.day(LAST),BOX,layers)
        parts=part.Partition(None,layers)
        units=bp.directory_for(directories,files,bf.day(FIRST))
        # Retire only the ungrouped selection records now contained
        # in a named district. Keep their sovereign source witnesses.
        for key,periods in self.superseded.items():
            i=int(key)
            row=units.rows[i]
            if row[2]!=2 or row[4:6]!=row[6:8]:raise ValueError('Grouped selection')
            for a,b in periods:
                for level in (1,2):
                    covered=[]
                    for j in units.by_point[row[4:6]]:
                        r=units.rows[j]
                        if r[2]!=level or r[0]>=b or r[1]<=a:continue
                        if r[3]!=row[3] or r[6:8]!=row[6:8]:raise ValueError('Changed administrative parent')
                        span=max(a,r[0]),min(b,r[1])
                        covered.append(span)
                        units.cuts[j].append(span)
                    if bf.merged(covered)!=[(a,b)]:raise ValueError(('Missing old unit',i,level,a,b))
        history=ed.mg.read(HISTORY)
        if history['first']!=LAST:raise ValueError('Occupied province period')
        header=parts.province.meta['history']['province-history.json']
        from north_america.colonies_review import TERMS
        foundations=[]
        for code,periods in TERMS.items():
            for start,until in periods:
                if code=='va':start=FIRST
                terms={k:n for region in REGIONS for k,n in region.names(start).items()}
                first=next((a for a,_,_,cells in self.rows if start<=a<until and code in cells),None)
                note=dict(code=code,start=start,until=until,names=list(terms[code]),firstFace=first)
                if code=='va':note['site']='Jamestown'
                foundations.append(note)
        header['foundations']=foundations
        self.records=[]
        groups={}
        updated={}
        known={}
        spans=defaultdict(list)
        for start,until,owner,cells in self.rows:
            for code,(digest,names) in cells.items():
                spans[code,digest,tuple(names),owner].append((bf.day(start),bf.day(until)))
        for index,((code,digest,names,owner),times) in enumerate(spans.items()):
            if index%100==0:print('Selecting',index,len(spans),flush=True)
            if digest not in known:
                raw=(self.root/digest).read_bytes()
                if sha256(raw).hexdigest()!=digest:raise ValueError('Stale selection face')
                known[digest]=(*detail(raw),units.data.append(raw),len(raw))
            xy,footprint,bounds,at,size=known[digest]
            group=groups.setdefault(code,parts.next_id+len(groups))
            for a,b in bf.merged(times):
                point=xy
                west,south,east,north=bounds
                x,y=points['xy'].T
                donors=points[(points['id']==owner)&(points['start']<=a)&(b<=points['end'])&
                              (west<x)&(x<east)&(south<y)&(y<north)]
                if len(donors):
                    land=sh.MultiPolygon(bp.gl.polygons(units.data.read(at,size)))
                    valid=donors[sh.contains_xy(land,*donors['xy'].T)]
                    if len(valid)>1:valid=valid[np.argsort(np.linalg.norm(valid['xy']-xy,axis=1))]
                    for candidate in valid:
                        pt=tuple(map(float,candidate['xy']))
                        if any(lo<b and a<hi for j in units.by_point[pt]
                               for lo,hi in bf.subtract(units.rows[j][:2],units.cuts.get(j,()))):continue
                        point=pt
                        break
                if parts.province.get(point,a,b) is not None:raise ValueError('Assigned province')
                prior=parts.polity.get(point,a,b)
                if prior is None:parts.polity.extra[point,owner].append((a,b))
                elif prior!=owner:raise ValueError('Inherited wrong government')
                parts.province.extra[point,group].append((a,b))
                for tier in (1,2):
                    units.insert[tier,owner,*point,*point,*bounds,at,size].append((a,b))
                updated.setdefault(code,[]).append(dict(code=code,start=ed.stamp(a),until=ed.stamp(b),
                                                        label=footprint,names=list(names),owner=owner))
        units.contacts=[(known[l][-2],known[r][-2],i,n) for l,r,i,n in self.arcs]
        for code,rows in sorted(updated.items()):
            prev=None
            for row in sorted(rows,key=lambda x:x['start']):
                if prev and row['start']<prev['until']:raise ValueError('Overlapping names')
                if prev and row['start']==prev['until'] and all(row[k]==prev[k] for k in ('label','names','owner')):
                    prev['until']=row['until']
                else:
                    prev=row
                    self.records.append(row)
        timeline=[]
        for row in self.records:
            header['administrations'][row['code']+'/'+row['start']]=dict(names=row['names'],until=row['until'])
            timeline.append(dict(code=row['code'],start=row['start'],until=row['until'],label=row['label'],
                                 edges='',releases=[]))
        timeline.sort(key=lambda r:(r['start'],r['code']))
        history['first']=timeline[0]['start']
        history['administrations']=timeline+history['administrations']
        (root/HISTORY).write_bytes(bp.encode(history))
        files[HISTORY]=bp.fs.filehash(root/HISTORY)
        parts.sources(root,base,source,True)
        self.counts={p.name:sum(len(bf.merged(v)) for v in p.extra.values()) for p in (parts.province,parts.polity)}
        print('Selection faces',len(known),'names',len(timeline),'points',self.counts,flush=True)
        for a,b,cut,add,role in self.jobs:
            if not role&1 or len(cut) or not len(add):continue
            chunk=bp.split_chunk(dict(iso='USA',level=1,early=False,count=len(add),
                                      offset=segments.append(add.tobytes()),bounds=bp.boxes(add)),a,b)
            adm['chunks'].extend(dict(chunk,lod=i) for i in (0,1))
        return parts

    def grades(self,files,levels):
        return set()

    def imprints(self,root,files,meta,owners):
        from north_america.colonies_labels import imprints
        imprints(root,files,meta,self.records,owners)

    def verify(self,root,base,files):
        import json
        if sha256((self.root/'calendar.json').read_bytes()).hexdigest()!=self.calendar:
            raise ValueError('Replaced calendar')
        report=self.review.result()
        (root/'provincial-checks.json').write_bytes(bp.encode(dict(calendar=self.calendar,**report)))
        # These gaps were checked against the published sovereign polygons.
        limits={'Plymouth':('1620-12-25','1622-01-01'),'New Haven':('1638-07-01','1640-01-01'),
                'St Marys City':('1634-03-27','1636-01-01'),'Hartford':('1636-07-01','1650-09-29'),
                'Savannah':('1733-02-12','1734-01-01'),'Fort Pitt':('1773-10-11',LAST)}
        for key,periods in report['issues'].items():
            site={'missing plymouth':'Plymouth','missing newhaven':'New Haven'}.get(key)
            if not site:site=next((s for s in limits if key.startswith('absent '+s+' ')),None)
            if not site or any(a<limits[site][0] or b>limits[site][1] for a,b in periods):
                raise ValueError(('Unexpected temporal gap or assignment',key,periods))
        if report['summary']['positivePairs']:
            raise ValueError(('Review failed',report['issues']))
        for name in (bp.SHAPES,bp.INDEX,'边界场/exterior.bin',bp.P+'world-units.idx',bp.P+'world-units.bin'):
            if base[name]!=files[name]:raise ValueError('Changed inherited data '+name)
        previous=ed.mg.read(bp.LEVEL)
        current=json.loads(bp.cache.point_object(files[bp.LEVEL]).read_bytes())
        if current!=dict(previous,points=current['points'],edges=current['edges']):raise ValueError('Changed grades')
        for name,n in self.counts.items():
            k=name+'/points.json'
            prior=ed.mg.read(k)
            new=json.loads((root/k).read_bytes())
            if new['count']!=prior['count']+n:raise ValueError('Unexpected witness count')
            if name==part.POLITY:
                if new['polities']!=prior['polities']:raise ValueError('Changed polity dictionary')
                groups=new['levelMeta']['groups']
                for g in groups:g['pointFirst']-=n
                if new['levelMeta']!=prior['levelMeta']:raise ValueError('Changed control levels')
        print('Preserved sovereign shapes, levels, coast and modern selection',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepared')
    parser.add_argument('--activate',action='store_true')
    args=parser.parse_args()
    if not args.prepared:
        if args.activate:parser.error('Review the dated selection faces before activation')
        from north_america.colonies_enclaves import revise
        from north_america.colonies_junctions import balance
        balance(revise(prepare()))
        return
    cache=bp.cache
    source=cache.require_staging(cache.workspace(pub.LIVE)/args.prepared)
    if source.parent!=cache.workspace(pub.LIVE):raise ValueError('Wrong workspace')
    draft=ed.active()
    batch=Provinces(source,draft)
    from concurrent.futures import ThreadPoolExecutor
    from north_america.colonies_review import review
    with ThreadPoolExecutor(1) as pool:
        batch.review=pool.submit(review,source,batch.rows)
        report=ed.stage(draft,jobs=batch.jobs)
        print('Sealed',report['folder'],flush=True)
        result=pub.publish(Path(report['folder']),install=args.activate,administration=batch)
    print('Complete',result['revision'],result['activated'],flush=True)


if __name__=='__main__':main()
