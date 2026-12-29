"""DATA-ATLANTIC-008. Apply a reviewed early-face calendar against immutable addresses."""
from collections import defaultdict,Counter
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
import shapely as sh
from north_america import atlantic_review as review, atlantic_events as ae
from north_america.colonies_corrections import (
    bp,cc,h,ed,of,day,stamp,fs,cache,point_source,clipped,POL,POINTS,POINT_V2,DATA,EDGES)
from storage import boundary_arcs as arcs

ZERO = (9,10,20,21,38,44,45,48,62,74,117,269,276,277,287,288,314,375,384,424,425,427)
CROSS = (5,58,79,84,382,423)
BASE = 'ade07376dd8c130772201ae3fccfeec3efba47f8a929ba0e8fab4af15671d310'


def polygon(g):
    return bp.gl.poly(sh.make_valid(g,method='structure',keep_collapsed=False)) if not g.is_valid else bp.gl.poly(g)


def grid(g):
    # Node before rounding, then remove collapsed segments on the storage grid.
    for _ in range(4):
        g=sh.transform(polygon(g),lambda xy:xy.astype('<f4').astype('<f8'))
        if g.is_valid:return g
    raise ValueError(sh.is_valid_reason(g))


@lru_cache(144)
def face(addr):
    return cc.area(*addr)


def overlap(a,b):
    return a[0]<b[2] and a[1]<b[3] and b[0]<a[2] and b[1]<a[3]


class Revision:
    __name__ = __name__

    def __init__(self,refs,rows):
        self.old=rows
        self.notes={r['n']:r for r in review.load(refs).values()}
        self.by=defaultdict(list)
        self.xy=defaultdict(list)
        self.rules=defaultdict(list)
        self.new=[]
        self.covered=set()
        self.changes=defaultdict(list)
        self.losses={}
        for r in rows:
            if r[2]==2:
                self.by[r[-2:]].append(r)
                self.xy[r[4:6]].append(r)
        self.schedule()

    def target(self,n):
        v=self.notes[n]
        file,pos,size=v['face'].split('/')
        if file!='early-units.bin':raise ValueError(file)
        r, = [r for r in self.by[int(pos),int(size)] if r[int(v['side']=='止')]==day(v['date'])]
        return r

    def schedule(self):
        def set_owner(n,r,a,b,i):
            a,b=max(a,r[0]),min(b,r[1])
            if a<b:
                self.rules[r].append((a,b,i,n))
                self.covered.add(n)
        def assign(n,i,until=None,start=None):
            r=self.target(n)
            set_owner(n,r,day(start) if start else r[0],day(until) if until else r[1],i)
        def chain(n,owners,until):
            r=self.target(n)
            for q in self.xy[r[4:6]]:
                if q[3] in owners:set_owner(n,q,r[0],day(until),None)
        def extend(n,start,end):
            r=self.target(n)
            self.new.append((day(start),day(end),*r[2:]))
            self.covered.add(n)
        for n in ZERO:
            r=self.target(n)
            if polygon(face(r[-2:])).area:raise ValueError(('Nonempty',n))
            for q in self.by[r[-2:]]:
                if q not in self.rules:set_owner(n,q,*q[:2],None)
            self.covered.add(n)
        # Roll the whole damaged composite back to an unallocated state for
        # Greenwich. Its deed describes one site inside the larger unit.
        assign(79,None)
        self.covered.update(CROSS)
        assign(1,None,'1585-08-25')
        extend(1,'1586-01-01','1586-06-19')
        chain(6,{419},'1660-01-01')
        extend(8,'1617-01-01','1624-01-01')
        assign(37,416)
        self.covered.add(47)
        chain(67,{419},'1670-01-01')
        self.covered.add(124)
        assign(142,None)
        assign(143,None)
        chain(146,{419,477},'1718-01-01')
        for n in (197,198):chain(n,{419,477},'1775-01-01')
        for n in (212,221,222,223):assign(n,424)
        for n in (213,214):assign(n,416)
        for n in (231,232,234):
            assign(n,416,'1735-01-10')
            assign(n,253,start='1735-01-10')
        for n in (239,240):assign(n,429)
        for n,i in ((242,416),(246,None),(247,416)):assign(n,i,'1713-04-11')
        assign(309,None,start='1756-08-14')
        extend(338,'1759-07-01','1762-01-01')
        # Two actual fort polygons already start at capture. Retire only
        # the surrounding duplicate circular badges.
        assign(323,553)
        assign(337,576)
        self.covered.add(378)
        for n in (325,328,333,334):assign(n,578,'1763-10-07')
        for n in (326,329):assign(n,578,'1763-04-25')
        assign(348,None)
        for n in (366,367):
            assign(n,416,'1763-02-10')
            assign(n,None,start='1763-02-10')
        assign(368,423,'1763-02-10')
        assign(368,None,'1763-04-25','1763-02-10')
        assign(371,None)
        # The 16-gon at the old fort does not include the replacement fort.
        assign(373,None)
        # The marker is at the replica park, not the French fort.
        assign(374,575)
        self.covered.add(380)
        # The two visits to the Lake Pontchartrain junction differ by
        # one float32 step. Folding back to the shared vertex leaves no area.
        for q in self.by[self.target(382)[-2:]]:set_owner(382,q,*q[:2],None)
        expected=set(CROSS+ZERO)|{n for n,v in self.notes.items() if v['status']=='分期偏差'}
        expected.update((67,124))
        if self.covered!=expected:raise ValueError(self.covered^expected)

    def selections(self,append):
        edits={}
        damaged={self.target(n)[-2:]:n for n in CROSS}
        for addr,n in damaged.items():
            g=face(addr)
            if g.is_valid:raise ValueError(('Already valid',n))
            fixed=grid(g)
            if n==423:
                # The adjacent Rupert's Land bank already owns the western spike.
                neighbor,=[q for q in self.old if q[2]==2 and q[-2]==15887128]
                other=polygon(face(neighbor[-2:]))
                # Last float32 lattice point before the crossing along the
                # existing 27 x 52.5 m bank (two thirds of the segment).
                a,b,c=sh.get_coordinates(g)[1:4]
                fixed=sh.Polygon([b,c,b+(a-b)*2/3])
                if fixed.intersection(other).area>0:raise ValueError('Rockies overlap')
            for r in self.by[addr]:edits[r]=fixed
        updated={}
        for r in sorted(set(self.rules)|set(edits)):
            rules=self.rules[r]
            a,b,_,owner=r[:4]
            before=face(r[-2:])
            tail=r[4:]
            if r in edits:
                g=edits[r]
                if g.is_empty:raise ValueError('Empty repair')
                x,y=r[4:6]
                if not sh.contains_xy(g,x,y):
                    p=max(sh.get_parts(g),key=lambda t:t.area).representative_point()
                    x,y=p.x,p.y
                if not sh.contains_xy(g,x,y):raise ValueError('Invalid repaired witness')
                raw=bp.payload(g)
                tail=(x,y,x,y,*g.bounds,append(raw),len(raw))
            result=[]
            for u,w in bp.spans({a,b,*(t for x,y,_,_ in rules for t in (x,y))}):
                choice=[i for x,y,i,_ in rules if x<=u<y]
                i,=choice or [owner]
                if i is not None:result.append((u,w,2,i,*tail))
                if owner!=i or r in edits:
                    self.changes[owner].append((u,w,-1,r[-2:]))
                    if i is not None:self.changes[i].append((u,w,1,tail[-2:]))
            updated[r]=result
        for q in self.new:self.changes[q[3]].append((*q[:2],1,q[-2:]))
        out=[]
        for r in self.old:
            key=(*r[:2],2,*r[3:])
            if key in updated:
                out.extend((*q[:2],r[2],*q[3:]) for q in updated[key])
            else:out.append(r)
        out.extend((*q[:2],t,*q[3:]) for q in self.new for t in (1,2))
        self.updated=updated
        self.fixed_rockies=updated[self.target(423)][0][-2:]
        self.pairs=out
        self.dates={d for entries in self.changes.values() for a,b,*_ in entries for d in (a,b)}
        return out

    def retime_points(self,points):
        before=defaultdict(list)
        after=defaultdict(list)
        for r,items in self.updated.items():
            before[r[3:6]].append(r[:2])
            for q in items:after[q[3:6]].append(q[:2])
        for q in self.new:after[q[3:6]].append(q[:2])
        keys=before.keys()|after.keys()
        before[419,*self.target(8)[4:6]].append((day('1612-01-01'),day('1617-01-01')))
        before[419,*self.target(67)[4:6]].append((day('1659-01-01'),day('1662-01-01')))
        for r in self.old:
            if r[2]==2 and r[3:6] in keys and r not in self.updated:after[r[3:6]].append(r[:2])
        mask=np.zeros(len(points),bool)
        for j,r in enumerate(points):
            k=(r['id'],*r['xy'])
            if k in keys:
                if (r['level'],r['priority'],r['flags'])!=(0,0,1):raise ValueError('Point attributes')
                mask[j]=True
                # Preserve other eras and intervals not represented by early rows.
                keep=[(int(r['start']),int(r['end']))]
                for a,b in before[k]:
                    keep=[(x,y) for u,w in keep for x,y in ((u,min(w,a)),(max(u,b),w)) if x<y]
                after[k].extend(keep)
        entries=[(k,a,b) for k in sorted(keys) for a,b in bp.bf.merged(after[k])]
        added=np.zeros(len(entries),dtype=points.dtype)
        for r,((i,x,y),a,b) in zip(added,entries):
            r['id'],r['xy'],r['flags'],r['start'],r['end']=i,(x,y),1,a,b
        return np.concatenate((points[~mask],added))

    def geometry(self,addr):
        if addr[0]<self.data.data.size:return face(addr)
        return sh.MultiPolygon(bp.gl.polygons(self.data.data.read(*addr)))

    def reshape(self,raw,items):
        # Only touch components intersecting the edited selection. Splice
        # all other rings back with unchanged float32 coordinates.
        # Zero-area addresses have no independent colour. At the Rockies
        # junction the merged display already follows the undamaged bank.
        items=[(s,z) for s,z in items if self.geometry(z).area and
               z!=self.target(423)[-2:] and z!=self.fixed_rockies]
        if not items:return raw,0,[]
        parts=bp.gl.polygons(raw) if raw else []
        before=sum(p.area for p in parts)
        losses=[]
        adds=[]
        for sign,addr in items:
            g=self.geometry(addr)
            if sign>0:
                adds.append(g)
                continue
            bounds=g.bounds
            if addr==self.target(382)[-2:]:
                old,_,junction,*_=sh.get_coordinates(g)
                def snap(xy):
                    xy[(xy==old).all(axis=1)]=junction
                    return xy
                parts=[sh.transform(p,snap) if overlap(bounds,p.bounds) else p for p in parts]
                continue
            loss=polygon(g)
            losses.append(loss)
            for j,p in enumerate(parts):
                if not overlap(p.bounds,bounds):continue
                if p.bounds==bounds and abs(p.area-g.area)<.01:
                    parts[j]=sh.Polygon()
                    continue
                if not p.intersects(loss):continue
                if addr==self.target(67)[-2:] and p.area>loss.area:
                    from north_america import colonies_cut
                    # A mainland polygon may have unrelated defects thousands
                    # of kilometres away. Cancel just the shared arcs here.
                    pieces=colonies_cut._components(p,loss)
                    if abs(sum(t.area for t in pieces)+loss.area-p.area)>.01:
                        raise ValueError('Nanticoke perimeter changed')
                    parts[j]=sh.MultiPolygon(pieces)
                    continue
                valid=polygon(p)
                if not valid.intersects(loss):continue
                intersection=valid.intersection(loss)
                if not intersection.area:continue
                parts[j]=grid(valid.difference(loss))
        for g in adds:
            if not g.is_valid:raise ValueError('Invalid gain')
            for j,p in enumerate(parts):
                if p.is_empty or not overlap(p.bounds,g.bounds):continue
                if not p.intersects(g):continue
                valid=polygon(p)
                if not valid.intersects(g):continue
                if valid.contains(g):g=sh.Polygon();break
                if valid.intersection(g).area or valid.boundary.intersection(g.boundary).length:
                    g=grid(g.union(valid))
                    parts[j]=sh.Polygon()
            if not g.is_empty:parts.append(g)
        parts=[q for p in parts if not p.is_empty for q in sh.get_parts(p)]
        if not parts:return None,0,[]
        result=bp.payload(sh.GeometryCollection(parts))
        if result==raw:return raw,0,[]
        return result,sum(p.area for p in parts)-before,losses

    def project(self,plan,meta,bins,files):
        history=plan['history']
        source=defaultdict(dict)
        template={}
        for r in history['records']:
            i=meta['polities'][r['polityIndex']]['pointId']
            source[day(r['fromDate'])][i]=r
            if (i==419 and r['fromDate']=='1585-01-01' or
                i in (423,578) and r['untilDate']==('1763-01-01' if i==423 else '1762-01-01')):
                template[i]=r
        periods,records,origin,changed=[],[],{},{}
        memo={}
        for p in plan['periods']:
            start,end=p['start'],p['end']
            old=source[start]
            if len(old)!=p['count']:raise ValueError('Inconsistent history period')
            for a,b in bp.spans({start,end,*(d for d in self.dates if start<d<end)}):
                first=len(records)
                for i in [*old,*(k for k in self.changes if k not in old)]:
                    items=tuple(sorted((s,z) for x,y,s,z in self.changes.get(i,()) if x<=a<y))
                    if i not in old and not items:continue
                    r=old[i] if i in old else template[i]
                    if a!=day(r['fromDate']):origin[stamp(a),i]=r['fromDate']
                    item=h.period_record(r,a,b) if (start,end)!=(a,b) or i not in old else r
                    if items:
                        key=i,r['byteOffset'] if i in old else -1,items
                        if key not in memo:
                            raw=bins.read(r['byteOffset'],r['byteLength']) if i in old else None
                            payload,delta,losses=self.reshape(raw,items)
                            if payload is None:memo[key]=None
                            elif payload==raw:memo[key]={}
                            else:
                                pos=bins.append(payload)
                                memo[key]=dict(bounds=list(bp.struct.unpack_from('<4d',payload)),
                                    byteOffset=pos,byteLength=len(payload),
                                    area=(r['area'] if raw else 0)+2*delta)
                                self.losses[pos]=losses
                            if len(memo)%10==0:print('Changed surfaces',len(memo),stamp(a),flush=True)
                        patch=memo[key]
                        if patch is None:
                            if i!=419 or a!=day('1585-01-01'):raise ValueError(('Empty polity',i,stamp(a)))
                            continue
                        if patch:
                            item=dict(item,**patch)
                            if item['area']<=0:raise ValueError(('Area',i,stamp(a)))
                            changed[a,i]=item
                    records.append(item)
                periods.append(dict(start=a,end=b,count=len(records)-first))
        plan['periods']=periods
        history.update(records=records,recordCount=len(records),binSha256=bins.publish(files),
            changeYears=sorted(set(history['changeYears'])|{int(stamp(t)[:4]) for t in self.dates}))
        return changed,origin

    def render(self,w,raw,a,i):
        from hashlib import sha256
        pos=self.bins.parts[sha256(raw).digest()][0]
        components=[of.shape_rings(raw)]
        n,l,data=cc.original(w)[2]
        mask=l>0
        if mask.any():
            n,l,data=n[mask],l[mask],data[np.repeat(mask,n)]
            components.extend(((n,l,data),(n,l*0,data)))
            for g in self.losses[pos]:clipped(components,(n,l,data),g)
        block,odd=of.close_world(raw,components)
        if odd:raise ValueError(('Unclosed grade',i,stamp(a)))
        of.decode_index(raw,block)
        return block

    def verify(self,rows,pts):
        arcs.calendars(rows)
        invalid={self.target(n)[-2:] for n in ZERO+CROSS}
        originals=set(self.old)
        if any(r[-2:] in invalid for r in rows):raise ValueError('Damaged face retained')
        idx=defaultdict(list)
        for p in pts:idx[int(p['id']),*p['xy']].append((int(p['start']),int(p['end'])))
        pairs=set(rows)
        for r in rows:
            if r in originals or r[2]!=2:continue
            if (*r[:2],1,*r[3:]) not in pairs:raise ValueError('Tier mismatch')
            g=self.geometry(r[-2:])
            if not g.is_valid or g.area<=0 or not sh.contains_xy(g,*r[4:6]):
                raise ValueError(('Invalid replacement',r[:6],sh.is_valid_reason(g)))
            if not any(x<=r[0]<r[1]<=y for x,y in idx[r[3:6]]):raise ValueError('Point coverage')
        print('Verified',len(self.covered),'endpoints',len(invalid),'invalid addresses retired',flush=True)


def prepare(root,base,files,refs,checkpoints=()):
    if ed.mg.parent()!=BASE:raise ValueError('Different review baseline')
    (root/'边界场').mkdir(exist_ok=True)
    data=bp.Units(files)
    job=Revision(refs,data.rows)
    job.data=data
    rows=job.selections(data.data.append)
    meta=ed.mg.read(POL+'.json')
    by={r['pointId']:r for r in meta['polities']}
    by[419]['names'][0].update(start=day('1585-08-25'),end=day('1586-06-19'))
    by[578]['names'][0]['end']=day('1763-10-07')
    points=job.retime_points(np.frombuffer((DATA/POINTS).read_bytes(),POINT_V2)[:meta['baseCount']])
    job.verify(rows,points)
    verify_topology(job,rows)
    point_source(root,files,meta,[job])
    files[POL+'.json']=fs.filehash(root/(POL+'.json'))
    positions={r:j for j,r in enumerate(data.rows)}
    origins=[positions.get(r,-1) for r in rows]
    bp.br.directory(files,bp.ROWS,data.rows,rows,origins)
    data.data.publish(files)
    revisions={bp.ROWS:(data,rows,origins)}
    sections=arcs.revise(root,files,base,revisions)
    incidence=dict(revisions=revisions,sections=sections,draft=ed.active())
    plan=ed.mg.read(bp.PLAN)
    if any(base[k]!=v for k,v in plan['inputs'].items()):raise ValueError('Stale projection')
    plan['boundaryUpdate']=dict(previous=base[bp.PLAN],source=files[EDGES],priorEdges=base[EDGES],windows=[],grades=[])
    bins=job.bins=bp.Product(bp.SHAPES,files)
    changed,labels=job.project(plan,meta,bins,files)
    levels=h.controls(root,plan,meta,files,bins,render=job.render,start=min(job.dates),end=max(job.dates),
                      affected=set(job.changes),checkpoints=checkpoints)
    province='省份归属场/points.json'
    (root/province).write_bytes((DATA/province).read_bytes())
    h.finalize(root,base,files,meta,plan,bins,changed,labels,levels,incidence)
    from nomos_fields import extent_key
    def lines(items):
        incidence_prefix=extent_key('边界场',items[arcs.KEY])
        return {k:v for k,v in items.items() if k.startswith('边界场/') and
                k!=arcs.KEY and not k.startswith(incidence_prefix)}
    if lines(files)!=lines(base):raise ValueError('Changed source lines')
    return incidence,points

def follow(refs):
    from urllib.parse import urlsplit
    original={r['n']:r for r in review.load(refs).values()
              if r['status'] in ('分期偏差','证据不足')}
    data=[]
    for part in review.SIZES:
        data.extend(json.loads(Path(__file__).with_name('atlantic_follow_'+part+'.json').read_bytes()))
    if sorted(r['n'] for r in data)!=sorted(original):raise ValueError('Missing follow-up')
    for r in data:
        if (not r['finding'] or r['status'] not in review.STATES or
            not set(r['sources'])-set(original[r['n']]['sources']) or
            any(urlsplit(u).scheme!='https' or not urlsplit(u).hostname for u in r['sources'])):
            raise ValueError(('Missing independent evidence',r['n']))
    return data

def baseline():
    """Use the sealed parent directory, including its extent offsets."""
    import nomos_fields as nf
    from contextlib import closing
    path=DATA/bp.ROWS
    catalog,key=nf.catalog(path)
    with closing(nf.reader(catalog)) as db:
        entries=nf.logical_keys({p:(obj,size) for p,obj,size in db.execute(
            'SELECT path,object,size FROM files JOIN objects ON object=hash WHERE rev=?',(BASE,))})
    return catalog,entries


def prior_rows():
    import nomos_fields as nf
    catalog,entries=baseline()
    with nf.Source(DATA/bp.ROWS,catalog,entries[bp.ROWS],BASE) as stream:
        return list(bp.pu.ROW.iter_unpack(stream.read()))


def verify_live(refs,files):
    _,entries=baseline()
    for key in (EDGES,'边界场/exterior.bin',bp.SEG,'省份归属场/points.bin'):
        if files[key]!=entries[key][0]:raise ValueError('Changed immutable line or province '+key)
    job=Revision(refs,prior_rows())
    data=job.data=bp.Units(files)
    size=entries[bp.UNITS][1]
    data.data.end=data.data.size=size
    if data.rows!=job.selections(data.data.append):raise ValueError('Different live time intervals')
    for pos,raw in data.data.parts.values():
        if cc.packed(bp.UNITS,pos,len(raw))!=raw:raise ValueError('Different live geometry')
    meta=ed.mg.read(POL+'.json')
    pts=np.frombuffer((DATA/POINTS).read_bytes(),POINT_V2)[:meta['baseCount']]
    job.verify(data.rows,pts)
    verify_topology(job,data.rows)


DECISIONS = {
    (67,124):'补查发现同一地块反复提早着色，撤掉 1636 至 1653 年及 1662 至 1670 年原面。1672 年贾德温授地按单宗事件记录。',
    (1,):'罗阿诺克首期据点按建驻日至确认已撤离的日期绘制，1585-08-25 至 1586-06-19 前。撤离事件本身仍保留月精度。',
    (6,):'撤销 1622 年起的提前着色。1659 年有迁入、1660 年有部分购地，1660 年版起保留殖民地行政记录，不推定原住民地权整体转让。',
    (8,):'保留 1612 年圣乔治据点，主岛采用 1616 年测量完成后的首个年版 1617。没有据此生成元旦交接事件。',
    (37,47):'取消 1629 至 1632 年的整岛英治，恢复新法兰西原属。驻堡和堡垒失守保留在史料栏。',
    (79,):'退役自交面，撤销 1640 至 1642 年的整面管辖。7 月 18 日契据只标老格林尼治。',
    (142,):'撤销阿什利河 1670 年一季度的提前实控，四月起保留原定居记录。',
    (143,):'移除 1670 至 1685 年原面。1674 年购岛与后续定居分别记录，不据此填满周边。',
    (146,):'撤销费尔角 1670 至 1718 年间六段连续实控，保留前后实际聚落时间。',
    (197,198):'删去 1683 至 1775 年两期整岛英方色块。保留采盐和聚落记载，未将早期西班牙主张当作实控。',
    (212,221,222,223):'圣奥古斯丁 1702 至 1706 年保持西班牙管辖。另记英军围城与炮战。',
    (213,214,231,232,234):'消除 1700 至 1706 年和 1713 年起的英属误记。保留法国管辖至 1735-01-10 正式移交丹麦公司。',
    (239,240):'保留贝奥图克原属至本时段结束。1713 年条约单列，不把欧洲主张等同岛内交接。',
    (242,247):'保留法属至 1713-04-11，按条约记录行政权属。附近军事撤离另计。',
    (246,):'撤销 1713 年元旦至 4 月 11 日前的整面英治。原面混合多方，期间不指派单一前主。签约日起沿用殖民行政范围。',
    (309,338):'河口驻军自 1756-08-14 起中断。1759 年六月已重返，以 7 月 1 日出征记录为驻军在场的可证上限。',
    (323,):'保留自 1760-11-29 实际接管的堡址，将 1762 年扩出的外围色圈还给怀安多特。',
    (325,328,333,334):'保留军管至 1763-10-07，按王室公告切入殖民行政。',
    (326,329):'保留军管至 1763-04-25，按总督委任状改列殖民行政。',
    (337,378):'保留 1759-07-25 起的真实尼亚加拉堡面和后续记录，1762 至 1769 年外围色圈归回密西沙加。',
    (348,):'撤销偏离堡址的 1762 年符号面，另按原址记 1758 年施工。',
    (366,367):'保留新法兰西至 1763-02-10。此后只记录沿海委任，不在深及内陆的整面着色。',
    (368,):'法国管辖到 1763-02-10，1763-04-25 起按委任状记录英方行政。中间不补实控。',
    (371,):'撤销万塞讷 1763 至 1775 年过早的驻军符号，另记 1777-05-19 执政官到达。',
    (373,):'撤销已废旧堡的英方圆斑，按后建堡位置记录 1763 年五月失守。',
    (374,380):'移除复建公园位置的英军符号，恢复迈阿密原属。1763-06-01 守军被俘单列事件。',
    (5,58,84):'在原面精度上拆开相交环并清除折返，不另画岸线。',
    (382,):'归并相差一个存储精度单位的同一交点，退役塌缩的狭条。',
    (423,):'沿原鲁珀特地共边裁掉重叠尖角，剩余有效面重选内点。',
    ZERO:'撤销没有面积的选区及对应无效见证点，保留原有线段。'
}
ACTIONS={n:message for numbers,message in DECISIONS.items() for n in numbers}


def verify_topology(job,rows):
    bounds=np.array([r[8:12] for r in rows])
    originals=set(job.old)
    checked=0
    for r in rows:
        if r[2]!=2 or r in originals:continue
        g=job.geometry(r[-2:])
        w,s,e,n=g.bounds
        for j in np.flatnonzero((bounds[:,0]<e)&(bounds[:,1]<n)&(bounds[:,2]>w)&(bounds[:,3]>s)):
            q=rows[j]
            if q==r or q[2]!=2 or q[0]>=r[1] or q[1]<=r[0]:continue
            z=polygon(job.geometry(q[-2:]))
            if z.intersects(g) and z.intersection(g).area>0:
                raise ValueError(('Selection overlap',stamp(r[0]),r[-2],q[-2]))
            checked+=1
    print('Checked local selection pairs',checked,flush=True)
