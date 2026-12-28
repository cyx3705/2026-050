"""DATA-ATLANTIC-007. Replace two invalid historical outlines with four original island faces."""
from collections import defaultdict
import json
import numpy as np
import shapely as sh

from north_america.colonies_corrections import (
    bp,cc,h,ed,day,stamp,fs,point_source,POL,POINTS,POINT_V2,DATA,EDGES)
from storage import boundary_arcs as arcs

LO,HI = day('1775-01-01'),day('1900-01-01')
BASSE,GRANDE,MARIE,MARTIN = 632,985,1012,972
OWNERS = {255,259,523,525}
# Old selections are immutable and were already used for the 1759/1762 occupations.
ADDRESS = {BASSE:(33178984,137896),GRANDE:(33316880,161064),
           MARIE:(33477944,53072),MARTIN:(46703888,326184)}
DAMAGED = {(6872556,15464),(7330652,7408)}

# Use civil capitulation for main islands, not the first capture of an outpost.
MAIN = ('guadeloupe-final-conquest-1810','guadeloupe-out-1814',
        'guadeloupe-return-1815','guadeloupe-out-1816')
TRANSFERS = {
    BASSE:('guadeloupe-british-1794','guadeloupe-republicans-1794',*MAIN),
    GRANDE:('guadeloupe-british-1794','grande-terre-withdrawal-1794',*MAIN),
    MARIE:('marie-galante-transfer-1794','marie-galante-rameaux-1794',
           'marie-galante-in-1808','marie-galante-out-1814','marie-galante-in-1815',
           'guadeloupe-out-1816'),
    MARTIN:('martinique-british-1794','martinique-out-1802',
            'martinique-villaret-1809','martinique-evacuation-1814'),
}


def periods(refs):
    for k,events in TRANSFERS.items():
        dates = [refs[key]['date'] for key in events]
        if any(len(d)!=10 or d not in refs[name]['mapDates'] for d,name in zip(dates,events)):
            raise ValueError('Missing evidence for island handover')
        edges = [LO,*map(day,dates),HI]
        if edges!=sorted(set(edges)):raise ValueError('Conflicting island dates')
        for j,(a,b) in enumerate(zip(edges,edges[1:])):
            yield k,a,b,((259,525) if k==MARTIN else (255,523))[j%2]


def active(i,a,b):
    return i in OWNERS and a<HI and LO<b


def exterior():
    index = json.loads((DATA/(bp.P+'islands.idx')).read_bytes())
    faces = {}
    with (DATA/'边界场/exterior.bin').open('rb') as stream:
        for k,addr in ADDRESS.items():
            (pos,size), = index[k]['rings']
            stream.seek(pos)
            coast = sh.Polygon(np.frombuffer(stream.read(size),'<f8').reshape(-1,2).astype('<f4'))
            g, = cc.area(*addr).geoms
            if not g.is_valid or not coast.is_valid or not g.equals(coast) or g.area<=0:
                raise ValueError(('Different from original coast',k,sh.is_valid_reason(g)))
            if any(g.intersects(p) for p in faces.values()):raise ValueError('Island overlap')
            faces[k] = g
    return faces


class Islands:
    __name__ = __name__

    def __init__(self,refs,rows):
        self.faces = exterior()
        self.times = list(periods(refs))
        self.dates = {v for _,a,b,_ in self.times for v in (a,b)}
        self.samples = {}
        for k,addr in ADDRESS.items():
            template, = {r[4:] for r in rows if r[-2:]==addr and r[1]<=LO and r[3] in (523,525)}
            if not self.faces[k].contains(sh.Point(*template[:2])):raise ValueError('Offshore point')
            self.samples[k] = template
        self.names = {i:bp.bf.merged((a,b) for _,a,b,j in self.times if j==i) for i in OWNERS}

    def groups(self,a):
        current = defaultdict(list)
        for k,x,y,i in self.times:
            if x<=a<y:current[i].append(k)
        return {i:tuple(keys) for i,keys in current.items()}

    def retime_points(self,points):
        selected = np.isin(points['id'],list(OWNERS)) & (points['start']<HI) & (points['end']>LO)
        previous = points[selected]
        if (len(previous)!=12 or previous['start'].min()<LO or previous['end'].max()>HI or
                set(map(tuple,previous['xy']))!={r[:2] for r in self.samples.values()} or
                any((r['level'],r['flags'],r['priority'])!=(0,1,0) for r in previous)):
            raise ValueError('Changed island witnesses')
        inserted = np.zeros(len(self.times),dtype=points.dtype)
        for row,(k,a,b,i) in zip(inserted,self.times):
            row['start'],row['end'],row['id'],row['flags'] = a,b,i,1
            row['xy'] = self.samples[k][:2]
        return np.concatenate((points[~selected],inserted))

    def rename(self,meta):
        for v in meta['polities']:
            i = v['pointId']
            if i not in OWNERS:continue
            old = [r for r in v['names'] if active(i,r['start'],r['end'])]
            name, = {r['name'] for r in old}
            tail = max(r['end'] for r in old)
            keep = [r for r in v['names'] if r not in old]
            keep.extend(dict(start=a,end=max(b,tail) if b==HI else b,name=name) for a,b in self.names[i])
            v['names'] = sorted(keep,key=lambda r:r['start'])

    def units(self,files,data):
        old = data.rows
        replaced = [r for r in old if active(r[3],*r[:2])]
        if (len(replaced)!=26 or any(r[0]<LO or r[1]>HI for r in replaced) or
                {r[-2:] for r in replaced}!=DAMAGED|{ADDRESS[k] for k in (BASSE,GRANDE,MARIE)} or
                any(cc.area(*key).is_valid for key in DAMAGED)):
            raise ValueError('Unexpected outline baseline')
        origins = [j for j,r in enumerate(old) if not active(r[3],*r[:2])]
        rows = [old[j] for j in origins]
        for k,a,b,i in self.times:
            for tier in (1,2):
                rows.append((a,b,tier,i,*self.samples[k]))
                origins.append(-1)
        bp.br.directory(files,bp.ROWS,old,rows,origins)
        return dict(revisions={bp.ROWS:(data,rows,origins)})

    def project(self,plan,meta,bins,files):
        history = plan['history']
        def owner(r):return meta['polities'][r['polityIndex']]['pointId']
        by,templates = defaultdict(list),{}
        reuse = {}
        for r in history['records']:
            a = day(r['fromDate'])
            by[a].append(r)
            i = owner(r)
            if i in OWNERS and LO<=a<HI:templates.setdefault(i,r)
            if (a==day('1762-02-12') and i in (523,525)) or (a==day('1763-07-04') and i==523):
                keys = (MARTIN,) if i==525 else ((MARIE,) if a==day('1763-07-04') else (BASSE,GRANDE,MARIE))
                reuse[keys] = r['byteOffset'],r['byteLength']
        products = {}
        def product(keys):
            if keys not in products:
                geom = sh.MultiPolygon([self.faces[k] for k in keys])
                if keys in reuse:
                    offset,size = reuse[keys]
                else:
                    raw = bp.payload(geom)
                    offset,size = bins.append(raw),len(raw)
                products[keys] = dict(bounds=list(geom.bounds),area=2*geom.area,byteOffset=offset,byteLength=size)
            return products[keys]
        result,records,origin,changed = [],[],{},{}
        for p in plan['periods']:
            start,end = p['start'],p['end']
            previous = by[start]
            if len(previous)!=p['count']:raise ValueError('Incomplete period')
            for a,b in bp.spans({start,end,*(t for t in self.dates if start<t<end)}):
                before = len(records)
                for r in previous:
                    i = owner(r)
                    if active(i,a,b):continue
                    if start!=a:origin[stamp(a),i]=r['fromDate']
                    records.append(r if (a,b)==(start,end) else h.period_record(r,a,b))
                for i,keys in self.groups(a).items():
                    r = templates[i]
                    origin[stamp(a),i] = r['fromDate']
                    item = dict(h.period_record(r,a,b),**product(keys))
                    changed[a,i] = item
                    records.append(item)
                result.append(dict(start=a,end=b,count=len(records)-before))
        plan['periods'] = result
        years = set(history['changeYears'])|{int(stamp(t)[:4]) for t in self.dates}
        history.update(recordCount=len(records),records=records,changeYears=sorted(years),binSha256=bins.publish(files))
        print('New display bytes',bins.end-bins.size,'with',len(products),'island groups',flush=True)
        return changed,origin


    def verify(self,meta,plan,rows,points,bins,files):
        _,early = arcs.sections((DATA/arcs.KEY).read_bytes(),files)
        keys = {arcs.face(pos) for pos,_ in DAMAGED|set(ADDRESS.values())}
        if any(x in keys or y in keys for x,y,*_ in arcs.unpack(early)):
            raise ValueError('Coast has a shared administrative side')
        arcs.calendars(rows)
        actual = [r for r in rows if active(r[3],*r[:2])]
        expected = [(a,b,tier,i,*self.samples[k]) for k,a,b,i in self.times for tier in (1,2)]
        if sorted(actual)!=sorted(expected):raise ValueError('Selection and island periods differ')
        if any(r[-2:] in DAMAGED for r in rows):raise ValueError('Invalid contour still selected')
        expected = [(a,b,i,*self.samples[k][:2],0,0,1) for k,a,b,i in self.times]
        actual = [(r['start'],r['end'],r['id'],*r['xy'],r['level'],r['priority'],r['flags'])
                  for r in points if active(r['id'],r['start'],r['end'])]
        if sorted(expected)!=sorted(actual):raise ValueError('Point calendar')
        for owner in meta['polities']:
            i = owner['pointId']
            if i not in OWNERS:continue
            if [(max(LO,v['start']),min(HI,v['end'])) for v in owner['names']
                if active(i,v['start'],v['end'])]!=self.names[i]:raise ValueError('Name intervals')
        region = sh.MultiPolygon(list(self.faces.values()))
        sh.prepare(region)
        def near(bounds):
            w,s,e,n = bounds
            x,y,u,v = region.bounds
            return w<u and e>x and n>y and s<v
        for r in rows:
            if (r[3] not in OWNERS and r[0]<HI and r[1]>LO and r[2]&3==2 and near(r[8:12])):
                body = bp.P+'units.bin' if r[2]&8 else bp.UNITS
                if any(region.intersects(z) for z in bp.gl.polygons(cc.packed(body,*r[-2:]))):
                    raise ValueError('Foreign selection on an island')
        history = plan['history']
        if history['binSha256']!=files[bp.SHAPES]:raise ValueError('Surface fingerprint')
        by = defaultdict(dict)
        tested = set()
        for r in history['records']:
            i=meta['polities'][r['polityIndex']]['pointId']
            a,b=day(r['fromDate']),day(r['untilDate'])
            if b<=LO or a>=HI:continue
            if i not in OWNERS and not near(r['bounds']):continue
            addr = r['byteOffset'],r['byteLength']
            group = self.groups(a).get(i)
            if i in OWNERS:
                if not group or i in by[a] or self.groups(b-1).get(i)!=group:raise ValueError('Owner')
                by[a][i]=b
            token = addr,group,tuple(r['bounds']),r['area']
            if token in tested:continue
            tested.add(token)
            parts = bp.gl.polygons(bins.read(*addr))
            if group:
                expected = sh.MultiPolygon([self.faces[k] for k in group])
                g = sh.MultiPolygon(parts)
                if (not g.is_valid or not g.equals(expected) or g.bounds!=tuple(r['bounds']) or
                        g.area*2!=r['area'] or g.symmetric_difference(expected).area!=0):
                    raise ValueError(('Incorrect island surface',stamp(a),i,sh.is_valid_reason(g)))
            elif any(region.intersects(z) for z in parts):raise ValueError(('Foreign overlap',i))
        cursor = LO
        for p in plan['periods']:
            a,b=p['start'],p['end']
            if a>=HI or b<=LO:continue
            if (a!=cursor or by.pop(a)!={i:b for i in self.groups(a)} or
                    any(a<d<b for d in self.dates)):raise ValueError(('Political coverage',stamp(a)))
            cursor = b
        if cursor!=HI or by:raise ValueError('Island period coverage')
        print('Validated coasts',list(self.faces),'area difference 0, island intervals',len(self.times),
              'selection rows',len(actual)*2,flush=True)


def prepare(root,base,files,refs):
    data = bp.Units(files)
    islands = Islands(refs,data.rows)
    meta = ed.mg.read(POL+'.json')
    count = meta['baseCount']
    islands.rename(meta)
    point_source(root,files,meta,[islands])
    files[POL+'.json'] = fs.filehash(root/(POL+'.json'))
    incidence = islands.units(files,data)
    plan = ed.mg.read(bp.PLAN)
    if any(base[k]!=v for k,v in plan['inputs'].items()):raise ValueError('Stale projection')
    plan['boundaryUpdate'] = dict(previous=base[bp.PLAN],source=files[EDGES],priorEdges=base[EDGES],
                                  windows=[],grades=[])
    bins = bp.Product(bp.SHAPES,files)
    changed,origin = islands.project(plan,meta,bins,files)
    levels = ed.mg.read(bp.LEVEL)
    levels['points'] = files[POINTS]
    bp.cache_json(bp.LEVEL,levels,files)
    province = '省份归属场/points.json'
    (root/province).write_bytes((DATA/province).read_bytes())
    if fs.filehash(root/province)!=base[province]:raise ValueError('Stale province metadata')
    h.finalize(root,base,files,meta,plan,bins,changed,origin,levels,incidence)
    for k in (bp.UNITS,*(key for key in base if key.startswith('边界场/'))):
        if files[k]!=base[k]:raise ValueError('Unexpected geometry write '+k)
    points = islands.retime_points(np.frombuffer((DATA/POINTS).read_bytes(),POINT_V2)[:count])
    islands.verify(meta,plan,incidence['revisions'][bp.ROWS][1],points,bins,files)
    return incidence,points


def verify_live(refs,files):
    meta = ed.mg.read(POL+'.json')
    rows = list(bp.pu.ROW.iter_unpack((DATA/bp.ROWS).read_bytes()))
    points = np.frombuffer((DATA/POINTS).read_bytes(),POINT_V2)[:meta['baseCount']]
    Islands(refs,rows).verify(meta,ed.mg.read(bp.PLAN),rows,points,bp.Product(bp.SHAPES,files),files)
