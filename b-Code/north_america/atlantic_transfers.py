"""DATA-ATLANTIC-006. Dated changes of command on unchanged island faces."""
from collections import Counter, defaultdict
import numpy as np
from north_america.colonies_corrections import (
    bp, ed, fs, h, day, stamp, point_source, EDGES, POL, POINTS)

# Source intervals and replacement intervals are half open. No other British
# holdings, including the earlier separate occupation of Marie-Galante, move.
DEFERRED = (
    ((525,259), ('1794-03-24','1802-03-25','1809-02-24'), ('1802-09-14',)),
    ((523,255), ('1810-02-05','1816-07-01','1900-01-01'),
     ('1814-12-07','1815-08-10','1816-07-25')),
)
ISLANDS = (
    ((269,524), ('1775-01-01','1778-09-01','1783-09-03','1793-01-01','1816-03-20','1900-01-01'),
     ('1778-09-14','1783-07-28','1793-05-14','1802-08-20','1803-03-20','1816-06-22')),
)


def intervals(pair, bounds, dates):
    edges = list(map(day,bounds))
    a,c = edges[0],edges[-1]
    steps = [a,*map(day,dates),c]
    if edges!=sorted(set(edges)) or steps!=sorted(set(steps)) or len(steps)%2!=len(edges)%2:
        raise ValueError('Invalid transfer dates')
    for j,(x,y) in enumerate(zip(edges,edges[1:])):
        spans = [(steps[j],steps[j+1])]
        if j>=len(edges)-3:spans.extend(zip(steps[j+2::2],steps[j+3::2]))
        yield (pair[j%2],x,y),spans


RETIME = dict(item for group in ISLANDS for item in intervals(*group))
DATES = {day(s) for _,_,dates in ISLANDS for s in dates}


def split(rows, key, replace, identity):
    hits = Counter()
    witnesses = {}
    for row in rows:
        k = key(row)
        if k not in RETIME:
            yield row
            continue
        hits[k] += 1
        value = identity(row)
        if witnesses.setdefault(k[0],value)!=value:
            raise ValueError(('Changed witness in interval',k))
        for a,b in RETIME[k]:
            yield replace(row,a,b)
    if hits != Counter(RETIME.keys()):
        raise ValueError(('Transfer baseline changed',hits))
    for (u,v),_,_ in ISLANDS:
        if witnesses[u]!=witnesses[v]:
            raise ValueError(('Distinct faces',u,v))


def retime_points(points):
    def change(row,a,b):
        copy = row.copy()
        copy['start'],copy['end'] = a,b
        return copy
    return np.array(list(split(points,
        lambda r: (int(r['id']),int(r['start']),int(r['end'])), change,
        lambda r: (tuple(r['xy']),int(r['level']),int(r['priority']),int(r['flags'])))),dtype=points.dtype)


def retime_units(rows,append):
    updates = {}
    for tier in (1,2):
        items = [(i,r) for i,r in enumerate(rows) if r[2]&3==tier and (r[3],*r[:2]) in RETIME]
        for i,r in split(items,lambda p:(p[1][3],*p[1][:2]),
                lambda p,a,b:(p[0],(a,b,*p[1][2:])),lambda p:(p[1][2],*p[1][4:])):
            updates.setdefault(i,[]).append(r)
    return [entry for i,r in enumerate(rows) for entry in updates.get(i,[r])]


def names(meta):
    by_id = {z['pointId']:z for z in meta['polities']}
    for (i,a,b),dates in RETIME.items():
        name = by_id[i]['names']
        matches = [r for r in name if r['start']==a and r['end']>=b]
        if len(matches)!=1:raise ValueError(('Name baseline',i))
        name.remove(matches[0])
        name.extend(dict(matches[0],start=x,end=matches[0]['end'] if y==b else y) for x,y in dates)
        name.sort(key=lambda r:r['start'])


def timeline(plan,meta):
    history = plan['history']
    owners = meta['polities']
    def owner(r):return owners[r['polityIndex']]['pointId']
    by = defaultdict(list)
    templates = {}
    starts = {(i,t) for i,t,_ in RETIME}
    for r in history['records']:
        a = day(r['fromDate'])
        by[a].append(r)
        i = owner(r)
        if (i,a) in starts:templates[i] = r
    periods,records,labels = [],[],{}
    for p in plan['periods']:
        start,end = p['start'],p['end']
        if len(by[start])!=p['count']:raise ValueError('Incomplete source period')
        for a,b in bp.spans({start,end,*(t for t in DATES if start<t<end)}):
            active = {}
            for (u,v),bounds,_ in ISLANDS:
                if day(bounds[0])<=a<day(bounds[-1]):
                    before, = [i for i,x,y in RETIME if i in (u,v) and x<=a<y]
                    after, = [i for (i,_,_),dates in RETIME.items()
                              if i in (u,v) and any(x<=a<y for x,y in dates)]
                    active[before] = after
            for r in by[start]:
                i = owner(r)
                if i in active:
                    replacement = templates[active.pop(i)]
                    if any(r[k]!=replacement[k] for k in ('byteOffset','byteLength','bounds','area')):
                        raise ValueError(('Changed island geometry',a,i))
                    if owner(replacement)!=i:r = replacement
                if start!=a or r['fromDate']!=stamp(a):labels[stamp(a),owner(r)] = r['fromDate']
                records.append(r if r['fromDate']==stamp(a) and r['untilDate']==stamp(b)
                               else h.period_record(r,a,b))
            if active:raise ValueError(('Missing island',a,active))
            periods.append(dict(start=a,end=b,count=p['count']))
    years = set(history['changeYears'])|{int(stamp(d)[:4]) for d in DATES}
    history.update(records=records,recordCount=len(records),changeYears=sorted(years))
    plan['periods'] = periods
    return labels


def selections(files):
    # Identity and active duration of each face must be identical. Adjacency
    # depends on these two values, never on who owns the face.
    from storage import boundary_arcs as arcs
    data = bp.Units(files)
    rows = retime_units(data.rows,None)
    def presence(entries):
        return {k:bp.bf.merged(v) for k,v in arcs.calendars(entries).items()}
    if presence(rows)!=presence(data.rows):raise ValueError('Face presence changed')
    index = {r:i for i,r in enumerate(data.rows)}
    origins = [index.get(r,-1) for r in rows]
    bp.br.directory(files,bp.ROWS,data.rows,rows,origins)
    return dict(revisions={bp.ROWS:(data,rows,origins)})


def prepare(root,base,files):
    import sys
    module = sys.modules[__name__]
    meta = ed.mg.read(POL+'.json')
    names(meta)
    point_source(root,files,meta,[module])
    files[POL+'.json'] = fs.filehash(root/(POL+'.json'))
    incidence = selections(files)
    plan = ed.mg.read(bp.PLAN)
    if any(base[k]!=v for k,v in plan['inputs'].items()):raise ValueError('Stale projection')
    plan['boundaryUpdate'] = dict(previous=base[bp.PLAN],source=files[EDGES],priorEdges=base[EDGES],
                                  windows=[],grades=[])
    labels = timeline(plan,meta)
    levels = ed.mg.read(bp.LEVEL)
    levels['points'] = files[POINTS]
    bp.cache_json(bp.LEVEL,levels,files)
    from storage.field_sources import DATA
    province = '省份归属场/points.json'
    (root/province).write_bytes((DATA/province).read_bytes())
    if fs.filehash(root/province)!=base[province]:raise ValueError('Stale province metadata')
    h.finalize(root,base,files,meta,plan,bp.Product(bp.SHAPES,files),{},labels,levels,incidence)
    for k in (bp.UNITS,bp.SHAPES,'省份归属场/points.json',*(k for k in base if k.startswith('边界场/'))):
        if files[k]!=base[k]:
            raise ValueError('Unexpected geometry write '+k)
    return incidence
