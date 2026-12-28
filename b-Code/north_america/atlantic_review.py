"""DATA-ATLANTIC-007. Keep a fixed order of observed endpoints distinct from dated events."""
from collections import Counter
from datetime import date
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit
import json

# Ordered triples of map date, start/end and immutable selection address in DATA-ATLANTIC-006.
SOURCE = 'a9a7ee1ebae5335c8c115f2868877680f4278b0e8dabeae632294f7f6ee13dc6'
SIZES = dict(north=110,central=171,south=167)
STATES = ('史实相符','制图变化','分期偏差','证据不足')


def digest(keys):
    return sha256(json.dumps(keys,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def checked(reviews,refs):
    entries = sorted(reviews,key=lambda x:x['n'])
    if [r['n'] for r in entries]!=list(range(1,sum(SIZES.values())+1)):
        raise ValueError('Incomplete endpoint numbering')
    keys = [(r['date'],r['side'],r['face']) for r in entries]
    if len(set(keys))!=len(keys) or digest(keys)!=SOURCE:raise ValueError('Endpoint identity changed')
    for r in entries:
        if (r['status'] not in STATES or not r['place'].strip() or not r['finding'].strip() or
            not r['sources'] or any(urlsplit(u).scheme!='https' or not urlsplit(u).hostname
                                    for u in r['sources']) or set(r['refs'])-refs.keys()):
            raise ValueError(('Unsubstantiated review',r['n']))
        d = r['when']
        if d and (len(d) not in (4,7,10) or date.fromisoformat(d+'-01'*((10-len(d))//3)).isoformat()[:len(d)]!=d):
            raise ValueError(('Date precision',r['n']))
        if r['status']=='史实相符' and (not d or not r['date'].startswith(d)):
            raise ValueError(('Unsupported match',r['n']))
    return dict(zip(keys,entries))


def load(refs):
    reviews = []
    for name,size in SIZES.items():
        group = json.loads(Path(__file__).with_name('atlantic_review_'+name+'.json').read_bytes())
        if len(group)!=size:raise ValueError(('Missing reviews',name))
        reviews.extend(group)
    return checked(reviews,refs)


def topology(face):
    from north_america.colonies_corrections import bp,cc,sh
    body,offset,length = face.split('/')
    g = sh.MultiPolygon(bp.gl.polygons(cc.packed(bp.P+body,int(offset),int(length))))
    if g.area==0:return '零面积'
    if not g.is_valid:return sh.is_valid_reason(g).replace('Self-intersection','自交')
    return '有效'


def attach(records,refs):
    # The same event can explain one part of a composite polygon. No membership
    # or transfer is inferred from a matching date or enclosing bounding box.
    reviews = load(refs)
    result = {}
    checked_faces = {}
    for row in records:
        key = tuple(row[:3])
        if key not in reviews:continue
        r = reviews[key]
        n = r['n']
        if n in result:raise ValueError(('Ambiguous endpoint',n))
        mark = f'review-{n:03}'
        if key[2] not in checked_faces:checked_faces[key[2]]=topology(key[2])
        condition = checked_faces[key[2]]
        refs[mark] = dict(id=mark,title=f"#{n}　"+r['place'],status=r['status'],date=r['when'] or '未定',
                          kind='逐块复核',mapDates=[r['date']],detail=r['finding']+'　原面拓扑为'+condition+'。',
                          sources=r['sources'])
        row[7],row[8] = r['status'],[mark,*r['refs']]
        result[n] = [n,*row[:7],r['place'],r['status'],r['when'],r['finding'],
                     ' | '.join(r['refs']),' | '.join(r['sources']),condition]
    if len(result)!=len(reviews):
        raise ValueError(('Missing observed faces',sorted(set(range(1,449))-result.keys())))
    print('Reviewed endpoints',dict(Counter(v[9] for v in result.values())))
    return [result[n] for n in sorted(result)]
