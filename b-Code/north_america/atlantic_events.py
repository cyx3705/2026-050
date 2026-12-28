"""Evidence for British America. Preserve the precision of each independent source."""
from collections import Counter
from datetime import date,timedelta
from pathlib import Path
from urllib.parse import urlsplit
import json

KEY = '事件场/historical-events.json'
SERIES = 'british-america'
SOURCES = ('thirteen','north','interior','islands','numbered')
KINDS = dict(treaty='diplomacy',occupation='conflict',settlement='period',administration='law',
             independence='claim',withdrawal='transfer',claim='claim')
REUSE = {
    'north-kirke-1629':'ca-kirkes','north-annapolis-1710':'ca-annapolis',
    'north-utrecht-acadia-1713':'ca-utrecht','north-canada-division-1791':'ca-canadas',
    'north-hbc-charter-1670':'ca-hbc','north-halifax-1749':'ca-halifax',
    'north-louisbourg-1758':'ca-louisbourg','north-quebec-1759':'ca-fall',
    'north-montreal-1760':'ca-capitulation','north-paris-canada-1763':'ca-paris',
    'north-st-croix-1798':'westward-st-croix','north-london-prairies-1818':'westward-red-river',
    'north-canada-union-1841':'ca-union','north-ashburton-maine-1842':'westward-maine',
    'north-calhoun-1844':'westward-oregon-basin','north-polk-oregon-1845':'westward-oregon-polk',
    'north-oregon-treaty-1846':'westward-oregon','north-confederation-1867':'ca-confederation',
    'north-san-juan-award-1872':'westward-san-juan',
}


def validate(e):
    d = e['date']
    # The expansion is used for syntax checking only, never for publication.
    if len(d) not in (4,7,10) or date.fromisoformat(d+'-01'*((10-len(d))//3)).isoformat()[:len(d)]!=d:
        raise ValueError(('Precision',e['id']))
    for s in e['mapDates']:
        if date.fromisoformat(s).isoformat()!=s:raise ValueError(s)
    x,y = e['coordinates']
    w,s,east,n = e['bounds']
    if not (-180<=w<=x<=east<=180 and -85<=s<=y<=n<=85):raise ValueError(('Location',e['id']))
    if not e['sources'] or any(urlsplit(v).scheme!='https' or not urlsplit(v).hostname
                               for v in e['sources']):raise ValueError(('Evidence',e['id']))
    if not all(e[k].strip() for k in ('title','id','detail')) or e['kind'] not in KINDS:
        raise ValueError(('Incomplete',e['id']))


def evidence():
    result = {}
    for name in SOURCES:
        rows = json.loads(Path(__file__).with_name('atlantic_'+name+'.json').read_bytes())
        for e in rows:
            validate(e)
            if e['id'] in result:raise ValueError(('Duplicate event',e['id']))
            result[e['id']] = e
    return result


def publishable(event):
    weak = {'rulers.org','www.rulers.org','worldstatesmen.org','www.worldstatesmen.org'}
    return len(event['date'])==10 and any(urlsplit(u).hostname not in weak for u in event['sources'])


def merge(doc,refs):
    events = {r['id']:r.copy() for r in doc['events']}
    if len(events)!=len(doc['events']):raise ValueError('Duplicate field event')
    for key,e in refs.items():
        if not publishable(e):continue
        d = date.fromisoformat(e['date'])
        if d>date(2000,1,1):raise ValueError('Outside the map')
        if key in REUSE:
            row = events[REUSE[key]]
            if row['date']!=e['date']:
                size = {'year':4,'month':7}.get(row.get('precision'))
                if not size or row['date'][:size]!=e['date'][:size]:
                    raise ValueError(('Date differs',key))
                row.update(date=e['date'],until=(d+timedelta(days=120)).isoformat(),
                           title=e['title'],description=e['detail'],source=e['sources'][0])
                row['precision'] = 'day'
                if len(e['sources'])>1:row['additionalSources'] = e['sources'][1:]
            continue
        row = dict(id=key,date=e['date'],until=(d+timedelta(days=90)).isoformat(),series=SERIES,
                   title=e['title'],description=e['detail'],kind=KINDS[e['kind']],
                   source=e['sources'][0],coordinates=e['coordinates'])
        if len(e['sources'])>1:row['additionalSources'] = e['sources'][1:]
        if key in events and events[key]!=row:raise ValueError(('Existing event differs',key))
        events[key] = row
    return dict(doc,events=list(events.values()))


def statistics(refs,doc):
    return dict(precision=dict(Counter({k:sum(len(r['date'])==n for r in refs.values())
                                        for k,n in [('year',4),('month',7),('day',10)]})),
                existing=sum(k in REUSE and len(e['date'])==10 for k,e in refs.items()),
                events=len(doc['events']),added=sum(e.get('series')==SERIES for e in doc['events']))
