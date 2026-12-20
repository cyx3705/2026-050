"""DATA-076. Verify the materialised candidate from disk, visiting dates backwards."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen

import shapely as sh

from storage.political_regions import (Sources, DATA, check_semantics, edges, encode, modern, operators,
                                       reader, unpack)


def baseline(port,date,probes):
    url = f'http://127.0.0.1:{port}/_engine/regions/snapshot?year={int(date[:4])}&date={date}'
    with urlopen(url,timeout=90) as response:
        data = response.read()
    points = {name:sh.Point(row['xy']) for name,row in probes.items()}
    result = {k:[] for k in points}
    for owner,_,geom in modern(data,sh.total_bounds(list(points.values()))):
        if geom.is_empty:
            continue
        if not geom.is_valid:
            geom = sh.make_valid(geom)
        sh.prepare(geom)
        for k,p in points.items():
            if geom.covers(p):
                result[k].append(owner)
    return {k:sorted(set(v)) for k,v in result.items()}


def replay(folder,port=None):
    report = json.loads((folder/'report.json').read_bytes())
    tables = unpack(folder)
    sources = unpack(folder/'sources')
    print('Source evidence',check_semantics(sources),flush=True)
    for rows,key in [(tables,'digests'),(sources,'sourceDigests')]:
        if {k:sha256(encode(v)).hexdigest() for k,v in rows.items()}!=report[key]:
            raise ValueError('Unexpected candidate generation')
    count = 0
    failures = []
    with closing(reader(DATA)) as db:
        db.execute('BEGIN')
        src = Sources(db,geometry_origins=report['origins'])
        if src.rev!=report['parent']:
            raise ValueError('Active sources changed')
        for sample in sorted(report['dates'],key=lambda r:r['date'],reverse=True):
            date = sample['date']
            if sample['partial']:
                failures.append(dict(date=date,partial=sample['partial']))
            t = edges.day(date)
            faces,key,_ = src.partition(t,tuple(sample['extent']))
            if key!=sample['geometry']:
                raise ValueError('Different topology inputs for '+date)
            rows = sample['probes']
            if port:
                legacy = baseline(port,date,rows)
            start = perf_counter()
            result = operators().evaluate_vector('polities',tables,day=t,partition=faces)
            for name,row in rows.items():
                count += 1
                xy = row['xy']
                actual = result.point(xy)
                atlas = sorted({r['owner'] for r in actual.get('records',[]) if r['relation']=='atlas'})
                old = legacy[name] if port else row['old']
                windows = result.window((xy[0]-1,xy[1]-1,xy[0]+1,xy[1]+1))
                if (actual['state'] in ('unresolved','outsideCoverage','conflict') or row['partial'] or
                        row['face']!=actual['face'] or row['state']!=actual['state'] or
                        row['owner']!=actual.get('owner') or row['claims']!=actual.get('claims',[]) or
                        row['levels']!=actual.get('levels',{}) or atlas!=row['atlas'] or old!=atlas or
                        any(not result.contains(xy,k) for k in atlas) or
                        (actual['face'] and actual['face'] not in windows)):
                    failures.append(dict(date=date,name=name,xy=xy,face=actual['face'],
                                         old=old,new=atlas,state=actual['state'],partial=row['partial']))
            print(date,len(rows),'probes',round(perf_counter()-start,4),'seconds after topology',flush=True)
    print(json.dumps(dict(probes=count,http=bool(port),failures=failures),ensure_ascii=False))
    if failures or not count:
        raise SystemExit(1)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--port',type=int)
    args = parser.parse_args()
    replay(args.input,args.port)
