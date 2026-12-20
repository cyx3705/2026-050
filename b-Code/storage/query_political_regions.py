"""DATA-076. Read only certified candidate faces. No legacy geometry fallback."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path

from storage.political_regions import Sources, DATA, edges, encode, operators, point, reader, unpack


class Candidate:
    def __init__(self,db,folder):
        self.report = json.loads((folder/'report.json').read_bytes())
        self.tables = unpack(folder)
        if {k:sha256(encode(v)).hexdigest() for k,v in self.tables.items()}!=self.report['digests']:
            raise ValueError('Candidate table digest mismatch')
        self.source = Sources(db,geometry_origins=self.report['origins'])
        if self.source.rev!=self.report['parent']:
            raise ValueError('Candidate and active geometry differ')
        self.dates = {row['date']:row for row in self.report['dates']}
        self.loaded = None

    def snapshot(self,date):
        if date not in self.dates:
            raise ValueError('Date not materialised in this candidate')
        if self.loaded==date:
            return self.result
        t = edges.day(date)
        row = self.dates[date]
        faces,key,_ = self.source.partition(t,tuple(row['extent']))
        if key!=row['geometry'] or row['partial']:
            raise ValueError('Unverified coverage or different boundary inputs')
        self.result = operators().evaluate_vector('polities',self.tables,day=t,partition=faces)
        self.loaded = date
        return self.result

    def query(self,date,lon,lat):
        if not -180<=lon<=180 or not -85.05112878<=lat<=85.05112878:
            raise ValueError('Invalid Mercator position')
        result = self.snapshot(date).point(point(lon,lat))
        if self.report['scope']=='probes' and result['face'] is not None:
            verified = {v['face'] for v in self.dates[date]['probes'].values()}
            if result['face'] not in verified:
                return dict(face=result['face'],state='outsideCoverage')
        return result

    def transitions(self,previous,date):
        before = self.snapshot(previous).faces
        after = self.snapshot(date).faces
        keys = before.ids if self.report['scope']=='faces' else {
            p['face'] for p in self.dates[previous]['probes'].values() if p['face']}
        t = edges.day(date)
        return list(operators().vector('faceTransitions',before,after,keys,t,t+1))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--date',required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--point',type=float,nargs=2,action='append',metavar=('LON','LAT'))
    action.add_argument('--previous',help='Trace the earlier or later partition to the requested day')
    args = parser.parse_args()
    with closing(reader(DATA)) as db:
        db.execute('BEGIN')
        candidate = Candidate(db,args.input)
        if args.previous:
            print(json.dumps(candidate.transitions(args.previous,args.date)))
        for p in args.point or []:
            print(json.dumps(candidate.query(args.date,*p),ensure_ascii=False))
