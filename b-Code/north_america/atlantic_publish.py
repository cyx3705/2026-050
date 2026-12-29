"""DATA-ATLANTIC-006. Seal an event and point correction before explicit online promotion."""
from collections import defaultdict
from contextlib import closing
from uuid import uuid4
import argparse
import json
import numpy as np
import shapely as sh

from north_america import atlantic_coasts as coasts, atlantic_events as ae, atlantic_transfers as at
from north_america.colonies_corrections import (
    bp,cc,ed,fs,cache,pub,restore,logical_files,day,stamp,POL,EDGES,POINTS,POINT_V2,DATA)
from storage import boundary_arcs as arcs
from north_america import atlantic_review as review
from north_america import atlantic_revision as revision


def check_calendar(meta,plan,units,points,refs):
    owners = meta['polities']
    owner = lambda r:owners[r['polityIndex']]['pointId']
    physical = defaultdict(list)
    for row in units:
        physical[row[-2:]].append(row)
    arcs.calendars(units)
    for pair,bounds,dates in at.ISLANDS:
        lo,hi = day(bounds[0]),day(bounds[-1])
        active = lambda a,b: a<hi and lo<b
        rows = [r for r in units if r[3] in pair and active(*r[:2])]
        token, = {r[-2:] for r in rows}
        if any(r[3] not in pair and active(*r[:2]) for r in physical[token]):
            raise ValueError('Foreign witness')
        geometry = cc.area(*token)
        if not geometry.is_valid or geometry.is_empty:raise ValueError(sh.is_valid_reason(geometry))
        point, = {r[4:6] for r in rows}
        if not geometry.contains(sh.Point(*point)):raise ValueError('Offshore witness')
        dates_in_field = {e['date'] for e in refs.values() if e['id'].startswith('north-saint-pierre-')}
        if set(dates)-dates_in_field:raise ValueError(('Unverified change',set(dates)-dates_in_field))
        expected = [day(s) for s in [bounds[0],*dates,bounds[-1]]]
        periods = [(a,b,pair[j%2]) for j,(a,b) in enumerate(zip(expected,expected[1:]))]
        for tier in (1,2):
            if sorted((a,b,i) for a,b,t,i,*_ in rows if t&3==tier)!=periods:
                raise ValueError(('Selection disagreement',tier))
        filtered = [r for r in points if r['id'] in pair and active(r['start'],r['end'])]
        if sorted((r['start'],r['end'],r['id']) for r in filtered)!=periods or any(
                tuple(r['xy'])!=point or r['level']!=0 for r in filtered):
            raise ValueError('Point disagreement')
        names = sorted((max(lo,r['start']),min(hi,r['end']),v['pointId']) for v in owners
                       if v['pointId'] in pair for r in v['names'] if active(r['start'],r['end']))
        if names!=periods:raise ValueError('Name disagreement')
        spans = sorted((day(r['fromDate']),day(r['untilDate']),owner(r),r['byteOffset'],r['byteLength'])
                       for r in plan['history']['records'] if owner(r) in pair
                       and active(day(r['fromDate']),day(r['untilDate'])))
        if spans[0][0]!=lo or spans[-1][1]!=hi or any(x[1]!=y[0] for x,y in zip(spans,spans[1:])):
            raise ValueError('Missing or overlapping control')
        if any(not any(i==k and x<=a<b<=y for x,y,k in periods) for a,b,i,_,_ in spans):
            raise ValueError('Map calendar')
        for address in {r[-2:] for r in spans}:
            surface = sh.MultiPolygon(bp.gl.polygons(cc.packed(bp.SHAPES,*address)))
            if not surface.is_valid or not surface.equals(geometry):
                raise ValueError('Selection and political geometry differ')
        print('Validated intervals',[(stamp(a),stamp(b),i) for a,b,i in periods],flush=True)


def check_events(doc,refs):
    if ae.merge(doc,refs)!=doc:raise ValueError('Incomplete event record')
    by_id = {r['id']:r for r in doc['events']}
    for k,r in refs.items():
        if ae.publishable(r):
            item = by_id[ae.REUSE.get(k,k)]
            if item['date']!=r['date'] or item.get('until','9999-01-01')<=r['date']:
                raise ValueError(('Event date',k))
        elif k in by_id:raise ValueError(('False precision',k))


def evidence_hash(refs,repair):
    source = [refs]
    if repair:source.append(list(review.load(refs).values()))
    if repair=='review':source.append(revision.follow(refs))
    return fs.hash_bytes(bp.encode(source))


def stage(events_only,repair=False,checkpoints=()):
    refs = ae.evidence()
    with cache.job_lease('boundary-local'):
        work = cache.workspace(pub.LIVE)
        root = cache.require_staging(work/('boundary-edit-'+uuid4().hex))
        print('Source',root.name,flush=True)
        candidate = cache.require_staging(work/('boundary-publish-'+uuid4().hex))
        with closing(fs.reader(pub.LIVE)) as db:
            db.execute('BEGIN')
            parent,base = pub.head(db),logical_files(db)
        files = base.copy()
        for name in (('事件场',) if events_only else ('政权归属场','省份归属场','事件场')):
            (root/name).mkdir(parents=True)
        doc = ae.merge(ed.mg.read(ae.KEY),refs)
        check_events(doc,refs)
        with cache.write_space(48<<20):
            (root/ae.KEY).write_bytes(bp.encode(doc))
            files[ae.KEY] = fs.filehash(root/ae.KEY)
            info = dict(parent=parent,source=base[EDGES],evidence=evidence_hash(refs,repair),
                        coasts=repair)
            (root/'verified-source.json').write_bytes(bp.encode(info))
        if events_only:
            incidence = {}
            check_current(refs)
        else:
            if repair=='review':
                prior=[cache.require_staging(work/key) for key in checkpoints]
                if any(p.parent!=work or not p.name.startswith('boundary-edit-') or
                       json.loads((p/'verified-source.json').read_bytes())['parent']!=parent
                       for p in prior):raise ValueError('Different control baseline')
                incidence,pts = revision.prepare(root,base,files,refs,prior)
            elif repair:
                incidence,pts = coasts.prepare(root,base,files,refs)
            else:
                incidence = at.prepare(root,base,files)
                prior = ed.mg.read(POL+'.json')['baseCount']
                pts = at.retime_points(np.frombuffer((DATA/POINTS).read_bytes(),POINT_V2)[:prior])
            units = incidence['revisions'][bp.ROWS][1]
            meta = json.loads((root/(POL+'.json')).read_bytes())
            plan = json.loads(cache.point_object(files[bp.PLAN]).read_bytes())
            check_calendar(meta,plan,units,pts,refs)
        changes = {k:v for k,v in files.items() if base.get(k)!=v}
        if events_only and set(changes)!={ae.KEY}:raise ValueError('Expected only new events')
        state,files,edits = pub.candidate(root,dict(parent=parent,changes=changes,
                            removed=base.keys()-files.keys()),candidate)
        pub.seal(candidate,parent,state,files,incidence)
        print('Evidence',ae.statistics(refs,doc))
        print('Verified',root.name,candidate.name,pub.revision(files),flush=True)


def promote(folder,candidate,revision):
    root = cache.require_staging(cache.workspace(pub.LIVE)/folder)
    refs = ae.evidence()
    if root.parent!=cache.workspace(pub.LIVE):raise ValueError('Outside job')
    source = json.loads((root/'verified-source.json').read_bytes())
    if source['evidence']!=evidence_hash(refs,source['coasts']):raise ValueError('Evidence changed')
    check_events(json.loads((root/ae.KEY).read_bytes()),refs)
    restore.activate(folder,candidate,revision)
    verify_live(source['coasts'])


def check_current(refs):
    meta = ed.mg.read(POL+'.json')
    check_calendar(meta,ed.mg.read(bp.PLAN),list(bp.pu.ROW.iter_unpack((DATA/bp.ROWS).read_bytes())),
                   np.frombuffer((DATA/POINTS).read_bytes(),POINT_V2)[:meta['baseCount']],refs)


def verify_live(repair=True):
    refs = ae.evidence()
    doc = ed.mg.read(ae.KEY)
    check_events(doc,refs)
    check_current(refs)
    if repair:
        with closing(fs.reader(pub.LIVE)) as db:files=logical_files(db)
        coasts.verify_live(refs,files)
        if repair=='review':revision.verify_live(refs,files)
    print(ed.mg.parent(),ae.statistics(refs,doc))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--stage-events',action='store_true')
    action.add_argument('--stage',action='store_true')
    action.add_argument('--stage-coasts',action='store_true')
    action.add_argument('--stage-review',action='store_true')
    parser.add_argument('--reuse-controls',action='append',default=[])
    action.add_argument('--activate',nargs=3,metavar=('SOURCE','CANDIDATE','REVISION'))
    action.add_argument('--live',action='store_true')
    args = parser.parse_args()
    if args.activate:promote(*args.activate)
    elif args.stage_review:stage(False,'review',args.reuse_controls)
    elif args.stage_coasts:stage(False,True)
    elif args.stage or args.stage_events:stage(args.stage_events)
    else:verify_live()
