"""DATA-HISTORICAL-FRAGMENTS-002. Bind external reviews to the full dated ring census."""
import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from uuid import uuid4

import numpy as np
import shapely as sh

from north_america import colonies_fragments as cf
from north_america.atlantic_ledger import LL
from north_america.colonies_nodes import coastline
from north_america.colonies_corrections import (
    DATA, POL, POINTS, POINT_V2, EDGES, bp, ed, pub, fs, logical_files, cache, day
)

TEAMS = ('north', 'central', 'world')
DECISIONS = ('island', 'keep', 'unresolved', 'repair')
INPUTS = (bp.PLAN, bp.SHAPES, bp.LEVEL, bp.INDEX, POL+'.json', POINTS, bp.ROWS,
          EDGES, '边界场/exterior.bin', '省份归属场/points.bin')


def team(row):
    lon, lat = row['pt']
    if -180 <= lon <= -10 and lat >= 45:
        return 'north'
    if -180 <= lon <= -60 and 8 <= lat < 45:
        return 'central'
    return 'world'


def job(name):
    base = cache.workspace(pub.LIVE)
    root = cache.require_staging(base / name)
    if root.parent != base:
        raise ValueError('Foreign job')
    return root


def snapshot():
    with closing(fs.reader(pub.LIVE)) as db:
        db.execute('BEGIN')
        files = logical_files(db)
        return dict(parent=pub.head(db), inputs={key:files[key] for key in INPUTS})


def inventory(plan, meta):
    _, groups = cf.census(plan, meta)
    result = []
    for idx, ((who, key), entries) in enumerate(groups.items()):
        poly = entries[0][0]
        spans = sorted([r['fromDate'], r['untilDate'], r['byteOffset'], r['byteLength'],
                        meta['polities'][r['polityIndex']]['pointId']]
                       for _, rows in entries for r in rows)
        result.append(dict(id=idx, who=who, key=key.hex(), xy=list(poly.exterior.coords),
                           bounds=poly.bounds, area=poly.area, valid=poly.is_valid,
                           pt=LL(*poly.centroid.coords[0]), spans=spans, points=[], shore=0))
    return result


def measure(rows, points):
    """The three-metre query measures proximity. It does not classify islands."""
    polys = [sh.make_valid(sh.Polygon(r['xy'])) for r in rows]
    tree = sh.STRtree(polys)
    for j in range(0, len(points), 50000):
        group = points[j:j+50000]
        hits, positions = tree.query(sh.points(group['xy']), predicate='intersects')
        for i, p in zip(positions, group[hits]):
            row = rows[i]
            if any(day(x) < p['end'] and day(y) > p['start'] for x,y,*_ in row['spans']):
                row['points'].append([int(p['id']), int(p['level']), cf.stamp(p['start']),
                                      cf.stamp(p['end']), *p['xy']])
    for block in coastline(sh.total_bounds(polys)):
        xy = block.reshape(-1, 2)
        if not len(tree.query(sh.box(*(xy.min(axis=0)-3), *(xy.max(axis=0)+3)))):
            continue
        _, positions = tree.query(ed.lines(block), predicate='dwithin', distance=3.)
        for i, count in Counter(positions).items():
            rows[i]['shore'] += count


def audit():
    origin = snapshot()
    root = job('boundary-edit-'+uuid4().hex)
    root.mkdir()
    print('Review folder', root.name, flush=True)
    rows = inventory(ed.mg.read(bp.PLAN), ed.mg.read(POL+'.json'))
    measure(rows, np.frombuffer((DATA/POINTS).read_bytes(), POINT_V2))
    if snapshot() != origin:
        raise ValueError('Changed source')
    evidence = bp.encode(rows)
    with cache.write_space(len(evidence)+65536):
        (root/'evidence.json').write_bytes(evidence)
        (root/'origin.json').write_bytes(bp.encode(dict(origin, digest=sha256(evidence).hexdigest())))
    print('Records', len(rows), 'periods', sum(len(r['spans']) for r in rows), flush=True)


def span_groups(row):
    # Retain every source cut in evidence.json. Never merge across an owner change or gap.
    result = []
    for start, until, _, _, owner in row['spans']:
        if result and result[-1][1] == start and result[-1][2] == owner:
            result[-1][1] = until
        else:
            result.append([start, until, owner])
    return result


def checked(rows, reviews):
    by_id = {r['id']:r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError('Repeated ID')
    seen = set()
    fixes = {}
    ledger = []
    for group in TEAMS:
        for review in reviews[group]:
            idx = review['id']
            row = by_id[idx]
            if idx in seen or team(row) != group or review['key'] != row['key']:
                raise ValueError(('Record identity', idx))
            seen.add(idx)
            vs = review['spans']
            if vs != [s[:2] for s in row['spans']]:
                raise ValueError(('Unreviewed period', idx))
            if any(a >= b for a,b in vs) or any(a[1] > b[0] for a,b in zip(vs, vs[1:])):
                raise ValueError(('Overlapping periods', idx))
            decision = review['decision']
            changes = review.get('fixes', [])
            if (decision not in DECISIONS or not review['source'] or not review['reason']
                    or bool(changes) != (decision == 'repair')):
                raise ValueError(('Unsubstantiated review', idx))
            for fix in changes:
                start, until = fix['start'], fix['until']
                target = fix['to']
                if not fix['evidence'] or type(target) is not int or target < 0:
                    raise ValueError(('Missing correction evidence', idx))
                affected = [s for s in row['spans'] if start < s[1] and until > s[0]]
                if (not affected or start != affected[0][0] or until != affected[-1][1]
                        or any(x[1] != y[0] or x[4] != y[4] for x,y in zip(affected, affected[1:]))):
                    raise ValueError(('Correction crosses a gap or owner change', idx))
                for a,b,pos,size,i in affected:
                    key = (a,b,row['key'])
                    if key in fixes or (i == target and not fix.get('duplicate')):
                        raise ValueError(('Repeated or empty correction', idx))
                    fixes[key] = (idx,pos,size,i,target)
            ledger.append(dict(id=idx, key=row['key'], group=group, position=row['pt'],
                               spans=span_groups(row), records=len(vs), decision=decision,
                               reason=review['reason'], source=review['source'], fixes=changes))
    if seen != set(by_id):
        raise ValueError(('Missing records', len(set(by_id)-seen)))
    return sorted(ledger, key=lambda r:r['id']), fixes


def load(root):
    origin = json.loads((root/'origin.json').read_bytes())
    evidence = (root/'evidence.json').read_bytes()
    if sha256(evidence).hexdigest() != origin['digest'] or snapshot()['inputs'] != origin['inputs']:
        raise ValueError('Review inputs changed')
    rows = json.loads(evidence)
    reviews = {g:json.loads((root/(g+'.json')).read_bytes()) for g in TEAMS}
    ledger, fixes = checked(rows, reviews)
    return rows, ledger, fixes


def tables(root,report):
    import csv
    from io import StringIO
    labels={'island':'岛屿保留','keep':'其他保留','unresolved':'证据不足','repair':'分期修复'}
    groups={'north':'北美北部','central':'美洲中部','world':'其余地区'}
    names={p['pointId']:p['id'] for p in ed.mg.read(POL+'.json')['polities']}
    for name,subset in [('全部复核',None),('证据不足','unresolved'),('分期修复','repair')]:
        text=StringIO(newline='')
        out=csv.writer(text)
        out.writerow(['编号','组别','处置','经度','纬度','分期记录数','原归属区间（不含止日）',
                      '修复区间（不含止日）','判断依据','资料来源','原环摘要'])
        for row in report['rows']:
            if subset and row['decision']!=subset:
                continue
            prior=' / '.join(f'{a} 至 {b} {names[i]}' for a,b,i in row['spans'])
            cuts=[]
            for fix in row['fixes']:
                action='撤销重复外环' if fix.get('duplicate') else names.get(fix['to'],'无归属')
                if 'level' in fix:
                    action+=f" 第{fix['level']}级"
                cuts.append(f"{fix['start']} 至 {fix['until']} {action}（{fix['evidence']}）")
            out.writerow([row['id'],groups[row['group']],labels[row['decision']],
                          *row['position'],row['records'],prior,' / '.join(cuts),row['reason'],
                          row['source'],row['key']])
        body=text.getvalue().encode('utf-8-sig')
        with cache.write_space(len(body)):
            (root/(name+'.csv')).write_bytes(body)


def verify(root):
    rows, ledger, fixes = load(root)
    counts = Counter(r['decision'] for r in ledger)
    report = dict(source=snapshot(), records=len(rows), periods=sum(r['records'] for r in ledger),
                  totals=dict(counts), repairedPeriods=len(fixes), rows=ledger)
    body = bp.encode(report)
    with cache.write_space(len(body)):
        (root/'review.json').write_bytes(body)
    tables(root,report)
    print('Decisions', dict(counts), 'periods', report['periods'], 'changes', len(fixes),
          'review', sha256(body).hexdigest(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--audit', action='store_true')
    mode.add_argument('--verify')
    args = parser.parse_args()
    with cache.job_lease('boundary-local'):
        if args.audit:
            audit()
        else:
            verify(job(args.verify))
