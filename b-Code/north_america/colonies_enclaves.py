"""Unify pre-existing, ungrouped British enclaves with contemporary provinces."""
from collections import defaultdict,deque
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4
from hashlib import sha256
import json
import shapely as sh
from north_america.colonies import bp,ed,pub,DATA,BOX,bf,atlas,LAST,FIRST,OWNERS,fw,clean
from north_america.colonies_precision import correct
from north_america.atlantic_frontier import rv
from storage.field_sources import cache


def union(raw,objects,code,day):
    face=sh.MultiPolygon(bp.gl.polygons(raw)) if raw else sh.Polygon()
    face=correct(code,day,face)
    if objects:
        face=sh.union_all([face,*objects])
    face=bp.pu.merged_unit_polygon(face)
    return bp.payload(sh.orient_polygons(face))


def harbour():
    # St Mary's City, on the east bank of St Mary's River. The AHCB
    # generalized river mouth excludes the State House. Restore only the
    # adjacent dated land from the original political rings.
    box=(*fw(-76.445,38.17),*fw(-76.414,38.204))
    known={}
    with (DATA/bp.SHAPES).open('rb') as f:
        for r in ed.mg.read(bp.PLAN)['history']['records']:
            if r['polityIndex'] not in OWNERS or r['untilDate']<='1634-03-25' or r['fromDate']>=LAST:continue
            off=r['byteOffset']
            if off not in known:
                f.seek(off)
                geoms=bp.gl.polygons(f.read(r['byteLength']))
                known[off]=sh.set_precision(sh.union_all([clean(p) for p in sh.clip_by_rect(geoms,*box) if not p.is_empty]),1.)
            yield r['fromDate'],r['untilDate'],known[off]


def revise(source):
    spec=json.loads((source/'calendar.json').read_bytes())
    if ed.active().parent!=spec['parent']:raise ValueError('Changed atlas')
    target=cache.require_staging(cache.workspace(pub.LIVE)/('boundary-edit-'+uuid4().hex))
    print(target,flush=True)
    _,outlines=atlas()
    before=list(bp.pu.ROW.iter_unpack((DATA/bp.ROWS).read_bytes()))
    groups=defaultdict(list)
    for i,r in enumerate(before):
        if (r[2]==2 and r[3] in OWNERS.values() and r[0]<bf.day(LAST) and r[1]>bf.day(FIRST)
                and BOX[0]<r[4]<BOX[2] and BOX[1]<r[5]<BOX[3]):
            if r[4:6]!=r[6:8]:raise ValueError('Already grouped')
            groups[r[3]].append((i,r,sh.Point(*rv(*r[4:6]))))
    coasts=list(harbour())
    print('Loaded coastal records',flush=True)
    removals=defaultdict(list)
    prior={}
    objects={}
    seen=set()
    queue=deque()
    def emit():
        key,task,record=queue.popleft()
        raw=task.result()
        digest=sha256(raw).hexdigest()
        if digest not in seen:
            (target/digest).write_bytes(raw)
            seen.add(digest)
        record[0]=digest
    with cache.write_space(600<<20),ThreadPoolExecutor(6) as pool,(DATA/bp.UNITS).open('rb') as f:
        target.mkdir()
        for index,(day,end,owner,cells) in enumerate(spec['rows']):
            a,b=bf.day(day),bf.day(end)
            districts,names=outlines(day)
            assigned=defaultdict(list)
            for i,r,point in groups[owner]:
                if not r[0]<=a<r[1]:continue
                if r[1]<b:raise ValueError(('Missing island interval',day,end,ed.stamp(r[1])))
                code=next((c for c,g in districts.items() if g.covers(point)),None)
                if code is None:continue
                at=r[-2]
                if at not in objects:
                    f.seek(at)
                    area=sh.union_all([p.buffer(0) for p in bp.gl.polygons(f.read(r[-1]))])
                    objects[at]=sh.set_precision(area,1.)
                if objects[at].area==0:continue
                assigned[code].append(at)
                removals[i].append((a,b))
            if 'md' in cells:
                land,=[p for x,y,p in coasts if x<=day<y]
                if land.area:
                    token=sha256(land.wkb).hexdigest()
                    objects[token]=land
                    assigned['md'].append(token)
            for code in sorted(set(cells)|set(assigned)):
                record=cells.setdefault(code,[None,list(names[code])])
                key=code,record[0],tuple(assigned[code])
                if key not in prior:
                    raw=(source/record[0]).read_bytes() if record[0] else None
                    if raw and sha256(raw).hexdigest()!=record[0]:raise ValueError('Changed packed selection')
                    prior[key]=pool.submit(union,raw,[objects[i] for i in assigned[code]],code,day)
                queue.append((key,prior[key],record))
                if len(queue)>28:emit()
            if index%100==0:print(day,len(seen),len(removals),flush=True)
        while queue:emit()
        spec['superseded']={str(i):bf.merged(v) for i,v in removals.items()}
        (target/'calendar.json').write_bytes(bp.encode(spec))
        print('Integrated',len(removals),len(seen),flush=True)
    return target


if __name__=='__main__':
    import sys
    revise(cache.require_staging(cache.workspace(pub.LIVE)/sys.argv[1]))
