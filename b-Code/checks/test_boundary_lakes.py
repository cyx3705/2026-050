"""Dated source regression. Run with --stage to keep the isolated source candidate."""
from hashlib import sha256
import json
import sys
from time import perf_counter

import numpy as np
import shapely as sh
from storage import boundary_edit as ed, boundary_field as bf
from storage.boundary_edit import arc, chains, segments

# Survey anchors on the original graph, not vertices digitised from a screenshot.
LAKES = (-10131000,5080000,-8260000,6610000)
CREE = (-12720000,5310000,-8790000,8050000)
SITES = [(-9112072.908529181,5575386.5),(-9622227.706524838,6063733.5),
         (-9039778.295594016,5209124.75),(-9195834.694793034,5227798.5)]
RIVER = (-8464335.25875435,5517445.598361113)
OUTLET = (-8468140.,5524064.)


def active(draft,date,bounds):
    t = bf.day(date)
    return draft.query(t,t+1,bounds,1)['xy']


def lake_edits(xy):
    paths = chains(xy)
    selected = [segments(arc(paths,start,end)) for start,end in [
        ((-9366338.375440782,5840496.799024058),(-9175146.73998903,5310014.843330721)),
        ((-9972497.666303612,6106917.844793114),(-9372791.553905983,5867236.946250859)),
        ((-8801744.877456756,5326165.614572436),OUTLET),
        ((-9253417.24733257,5178358.355708105),(-8787433.761571608,5305338.320835701)),
        ((-9234048.401446601,5212647.722041603),(-9189891.577498486,5248900.753095267))]]
    faces = ed.faces(xy)
    cells = []
    for site in SITES:
        cell, = faces[sh.contains_xy(faces,*site)]
        cells.append(cell)
    anchors = [(-8519971.,5490717.),(-8554291.,5484078.),(-8501792.,5507523.)]
    for p in paths:
        if p.is_ring and (any(g.covers(p) for g in cells) or any(a in p.coords for a in anchors)):
            selected.append(segments(np.array(p.coords)))
    return np.vstack(selected),np.array([[*OUTLET,*RIVER]])


def cree_edits(xy):
    paths = chains(xy)
    links = [((-10976306.,6907269.),(-10839071.,6946937.5)),
             ((-11150233.,6842819.5),(-11108495.,6856023.))]
    remove = []
    for a,b in links:
        # Only the northern arc. The other shore and all three-way nodes stay in place.
        path, = [p for p in paths if p.bounds[3]>b[1]+60000 and a in p.coords and b in p.coords]
        remove.append(segments(arc([path],a,b)))
    return np.vstack(remove),np.array([[*a,*b] for a,b in links])


def signature(draft,date,box):
    xy = active(draft,date,box)
    return sha256(np.sort(ed.keys(xy)).tobytes()).hexdigest()


def run(stage=False):
    draft = ed.active()
    baseline = ed.active()
    def edit(box,start,end,geometry):
        remove,add = geometry
        report = ed.command(draft,dict(action='replace',source=draft.meta['sha256'],parent=draft.parent,
                                       start=start,until=end,bounds=box,role=1,
                                       remove=remove.tolist(),add=add.tolist()))
        print(start,end,len(remove),len(add),len(report['periods']),sorted(draft.decoded),flush=True)
    began = perf_counter()
    box = LAKES
    first = active(draft,'1846-01-01',box)
    geometry = lake_edits(first)
    edit(box,'1841-02-10','1858-05-11',geometry)
    assert len(draft.decoded)==5
    print('first preview seconds',round(perf_counter()-began,3))
    for date in ('1841-02-09','1858-05-11','1867-07-01'):
        assert signature(draft,date,box)==signature(baseline,date,box)
    for date in ('1841-02-10','1846-01-01','1846-01-13','1846-01-14','1846-12-31','1858-05-10'):
        xy = active(draft,date,box)
        faces = ed.faces(xy)
        merged, = faces[sh.contains_xy(faces,*SITES[0])]
        assert all(merged.contains(sh.Point(p)) for p in SITES)
        assert merged.contains(sh.Point(-8649524,5415000))
        assert not np.isin(ed.keys(geometry[0]),ed.keys(xy)).any()
        assert len(merged.interiors)==0
    for start,end in [('1721-01-01','1775-01-01')]:
        old = active(draft,start,CREE)
        removal,addition = cree_edits(old)
        edit(CREE,start,end,(removal,addition))
        for date in (start,ed.stamp(bf.day(end)-1)):
            after = active(draft,date,CREE)
            assert not np.isin(ed.keys(removal),ed.keys(after)).any()
            assert np.isin(ed.keys(bf.canonical(addition)),ed.keys(after)).all()
    for date in ('1720-12-31','1775-01-01','1846-01-01','1846-01-14'):
        box = (-11360000,6480000,-10600000,7430000)
        assert signature(draft,date,box)==signature(baseline,date,box)
    print('source validation seconds',round(perf_counter()-began,3),flush=True)
    if stage:
        report = ed.command(draft,dict(action='stage'))
        print(json.dumps({k:v for k,v in report.items() if k!='edits'}),flush=True)


def installed():
    """Compare current geometry with the retained pre-edit revision, including the index."""
    from contextlib import closing
    from pathlib import Path
    from storage import admin_imprint, boundary_projection as bp, field_store as fs
    from storage.field_sources import DATA,logical_files
    from nomos_fields import Source
    import io
    plan=ed.mg.read(bp.PLAN)
    def snapshot(rev):
        with closing(fs.reader(DATA)) as db:
            files=logical_files(db,rev)
            def entry(k):
                obj=files['边界场/'+k]
                return obj,db.execute('SELECT size FROM objects WHERE hash=?',(obj,)).fetchone()[0]
            info={k:entry(k) for k in ['field.json','edges.bin']}
        class Archived:
            def __truediv__(self,key):
                class Item:
                    def open(self,mode):
                        return io.BufferedReader(Source(DATA/'边界场'/key,fs.catalog(Path(DATA)),info[key],rev))
                    def read_bytes(self):
                        with self.open('rb') as f:return f.read()
                return Item()
        return ed.Draft(Archived(),rev),files
    # Follow ancestry. Multiple later publications can share an edge digest
    # while changing selections or names. Compare each operation to its parent.
    with closing(fs.reader(DATA)) as db:
        files=logical_files(db)
        rev,=db.execute('SELECT rev FROM active WHERE id=1').fetchone()
        history=[]
        while rev and len(history)<3:
            parent,=db.execute('SELECT parent FROM revisions WHERE id=?',(rev,)).fetchone()
            if not parent:break
            def obj(key,r):
                return db.execute('SELECT object FROM files WHERE rev=? AND path=?',(r,key)).fetchone()[0]
            if obj('边界场/edges.bin',rev)!=obj('边界场/edges.bin',parent):
                update=json.loads(bp.cache.point_object(obj(bp.PLAN,rev)).read_bytes())['boundaryUpdate']
                windows=update['windows']
                if history or (len(windows)==26 and windows[0]['start']==bf.day('1775-01-01')):
                    assert update['priorEdges']==obj('边界场/edges.bin',parent)
                    history.append((rev,parent,windows))
            rev=parent
    periods,river,lake=history
    current,period_files=snapshot(periods[0])
    first,first_files=snapshot(periods[1])
    verify_periods(first,current,first_files,period_files,periods[2])
    lakes,lake_files=snapshot(lake[0])
    before,parent=snapshot(lake[1])
    pre_river,pre_files=snapshot(river[1])
    post_river,post_files=snapshot(river[0])
    verify_river(pre_river,post_river,pre_files,post_files)
    # Loading the witness prefix must preserve the query's northern bound.
    day=bf.day('1846-01-01')
    layers={}
    cold,guard=ed.context(day,day+1,LAKES,layers)
    warm,again=ed.context(day,day+1,LAKES,layers)
    for first,second in zip([*cold,guard],[*warm,again],strict=True):
        assert len(first)
        np.testing.assert_array_equal(first,second)
    assert all(lake_files[k]==parent[k] for k in ['边界场/exterior.bin','政权归属场/points.bin','省份归属场/points.bin',
        bp.P+'world-units.idx',bp.P+'world-units.bin',bp.INDEX])
    rows=list(bp.pu.ROW.iter_unpack((DATA/bp.ROWS).read_bytes()))
    jobs=[]
    for box,start,end,operation,dates in [
            (LAKES,'1841-02-10','1858-05-11',lake_edits,['1846-01-01','1846-01-13','1846-01-14']),
            (CREE,'1721-01-01','1775-01-01',cree_edits,['1750-01-01'])]:
        a,b=bf.day(start),bf.day(end)
        cut,add=operation(active(before,dates[0],box))
        jobs.append((a,b,cut,add))
        for date in [ed.stamp(a-1),end]:
            assert signature(before,date,box)==signature(lakes,date,box)
        for date in [start,*dates,ed.stamp(b-1)]:
            xy=active(lakes,date,box)
            assert not np.isin(ed.keys(cut),ed.keys(xy)).any()
            assert np.isin(ed.keys(bf.canonical(add)),ed.keys(xy)).all()
            if box==LAKES:
                day=bf.day(date)
                x,y=SITES[0]
                winners=[]
                for row in rows:
                    if not (row[2]==2 and row[0]<=day<row[1] and row[8]<=x<=row[10] and row[9]<=y<=row[11]):continue
                    off,size=row[-2:]
                    with (DATA/bp.UNITS).open("rb") as stream:
                        stream.seek(off)
                        shape=bp.geometry(stream.read(size))
                    if sh.contains_xy(shape,x,y):winners.append(shape)
                assert len(winners)==1 and all(sh.contains_xy(winners[0],*p) for p in SITES)
    bp.verify_source(before,lakes,jobs)
    bp.pu.validate_mapping(plan,files)
    admin_imprint.check(DATA,DATA)
    print('Passed: exact delta, dates, shared selection, protected objects and bilingual labels')


def verify_river(before,after,parent,files):
    """NOMOS-BOUNDARY-HOT-005. Verify the exact source delta and the unchanged political border."""
    from storage import boundary_projection as bp
    box=(-8473000,5500000,-7855000,5970000)
    assert all(files[k]==parent[k] for k in [bf.COAST,bp.INDEX,bp.SHAPES,
               bp.P+'world-units.idx',bp.P+'world-units.bin',bp.P+'units.bin','省份归属场/points.bin'])
    a,b=map(bf.day,('1846-01-01','1847-01-01'))
    old,new=[active(d,'1846-01-01',box) for d in (before,after)]
    cut=old[~np.isin(ed.keys(old),ed.keys(new))]
    add=new[~np.isin(ed.keys(new),ed.keys(old))]
    assert len(cut)==482 and len(add)==1
    assert sha256(np.sort(ed.keys(cut)).tobytes()).hexdigest()=='8788382449572b56e509967df299bf18857429436096464ae1fcc81a81c0c5b1'
    assert np.array_equal(add,[[-8315923.588694291,5621988.307012804,-8283651.,5654801.]])
    _,guard=ed.context(a,b,box,{})
    assert sh.intersection(sh.multilinestrings(ed.lines(np.vstack([cut,add]))),
                           sh.multilinestrings(ed.lines(guard))).length==0
    ed.audit_geometry(old,new,add)
    bp.verify_source(before,after,[(a,b,cut,add)])
    for date in ('1845-12-31','1847-01-01'):
        assert signature(before,date,box)==signature(after,date,box)
    print('Passed St Lawrence 1846 source, dates and protected international boundary')


def verify_periods(before,after,parent,files,windows):
    "NOMOS-BOUNDARY-HOT-006. Prove the full dated delta, including the prior 1846 gap."
    from storage import boundary_projection as bp
    assert all(files[k]==parent[k] for k in (bf.COAST,bp.INDEX,bp.SHAPES,
               bp.P+'units.bin'))
    jobs=[]
    digest=sha256()
    cuts=set()
    layers={}
    for w in windows:
        a,b=w['start'],w['end']
        assert w['administrative']
        bounds=(-8500000,5480000,-8250000,5650000) if a>=bf.HISTORICAL_END else (-8473000,5500000,-7855000,5970000)
        x,y=[active(d,ed.stamp(a),bounds) for d in (before,after)]
        remove=x[~np.isin(ed.keys(x),ed.keys(y))]
        add=y[~np.isin(ed.keys(y),ed.keys(x))]
        assert (len(remove),len(add))==(w['remove'],w['add'])
        digest.update(np.array([a,b,len(remove),len(add)],'<i4').tobytes())
        for lines in (remove,add):digest.update(np.sort(ed.keys(lines)).tobytes())
        cuts.update(ed.keys(remove).tolist())
        _,guard=ed.context(a,b,bounds,layers)
        line=sh.multilinestrings(ed.lines(np.vstack([remove,add])))
        assert line.intersection(sh.multilinestrings(ed.lines(guard))).length==0
        ed.audit_geometry(x,y,add)
        jobs.append((a,b,remove,add))
    assert len(cuts)==868 and len(jobs)==26
    assert list(bf.merged([j[:2] for j in jobs]))==[(bf.day(x),bf.day(y)) for x,y in
            [('1775-01-01','1846-01-01'),('1847-01-01','1920-01-01')]]
    assert digest.hexdigest()=='8f20ca2f782f939b7d8a928905c49491f5f9169823e82a15ca0b9c890baece73'
    bp.verify_source(before,after,jobs)
    print('Passed St Lawrence dated changes, protected objects and exact inherited periods')


def river():
    """NOMOS-BOUNDARY-HOT-004. Exercise both operations on the surviving land-side pair."""
    from contextlib import closing
    from pathlib import Path
    from storage import boundary_projection as bp, boundary_publish as pub
    from storage.point_migration import POINT,POINT_V2
    from nomos_fields import FieldPath,physical_ranges
    bounds=(-8315000,5621300,-8312300,5621840)
    keep=(-8313177.322120312,5621556.923637354)
    retire=(-8313199.062102182,5621631.777812408)
    new=(-8313191.54193376,5621547.75)
    edge=[-8313786.2864129,5621457.597438257,-8312582.755001305,5621677.034579673]
    cut=[-8313735.5,5621443.,-8312582.755001305,5621677.034579673]
    first,middle,last='1844-01-01','1844-07-01','1845-01-01'
    a,b,c=map(bf.day,(first,middle,last))
    draft=ed.active()
    live=ed.active()
    for operation in [dict(action='split',start=first,until=middle,other=new,add=[cut]),
                      dict(action='merge',start=middle,until=last,other=retire,remove=[edge])]:
        preview=ed.command(draft,dict(source=draft.meta['sha256'],parent=draft.parent,
                                      level=2,point=keep,bounds=bounds,**operation))
        for r in preview['periods']:
            assert r['closedAreaDelta3857']==0
            assert r['after']-r['before']==(1 if operation['action']=='split' else -1)
    report=ed.command(draft,dict(action='stage'))
    root=Path(report['folder'])
    result=pub.publish(root)
    assert not result['activated'] and ed.mg.parent()==report['parent']
    stage=Path(result['stage'])
    target=FieldPath(stage)
    candidate=ed.Draft.staged(root/'边界场',live)
    with closing(bp.fs.reader(stage)) as db,closing(bp.fs.reader(pub.LIVE)) as base:
        for k in [bf.COAST,bp.INDEX,bp.SHAPES,
                  bp.P+'world-units.idx',bp.P+'world-units.bin',bp.P+'units.bin']:
            assert bp.fs.stored(db,k)==bp.fs.stored(base,k),k
        for name,dtype in [('省份归属场',POINT),('政权归属场',POINT_V2)]:
            key=name+'/points.bin'
            delta=(root/key).read_bytes()
            header=json.loads((root/name/'points.json').read_bytes())
            assert header['boundary']['edges']==report['source']
            assert header['sha256']==bp.fs.stored(db,key)
            parts=physical_ranges(db,name,header['sha256'],header['count']*dtype.itemsize)
            assert [(off,n) for _,h,off,n in parts if h==bp.fs.hash_bytes(delta)]==[(0,len(delta))]
            rows=np.frombuffer(delta,dtype)
            assert len(rows)==2
            if name=='省份归属场':
                assert set(map(tuple,rows['xy']))=={keep,new} and len(set(rows['id']))==1
                assert (rows['start']==a).all() and (rows['end']==b).all()
            else:
                assert set(map(tuple,rows['xy']))=={retire} and (rows['id']==485).all()
                assert rows[0]['end']==b and rows[1]['start']==c
    plan=json.loads((target/bp.PLAN).read_bytes())
    assert not plan['boundaryUpdate']['grades']
    assert plan['history']==ed.mg.read(bp.PLAN)['history']
    assert [(w['start'],w['end']) for w in result['windows'] if w['administrative']]==[(a,b),(b,c)]
    def nearby(data):
        return [r for r in bp.pu.ROW.iter_unpack((data/bp.ROWS).read_bytes())
                if r[4:6] in (keep,new,retire) and r[0]<c+1 and a-1<r[1]]
    def units(data,rows,t):
        selected={}
        with (data/bp.UNITS).open('rb') as stream:
            for r in rows:
                if not r[0]<=t<r[1]:continue
                assert r[3]==485 and (r[2],r[4:6]) not in selected
                stream.seek(r[-2])
                shape=bp.geometry(stream.read(r[-1]))
                assert sh.contains_xy(shape,*r[4:6])
                selected[r[2],r[4:6]]=r[6:8],shape
        return selected
    prior,current=nearby(bp.DATA),nearby(target)
    for t in [a-1,a,b-1,b,c-1,c,b,a]:
        date=ed.stamp(t)
        old=units(bp.DATA,prior,t)
        revised=units(target,current,t)
        if not a<=t<c:
            assert revised==old and signature(live,date,bounds)==signature(candidate,date,bounds)
            continue
        original=sh.union_all([old[2,p][1] for p in (keep,retire)])
        shapes=[g for (tier,_),(_,g) in revised.items() if tier==2]
        assert len(shapes)==(3 if t<b else 1)
        assert original.equals(sh.union_all(shapes)) and sum(g.area for g in shapes)==original.area
        assert set(revised)==({(1,keep),(1,retire),(2,keep),(2,new),(2,retire)} if t<b
                              else {(1,keep),(2,keep)})
        if t<b:assert revised[2,new][0]==keep and revised[1,keep]==old[1,keep]
        else:assert revised[1,keep][1].equals(original)
        xy=active(candidate,date,bounds)
        assert np.isin(ed.keys(ed.coordinates([edge,cut])),ed.keys(xy)).tolist()==[t<b,t<b]
    print('Passed St Lawrence candidate',result['revision'],'3 / 1 / 2 counties, unchanged sovereign and grade geometry')


if __name__ == '__main__':
    if '--river' in sys.argv:
        installed()
        river()
    elif '--stage' in sys.argv:run(True)
    elif '--preview' in sys.argv:run()
    else:installed()
