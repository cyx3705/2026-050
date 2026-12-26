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
    prior=plan['boundaryUpdate']['priorEdges']
    with closing(fs.reader(DATA)) as db:
        files=logical_files(db)
        rev,=db.execute("SELECT rev FROM files WHERE path='边界场/edges.bin' AND object=? LIMIT 1",(prior,)).fetchone()
        parent=logical_files(db,rev)
        def entry(k):
            obj=parent['边界场/'+k]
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
    before=ed.Draft(Archived(),rev)
    current=ed.active()
    # Loading the witness prefix must preserve the query's northern bound.
    day=bf.day('1846-01-01')
    layers={}
    cold,guard=ed.context(day,day+1,LAKES,layers)
    warm,again=ed.context(day,day+1,LAKES,layers)
    for first,second in zip([*cold,guard],[*warm,again],strict=True):
        assert len(first)
        np.testing.assert_array_equal(first,second)
    assert all(files[k]==parent[k] for k in ['边界场/exterior.bin','政权归属场/points.bin','省份归属场/points.bin',
        bp.P+'region-perimeters.bin',bp.P+'world-units.idx',bp.P+'world-units.bin',bp.INDEX])
    rows=list(bp.pu.ROW.iter_unpack((DATA/bp.ROWS).read_bytes()))
    buf=(DATA/bp.UNITS).read_bytes()
    jobs=[]
    for box,start,end,operation,dates in [
            (LAKES,'1841-02-10','1858-05-11',lake_edits,['1846-01-01','1846-01-13','1846-01-14']),
            (CREE,'1721-01-01','1775-01-01',cree_edits,['1750-01-01'])]:
        a,b=bf.day(start),bf.day(end)
        cut,add=operation(active(before,dates[0],box))
        jobs.append((a,b,cut,add))
        for date in [ed.stamp(a-1),end]:
            assert signature(before,date,box)==signature(current,date,box)
        for date in [start,*dates,ed.stamp(b-1)]:
            xy=active(current,date,box)
            assert not np.isin(ed.keys(cut),ed.keys(xy)).any()
            assert np.isin(ed.keys(bf.canonical(add)),ed.keys(xy)).all()
            if box==LAKES:
                day=bf.day(date)
                x,y=SITES[0]
                winners=[]
                for row in rows:
                    if not (row[2]==2 and row[0]<=day<row[1] and row[8]<=x<=row[10] and row[9]<=y<=row[11]):continue
                    off,size=row[-2:]
                    shape=bp.geometry(buf[off:off+size])
                    if sh.contains_xy(shape,x,y):winners.append(shape)
                assert len(winners)==1 and all(sh.contains_xy(winners[0],*p) for p in SITES)
    bp.verify_source(before,current,jobs)
    bp.pu.validate_mapping(plan,files)
    admin_imprint.check(DATA,DATA)
    print('Passed: exact delta, dates, shared selection, protected objects and bilingual labels')


if __name__ == '__main__':
    if '--stage' in sys.argv:run(True)
    elif '--preview' in sys.argv:run()
    else:installed()
