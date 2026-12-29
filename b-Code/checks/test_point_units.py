"""NOMOS-POINT-002. Two adjacent faces merge and split without changing owner."""
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import numpy as np

from storage.field_sources import BUILD, CORE, cache, POINT_PREFIX
from storage.operator_library import operators
from storage.point_names import encode
from storage.point_units import compile_units, digest, MEMBERS, ROW, WORLD, validate_mapping, validate_release


def fixture(work, *, merged_final=False):
    graph, release = work/'topology', work/'release'
    graph.mkdir()
    inputs = {}

    def put(name, data):
        path = release/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        inputs[name] = digest(data).hex()

    def array(name, data, dtype='<u4'):
        np.asarray(data, dtype).tofile(graph/(name+'.bin'))

    pts = [(0,0),(100,0),(200,0),(200,100),(100,100),(0,100)]
    array('nodes',pts,'<f8')
    array('links',[(0,1),(1,2),(2,3),(3,4),(4,5),(5,0),(1,4)])
    array('sides',[(1,0),(2,0),(2,0),(2,0),(1,0),(1,0),(1,2)])
    array('estimated',[0,1,1],'i1')
    array('seeds',[(0,0),(50,50),(150,50)],'<f8')
    array('dates',[WORLD,0,1],'<i4')
    merged = [[0,0,0],[1,1,1],[1,1,1]]
    split = [[0,0,0],[1,1,1],[2,1,1]]
    array('states',split+merged if merged_final else merged+split)
    from storage import boundary_arcs as ba
    incidence=ba.Incidence()
    directory = []
    list(operators().vector('jurisdictionLines',graph,unit_directory=directory,incidence=incidence))
    put(POINT_PREFIX+'units.idx',''.join(f'{l} AAA {pos} {size}\n' for l,_,_,pos,size in directory).encode())
    put(POINT_PREFIX+'units.bin',(graph/'units.bin').read_bytes())
    begin = WORLD-1
    for name in ('省份归属场','政权归属场'):
        raw = struct.pack('<ddIii',50,50,1,begin,1)
        if name=='省份归属场':
            interval = (WORLD,0) if merged_final else (0,1)
            raw += struct.pack('<ddIii',150,50,1,*interval)
        put(name+'/points.bin',raw)
        meta = dict(version=1,encoding='f64x2-u32-i32x2-le',interval='[start,end)',coverage=[begin,1],
                    crs='EPSG:3857',count=len(raw)//28,sha256=digest(raw).hex(),
                    polities=[dict(pointId=1,id='A',names=[]),dict(pointId=2,id='B',names=[])],codes={'AAA':'A'},boundary={})
        put(name+'/points.json',encode(meta))

    coast = np.array([*pts,pts[0]],'<f8')
    raw = struct.pack('<II',1,len(coast))+coast.tobytes()
    from storage import boundary_field as bf
    blob,page=bf.packed_page(np.array([[0,0,100,0],[100,0,200,0]],'<f8'),
        np.array([1,2],'<u4'),np.array([[begin,WORLD]]*2,'<i4'),np.ones(2,'u1'))
    put('边界场/edges.bin',blob)
    put('边界场/exterior.bin',raw)
    put('边界场/field.json',encode(dict(version=2,encoding=bf.ROLE_ENCODING,pages=[dict(page,offset=0)],
        exterior=dict(offset=0,size=len(raw),sha256=digest(raw).hex()))))
    a,b = '1899-12-31','1900-01-01'
    shape = struct.pack('<4dI4fIIIII',0,0,200,100,1,0,0,200,100,0,1,1,len(pts),len(pts))+coast[:-1].astype('<f4').tobytes()
    put(POINT_PREFIX+'shapes.bin',shape)
    record = dict(fromYear=1899,fromDate=a,untilDate=b,byteLength=len(shape),byteOffset=0,polityIndex=0)
    plan = dict(inputs=inputs,periods=[dict(start=x,end=y) for x,y in [(begin,WORLD),(WORLD,0),(0,1)]],
                history=dict(binFile='shapes.bin',binSha256=digest(shape).hex(),records=[record]))
    compile_units(release,graph,plan,directory,{},inputs.copy(),incidence)
    world,early=ba.sections((release/ba.KEY).read_bytes(),plan['inputs'])
    shared=list(ba.unpack(world))
    assert len(shared)==1 and shared[0][-1]==1 and not early
    assert bool(shared[0][0]&1) != merged_final
    (release/POINT_PREFIX/'composition.json').write_bytes(encode(plan))
    return release,plan


class TestPointUnits(unittest.TestCase):

    def test_half_edges_require_a_shared_graph_period(self):
        from storage.boundary_arcs import Incidence,encode,unpack
        graph=Incidence()
        graph.shapes={0:[(2,4,7)],1:[(3,5,7)],2:[(8,4,7)],3:[(9,0,7)]}
        graph.bind(0,120,False,0)
        graph.bind(1,240,False,1)
        graph.bind(2,120,False,1)
        graph.bind(3,360,True,1)
        self.assertEqual(list(unpack(encode(graph.arcs()))),[(120,361,4,7)])
        graph.bind(1,240,False,0)
        self.assertEqual(list(unpack(encode(graph.arcs()))),[(120,240,4,7),(120,361,4,7)])

    def test_cut_only_emits_contacts_incident_on_new_faces(self):
        from storage.boundary_arcs import emitted_faces
        raw={}
        rows=[]
        for j in range(3):
            xy=np.array([[j,0],[j+1,0],[j+1,1],[j,1]],'<f4')
            raw[104*j]=struct.pack('<4dI4fIIIII',j,0,j+1,1,1,j,0,j+1,1,0,1,1,4,4)+xy.tobytes()
            rows.append((0,1,10 if j==0 else 2,1,0,0,0,0,j,0,j+1,1,104*j,104))
        read=lambda row:raw[row[-2]]
        self.assertEqual(list(emitted_faces(rows,read)),[(1,104,1,1),(104,208,1,1)])
        self.assertEqual(list(emitted_faces(rows,read,{208})),[(104,208,1,1)])
        self.assertEqual(list(emitted_faces(rows,read,set())),[])

    def test_single_county_key_per_dated_face(self):
        from storage.point_units import face_witnesses
        pts=[(10,20),(30,40),(45,50)]
        units={p:(1,p) for p in pts}
        def match(face,point,admin):
            chosen,covered=face_witnesses(np.array(face),np.array(point),pts,units,set(admin))
            return [point[i] for i in np.flatnonzero(chosen)],covered
        for order in ([0,1],[1,0]):
            self.assertEqual(match([0,0],order,[pts[0]]),([0],{0,1}))
        self.assertEqual(match([0,0],[0,1],pts),([],set()))
        self.assertEqual(match([0,0],[0,1],[]),([],set()))
        self.assertEqual(match([0,1],[0,1],[]),([0,1],{0,1}))
        self.assertEqual(match([0,1,1],[0,0,1],[pts[1]]),([],set()))
        units[pts[1]]=(2,pts[1])
        self.assertEqual(match([0,0],[0,1],[pts[0]]),([],set()))

    def test_merged_units_close_on_the_storage_grid(self):
        import shapely as sh
        from storage.point_units import merged_unit_polygon
        x=10000000.
        # A narrow inlet collapses onto a single float32 coordinate.
        poly=sh.Polygon([(x,0),(x+10,0),(x+10,10),(x+5.1,10),(x+5.1,5),
                         (x+5,5),(x+5,10),(x,10)])
        result=merged_unit_polygon(poly)
        self.assertTrue(result.is_valid)
        self.assertTrue(result.contains(sh.Point(x+3,8)))
        self.assertEqual(result.area,100.)

    def test_selection_crossing_uses_the_adjacent_outline(self):
        import shapely as sh
        from storage.point_units import clip_selection_face
        x=10000000.
        # The exact crossing at x+5.25 rounds into the established unit.
        face=sh.box(x,0,x+10,10)
        neighbor=sh.Polygon([(x-1,-1),(x+5,-1),(x+8,11),(x-1,11)])
        result=clip_selection_face(face,[neighbor])
        self.assertTrue(result.is_valid)
        self.assertTrue(result.contains(sh.Point(x+9,4)))
        self.assertEqual(result.intersection(neighbor).area,0)
        xy=sh.get_coordinates(result)
        np.testing.assert_array_equal(xy,xy.astype('<f4'))

    def test_boundary_rebases_published_edits_by_dated_witness(self):
        from storage.boundary_projection import rebase_edits, ROWS
        from types import SimpleNamespace
        from copy import deepcopy
        t=WORLD-10
        row=(t,WORLD,2,1,10.,11.,10.,11.)
        old=SimpleNamespace(rows=[row])
        edit=dict(start=t+1,end=t+9,groups=[dict(members=[[10,11]])],paint=[dict(offset=0,owner='B')])
        release=dict(version=1,base='old',periods=[dict(start=t,edits=[edit])])
        def apply(rows):
            return rebase_edits(deepcopy(release),'old','new',{ROWS:(old,rows,[])})
        first=(t,t+5,*row[2:])
        second=(t+5,WORLD,10,*row[3:])
        moved=apply([(t,WORLD,1,*row[3:]),second,first])
        self.assertEqual(moved['base'],'new')
        self.assertEqual(moved['periods'][0]['edits'][0]['paint'],
                         [dict(offset=i*ROW.size,owner='B') for i in (2,1)])
        for conflict in ([first],[second,second,first],[first,(*second[:3],3,*row[4:])]):
            with self.assertRaises(ValueError):apply(conflict)
        with self.assertRaises(ValueError):rebase_edits(release,'stale','new',{})
        release['blocks']=[dict(groups=edit.pop('groups'))]
        edit.update(block=0,paint=[])
        self.assertEqual(apply([first,second])['periods'][0]['edits'][0]['paint'],[])
        with self.assertRaises(ValueError):apply([first])

    def test_repeated_province_batch(self):
        from storage.publish_point_delta import province_batch
        from uuid import uuid4
        a,b=[1,2],[2,3]
        rev=str(uuid4())
        plan=dict(periods=[dict(start=i,end=i+1) for i in (0,1)])
        row=dict(parent=a,owner=1,group=123,members=[a,b])
        block=dict(remove=[a,b],groups=[row],polity=[dict(point=b,before=1,after=None)],
                   province=[dict(point=p,before=None,after=123) for p in (a,b)])
        request=dict(revision=rev,blocks=[block],periods=[dict(start=i,revision=rev,
                     edits=[dict(start=i,end=i+1,block=0,paint=[])]) for i in (0,1)])
        prior=dict(periods=[])
        province_batch(plan,prior,request)
        self.assertEqual(len(prior['periods']),2)
        with self.assertRaises(ValueError):province_batch(plan,prior,request)
        rev=str(uuid4())
        more=dict(request,revision=rev,periods=[dict(request['periods'][1],revision=rev)])
        province_batch(plan,prior,more)
        self.assertEqual([e['block'] for e in prior['periods'][1]['edits']],[0,1])
        self.assertEqual(len(prior['periods'][0]['edits']),1)
        row['owner']=2
        with self.assertRaises(ValueError):province_batch(plan,dict(periods=[]),request)

    def test_group_references_follow_new_periods(self):
        from storage.publish_point_delta import align_group_periods
        plan = dict(periods=[dict(start=i,end=i+5) for i in (0,5,10)])
        edit = dict(start=3,end=12,block=0,paint=[])
        late = dict(edit,start=8,block=1)
        prior = dict(periods=[dict(start=0,revision='a',edits=[edit,late])])
        align_group_periods(plan,prior)
        self.assertEqual([p['start'] for p in prior['periods']],[0,5,10])
        for day in range(15):
            self.assertEqual([e['block'] for p in prior['periods'] for e in p['edits']
                              if e['start']<=day<e['end']],
                             [e['block'] for e in (edit,late) if e['start']<=day<e['end']])
        edit['paint'] = [dict(offset=0,owner='B')]
        with self.assertRaises(ValueError):
            align_group_periods(plan,dict(periods=[dict(start=0,revision='a',edits=[edit])]))

    def test_sparse_publication(self):
        """NOMOS-POINT-004. Fail promotion once, then retry against the same live reader."""
        from contextlib import closing
        from unittest.mock import patch
        import os
        import sqlite3
        from storage import field_store as fs, publish_point_delta as release
        with cache.temporary_directory() as tmp, patch.dict(os.environ,
                NOMOS_GRID_CACHE=str(Path(tmp)/'cache'), NOMOS_RENDER_CACHE_READ_ONLY='0'):
            root = Path(tmp)/'installed'
            root.mkdir()
            parent = digest(b'initial').hex()
            src = Path(tmp)/'fixture'
            with cache.job_lease('test-point-publication'):
                with closing(sqlite3.connect(fs.catalog(root))) as db, db:
                    db.executescript(fs.SCHEMA)
                    db.execute('INSERT INTO active VALUES(1,?)', (parent,))
                    db.execute("INSERT INTO revisions VALUES(?,NULL,1,'{}')", (parent,))
                    src.write_bytes(encode(dict(pointUnits={'version':1}, inputs={},
                                                periods=[dict(start=0, end=10),dict(start=10, end=20)])))
                    base = fs.ingest(db,root,src,release.COMPOSITION)
                    db.execute('INSERT INTO files VALUES(?,?,?)',(parent,release.COMPOSITION,base))
                p = [1,2]
                delta = dict(start=2,end=5,remove=[p],province=[],
                             polity=[dict(point=p,before=1,after=2)],
                             groups=[dict(parent=p,group=None,owner=2,members=[p])],
                             paint=[dict(offset=0,owner='B')])
                request = dict(start=0,base=base,previous=None,revision='a'*36,edits=[delta])
                with closing(fs.reader(root)) as live:
                    with patch.object(cache,'promote_job',side_effect=ValueError('promotion failure')):
                        with self.assertRaisesRegex(ValueError,'promotion failure'):
                            release.publish(root,request,True)
                    self.assertEqual(release.head(live),parent)
                    with self.assertRaises(FileNotFoundError):
                        fs.stored(live,release.KEY)
                    first = release.publish(root,request,True)
                    self.assertEqual(release.head(live),first['revision'])
                    self.assertEqual(fs.stored(live,release.COMPOSITION),base)
                    self.assertEqual(fs.stored(live,release.KEY),first['object'])
                    with self.assertRaisesRegex(ValueError,'版本'):
                        release.publish(root,request,True)
                    self.assertEqual(release.head(live),first['revision'])
                    session=dict(start=0,edits=[dict(delta,start=6,end=7)])
                    later=dict(start=10,edits=[dict(delta,start=12,end=14)])
                    batch=dict(base=base,previous=first['object'],revision='b'*36,sessions=[later,session])
                    for invalid in ([],[session,session],[session,dict(later,edits=[delta])],
                                    [dict(session,start=4)],[dict(session,edits=[dict(delta,block=1)])]):
                        with self.assertRaises(ValueError):
                            release.publish(root,dict(batch,sessions=invalid),True)
                        self.assertEqual(release.head(live),first['revision'])
                    second=release.publish(root,batch,True)
                    data=json.loads(release.object_bytes(live,root,second['object']))
                    self.assertEqual([p['start'] for p in data['periods']],[0,10])
                    self.assertEqual(data['periods'][0]['edits'],[delta,*session['edits']])
                    self.assertEqual(data['periods'][1]['edits'],later['edits'])
                    with self.assertRaises(ValueError):
                        release.publish(root,dict(batch,previous=second['object']),True)
                    self.assertEqual(release.head(live),second['revision'])
                    self.assertFalse(list(root.glob('*.pack')))

    def test_changed_counties(self):
        with cache.job_lease('test-point-delta'), tempfile.TemporaryDirectory(dir=BUILD) as tmp:
            root,_=fixture(Path(tmp),merged_final=True)
            base=root/POINT_PREFIX
            rows=list(ROW.iter_unpack((base/'world-units.idx').read_bytes()))
            delta=(base/'world-units.bin').read_bytes()
            changes=[r for r in rows if not r[2]&8]
            self.assertEqual({(r[:3],r[4]) for r in changes},
                             {((WORLD,0,2),50),((WORLD,0,2),150)})
            self.assertEqual(sum(r[-1] for r in changes),len(delta))
            for row in changes:
                pos,size=row[-2:]
                self.assertEqual(struct.unpack_from('<4d',delta,pos),row[8:12])
                self.assertLessEqual(pos+size,len(delta))

    def test_projection(self):
        with cache.job_lease('test-point-units'), tempfile.TemporaryDirectory(dir=BUILD) as tmp:
            root,plan=fixture(Path(tmp))
            # NOMOS-POINT-003. Feed the actual 050 compiler output to the
            # sparse editor, including a province which loses its witness.
            subprocess.run(['node', Path(__file__).with_name('point_delta.mjs'), CORE, root], check=True)
            files={k:digest((root/k).read_bytes()).hex() for k in plan['inputs']}
            validate_mapping(plan,files)
            release={**files,POINT_PREFIX+'composition.json':digest(encode(plan)).hex()}
            before={k:v for k,v in files.items() if k not in MEMBERS}
            from storage.point_units import IMPRINTS, rebind_imprints
            from storage.point_names import COMPOSITION
            before[COMPOSITION]='old'
            old={**plan,'inputs':{k:v for k,v in before.items() if k!=COMPOSITION}}
            meta={'sources':{COMPOSITION:'old'},'rows':['same']}
            def rebind(new):
                return dict(rebind_imprints(old,new,lambda _:meta,before,release[COMPOSITION]))
            with self.assertRaises(ValueError):
                validate_release(before,release,plan)
            with self.assertRaises(ValueError):
                rebind({**plan,'periods':[]})
            inks=rebind(plan)
            self.assertEqual(set(inks),IMPRINTS)
            for key,raw in inks.items():
                self.assertEqual(json.loads(raw),{'sources':{COMPOSITION:release[COMPOSITION]},'rows':['same']})
                release[key]=digest(raw).hex()
            validate_release(before,release,plan)
            for bad in ({**release,'other':'new'},{**release,'省份归属场/points.bin':'changed'},
                        {k:v for k,v in release.items() if k!='边界场/field.json'}):
                with self.assertRaises(ValueError):
                    validate_release(before,bad,plan)
            for name in MEMBERS:
                with self.assertRaises(ValueError):
                    validate_mapping(plan,{**files,name:'stale'})
            def load(name):return (root/POINT_PREFIX/name).read_bytes()
            rows=list(ROW.iter_unpack(load('world-units.idx')))
            self.assertTrue(all(r[2]&8 for r in rows if r[0]<=0<r[1]))
            self.assertEqual(len([r for r in rows if r[2]==10 and r[0]<=0<r[1]]),2)
            # The merged county is exactly the final province. No extra payload.
            self.assertEqual(load('world-units.bin'),b'')
            self.assertTrue(any(r[:3]==(WORLD,0,10) for r in rows))
            prior=list(ROW.iter_unpack(load('early-units.idx')))
            self.assertEqual({r[2] for r in prior},{1,2})
            self.assertEqual(len({r[-2:] for r in prior}),1)
            self.assertEqual(json.loads(load('islands.idx'))[0]['rings'],[[8,112]])


if __name__=='__main__':
    unittest.main()
