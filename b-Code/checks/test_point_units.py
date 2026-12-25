"""NOMOS-POINT-002. Two adjacent faces merge and split without changing owner."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from storage.field_sources import BUILD, cache, POINT_PREFIX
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
    directory = []
    list(operators().vector('jurisdictionLines',graph,unit_directory=directory))
    put(POINT_PREFIX+'units.idx',''.join(f'{l} AAA {pos} {size}\n' for l,_,_,pos,size in directory).encode())
    put(POINT_PREFIX+'units.bin',(graph/'units.bin').read_bytes())
    begin = WORLD-1
    for name in ('省份归属场','政权归属场'):
        raw = struct.pack('<ddIii',50,50,1,begin,1)
        if name=='省份归属场':
            interval = (WORLD,0) if merged_final else (0,1)
            raw += struct.pack('<ddIii',150,50,1,*interval)
        put(name+'/points.bin',raw)
        meta = dict(encoding='f64x2-u32-i32x2-le',interval='[start,end)',coverage=[begin,1],
                    crs='EPSG:3857',count=len(raw)//28,sha256=digest(raw).hex(),
                    polities=[dict(pointId=1,id='A',names=[])],codes={'AAA':'A'},boundary={})
        put(name+'/points.json',encode(meta))

    coast = np.array([*pts,pts[0]],'<f8')
    raw = struct.pack('<II',1,len(coast))+coast.tobytes()
    put('边界场/exterior.bin',raw)
    put('边界场/field.json',encode(dict(exterior=dict(offset=0,size=len(raw),sha256=digest(raw).hex()))))
    a,b = '1899-12-31','1900-01-01'
    for name,binary,edges in [('region-field','region-segments.bin',[(0,0,100,0)]),
                              ('region-perimeters','region-perimeters.bin',[(100,0,200,0)])]:
        blob = np.asarray(edges,'<f8').tobytes()
        put(POINT_PREFIX+binary,blob)
        chunk = dict(lod=0,fromYear=1899,fromDate=a,untilDate=b,offset=0,count=len(edges))
        put(POINT_PREFIX+name+'.json',encode(dict(segments=binary,segmentSha256=digest(blob).hex(),chunks=[chunk])))
    shape = struct.pack('<4dI4fIIIII',0,0,200,100,1,0,0,200,100,0,1,1,len(pts),len(pts))+coast[:-1].astype('<f4').tobytes()
    put(POINT_PREFIX+'shapes.bin',shape)
    record = dict(fromYear=1899,fromDate=a,untilDate=b,byteLength=len(shape),byteOffset=0,polityIndex=0)
    plan = dict(inputs=inputs,periods=[dict(start=x,end=y) for x,y in [(begin,WORLD),(WORLD,0),(0,1)]],
                history=dict(binFile='shapes.bin',binSha256=digest(shape).hex(),records=[record]))
    compile_units(release,graph,plan,directory,{},inputs.copy())
    (release/POINT_PREFIX/'composition.json').write_bytes(encode(plan))
    return release,plan


class TestPointUnits(unittest.TestCase):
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
