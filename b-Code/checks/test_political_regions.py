"""DATA-076 reproducible geometry, evidence and candidate pack checks."""
from copy import deepcopy
from pathlib import Path
from storage.field_sources import cache as products
import unittest

import numpy as np
import shapely as sh

from storage.operator_library import operators
from storage.political_regions import LAYERS, Sources, edges, check_semantics, pack, unpack, selected
from storage.boundary_field import day


def partition(lines=(),extent=None):
    return operators().vector('partitionLand',dict(
        exterior=[sh.box(0,0,12,10),sh.box(15,0,20,5),sh.box(16,1,19,4),sh.box(17,2,18,3)],
        edges=lines),extent=extent)


def record(face,owner,relation='atlas',start=0,end=10):
    return dict(face=face,owner=owner,start=start,end=end,relation=relation)


class Politics(unittest.TestCase):
    def setUp(self):
        self.lines = [[6,-1,6,11]]
        self.faces = partition(self.lines)
        self.a,self.b = [self.faces.locate(p)[0] for p in [(1,1),(11,1)]]
        self.inputs = dict(membership=[record(self.a,1),record(self.b,1,end=1),
            record(self.b,2,start=1),record(self.b,3,'claim'),record(self.b,4,'claim')],
            polityPartitions=[dict(face=self.b,owner=2,start=1,end=8,level='settled')])

    def evaluate(self,t):
        return operators().evaluate_vector('polities',self.inputs,day=t,partition=self.faces)

    def test_partition_replays_v1_geometry_digest(self):
        src = Sources.__new__(Sources)
        extent = (-2,-2,14,12)
        src.files = {edges.COAST:'coast'}
        src.cache = {(extent,'coast'):[sh.box(0,0,12,10)]}
        src.pending = (0,10,extent)
        src.boundaries = lambda t,b:[np.array(self.lines,dtype='f8')]
        faces,digest,reused = src.partition(0,extent)
        self.assertFalse(reused)
        self.assertEqual(digest,'d964b888b11c6e5524b5b6df16be02317b602d6873a08f3ee0a7fc5f23b91f61')
        self.assertEqual(sorted(faces.ids),sorted([self.a,self.b]))
        self.assertEqual(src.partition(1,extent),(faces,digest,True))
        with self.assertRaises(KeyError):
            operators().evaluate_vector('landRegions',{},day=0)

    def test_time_and_no_inland_water(self):
        before = partition()
        self.assertEqual(before.locate((1,1)),before.locate((11,1)))
        self.assertNotEqual(self.a,self.b)
        self.assertEqual(list(self.evaluate(0).borders()),[])
        after = self.evaluate(1)
        self.assertEqual(len(list(after.borders())),1)
        row = after.point((10,5))
        self.assertEqual(row['owner'],2)
        self.assertEqual(row['levels'][2],['settled'])
        self.assertEqual(row['claims'],[3,4])
        self.assertNotIn('properties',row)
        self.assertEqual(self.evaluate(2).point((10,5))['owner'],2)
        self.assertEqual(self.evaluate(0).point((10,5))['owner'],1)
        self.assertFalse(after.contains((10,5),4))
        self.assertEqual(list(after.window((8,2,9,3))),[self.b])
        self.assertEqual(after.point((6,5))['face'],min(self.a,self.b))
        for water in ([],[sh.box(4,3,8,7)]):
            other = operators().evaluate_vector('polities',dict(self.inputs,
                boundaries=dict(exterior=[sh.box(0,0,12,10)],edges=self.lines),river=water),day=1)
            self.assertEqual(other.point((10,5)),row)
            self.assertEqual(len(list(other.borders())),1)
        self.assertEqual(before.locate((1,1)),partition().locate((1,1)))

    def test_coast_parity_and_unresolved(self):
        for xy,state in [((16.5,2),'sea'),((15.5,2),'land'),((17.5,2.5),'land'),((-1,0),'sea')]:
            self.assertEqual(self.faces.locate(xy)[1],state)
        interior = partition(extent=(1,1,5,5))
        self.assertEqual(interior.locate((2,2))[1],'unresolved')
        self.assertEqual(interior.locate((7,2))[1],'outsideCoverage')
        self.assertFalse(interior.ids)

    def test_no_claim_to_owner_inference(self):
        self.inputs['membership'] = [record(self.a,0),record(self.b,5,'claim')]
        result = self.evaluate(1)
        self.assertTrue(result.contains((3,3),0))
        self.assertEqual(result.point((3,3))['state'],'unowned')
        self.assertEqual(result.point((9,3))['state'],'unconfirmed')
        self.assertEqual(result.point((15.5,1))['state'],'missing')
        self.inputs['membership'].extend([record(self.b,1),record(self.b,2)])
        self.assertEqual(self.evaluate(1).point((9,3))['state'],'conflict')
        self.assertFalse(list(self.evaluate(1).borders()))

    def test_stable_and_crossing(self):
        faces = partition([[6,10,6,3],[6,0,6,7],[6,3,6,7],[6,2,6,2]])
        self.assertEqual(sorted(faces.ids),sorted(self.faces.ids))
        crossing = partition(self.lines+[[0,5,12,5],[0,2,6,2]])
        self.assertEqual(len(crossing.ids),len(self.faces.ids)+3)
        accepted,partial = operators().vector('overlayEvidence',self.faces,[(sh.box(0,0,6.00001,10),{})])
        self.assertEqual([x['face'] for x in accepted],[self.a])
        self.assertEqual([x['face'] for x in partial],[self.b])

    def test_lineage(self):
        before = partition()
        parent = before.locate((1,1))[0]
        links = list(operators().vector('faceTransitions',before,self.faces,[parent],1,2))
        self.assertTrue(links[0]['complete'])
        self.assertEqual(links[0]['children'],sorted([self.a,self.b]))
        reverse = list(operators().vector('faceTransitions',self.faces,before,[self.a,self.b],2,3))
        self.assertEqual([r['children'] for r in reverse],[[parent],[parent]])
        cut = partition(extent=(0,0,2,2))
        link, = operators().vector('faceTransitions',before,cut,[parent],1,2)
        self.assertFalse(link['complete'])

    def test_borders_use_only_membership(self):
        self.inputs['polityPartitions'] = []
        self.assertIsNone(self.evaluate(0).point((1,1))['paint'])
        self.assertEqual(len(list(self.evaluate(1).borders())),1)
        self.inputs['polityPartitions'] = [dict(face=self.a,owner=1,level='controlled',start=0,end=9,color='red'),
                                  dict(face=self.b,owner=9,level='settled',start=0,end=9)]
        self.inputs['membership'].append(record(self.b,9,'observation'))
        first = self.evaluate(0)
        self.assertFalse(list(first.borders()))
        self.assertEqual(first.point((11,1))['owner'],1)
        self.assertIsNone(first.point((11,1))['paint'])
        self.assertEqual(first.point((1,1))['paint'],'red')
        self.assertEqual(first.point((1,1))['shade'],'controlled')
        self.assertEqual(len(list(self.evaluate(1).borders())),1)
        self.assertFalse(list(self.evaluate(0).borders()))

    def test_overlapping_atlas_uses_draw_order(self):
        self.inputs['membership'] = [dict(record(self.a,1),order=[-100,2]),
                                     dict(record(self.a,2),order=[-20,1])]
        res = self.evaluate(1)
        self.assertEqual(res.point((1,1))['owner'],2)
        self.assertEqual(res.point((1,1))['members'],[1,2])

    def test_year_zero_and_wrapped_period(self):
        data = dict(polities=[dict(id='(A)'),dict(id='A')],records=[
            dict(polityIndex=0,fromYear=0,toYear=2,area=1),
            dict(polityIndex=1,fromYear=1,toYear=1,area=1,fromDate='0001-03-01',untilDate='0001-04-01')])
        self.assertEqual(sorted(selected(data)),[(0,day('0000-01-01'),day('0001-03-01')),
            (0,day('0001-04-01'),day('0003-01-01')),(1,day('0001-03-01'),day('0001-04-01'))])

    def test_pack_isolation(self):
        with products.temporary_directory() as tmp:
            path = Path(tmp)
            baseline = pack(path,self.inputs,'base')
            for k in LAYERS:
                rows = deepcopy(self.inputs)
                rows[k][0]['end'] += 1
                target = path/k
                target.mkdir()
                updated = pack(target,rows,'base')
                self.assertEqual([name for name in updated if updated[name]!=baseline[name]],[k])
                self.assertEqual(len(unpack(target)[k]),len(rows[k]))
            with (path/'政权分区场.pack').open('r+b') as f:
                # The block reader rejects a broken Zstd header before unpack checks the object.
                compressed = f.read(4) == b'\x28\xb5\x2f\xfd'
                f.seek(0)
                f.write(b'!')
            expected = r'^Corrupt field frame$' if compressed else r'^Corrupt field block [0-9a-f]{64}$'
            with self.assertRaisesRegex(ValueError,expected):
                unpack(path)

    def test_semantic_intervals(self):
        common = dict(region='a',owner=0,source='test',start=0,end=10)
        rows = dict(membership=[dict(common,relation='claim')],polityPartitions=[dict(common,level='claimed')],
                    dated=[dict(owner=0,start=0,end=7),dict(owner=0,start=7,end=10)])
        self.assertEqual(check_semantics(rows)['assignmentRecords'],0)
        for start in (6,8):
            rows['dated'][1]['start'] = start
            with self.assertRaises(ValueError):
                check_semantics(rows)
        rows['dated'][1]['start'] = 7
        rows['polityPartitions'][0]['region'] = 'other'
        with self.assertRaisesRegex(ValueError,'Orphan'):
            check_semantics(rows)


if __name__=='__main__':
    unittest.main()
