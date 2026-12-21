"""Independent regressions for DATA-084 offline point compilation."""
from pathlib import Path
from storage.field_sources import cache as products
import unittest

import numpy as np

from storage.operator_library import operators
from storage.point_migration import POINT,SIDES


class PointMigration(unittest.TestCase):
    def test_undirected_evidence_across_interleaved_buckets(self):
        xy=np.array([[2e6,1,3e6,1],[-2e6,2,0,3],[1,2,3,4],[0,0,1,1]],'f8')
        other=xy[[2,0,1]][:,[2,3,0,1]]
        tags,_=operators().vector('edgeSources',xy,[('AAA',2,other),('AAA',1,xy[2:3])])
        self.assertEqual(tags.tolist(),[6,6,5,0])

    def test_contacts_and_opposite_sides(self):
        ops=operators()
        xy=np.array([[.1,2.,3.,4.]],'<f4')
        pts=np.array([[.1,2.],[3.,4.],[3.+1e-9,4.]])
        restored=ops.vector('restoreVertices',xy,pts)
        self.assertEqual(restored[0,0],.1)
        self.assertEqual(restored[0,2],3.)
        rows=np.zeros(2,SIDES)
        rows['xy']=xy
        rows['owner']=[1,2]
        rows['left']=[True,False]
        rows['start']=[2,3]
        rows['end']=[5,6]
        segments=ops.vector('sharedFrontiers',rows,[])
        self.assertEqual([int(t[0]) for t in segments[0][1:]],[3,5])
        self.assertFalse(ops.vector('sharedFrontiers',rows,restored))
        rows['left']=True
        self.assertFalse(ops.vector('sharedFrontiers',rows,[]))

    def test_dated_cut_and_direct_owner_replay(self):
        v=operators().vector
        xy=np.array([[0,0],[1,1],[3,1],[5,1],[7,1]],'<f8')
        live=np.array([0,1,1,1,1],bool)
        scores=np.array([0,10,12,14,16.])
        adj=np.array([[1,2,1,2,3],[2,3,0,3,2],[3,4,0,3,1]],'<i4')
        dates=np.array([0,1,2,3])
        ownership=np.array([[0,1,2,2,3],[0,1,2,2,3],[0,0,2,2,3]],'u2')
        part=v('datedPartition',adj,live,scores)
        cuts=v('datedCuts',part,dates,ownership)
        self.assertEqual(cuts.tolist(),[[1,2,0,1,3]])
        part=v('datedPartition',np.vstack((adj,cuts)),live,scores)
        values,stats=v('compilePoints',part,dates,ownership)
        self.assertEqual([s['faces'] for s in stats],[4,4,3])
        self.assertEqual([s['nationalPairs'] for s in stats],[2,2,1])
        points=[]
        for data in values:
            p=np.zeros(len(data),POINT)
            p['xy']=xy[data[:,0]]
            p['id'],p['start'],p['end']=data[:,1:].T
            points.append(p)
        checked=v('replayPoints',part,dates,xy,points,ownership)
        self.assertFalse(any(i['mismatch'] for i in checked))
        points[1]['xy'][0,0]+=1.
        with self.assertRaises(ValueError):
            v('replayPoints',part,dates,xy,points,ownership)

    def test_dont_erase_ambiguous_province(self):
        adj=np.array([[1,2,0,1,2],[2,3,0,1,2],[1,3,0,1,1]],'<i4')
        part=operators().vector('datedPartition',adj,[0,1,1,1],np.ones(4))
        _,active,sides,kinds=part.at(0)
        province,stats=part.provinces(active,sides,kinds,np.ones(4))
        self.assertEqual(stats['deferredCounties'],3)
        self.assertFalse(province.any())

    def test_coast_closes_but_never_draws(self):
        with products.temporary_directory() as tmp:
            g=Path(tmp)
            np.array([[0,0],[0,2],[1,0],[1,2],[2,0],[2,2]],'<f8').tofile(g/'vertices.bin')
            pairs=[(0,1),(0,2),(1,3),(2,3),(2,4),(3,5),(4,5)]
            np.array([[a,b,0 if (a,b)==(2,3) else -1,0,10] for a,b in pairs],'<i4').tofile(g/'edges.raw')
            stats=operators().vector('traceFaces',g)
            self.assertEqual(stats['bounded'],2)
            self.assertEqual(stats['missing'],0)
            np.array([5],'<u2').tofile(g/'tags.bin')
            adj=operators().vector('faceAdjacency',g)
            self.assertEqual(adj.tolist(),[[1,2,0,10,1]])


if __name__=='__main__':
    unittest.main()
