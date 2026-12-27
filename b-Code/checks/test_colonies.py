"""DATA-ATLANTIC-002. Dated administrative contacts on immutable sovereign limits."""
from unittest import TestCase,main
from unittest.mock import patch
import numpy as np
import shapely as sh
from north_america import colonies_nodes as cn,colonies as col
from storage import boundary_edit as ed,boundary_field as bf


class Window(ed.Draft):
    def __init__(self):
        self.pages=[dict(bounds=[0,0,20,20],start=bf.day('1600-01-01'),end=bf.day('1800-01-01'),roles=3)]
        self.changed={}
        self.decoded={0:cn.records({('1650-01-01','1750-01-01'):[[0,5,10,5],[0,2,10,2]]})}
        self.decoded[0]['flags'][1]=2


class Colonies(TestCase):
    def test_node_only_shared_interval(self):
        d=Window()
        with patch.object(cn,'attach_shore',side_effect=lambda r:r):
            cn.insert(d,{('1700-01-01','1710-01-01'):[[4,0,4,10]]})
        def live(year):
            t=bf.day(str(year)+'-01-01')
            return d.query(t,t+1,[0,0,11,11])
        before,now,after=map(live,[1699,1700,1710])
        self.assertEqual(len(before),2)
        self.assertEqual(len(now),7)
        self.assertTrue(all(np.array_equal(before[k],after[k]) for k in ('xy','flags')))
        self.assertEqual(len(now[now['flags']==2]),2)
        self.assertEqual(ed.degrees(now['xy'])-ed.degrees(before['xy']),{(4,0),(4,10)})

    def test_reject_overlap(self):
        with patch.object(cn,'attach_shore',side_effect=lambda r:r):
            with self.assertRaisesRegex(ValueError,'Coincident'):
                cn.insert(Window(),{('1700-01-01','1710-01-01'):[[3,2,7,2]]})

    def test_control_reuse(self):
        d=Window()
        with patch.object(cn,'attach_shore',side_effect=lambda r:r):
            cn.insert(d,{('1700-01-01','1710-01-01'):[[0,2,10,2],[1,5,4,5],[4,0,4,1]]})
        t=bf.day('1700-01-01')
        active=d.query(t,t+1,[0,0,11,11])
        self.assertEqual(np.count_nonzero(active['flags']==3),1)
        self.assertEqual(len(np.unique(ed.keys(active['xy']))),len(active))
        self.assertEqual(len(active),5)
        self.assertEqual(sum(sh.length(ed.lines(active['xy']))),21)

    def test_grade_only_on_active_land(self):
        from north_america import colonies_control as cc
        land=sh.box(0,0,80,80)
        active=sh.box(20,0,60,80).difference(sh.box(25,20,35,60))
        raw=cc.bp.payload(land)
        old=cc.of.ring_index(raw,np.array([land]),np.array([1],'<u4'))
        with patch.object(cc,'area',return_value=active):
            diff=cc.transfer(cc.of.decode_index(raw,old),[(0,0)])
        data=cc.encode(raw,old,diff)
        compact,odd=cc.of.close_world(raw,[cc.of.decode_index(raw,data)])
        self.assertEqual(odd,0)
        marks=cc.grades_at(cc.of.decode_index(raw,compact),[(10,40),(22,40),(30,40),(54,70),(81,40)])
        np.testing.assert_array_equal(marks,[[0,1,0,0],[0,0,0,1],[0,1,0,0],[0,0,0,1],[0,0,0,0]])

    def test_self_touching_ownership_walk(self):
        from north_america import colonies_control as cc
        ring=sh.Polygon([(0,0),(4,4),(0,4),(4,0)])
        parts=cc.parity_parts(ring,sh.box(0,0,4,4))
        self.assertAlmostEqual(sum(g.area for g in parts),8)
        for x,y in [(2,1),(2,3)]:self.assertTrue(sh.contains_xy(parts,x,y).any())

    def test_witness_excludes_hole(self):
        face=sh.box(0,0,5000,5000).difference(sh.box(100,100,4900,4900))
        witness,label,_=col.detail(col.bp.payload(face))
        self.assertTrue(face.contains(sh.Point(witness)))
        self.assertEqual(len(label[-1].split('.')),2)


if __name__=='__main__':main()
