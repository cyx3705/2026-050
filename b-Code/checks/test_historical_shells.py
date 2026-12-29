"""DATA-HISTORICAL-FRAGMENTS-002. Exercise dated decisions without the live map."""
from unittest import TestCase,main
import shapely as sh
import numpy as np
from north_america import shell_transfers as st, historical_shells as hs


class Shells(TestCase):
    def test_periods(self):
        row=dict(id=0,key='1',pt=[-80,45],spans=[['a','b',1,4,3],['b','c',1,4,3]])
        fix=dict(start='a',until='c',to=5,evidence='dated mask')
        review=dict(id=0,key='1',spans=[['a','b'],['b','c']],decision='repair',
                    reason='paired interior',source='source',fixes=[fix])
        groups=dict(north=[review],central=[],world=[])
        self.assertEqual(len(hs.checked([row],groups)[1]),2)
        review['decision']='island'
        self.assertRaises(ValueError,hs.checked,[row],groups)
        review['decision']='repair'
        row['spans'][1][-1]=6
        self.assertRaises(ValueError,hs.checked,[row],groups)
        review['spans'].pop()
        self.assertRaises(ValueError,hs.checked,[row],groups)

    def test_adjacent(self):
        part=sh.box(0,0,10,10)
        east=sh.box(10,0,11,10)
        isle=sh.box(20,20,21,21)
        parts=[part,isle]
        st.stitch(parts,[(1,dict(bounds=east.bounds,xy=list(east.exterior.coords)),east)])
        self.assertEqual(len(parts),2)
        self.assertTrue(sh.union_all(parts).equals(sh.union_all([part,east,isle])))
        self.assertRaises(ValueError,st.stitch,[part],
                          [(1,dict(bounds=isle.bounds,xy=list(isle.exterior.coords)),isle)])

    def test_collinear_holes(self):
        a=sh.box(1,1,2,3)
        b=sh.box(3,3,4,9)
        p=sh.Polygon(sh.box(0,0,10,10).exterior,[a.exterior,b.exterior])
        result=[p]
        st.stitch(result,[(8,dict(bounds=a.bounds),a)])
        self.assertEqual(len(result[0].interiors),1)
        self.assertTrue(result[0].equals(p.union(a)))

    def test_split_hole_keeps_both_sides(self):
        hole=sh.Polygon([(1,1),(2,1),(4,1),(5,1),(5,4),(4,4),(2,4),(1,4)])
        original=sh.Polygon(sh.box(0,0,6,6).exterior,[hole.exterior])
        region=sh.box(2,1,4,4)
        parts=[original]
        st.stitch(parts,[(10,dict(bounds=region.bounds,xy=list(region.exterior.coords)),region)])
        self.assertTrue(parts[0].equals(original.union(region)))
        self.assertEqual(len(parts[0].interiors),2)

    def test_splits(self):
        edits={(1,4,9):[(8,12,2),(12,16,2)]}
        self.assertEqual(st.split(2,22,1,(4,9),edits),[(2,8,1),(8,16,2),(16,22,1)])
        self.assertEqual(st.split(8,12,3,(4,9),edits),[(8,12,3)])
        edits[1,4,9].append((10,14,3))
        self.assertRaises(ValueError,st.split,2,22,1,(4,9),edits)

    def test_high_grade(self):
        raw=st.bp.payload(sh.GeometryCollection([sh.box(1,1,4,4)]))
        index=st.of.shape_rings(raw,[5])
        result=st.cc.grades_at(index,[(0,7),(2,2)])
        self.assertTrue(np.array_equal(result[:,5],[0,1]))


if __name__=='__main__':
    main()
