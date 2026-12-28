"""DATA-ATLANTIC-005. Settlement clips and inherited control segments."""
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch
import numpy as np
import shapely as sh

from north_america import colonies_disputed as c


class Disputed(TestCase):
    def test_catawba_only_inside_tract_until_province_absorbs_it(self):
        tract=sh.box(30,30,80,80)
        old=sh.box(0,0,60,100)
        later=sh.box(0,0,20,100)
        cut=c.bf.day('1769-07-29')
        data=SimpleNamespace(epochs=[(c.START,cut,{417:'prior'}),(cut,c.END,{417:'late'})],
                             ground={'prior':old,'late':later})
        with patch.object(c,'atlas',return_value=(None,None,tract)), \
             patch.object(c,'frontiers',return_value={417:sh.Polygon()}):
            result=c.adjust(data)
        first,last=result.epochs
        self.assertTrue(result.ground[first[2][417]].equals(tract.intersection(old)))
        self.assertNotIn(417,last[2])

    def test_retrace_keeps_real_inlet_and_hole(self):
        def bank(y):
            return sh.Polygon([(0,0),(5,0),(3,y),(5,5),(0,5)],
                              [[(.5,1),(1,1),(1,2),(.5,2)]])
        clean=c.trim_retraces(bank(1e-10))
        self.assertEqual(len(clean.exterior.coords),5)
        self.assertEqual(len(clean.interiors),1)
        self.assertTrue(c.trim_retraces(bank(.1)).equals(bank(.1)))

    def test_only_covered_control_span_splits(self):
        rows=np.zeros(1,c.bf.ROLE_RAW)
        rows['xy'],rows['flags'],rows['start'],rows['end']=[1,1,9,1],2,c.START,c.END
        draft=SimpleNamespace(changed={},query=lambda *args:rows,select=lambda *args:[(0,rows)])
        jobs=c.grade_junctions(draft,{('1764-01-01','1765-01-01'):[[2,1,5,1]]})
        (a,b,old,new,r),=jobs
        self.assertEqual(r,2)
        self.assertEqual(new.tolist(),[[1,1,2,1],[2,1,5,1],[5,1,9,1]])
        q=draft.changed[0]
        for x in (a-1,b):
            self.assertTrue(np.array_equal(q['xy'][c.ed.dated(q,x,x+1,2)],old))

    def test_wilkes_only_on_purchase_date(self):
        former=sh.box(0,0,100,100)
        wilkes=sh.box(-100,0,40,100)
        data=SimpleNamespace(epochs=[(c.START,c.END,{432:'prior'})],ground={'prior':former})
        with patch.object(c,'atlas',return_value=(wilkes,None,None)), \
             patch.object(c,'frontiers',return_value={432:sh.Polygon()}):
            result=c.adjust(data)
        before,after=result.epochs
        self.assertEqual((before[1],after[0]),(c.PURCHASE,)*2)
        self.assertTrue(result.ground[before[2][432]].equals(former))
        self.assertTrue(result.ground[after[2][432]].equals(former.difference(wilkes)))


if __name__=='__main__':main()
