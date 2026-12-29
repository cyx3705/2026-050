"""DATA-HISTORICAL-FRAGMENTS-001. Ring identity, weak paths and exact control dates."""
from unittest import TestCase,main
import numpy as np
import shapely as sh
from north_america import colonies_fragments as cf


class Fragments(TestCase):
    def test_hole_and_island_independent(self):
        shell=sh.box(0,0,20,20)
        slit=sh.box(1,1,1.25,18)
        enclave=sh.box(4,4,9,9)
        island=sh.box(27,2,27.125,20)
        land=sh.Polygon(shell.exterior,[slit.exterior,enclave.exterior])
        raw=cf.bp.payload(sh.GeometryCollection([land,island]))
        self.assertEqual(cf.filtered(raw,set(),set()),(raw,0))
        clean,delta=cf.filtered(raw,{1},set())
        mainland,real=cf.bp.gl.polygons(clean)
        self.assertEqual(delta,slit.area)
        self.assertTrue(real.equals_exact(island,0))
        self.assertTrue(mainland.equals_exact(sh.Polygon(shell.exterior,[enclave.exterior]),0))
        self.assertRaises(ValueError,cf.filtered,raw,{0},set())
        self.assertRaises(ValueError,cf.filtered,raw,set(),{0})

    def test_self_touching_path(self):
        ring=sh.Polygon([(0,0),(1,0),(0,1),(0,0),(-1,0),(0,-1)])
        probes=cf.interiors(ring)
        self.assertEqual(len(probes),2)
        self.assertTrue(all(ring.contains(sh.Point(pt)) for pt in probes))

    def test_only_exact_witness_changes_in_interval(self):
        for xy,t in cf.CROPS.items():
            until=cf.REVOLUTION
            self.assertEqual(cf.transfer(t-1,until+1,cf.HAUD,xy),
                [(t-1,t,cf.HAUD),(t,until,cf.BRITAIN),(until,until+1,cf.HAUD)])
            for other in [np.nextafter(xy,0),xy[::-1]]:
                self.assertEqual(cf.transfer(t,until,cf.HAUD,other),[(t,until,cf.HAUD)])
            self.assertEqual(cf.transfer(t,until,420,xy),[(t,until,420)])


if __name__=='__main__':main()
