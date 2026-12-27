"""DATA-ATLANTIC-004. Calendar and exact-ring tests, no production catalog needed."""
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
import shapely as sh

from north_america import colonies_islands as ci
from storage.point_migration import POINT_V2


class Handover(TestCase):
    def setUp(self):
        edge=[(0,0),(1,1),(2,1),(3,2),(4,1),(5,0)]
        self.xy=np.array([(*a,*b) for a,b in zip(edge,edge[1:])],'<f8')
        self.rings={
            ci.HAVANA:sh.Polygon(edge+[(5,3),(0,3)]),
            (ci.CUBA,'1762-08-14'):sh.Polygon(edge+[(5,-5),(0,-5)]),
            (ci.CUBA,'1763-01-01'):sh.box(0,-5,5,3),
            ci.BASSE:sh.box(6,0,7,1), ci.GRANDE:sh.box(8,0,9,1),
            ci.MARIE:sh.box(10,0,11,1), ci.MART:sh.box(10,-2,11,-1),
            ci.LUCIA:sh.box(10,-4,11,-3),
        }
        self.enterContext(patch.object(ci,'_rings',return_value=self.rings))

    def test_garrison_only_and_shared_land_edges(self):
        d=object.__new__(ci.ed.Draft)
        d.pages=[dict(bounds=[0,-5,5,3],start=ci.JAN62,end=ci.JAN63,roles=1)]
        d.changed={}
        rows=np.empty(5,ci.ed.bf.ROLE_RAW)
        rows['xy'],rows['start'],rows['end'],rows['flags']=self.xy,ci.JAN62,ci.JAN63,1
        d.decoded={0:rows}
        jobs=ci.retime_boundaries(d)
        self.assertEqual([(len(r),len(a)) for _,_,r,a,_ in jobs],[(5,0),(0,5)])
        for t,occupied in ((ci.HAVANA_IN-1,False),(ci.HAVANA_IN,True),
                           (ci.JAN63,True),(ci.HAVANA_OUT-1,True),(ci.HAVANA_OUT,False)):
            got=d.query(t,t+1,[0,-5,5,3])
            np.testing.assert_array_equal(got['xy'],self.xy if occupied else self.xy[:0])
        (whole,notched),=ci.replacements(ci.JAN63,424)
        (_,port),=ci.replacements(ci.JAN63,477)
        self.assertEqual(port.wkb,self.rings[ci.HAVANA].wkb)
        self.assertTrue(notched.union(port).equals(whole))
        self.assertEqual(ci.replacements(ci.HAVANA_OUT,424),[])

    def test_marie_galante_remains_until_its_own_handover(self):
        after=ci.day('1764-01-01')
        rows=[]
        for xy in (ci.BASSE,ci.GRANDE,ci.MARIE,ci.MART,ci.LUCIA):
            for owner,a,b in ((535,ci.PARIS,after),
                              (477 if xy==ci.LUCIA else 525 if xy==ci.MART else 523,
                               ci.JAN63,ci.PARIS)):
                rows.append((a,b,owner,xy))
        rows.extend([(ci.JAN62,ci.JAN63,477,ci.HAVANA),
                     (ci.JAN62,ci.JAN63,477,ci.LUCIA),
                     (ci.JAN62-1,ci.JAN62,416,ci.LUCIA),
                     (ci.PARIS,after,535,(1,2))])
        base=np.zeros(len(rows),POINT_V2)
        for k,(a,b,owner,xy) in enumerate(rows):
            base[k]['start'],base[k]['end'],base[k]['id'],base[k]['xy']=a,b,owner,xy
        out=ci.retime_points(base)
        self.assertEqual(out[-1].tobytes(),base[-1].tobytes())
        for t,n in ((ci.GUA_OUT-1,3),(ci.GUA_OUT,1),(ci.MARIE_OUT,0)):
            active=out[(out['start']<=t)&(t<out['end'])&(out['id']==523)]
            self.assertEqual(len(active),n)
            self.assertEqual(len(ci.replacements(t,523)),n)
            if n==1:
                self.assertEqual(tuple(active[0]['xy']),ci.MARIE)
                self.assertEqual(ci.replacements(t,523)[0][1].wkb,self.rings[ci.MARIE].wkb)


class Mainland(TestCase):
    def test_ports_change_independently(self):
        from north_america import colonies_gulf as gulf
        xy = np.concatenate([gulf.center(p) + [[-10,-10],[10,-10],[10,10],[-10,10]]
                             for p in gulf.PORTS])
        grade=(np.full(3,4,'<u4'),np.full(3,3,'<u4'),xy.astype('<f4').view('<u8').ravel())
        for i,p in enumerate(gulf.PORTS):
            date=ci.day(p[3])
            self.assertEqual(gulf.labels_at(grade,date-1).tolist(),[3]*i+[1]*(3-i))
            self.assertEqual(gulf.labels_at(grade,date).tolist(),[3]*(i+1)+[1]*(2-i))
        self.assertEqual(grade[1].tolist(),[3,3,3])

    def test_only_northern_interior_witness_retires(self):
        from north_america import colonies_labrador as north
        old=np.zeros(4,POINT_V2)
        old['xy']=[north.HAMILTON,north.HAMILTON,north.RETAIN[3],north.HAMILTON]
        old['id']=[416,477,477,506]
        old['start']=[north.START-1,north.START,north.NAIN,north.END]
        old['end']=[north.START,north.END,north.END,north.END+1]
        revised=north.retime_points(old)
        self.assertEqual(revised.tobytes(),old[[0,2,3]].tobytes())
        with self.assertRaises(ValueError):
            north.retime_points(revised)


if __name__=='__main__':
    main()
