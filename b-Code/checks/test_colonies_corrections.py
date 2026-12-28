"""DATA-ATLANTIC-005. Delta layout, port calendars and even-odd grade intersections."""
from unittest import TestCase, main
import numpy as np
import shapely as sh
from north_america import colonies_corrections as c


class Transfers(TestCase):
    def test_split_point_keeps_tail(self):
        old=np.zeros(9,c.POINT_V2)
        old['id']=np.arange(9)
        old['end']=c.JAN
        work=old.copy()
        work['end'][7]=c.TREATY
        base=old[[0,1,3,3,4]]
        base['end'][3]=c.TREATY
        refs,patch=c.point_ranges(old,base,work,5)
        self.assertEqual(len(patch),2*old.itemsize)
        actual=b''.join((old.tobytes() if prior else patch)[p:p+n] for prior,p,n in refs)
        self.assertEqual(actual,base.tobytes()+work[5:].tobytes())

    def test_french_group_does_not_retain_unrelated_points(self):
        v=np.zeros(4,c.POINT_V2)
        v['end']=c.JAN
        v['xy']=[[1,1],[2,2],[4,4],[9,9]]
        groups=[dict(owner=i,pointFirst=j,pointCount=n,source=0)
                for i,j,n in [(c.FRANCE,0,2),(c.SPAIN,2,1),(c.BRITAIN,3,1)]]
        src=[dict(id=i,spans=[dict(until=c.stamp(c.TREATY))]) for i in (c.FRANCE,c.SPAIN)]
        c.extend_gulf(dict(levelMeta=dict(groups=groups,sources=src)),v,{c.FRANCE:sh.box(0,0,1.5,1.5)})
        self.assertEqual(v['end'].tolist(),[c.TREATY,c.JAN,c.TREATY,c.JAN])
        self.assertEqual(c.TREATY-c.JAN,40)

    def test_nested_control_hole(self):
        box=sh.box(0,0,10,10)
        inner=sh.box(3,3,7,7)
        n,_,xy=c.of.shape_rings(c.bp.payload(box.difference(inner)))
        parts=[]
        c.clipped(parts,(n,np.full(len(n),3,'<u4'),xy),sh.box(2,0,6,10))
        hits=c.cc.grades_at(parts[0],[(1,1),(3,1),(4,4),(8,1)])
        self.assertEqual(hits[:,3].tolist(),[0,1,0,0])
        self.assertEqual(parts[0][2].tobytes(),parts[1][2].tobytes())


if __name__=='__main__':main()
