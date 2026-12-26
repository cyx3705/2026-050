"""NOMOS-BOUNDARY-EDIT-001. No production data or compiler required."""
import json
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
from storage import boundary_edit as ed, boundary_field as bf
from storage.field_sources import cache
from storage.point_migration import POINT

BOX = [-1,-1,3,3]
CUT = [1,0,1,2]
SHELL = [[0,0,1,0],[1,0,2,0],[2,0,2,2],[1,2,2,2],[0,2,1,2],[0,0,0,2]]


class Boundary(TestCase):
    def setUp(self):
        work = cache.temporary_directory(staging=True)
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        pages = []
        wire = bytearray()
        for xy,role in [(SHELL,1),([CUT],3),([[20,0,20,2]],1)]:
            raw = np.array([(line,-100,100,role) for line in xy],bf.ROLE_RAW)
            (blob,item), = ed.encode_pages(raw)
            pages.append(dict(item,offset=len(wire)))
            wire.extend(blob)
        (self.root/'field.json').write_text(json.dumps(dict(version=2,encoding=bf.ROLE_ENCODING,pages=pages,sha256=ed.sha256(wire).hexdigest())))
        (self.root/'edges.bin').write_bytes(wire)
        self.draft = ed.Draft(self.root,'test')

    def test_internal_seam_preserves_political_record(self):
        import shapely as sh
        from storage.boundary_projection import history_change
        def cells(x,other):
            return [(sh.box(0,0,x,2),1,[]),(sh.box(x,0,2,2),other,[])]
        self.assertEqual(list(history_change(cells(1,1),cells(1.25,1))),[])
        changes={owner:(gain.area,loss.area)
                 for owner,gain,loss in history_change(cells(1,2),cells(1.25,2))}
        self.assertEqual(changes,{1:(.5,0),2:(0,.5)})

    def test_grade_gain_uses_stored_endpoints(self):
        import shapely as sh
        from storage.boundary_grades import grade_gain
        a=(-9363854.434947563,5826254.384491391)
        b=(-9362923.767638259,5822682.925471687)
        c=(-9363386.101292912,5824473.654981539)
        other=(-9365000.,5823000.)
        old=sh.Polygon([a,b,other])
        new=sh.Polygon([a,c,b,other])
        gain=grade_gain(old,new)
        expected=sh.Polygon(np.array([a,b,c],dtype='<f4'))
        self.assertTrue(gain.equals(expected))
        self.assertTrue(grade_gain(new,old).is_empty)
        self.assertTrue(grade_gain(sh.Polygon(),old).is_valid)

    def test_dirty_only(self):
        d = self.draft
        with patch.object(bf,'compile_pages',side_effect=AssertionError),patch.object(
                bf,'packed_page',wraps=bf.packed_page) as pack:
            for _ in range(2):
                d.replace(0,10,1,[CUT],[],BOX)
                d.undo()
            self.assertFalse(d.changed)
            d.replace(0,10,1,[CUT],[],BOX)
            self.assertEqual(pack.call_count,0)
            self.assertEqual(set(d.decoded),{0,1})
            dest = self.root/'candidate'
            m = d.seal(dest)
            self.assertEqual(pack.call_count,1)
            self.assertLess((dest/'edges.bin').stat().st_size,sum(p['size'] for p in m['pages']))
            self.assertEqual(m['pages'][2]['sha256'],d.pages[2]['sha256'])
        check = ed.Draft.staged(dest,d)
        for t,expected in [(-1,3),(0,2),(9,2),(10,3)]:
            rows = check.query(t,t+1,BOX)
            row, = rows[np.all(rows['xy']==CUT,axis=1)]
            self.assertEqual(row['flags'],expected)

    def test_rejected_changes_are_atomic(self):
        pts = np.array([([.5,1],1,0,10),([1.5,1],2,5,10)],POINT)
        d = self.draft
        with self.assertRaisesRegex(ValueError,'Conflicting'):
            d.replace(0,10,1,[CUT],[],BOX,[pts])
        with self.assertRaisesRegex(ValueError,'Protected'):
            d.replace(0,10,1,[CUT],[],BOX,protected=np.array([[1,0,1,1.]]))
        with self.assertRaisesRegex(ValueError,'Crossing'):
            d.replace(0,10,1,[],[[0,0,2,2]],BOX)
        with self.assertRaisesRegex(ValueError,'dangling'):
            d.replace(0,10,1,[],[[0,0,.5,.5]],BOX)
        with self.assertRaisesRegex(ValueError,'Stale'):
            d.replace(-101,10,1,[CUT],[],BOX)
        self.assertFalse(d.changed)
        self.assertFalse(d.undo_stack)

    def test_split_and_pick(self):
        d = self.draft
        d.replace(0,10,3,[CUT],[[1,0,1,1],[1,2,1,1]],BOX)
        selected = ed.trace(d.query(0,1,BOX),[1,.8],.1)
        self.assertEqual(len(selected),2)
        d.undo()
        self.assertEqual(len(ed.trace(d.query(0,1,BOX),[1,.8],.1)),1)


if __name__=='__main__':
    main()
