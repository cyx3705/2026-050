"""DATA-078 geometry and time regressions, independent of the installed atlas."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import struct

import numpy as np
from storage import boundary_field as b


class Boundaries(unittest.TestCase):
    def test_directed_duplicates_and_reappearance(self):
        raw = np.array([([1,2,3,4],-10,1),([3,4,1,2],-4,0),([1,2,3,4],1,3),
                        ([1,2,3,4],5,6),([5,5,9,9],0,1),([6,6,6,6],0,7),
                        ([9,9,5,5],b.COAST_TAG,0)],b.RAW)
        page,skipped = b.compact(raw)
        self.assertEqual(skipped,2)
        xy,ends,periods = page
        np.testing.assert_array_equal(xy,[[1,2,3,4]])
        np.testing.assert_array_equal(periods,[[-10,3],[5,6]])
        np.testing.assert_array_equal(ends,[2])
        for t,expected in [(0,1),(3,0),(5,1),(6,0),(-10,1)]:
            self.assertEqual(len(b.active_edges(page,t)),expected)
        for a,c in zip(page,b.decode(b.encode(page),1,2)):
            np.testing.assert_array_equal(a,c)

    def test_day_precision_and_year_zero(self):
        self.assertEqual(b.day('0000-01-01'),b.MIN_DAY)
        self.assertEqual(b.day('1970-01-01'),0)
        self.assertEqual(b.interval(dict(fromYear=0,toYear=0)),(b.MIN_DAY,b.MIN_DAY+366))
        self.assertEqual(b.interval(dict(fromYear=1867,toYear=1900,fromDate='1867-07-01')),
                         (b.day('1867-07-01'),b.day('1901-01-01')))
        with self.assertRaises(ValueError):
            b.day('1867-02-29')

    def test_overrides_and_release_ranges(self):
        whole = b.interval(dict(fromYear=1900,toYear=2000))
        self.assertEqual(list(b.subtract(whole,[(b.day('1775-01-01'),b.day('1901-01-01'))])),
                         [(b.day('1901-01-01'),b.day('2001-01-01'))])
        self.assertEqual(b.interval(dict(start='1900-07-01'),whole),(b.day('1900-07-01'),whole[1]))
        rows = [dict(polityIndex=0,area=1,byteOffset=0,byteLength=1,fromYear=1900,toYear=1999),
                dict(polityIndex=1,area=1,byteOffset=1,byteLength=1,fromYear=1901,toYear=1903,
                     fromDate='1901-03-12',untilDate='1903-07-19')]
        result = list(b.history_periods(dict(polities=[dict(id='(A)'),dict(id='A')],records=rows)))
        self.assertEqual(result[0][2],[(whole[0],b.day('1901-03-12')),
                                      (b.day('1903-07-19'),b.day('2000-01-01'))])
        self.assertEqual(result[1][2],[b.interval(rows[1])])

    def test_no_triangle_diagonal_and_independent_holes(self):
        p = np.array([[0,0],[5,0],[5,5],[0,5],[1,1],[2,1],[2,2]],'<f4')
        edges = b.outline(p[[0,1,2,2,3,0]])
        self.assertEqual(len(edges),4)
        self.assertFalse(np.any((edges==[0,0,5,5]).all(axis=1)))
        raw = bytes(36)+struct.pack('<4I',2,7,4,3)+p.tobytes()
        rings = b.atlas_edges(raw)
        np.testing.assert_array_equal(rings[3],[0,5,0,0])
        np.testing.assert_array_equal(rings[-1],[2,2,1,1])
        with self.assertRaises(ValueError):
            b.atlas_edges(raw[:-1])

    def test_partition_union_matches_independent_calendar(self):
        rng = np.random.default_rng(658)
        raw = np.empty(3200,b.RAW)
        raw['xy'] = rng.integers(-2,3,(len(raw),4))
        raw['start'] = rng.integers(-5,5,len(raw))
        raw['end'] = raw['start']+rng.integers(1,4,len(raw))
        pages = [b.compact(x)[0] for x in b.batches(raw,70)]
        for day in range(-6,9):
            expected = set()
            for xy,lo,hi in raw:
                a,c = tuple(xy[:2]),tuple(xy[2:])
                if lo<=day<hi and a!=c:
                    expected.add(min(a,c)+max(a,c))
            got = [tuple(x) for page in pages if page for x in b.active_edges(page,day)]
            self.assertEqual(set(got),expected)
            self.assertEqual(len(got),len(expected))

    def test_one_sided_perimeter_hole_and_shared_border(self):
        # A against unowned land. Its neighbour B appears only on [5,8).
        # Starting on the tip of a spike tests cyclic as well as nested walks.
        a = [(0,-1),(0,0),(4,0),(4,4),(0,4),(-1,4),(-2,4),(-2,4),(-1,4),(0,4),(0,0)]
        hole = [(1,1),(1,2),(2,2),(2,1)]
        right = [(4,0),(6,0),(6,4),(4,4)]
        def perimeter(*rings):
            return b.ring_perimeters(np.vstack(rings),np.array(list(map(len,rings))))
        left = perimeter(a,hole)
        self.assertEqual(len(left),8)
        raw = np.array([(e,0,10) for e in left]+[(e,5,8) for e in perimeter(right)],b.RAW)
        page,_ = b.compact(raw)
        for day,n in [(4,8),(5,11),(8,8),(10,0),(4,8)]:
            actual = b.active_edges(page,day)
            self.assertEqual(len(actual),n)
            if n:
                self.assertEqual(np.sum((actual==[4,0,4,4]).all(axis=1)),1)
                self.assertTrue((actual==[1,1,1,2]).all(axis=1).any())

    def test_coast_join_preserves_reappearance_and_nearby_vertices(self):
        import shapely as sh
        from storage.operator_library import operators
        shore = np.array([[10000000.125,1],[10000001.125,2],[10000000.125,3]])
        restore = operators().vector('coastEncoding',[sh.Polygon(shore)],{(0,0)},
                                     (9999999,0,10000002,4))
        first = [10000000.,1,10000000.01,2]
        raw = np.array([(first,0,3),(first,5,8)],b.RAW)
        rows,moved = b.joined_rows(b.compact(raw)[0],restore)
        self.assertEqual(moved,1)
        page,_ = b.compact(rows)
        np.testing.assert_array_equal(page[0],[[10000000.01,2,10000000.125,1]])
        np.testing.assert_array_equal(page[2],[[0,3],[5,8]])

    def test_partial_reversals_leave_only_the_enclosed_outline(self):
        # The first turn crosses the last/first boundary of the ring.
        a = [(7,0),(4,0),(4,4),(0,4),(0,0),(1,0)]
        b2 = [(0,0),(0,0),(0,0)]
        diagonal = [(10,0),(16,6),(12,2),(10,3)]
        wedge = [(0,0),(7,0),(4,1e-8),(4,4),(0,4)]
        rings = [a,b2,diagonal,wedge]
        result = b.ring_perimeters(np.vstack(rings),np.array(list(map(len,rings))))
        expected = [a[1:],[(10,0),(12,2),(10,3)],wedge]
        np.testing.assert_array_equal(result,b.ring_edges(np.vstack(expected),np.array([5,3,5])))

    def test_contact_underlays_are_not_frontiers(self):
        self.assertTrue(b.paint_only(dict(contact=True,underlay=True)))
        self.assertTrue(b.paint_only(dict(contactLand=True)))
        self.assertFalse(b.paint_only(dict(contact=True)))
        self.assertFalse(b.paint_only(dict(underlay=True)))
        self.assertFalse(b.paint_only(dict(spans=[])))

    def test_cycles_bridges_and_temporal_junctions(self):
        # Two edges joining a contracted shore and a junction form a cycle.
        self.assertEqual(set(b.bridges([(0,1),(0,1),(1,2),(2,3),(3,4),(4,2)])),{2})
        square = np.array([[0,0,4,0],[4,0,4,4],[4,4,0,4],[0,4,0,0]],float)
        xy = np.vstack((square,[[2,0,2,4],[0,2,4,2],[2,2,3,3]]))
        result = b.partition_edges(xy,{})
        self.assertEqual(len(result),12)
        summary = b.closure_report(result,[],(-1,-1,5,5))
        self.assertEqual(summary['crossings'],0)
        self.assertFalse(summary['dangles'] or summary['cuts'] or summary['invalid'])
        self.assertEqual(summary['faces'],5)
        self.assertEqual(len(b.partition_edges(square,{})),4)
        # An inland break cannot be healed by the diagnostic frame.
        r = b.closure_report(square[:3],[],(-1,-1,5,5))
        self.assertTrue(r['dangles'])
        through = b.closure_report([[-2,0,2,0]],[],(-1,-1,1,1))
        self.assertFalse(through['dangles'])

    def test_coast_reuse_no_lake_clipping_or_temporal_leak(self):
        import shapely as sh
        land = sh.box(0,0,10000,10000)
        shore = np.array([[0,0,5000,50],[5000,50,10000,0],[10000,0,10000,10000],
                          [10000,10000,0,10000],[0,10000,0,0]],float)
        raw = np.array([([0,0,10000,0],1,3),([0,0,10000,10000],1,3),
                        ([0,10000,10000,0],2,3)],b.RAW)
        steps = list(b.colonial_partitions(raw,shore,(-1,-1,10001,10001),land))
        self.assertEqual([(a,c,len(xy)) for a,c,xy in steps],[(1,2,1),(2,3,4)])
        self.assertTrue((steps[1][2].reshape(-1,2)==[5000,5000]).all(1).any())
        np.testing.assert_array_equal(b.interior(np.array([[0,0,2,1],[2,1,8,1],[1,2,2,3]]),
                                                (-1,-1,5,5)),[False,False,True])

    def test_parallel_crossings_and_land_approaches(self):
        shore = b.ring_edges(np.array([[0,0],[20000,0],[20000,10000],[0,10000]],float),np.array([4]))
        xy = np.array([[2000,120,4000,-120],[4000,-120,6000,100], # repeated intersections
                       [7000,100,9000,100],                     # parallel, disjoint
                       [10000,-80,10000,120],                   # transverse
                       [11000,0,11050,120],                     # ends at shore
                       [12000,300,13500,300],[13500,300,13500,3000], # bend into interior
                       [15000,1600,17500,1600]],float)
        drop,edits = b.shore_duplicates(xy,shore,np.ones(len(xy),int),np.tile([-10,10],(len(xy),1)))
        self.assertEqual(drop.tolist(),[True,True,True,False,False,False,False,False])
        self.assertFalse(edits)
        np.testing.assert_array_equal(b.shore_filter(shore)(xy),np.arange(len(xy)))

    def test_shortcuts_across_bay_and_different_islands(self):
        coast = b.ring_edges(np.array([[0,0],[4000,0],[4000,5000],[6000,5000],[6000,0],
                                       [10000,0],[10000,8000],[0,8000],[11000,0],[14000,0],
                                       [14000,4000],[11000,4000]],float),np.array([8,4]))
        xy = np.array([[3000,0,7000,0],[9000,0,12000,0]],float)
        drop,_ = b.shore_duplicates(xy,coast,np.ones(2,int),np.array([[0,1],[0,1]]))
        self.assertFalse(drop.any())

    def test_temporal_coast_cleanup_across_pages(self):
        shore = np.array([[0,0],[20000,0],[20000,10000],[0,10000]],'<f8')
        raw = struct.pack('<II',1,4)+shore.tobytes()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            meta = dict(inputs={b.COAST:b.hash_bytes(raw)},omitted=0,count=3,periods=4,pages=[])
            with (folder/'edges.bin').open('wb') as out:
                for xy,t in [([2000,100,4000,100],[[-10,10]]),
                             ([4000,100,4000,4000],[[-5,-2],[2,6]]),
                             ([5000,-50,8000,50],[[0,10]])]:
                    blob,page = b.packed_page(np.array([xy],'<f8'),np.array([len(t)],'<u4'),np.array(t,'<i4'))
                    meta['pages'].append(dict(page,offset=out.tell()))
                    out.write(blob)
            meta['sha256'] = b.hash_bytes((folder/'edges.bin').read_bytes())
            (folder/'field.json').write_text(json.dumps(meta))
            target = folder/'new'
            b.clean_coastal(folder,target,raw,1)
            data = b.verify(target)
            self.assertEqual((data['count'],data['periods']),(2,4))
            for day,expected in [(2,2),(6,0),(-2,0),(-5,2),(-6,0),(2,2)]:
                date = str(np.datetime64(day,'D'))
                self.assertEqual(sum(map(len,b.query(target,date,(0,0,10000,10000)))),expected)

    def test_stored_query_t_and_page_integrity(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            spool = b.Spool(folder)
            spool.add(np.array([[0,0,3,3],[3,3,0,0],[1,0,0,1]]),[(0,2)],'lines')
            spool.flush()
            (folder/'inputs.json').write_text(json.dumps(dict(counts=spool.stats)))
            out = folder/'output'
            b.compile_pages(folder,out,1)
            self.assertEqual(b.verify(out)['count'],2)
            window = (1.9,1.9,2.1,2.1)
            def lookup(d):
                return [tuple(edge) for rows in b.query(out,d,window) for edge in rows]
            self.assertEqual(lookup('1970-01-02'),[(0,0,3,3)])
            self.assertFalse(lookup('1970-01-03'))
            self.assertEqual(lookup('1970-01-01'),[(0,0,3,3)])
            self.assertFalse(list(b.query(out,'1970-01-01',(1,2,1.5,3))))
            (out/'edges.bin').write_bytes(b'broken')
            with self.assertRaisesRegex(ValueError,'Corrupt'):
                b.verify(out)


if __name__=='__main__':
    unittest.main()
