"""DATA-078 geometry and time regressions, independent of the installed atlas."""
import unittest
from pathlib import Path
from storage.field_sources import cache as products
import json
import struct

import numpy as np
from storage import boundary_field as b


def add_exterior(folder,meta):
    ring = np.array([[16,0],[20,0],[20,6],[16,6],[16,0]],'<f8')
    raw = struct.pack('<II',1,len(ring))+ring.tobytes()
    meta['exterior'] = dict(file='exterior.bin',offset=0,size=len(raw),sha256=b.hash_bytes(raw),
                            encoding='directed-rings-u32-f64le',components=1,segments=4,
                            tolerance=0,minSpan=0)
    (folder/'exterior.bin').write_bytes(raw)
    (folder/'field.json').write_text(json.dumps(meta))
    return raw


class RolePages(unittest.TestCase):
    def test_conflicting_calendars(self):
        r=np.array([([0,0,2,0],2,6,1),([2,0,0,0],3,9,2),
                    ([0,0,2,0],5,10,2),([2,0,0,0],8,11,1),
                    ([2,0,0,0],11,12,1),([0,1,2,1],2,10,2)],b.ROLE_RAW)
        page,skip=b.compact(r)
        self.assertEqual(skip,0)
        blob,item=b.packed_page(*page)
        self.assertEqual(item['roles'],3)
        all_roles=b.verify_page(blob,item,roles=True)
        graph=b.verify_page(blob,item)
        for date in (2,3,5,9,11,12,10,8,7,6,3):
            for mask in (1,2,3):
                active=r[(r['start']<=date)&(date<r['end'])&((r['flags']&mask)!=0)]
                expected=set(map(tuple,b.canonical(active['xy'])))
                self.assertEqual(set(map(tuple,b.active_edges(all_roles,date,mask))),expected)
                if mask==1:self.assertEqual(set(map(tuple,b.active_edges(graph,date))),expected)
        self.assertEqual(graph[2].tolist(),[[2,6],[8,12]])
        with self.assertRaises(ValueError):b.decode(blob,item['count'],item['periods'],3)
        with self.assertRaises(ValueError):b.verify_page(blob,dict(item,roles=1))
        with self.assertRaises(ValueError):b.encode((*page[:3],np.full(len(page[2]),4)))

    def test_point_roles(self):
        from storage import point_migration as pm
        self.assertEqual(pm.POINT_V2.itemsize,36)
        p=np.zeros(2,pm.POINT_V2)
        p['id']=1
        p['end']=1
        p['flags']=[1,10]
        p['level']=[0,1]
        p['priority']=[0,-1]
        header=dict(encoding=pm.ENCODING_V2,version=2,count=2,levels=['base','claimed'],polities=[dict(pointId=1)])
        self.assertEqual(len(pm.point_records(header,p.tobytes(),ownership=True)),1)
        self.assertEqual(pm.point_records(header,p.tobytes())[1]['priority'],-1)
        for name,value in [('reserved',3),('flags',3),('flags',32),('id',2),('level',2),('end',10959)]:
            bad=p.copy()
            bad[name][1]=value
            with self.assertRaises(ValueError):pm.point_records(header,bad.tobytes())
        with self.assertRaises(ValueError):pm.point_records(dict(header,version=3),p.tobytes())


class NearIslands(unittest.TestCase):
    @staticmethod
    def box(x,y,w=1,h=1):
        return np.array([(x,y),(x+w,y),(x+w,y+h),(x,y+h),(x,y)],'<f8')*1000

    @staticmethod
    def select(*rings,limit=10.):
        from storage import near_islands as ni
        raw = struct.pack('<I',len(rings))+b''.join(
            struct.pack('<I',len(p))+p.tobytes() for p in rings)
        offsets = ni.index(raw)
        return ni.select(raw,offsets,ni.inspect(raw,offsets),limit=limit).tolist()

    def test_expanded_nearshore(self):
        from storage.coastal_territories import LIMIT
        box = self.box
        self.assertEqual(self.select(box(0,0,50,50),box(60,0,9,11),box(80,0,10,11),
                                     box(155,0,5,10),limit=LIMIT),[False,True,False,False])

    def test_last_land_per_owner(self):
        from storage.coastal_territories import last_land
        # Repeated faces, single island, continental owner and unassigned island.
        result = list(last_land(np.array([1,1,1,2,3,3,0]),np.array([1,2,2,1,0,3,4]),
                                np.array([5.,7.,6.,8.])))
        self.assertEqual(result,[(1,1,2),(2,0,1)])

    def test_complete_historical_shells(self):
        from storage.coastal_territories import filter_shape
        xy = np.vstack([self.box(0,0),self.box(3,0)]).astype('<f4')
        raw = (struct.pack('<4dI',0,0,4000,1000,2)
               +struct.pack('<4fII',0,0,1000,1000,0,1)
               +struct.pack('<4fII',3000,0,4000,1000,1,1)
               +struct.pack('<4I',2,10,5,5)+xy.tobytes())
        keys = np.unique(xy.view('<u8'))
        with self.assertRaisesRegex(ValueError,'final territory'):
            filter_shape(raw,keys)
        out,n = filter_shape(raw,np.unique(xy[:5].view('<u8')))
        self.assertEqual(n,1)
        self.assertEqual(struct.unpack_from('<4dI',out),(3000,0,4000,1000,1))
        self.assertEqual(out[72:],xy[5:].tobytes())
        self.assertEqual(filter_shape(out,keys[:1]),(out,0))

    def test_distance_to_segment_and_no_island_chaining(self):
        box = self.box
        # The endpoints of the tall coast segment are both over 100 km away.
        result = self.select(box(-50,-80,50,160),box(99,0),box(101,0),
                             box(35,15,5,4),box(112,20))
        self.assertEqual(result,[False,True,False,False,False])

    def test_inland_hole_and_island(self):
        box = self.box
        self.assertEqual(self.select(box(0,0,50,50),box(10,10,25,25)[::-1],
                                     box(15,15),box(65,5)),[False,False,False,True])

    def test_world_seam_and_high_latitude(self):
        from storage.near_islands import R
        h = np.pi*R/1000
        box = self.box
        self.assertEqual(self.select(box(h-40,0,30,30),box(-h+10,0),
                                     box(-h,50,2,4),box(h-2,50,2,4)),
                         [False,True,False,False])
        self.assertEqual(self.select(box(0,10000,80,80),box(260,10000)),
                         [False,True])


class Boundaries(unittest.TestCase):
    def test_modern_source_cutoff(self):
        boundary = b.day('1900-01-01')
        old = b.day('1899-12-31')
        stop = b.day('2001-01-01')
        edge = np.array([[1.,2.,3.,4.]])
        with products.temporary_directory() as tmp:
            spool = b.Spool(Path(tmp))
            for source in ('province','subdivision','atlas','datedLines'):
                spool.add(edge, [(old,stop),(boundary,stop)], source)
                self.assertEqual(spool.stats[source],1)
                self.assertEqual(spool.pending[-1]['end'][0],boundary)
            for source in ('admin','perimeter'):
                spool.add(edge, [(boundary,stop)], source)
                self.assertEqual(spool.pending[-1]['start'][0],boundary)
                self.assertEqual(spool.pending[-1]['end'][0],stop)

    def test_node_crossing_without_removing_vertices(self):
        from storage.modern_boundary import exterior_bytes
        from storage.planet_topology import Network
        # A tiny bowtie is two cycles, including the small return loop.
        xy = np.array([[0,0],[2,2],[0,2],[2,0]],float)
        edges = np.column_stack((xy,np.roll(xy,-1,axis=0)))
        with products.temporary_directory() as tmp:
            index = Network(edges,Path(tmp))
            try:
                pairs = index.crossings()
            finally:
                index.close()
        self.assertEqual(pairs.tolist(),[[0,2]])
        raw,count,n = exterior_bytes(edges,np.empty((0,3)),crossings=pairs)
        self.assertEqual((count,n),(2,6))
        self.assertEqual(set(map(tuple,b.coast_edges(raw)[:,:2])),set(map(tuple,xy))|{(1.,1.)})

    def test_unified_ocean_face(self):
        from storage import modern_boundary as m
        def island(x):
            return [[x,0,x+10,0],[x+10,0,x+10,10],[x+10,10,x,10],[x,10,x,0]]
        coast = np.array(island(0)+island(20),float)
        raw = np.array([([-1,5,31,5],b.day('1800-01-01'),b.day('2002-01-01'))],b.RAW)
        (xy,ends,times),_ = b.compact(raw)
        blob,page = b.packed_page(xy,ends,times)
        meta = dict(version=1,count=1,periods=1,sha256=b.hash_bytes(blob),pages=[dict(page,offset=0)])
        with products.temporary_directory() as tmp:
            src,dst = Path(tmp),Path(tmp)/'boundary'
            (src/'edges.bin').write_bytes(blob)
            from storage.planet_topology import Network
            land = Network(coast,src)
            try:
                parts,owner,locks = m.split_at_ocean(xy,np.array([True]),coast,land)
            finally:
                land.close()
            m.assemble(src,dst,meta,[np.array([0])],parts,owner,np.empty(0,b.RAW),
                       coast,locks,dict(protected=0,tolerance=0,minSpan=0))
            doc = b.verify(dst)
            self.assertEqual(doc['exterior']['components'],2)
            for date in ['1899-12-31','1900-01-01','2000-12-31','2001-01-01']:
                water = b.read_exterior(dst,doc)
                rows = np.vstack(list(b.query(dst,date,(-10,-10,40,20))))
                if '1900'<=date[:4]<='2000':
                    self.assertEqual(set(map(tuple,rows)),{(0,5,10,5),(20,5,30,5)})
                    nodes = set(map(tuple,b.coast_edges(water)[:,:2]))
                    self.assertTrue(set(map(tuple,rows.reshape(-1,2)))<=nodes)
                else:
                    self.assertEqual(b.hash_bytes(water),doc['exterior']['sha256'])
                    np.testing.assert_array_equal(rows,xy)
            doc['exterior']['tolerance'] = 1
            (dst/'field.json').write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError,'every Planet vertex'):
                b.verify(dst)
            doc['exterior']['tolerance'] = 0
            (dst/'field.json').write_text(json.dumps(doc))
            with (dst/'exterior.bin').open('r+b') as f:
                f.seek(doc['exterior']['offset'])
                f.write(bytes(4))
            with self.assertRaisesRegex(ValueError,'Corrupt boundary exterior'):
                b.verify(dst)

    def test_dated_cycles_and_bridges(self):
        from storage.boundary_cycles import clean_cycles
        # Two loops linked by a bridge, repeated and overlapping tails, and
        # a spur across a side of the right loop. Neither a duplicate nor a
        # bridge can enclose a region. Only the interior chord survives.
        def loop(x):
            return [[x,0,x+2,0],[x+2,0,x+2,2],[x+2,2,x,2],[x,2,x,0]]
        data = [(line,0,10) for line in loop(0)+loop(5)+[
            [2,0,5,0],[7,0,9,0],[8,0,10,0],[6,-1,6,3],[0,0,2,0],
            [15,4,25,4],[30,1,31,1],[31,1,31,2]]]
        # Closure for just part of a line's life, with an intervening gap.
        data += [([30,1,31,2],a,z) for a,z in [(2,4),(6,9)]]
        raw = np.array(data,b.RAW)
        with products.temporary_directory() as tmp:
            src,dst = Path(tmp)/'input',Path(tmp)/'output'
            src.mkdir()
            (xy,ends,times),_ = b.compact(raw)
            blob,page = b.packed_page(xy,ends,times)
            meta = dict(version=1,count=len(xy),periods=len(times),sha256=b.hash_bytes(blob),
                        pages=[dict(page,offset=0)])
            (src/'edges.bin').write_bytes(blob)
            coast = add_exterior(src,meta)
            clean_cycles(src,dst)
            result = b.verify(dst)
            self.assertGreater(result['cycleCleanup']['removed'],0)
            clean_cycles(dst,Path(tmp)/'repeat')
            self.assertEqual(result['sha256'],b.verify(Path(tmp)/'repeat')['sha256'])
            for t in [0,2,3,4,6,9,2]:
                date = str(np.datetime64('1970-01-01')+np.timedelta64(t,'D'))
                window = (-2,-2,34,10)
                rows = np.vstack(list(b.query(dst,date,window)))
                edges = set(map(tuple,rows))
                self.assertIn((16,4,20,4),edges)
                self.assertIn((6,0,6,2),edges)
                self.assertNotIn((2,0,5,0),edges)
                self.assertEqual(sum(x>=30 for x,_,_,_ in edges),3 if 2<=t<4 or 6<=t<9 else 0)
                report = b.closure_report(rows,b.coast_edges(coast),window)
                for key in ('cuts','invalid','dangles'):
                    self.assertFalse(report[key])

    def test_county_resolution_only_filters_selected_admin_sources(self):
        for iso in ('LTU','ROU','MKD','TUN','VNM','LVA','MDA','ALB','DZA','LAO','KHM'):
            with self.subTest(iso=iso):
                row = dict(iso=iso,lod=0,level=2)
                self.assertEqual(b.include_chunk(b.ADMIN,row),iso in ('LVA','MDA','ALB','DZA','LAO','KHM'))
                self.assertTrue(b.include_chunk(b.ADMIN,dict(row,level=1)))
                self.assertTrue(b.include_chunk(b.PERIMETER,dict(row,level=0)))
                self.assertFalse(b.include_chunk(b.ADMIN,dict(row,level=1,lod=1)))

    def test_directed_duplicates_and_reappearance(self):
        raw = np.array([([1,2,3,4],-10,1),([3,4,1,2],-4,0),([1,2,3,4],1,3),
                        ([1,2,3,4],5,6),([5,5,5,5],0,1),([6,6,6,6],0,7)],b.RAW)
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
        self.assertTrue(b.paint_only(dict(paintOnly=True)))
        self.assertFalse(b.paint_only(dict(paintOnly=False)))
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

    def test_stored_query_t_and_page_integrity(self):
        with products.temporary_directory() as tmp:
            folder = Path(tmp)
            spool = b.Spool(folder)
            spool.add(np.array([[0,0,3,3],[3,3,0,0],[1,0,0,1]]),[(0,2)],'lines')
            spool.flush()
            (folder/'inputs.json').write_text(json.dumps(dict(counts=spool.stats)))
            out = folder/'output'
            b.compile_pages(folder,out,1)
            add_exterior(out,json.loads((out/'field.json').read_bytes()))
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
