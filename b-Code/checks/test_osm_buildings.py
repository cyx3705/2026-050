"""DATA-065. Exercise the actual PBF reader, ring assembly and coverage rasterizer."""
import json
import gzip
import sqlite3
import subprocess
from storage.field_sources import cache as products
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np
import osmium

from terrain.build_osm_buildings import boundaries, compile_tools, extract, package_detail, rasterize, stream_range, wsl
from storage.field_store import CHUNK, SCHEMA, detail_slots, hash_bytes, ingest


def fixture(path):
    nodes, ways = [], []

    def box(w,s,e,n,**tags):
        start = len(nodes)+1
        nodes.extend([(w,s),(w,n),(e,n),(e,s)])
        ways.append(([start,start+1,start+2,start+3,start], tags))
        return len(ways)

    shell = box(0,-.01,.01,0,building='yes')
    hole = box(.002,-.008,.008,-.002)
    box(.003,-.005,.005,-.003,building='house')
    box(.003,-.005,.005,-.003,building='yes')
    box(.004,-.005,.006,-.003,building='shed')
    box(.03,-.01,.04,0,building='no')
    box(.04,-.01,.05,0,**{'building:part':'yes'})
    box(.05,-.01,.06,0,building='yes',area='no')
    box(179.995,0,-179.995,.005,building='yes')
    box(-.002,59.999,.002,60.001,building='yes')
    with osmium.SimpleWriter(str(path)) as out:
        for i,p in enumerate(nodes,1):
            out.add_node(osmium.osm.mutable.Node(id=i,location=p))
        for i,(refs,tags) in enumerate(ways,1):
            out.add_way(osmium.osm.mutable.Way(id=i,nodes=refs,tags=tags))
        out.add_relation(osmium.osm.mutable.Relation(id=1,tags={'type':'multipolygon','building':'yes'},
                         members=[('w',shell,'outer'),('w',hole,'inner')]))


class Buildings(unittest.TestCase):
    def test_reject_invalid_fraction_even_with_matching_checksum(self):
        with products.temporary_directory() as directory, closing(sqlite3.connect(':memory:')) as db:
            db.executescript(SCHEMA)
            root = Path(directory)
            path = root/'tiles.bin'
            for value in (-.1, 1.01, np.nan, np.inf):
                raw = np.full(CHUNK//4,value,'<f4').tobytes()
                path.write_bytes(raw)
                meta = {'channels':['building'], 'sha256':{'0-0.bin':hash_bytes(raw)}}
                with self.assertRaisesRegex(ValueError,'Invalid building coverage'):
                    ingest(db,root,path,'建筑场/tiles.bin',raster=meta)

    def test_coverage(self):
        work = self.enterContext(products.temporary_directory())
        scratch = subprocess.check_output(['wsl.exe', '-e', 'wslpath', '-a', '-u', work],
                                          text=True, encoding='utf8').strip()
        if not scratch.startswith('/'):
            raise ValueError('Expected an absolute WSL work directory')
        compile_tools(scratch)
        with products.temporary_directory() as directory:
            path = Path(directory)/'fixture.osm.pbf'
            fixture(path)
            sections = boundaries(path)
            stream_range(path,0,sections[3],b'', ['wsl.exe','--cd',scratch,'-e','./index','-','nodes'])
            extract(path,scratch,sections)
        stats = json.loads(wsl(scratch,'cat','stats.json',capture_output=True).stdout)
        self.assertEqual((stats['simple'],stats['assembled'],stats['footprints']),(5,1,6))
        rasterize(scratch)

        def tile(row,col):
            raw=wsl(scratch,'cat','coverage/'+str(row*128+col),capture_output=True).stdout
            return np.frombuffer(raw,'<f4').reshape(256,256)
        with products.temporary_directory() as directory:
            dest=Path(directory)
            stats=package_detail(scratch,dest)
            index=json.loads((dest/'detail/index.json').read_bytes())
            self.assertEqual((index['grid']['width'],index['grid']['height']),(393216,196608))
            self.assertGreater(stats['nonzeroCells'],100)
            slots={k:path for k,path,_,_ in detail_slots(index,'detail/') if path}
            self.assertEqual(len(slots),stats['pages'])
            self.assertIn('3.2958984375-0-95',slots)
            self.assertIn('3.2958984375-383-95',slots)
            self.assertIn('13.18359375-64-32',slots)
            self.assertIn('39.55078125-16-8',slots)
            self.assertIn('79.1015625-16-8',slots)
            page=gzip.decompress((dest/slots['3.2958984375-192-96']).read_bytes())
            cells=np.frombuffer(page,'<f4').reshape(1024,1024)
            self.assertEqual(cells[0,0],1)
            self.assertEqual(cells[7,7],0)   # courtyard
            self.assertEqual(cells[4,4],1)   # structure inside courtyard
            self.assertAlmostEqual(cells[:12,:12].mean(),tile(32,64)[0,0],places=6)
        step=360/32768
        origin=tile(32,64)
        self.assertEqual(np.count_nonzero(origin),1)
        self.assertAlmostEqual(origin[0,0],(.01**2-.006**2+.003*.002)/step**2,places=6)
        for col,x in [(0,0),(127,255)]:
            self.assertAlmostEqual(tile(31,col)[-1,x],.005**2/step**2,places=6)
        # A high-latitude polygon crosses a tile seam. Integrate per-row spherical areas.
        y=np.arange(256)+10*256
        scale=step*np.diff(-np.sin(np.radians(90-np.arange(y[0],y[-1]+2)*step)))
        area=sum(float(t.sum(axis=1)@scale) for t in (tile(10,63),tile(10,64)))
        expected=.004*(np.sin(np.radians(60.001))-np.sin(np.radians(59.999)))
        self.assertAlmostEqual(area/expected,1,places=6)


if __name__ == '__main__':
    unittest.main()
