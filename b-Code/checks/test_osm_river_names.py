"""DATA-012-RIVER-001: exercise a miniature Planet, cross-tile order, and name provenance."""
from contextlib import closing
from pathlib import Path
import sqlite3
from storage.field_sources import cache as products
import numpy as np
from water.osm_water_source import extract
from water.osm_river_names import compile_names
from water.osm_river_segments import align
from water.water_vector_tiles import RADIUS, write_tiled_binaries

from water import build_osm_river_names as builder

XML = """<osm version="0.6" generator="Nomos">
<node id="1" lat="1" lon="4"/><node id="2" lat="2" lon="4.8"/><node id="3" lat="1" lon="6"/>
<way id="10"><nd ref="1"/><nd ref="2"/><nd ref="3"/><tag k="waterway" v="river"/>
<tag k="name" v="Río"/><tag k="name:en" v="River"/></way>
<way id="11"><nd ref="1"/><nd ref="2"/><tag k="waterway" v="river"/></way>
<way id="12"><nd ref="1"/><nd ref="2"/><tag k="waterway" v="river"/></way>
<way id="13"><nd ref="1"/><nd ref="2"/><tag k="waterway" v="river"/></way>
<way id="14"><nd ref="2"/><nd ref="3"/><tag k="waterway" v="canal"/><tag k="loc_name" v="Local"/></way>
<way id="15"><nd ref="1"/><nd ref="2"/><tag k="waterway" v="stream"/></way>
<relation id="20"><member type="way" ref="10" role=""/><member type="way" ref="11" role="main_stream"/>
<member type="way" ref="12" role="tributary"/><member type="way" ref="13" role=""/>
<tag k="type" v="waterway"/><tag k="name" v="Main"/></relation>
<relation id="21"><member type="way" ref="13" role="main_stream"/><tag k="type" v="waterway"/>
<tag k="waterway" v="river"/><tag k="name" v="Other"/></relation>
</osm>"""


def main():
    with products.temporary_directory(staging=True) as tmp:
        folder = Path(tmp)
        source = folder / 'source.osm'
        source.write_text(XML, encoding='utf8')
        ways, nodes = extract(source, folder / 'cache')
        db_path = folder / 'names.sqlite'
        compile_names(ways, db_path)
        a, b, c = [(RADIUS*np.radians(x), RADIUS*np.arcsinh(np.tan(np.radians(y))))
                   for x, y in [(4,1), (4.8,2), (6,1)]]
        shore = [*a,*b,0,0]
        ab, bc = [*a,*b,12,12], [*b,*c,12,12]
        payload = folder / 'water-lines.bin'
        detail, overview = write_tiled_binaries(payload, [
            (5,{(18,36):np.array([shore,ab,ab,ab,ab]), (18,37):np.array([bc,bc])}),
            (10,{(9,18):np.array([shore,ab,bc])})], [0,2], [1,3])
        meta = dict(version=3, tiles=detail, overviewTiles=overview,
                    parameters=dict(includeStreams=False, stepDegrees=5, riverToleranceMetres=50),
                    counts=dict(river=6,riverWays=dict(river=4,canal=1)))
        with closing(sqlite3.connect(db_path)) as db:
            assert db.execute("SELECT id,name,name_source,name_relation FROM ways ORDER BY id").fetchall() == [
                (10,'Río','name',None), (11,'Main','relation',20), (12,None,None,None),
                (13,None,None,None), (14,'Local','loc_name',None)]
            assert align(ways, nodes, folder, meta, db) == (6,2)
            assert db.execute("SELECT * FROM runs WHERE way_id=10 ORDER BY overview,seq").fetchall() == [
                (1,1,10,0,0),(5,1,10,1,0),(8,2,10,0,1)]
            assert builder.validate(db, meta)['river']['named'] == 2
            from water.river_imprint import sheets, Lettering, RECORD, HEADER, baseline
            from io import BytesIO
            from PIL import Image
            np.full(10, 500000, dtype='<f4').tofile(folder/'water-ranks.bin')
            pages=sheets(meta,db,folder)
            fine=[p for t in detail for p in pages[t['offset']]]
            assert fine and all(p[-1] in ('Main','Río') for p in fine)
            assert sorted(p for p in fine if p[0]>=256)==sorted(pages[overview[0]['offset']])
            with closing(Lettering()) as text:
                bend=baseline([complex(i*500, i*i*30) for i in range(13)], 2000)
                page=text.page([(32,bend,'Río')], (0,0))
                assert HEADER.unpack_from(page)==(b'RIM2',1,12)
                records=list(RECORD.iter_unpack(page[12:12+12*RECORD.size]))
                assert len({r[5] for r in records})>2 and abs(records[6][4])<.001
                assert all(a[2:4]==b[:2] and int(a[5])//4096==int(b[5])%4096
                           for a,b in zip(records,records[1:]))
                with Image.open(BytesIO(page[12+12*RECORD.size:])) as image:
                    assert image.getbbox() and image.mode=='RGBA'
            db.execute("DROP TABLE runs")
            bad = np.fromfile(payload, '<f4')
            bad[6] += 1
            bad.tofile(payload)
            try:
                align(ways, nodes, folder, meta, db)
            except ValueError as exc:
                assert 'Endpoint mismatch' in str(exc)
            else:
                raise AssertionError('Accepted incorrect geometry')
    print("DATA-012-RIVER-001 passed")


if __name__ == '__main__':
    main()
