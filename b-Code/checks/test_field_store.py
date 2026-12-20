"""DATA-057. Mutation, rollback, corruption, exact ranges and live affine placement."""
import sqlite3
import unittest
from pathlib import Path
from unittest.mock import patch
from storage import field_store
from tempfile import TemporaryDirectory
from contextlib import closing
from storage.field_sources import DATA, cache_path
from storage.field_store import (CHUNK, SCHEMA, chunks, hash_bytes, ingest, reader, stored,
                         layout, window, detail_bytes)


class Storage(unittest.TestCase):
    def test_split_divides_keeps_history_and_restores_after_interrupted_install(self):
        from storage.split_divides import prepare, install
        with TemporaryDirectory() as tmp:
            root, stage = Path(tmp)/'live', Path(tmp)/'split'
            root.mkdir()
            src = root/'input'
            both = b'x'*CHUNK
            with closing(sqlite3.connect(field_store.catalog(root))) as db, db:
                db.executescript(SCHEMA)
                db.execute("INSERT INTO active VALUES(1,'before')")
                for name in ['tiles.bin','field.json','global-divides.bin','global-divides.json']:
                    src.write_bytes(both+name.encode())
                    path = '高度场/'+name
                    obj = ingest(db,root,src,path)
                    db.execute("INSERT INTO files VALUES('before',?,?)", (path,obj))
                db.execute("INSERT INTO spatial VALUES(?,'tiles','0','高度场/global-divides.bin',0,24,-1,-1,1,1)", (obj,))
                src.write_bytes(b'old')
                previous = ingest(db,root,src,'高度场/global-divides.bin')
                db.execute("INSERT INTO files VALUES('historic','高度场/global-divides.bin',?)", (previous,))
            prepare(root,stage)
            old = (root/'高度场.pack').read_bytes()
            rename = Path.rename
            def interrupt(path, dest):
                if path.name == '分水岭场.pack':
                    raise OSError('interrupted')
                return rename(path, dest)
            with patch.object(Path,'rename',interrupt), self.assertRaisesRegex(OSError,'interrupted'):
                install(root,stage)
            self.assertEqual((root/'高度场.pack').read_bytes(),old)
            with closing(reader(root)) as db:
                self.assertEqual(db.execute('SELECT rev FROM active').fetchone(),('before',))
            prepare(root,Path(tmp)/'next')
            install(root,Path(tmp)/'next')
            with closing(reader(root)) as db:
                self.assertEqual(stored(db,'分水岭场/global-divides.json'),obj)
                with self.assertRaises(FileNotFoundError):
                    stored(db,'高度场/global-divides.json')
                self.assertEqual(db.execute('SELECT count(*) FROM blocks WHERE hash=?',(hash_bytes(both),)).fetchone(),(2,))
                self.assertEqual(next(window(db,'分水岭场/global-divides.json','tiles',16384,8192,1,1))[1],
                                 '分水岭场/global-divides.bin')
                self.assertEqual(next(window(db,'高度场/global-divides.json','tiles',16384,8192,1,1,'before'))[1],
                                 '高度场/global-divides.bin')
            out = Path(tmp)/'restored'
            field_store.restore(root,'historic','高度场/global-divides.bin',out)
            self.assertEqual(out.read_bytes(),b'old')
            misplaced = root/'高度场/global-divides.json'
            misplaced.parent.mkdir()
            misplaced.write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError,'分水岭场'):
                field_store.inventory(root)

    def test_historical_city_replacement_requires_both_files(self):
        with TemporaryDirectory() as tmp:
            stage=Path(tmp)/'stage'
            city=stage/'城市场'
            city.mkdir(parents=True)
            (city/'history-cities.json').write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError,'paired historical city'):
                field_store.sync(Path(tmp)/'catalogue',historical=stage)

    def test_split_polities_preserves_old_revisions_and_independent_blocks(self):
        from storage.field_sources import FieldPath
        from storage.region_storage import StoredAtlas, header
        import zlib
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/'combined'
            root.mkdir()
            source = root/'fixture'
            output = Path(tmp)/'split'
            shared = b'x'*CHUNK
            atlas = header({'records':[]})+b'baseline'
            with closing(sqlite3.connect(field_store.catalog(root))) as db,db:
                db.executescript(SCHEMA)
                db.execute("INSERT INTO active VALUES(1,'old')")
                for name in ('region-field.json','province-history.json','region-perimeters.json','history-regions.json'):
                    source.write_bytes(shared+name.encode())
                    path = '区域场/'+name
                    obj = ingest(db,root,source,path)
                    db.execute("INSERT INTO files VALUES('old',?,?)",(path,obj))
                db.execute("INSERT INTO spatial VALUES(?,'history','0','区域场/history-regions.json',0,1,0,0,1,1)",(obj,))
                db.executescript("""
                    CREATE TABLE history_blocks(id INTEGER PRIMARY KEY, hash BLOB, object TEXT);
                    CREATE TABLE history_versions(name TEXT, digest TEXT, size INTEGER);
                    CREATE TABLE history_pieces(name TEXT, start INTEGER, block INTEGER);
                """)
                source.write_bytes(zlib.compress(atlas))
                obj = ingest(db,root,source,'区域场/base')
                digest = hash_bytes(atlas)
                db.execute("INSERT INTO history_blocks VALUES(1,?,?)",(bytes.fromhex(digest),obj))
                db.execute("INSERT INTO history_versions VALUES('old.bin',?,?)",(digest,len(atlas)))
                db.execute("INSERT INTO history_pieces VALUES('old.bin',0,1)")
            field_store.split_polities(root,output)
            with closing(reader(output)) as db:
                self.assertEqual({r[0] for r in db.execute('SELECT path FROM active JOIN files USING(rev)')},
                    {'区域场/region-field.json','区域场/province-history.json','政权场/region-perimeters.json','政权场/history-regions.json'})
                self.assertEqual(db.execute('SELECT path FROM spatial').fetchone()[0],'政权场/history-regions.json')
                for prefix,rev in [('区域场','old'),('政权场',None)]:
                    name = prefix+'/history-regions.json'
                    spans = list(window(db,name,'history',0,0,32768,16384,rev))
                    self.assertEqual([row[1] for row in spans],[name])
                self.assertEqual(db.execute('SELECT count(*) FROM blocks WHERE hash=?',(hash_bytes(shared),)).fetchone()[0],2)
            with StoredAtlas(output/'政权场/old.bin') as stream:
                self.assertEqual(stream.read(),atlas)
            field_store.restore(output,'old','区域场/history-regions.json',root/'restored')
            self.assertEqual((root/'restored').read_bytes(),shared+b'history-regions.json')
            self.assertEqual(FieldPath(output/'区域场/province-history.json').read_bytes(),shared+b'province-history.json')
            self.assertFalse(FieldPath(output/'区域场/history-regions.json').exists())

    def test_incremental(self):
        with TemporaryDirectory() as tmp, closing(sqlite3.connect(':memory:')) as db:
            root = Path(tmp)
            db.executescript(SCHEMA)
            path = root/'tiles.bin'
            original = b'a'*CHUNK + b'b'*CHUNK + b'c'*19
            path.write_bytes(original)
            first = ingest(db,root,path,'高度场/tiles.bin')
            db.execute('INSERT INTO files VALUES(?,?,?)',('one','高度场/tiles.bin',first))
            db.commit()
            changed = original[:CHUNK]+b'd'+original[CHUNK+1:]
            swap = root/'new'
            swap.write_bytes(changed)
            swap.replace(path)
            second = ingest(db,root,path,'高度场/tiles.bin')
            db.execute('INSERT INTO files VALUES(?,?,?)',('two','高度场/tiles.bin',second))
            self.assertEqual(db.execute('SELECT COUNT(*) FROM blocks').fetchone()[0],4)
            self.assertEqual(b''.join(chunks(db,root,first)),original)
            self.assertEqual(b''.join(chunks(db,root,second)),changed)
            self.assertEqual(b''.join(chunks(db,root,second,CHUNK-3,CHUNK+3)),changed[CHUNK-3:CHUNK+3])
            self.assertEqual(second,ingest(db,root,path,'高度场/tiles.bin'))
            db.execute("UPDATE blocks SET pos=0")
            with self.assertRaises(ValueError):
                list(chunks(db,root,second))
            db.rollback()
            self.assertEqual(db.execute('SELECT COUNT(*) FROM blocks').fetchone()[0],3)
            self.assertEqual(hash_bytes(b''.join(chunks(db,root,first))),first)

    def test_packs_are_independent_even_for_identical_blocks(self):
        from storage.field_sources import FieldPath
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            source=root/'fixture'
            source.write_bytes(bytes(CHUNK)+b'hello')
            with closing(sqlite3.connect(field_store.catalog(root))) as db,db:
                db.executescript(SCHEMA)
                db.execute("INSERT INTO active VALUES(1,'first')")
                for layer in ('交通场','区域场'):
                    name=layer+'/test.bin'
                    obj=ingest(db,root,source,name)
                    db.execute("INSERT INTO files VALUES('first',?,?)",(name,obj))
                    self.assertEqual(obj,ingest(db,root,source,name))
                    self.assertEqual(field_store.pack_path(root,layer).stat().st_size,CHUNK+5)
                self.assertEqual(db.execute('SELECT count(*) FROM blocks').fetchone()[0],4)
            self.assertEqual({p.name for p in root.iterdir()}, {'fixture','catalog.sqlite','交通场.pack','区域场.pack'})
            field_store.pack_path(root,'区域场').unlink()
            self.assertEqual(FieldPath(root/'交通场/test.bin').read_bytes(),source.read_bytes())
            with self.assertRaises(FileNotFoundError):
                FieldPath(root/'区域场/test.bin').read_bytes()

    def test_reader_stays_on_last_verified_snapshot(self):
        with TemporaryDirectory() as tmp, patch.object(field_store,'FIELDS',['事件场']), \
                patch.object(field_store,'RANKS',{}), patch.object(field_store,'layout',return_value=({}, {}, {}, [])):
            root = Path(tmp)
            path = root/'事件场/sample.bin'
            path.parent.mkdir()
            path.write_bytes(b'first')
            one = field_store.sync(root)
            path.write_bytes(b'second')
            old_validate = field_store.validate
            def concurrent(db, folder, revision):
                with closing(reader(folder)) as other:
                    self.assertEqual(stored(other,'事件场/sample.bin'),hash_bytes(b'first'))
                old_validate(db,folder,revision)
            with patch.object(field_store,'validate',concurrent):
                two = field_store.sync(root)
            self.assertNotEqual(one,two)
            self.assertEqual(two,field_store.sync(root))
            path.write_bytes(b'unverified')
            with patch.object(field_store,'validate',side_effect=ValueError('corrupt')):
                with self.assertRaises(ValueError):
                    field_store.sync(root)
            with closing(reader(root)) as db:
                self.assertEqual(stored(db,'事件场/sample.bin'),hash_bytes(b'second'))
                self.assertEqual(stored(db,'事件场/sample.bin',one),hash_bytes(b'first'))

    def test_cache_policy(self):
        with self.assertRaises(ValueError):
            cache_path(root='relative')
        if __import__('os').name=='nt':
            with self.assertRaises(ValueError):
                cache_path(root='C:/forbidden')

    def test_water_generators(self):
        import json
        from storage.field_sources import FieldPath
        from storage.field_store import inventory
        with TemporaryDirectory() as tmp:
            misplaced = Path(tmp)/'内水场/exterior.bin'
            misplaced.parent.mkdir()
            misplaced.write_bytes(b'wrong generator')
            with self.assertRaisesRegex(ValueError, '边界场/exterior.bin'):
                inventory(tmp)
        root = FieldPath(DATA)
        with closing(reader(root)) as db:
            current = dict(db.execute('SELECT path,object FROM files JOIN active USING(rev)'))
            self.assertEqual([p for p in current if p.endswith('/exterior.bin')],['边界场/exterior.bin'])
            for layer,channel in [('内水场','river-coverage')]:
                info = json.loads((root/layer/'field.json').read_bytes())
                self.assertEqual(info['channels'],[channel])
                self.assertEqual((root/layer/'tiles.bin').stat().st_size,8192*CHUNK)
            paths={'边界场/field.json','边界场/edges.bin','边界场/exterior.bin'}
            self.assertEqual({p for p in current if p.startswith('边界场/')},paths)
            meta = json.loads((root/'边界场/field.json').read_bytes())
            self.assertEqual(meta['exterior']['sha256'],current['边界场/exterior.bin'])
            desc = json.loads((root/'内水场/water-lines.json').read_bytes())['waterField']
            self.assertEqual(set(desc['assets']),{'water-lines.bin','water-lakes.bin','water-ranks.bin','water-lake-ranks.bin','field.json'})
            self.assertEqual(desc['raster']['channels'],['river-coverage'])
            for name in ('water-lines.bin','water-lakes.bin','water-ranks.bin','water-lake-ranks.bin'):
                self.assertEqual(desc['assets'][name]['sha256'],current['内水场/'+name])

    def test_live(self):
        _,rasters,detail,spatial = layout(DATA)
        with closing(reader(DATA)) as db:
            for path in rasters:
                source=path.rsplit('/',1)[0]+'/field.json'
                cells = list(window(db,source,'grid',32767,1024,2,1))
                self.assertEqual({r[0] for r in cells},{'127-4','0-4'})
                for _,name,pos,n,*_ in cells:
                    with (DATA/name).open('rb') as f:
                        f.seek(pos)
                        self.assertEqual(f.read(n),b''.join(chunks(db,DATA,stored(db,name),pos,pos+n)))
            for name in list(detail)[::257]:
                blob = detail_bytes(DATA/Path(name).parent,Path(name).name)
                self.assertEqual(hash_bytes(blob),stored(db,name))
            for row in spatial[::101]:
                self.assertEqual(db.execute('SELECT * FROM spatial WHERE source=? AND kind=? AND slot=?',
                                            row[:3]).fetchone(),row)


if __name__ == '__main__':
    unittest.main()
