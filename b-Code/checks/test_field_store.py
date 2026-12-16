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

    def test_live(self):
        _,rasters,detail,spatial = layout(DATA)
        with closing(reader(DATA)) as db:
            for path in rasters:
                source=path.split('/')[0]+'/field.json'
                cells = list(window(db,source,'grid',32767,1024,2,1))
                self.assertEqual({r[0] for r in cells},{'127-4','0-4'})
                for _,name,pos,n,*_ in cells:
                    with (DATA/name).open('rb') as f:
                        f.seek(pos)
                        self.assertEqual(f.read(n),b''.join(chunks(db,DATA,stored(db,name),pos,pos+n)))
            for name in list(detail)[::257]:
                blob = detail_bytes(DATA/'人口场/detail',Path(name).name)
                self.assertEqual(hash_bytes(blob),stored(db,name))
            for row in spatial[::101]:
                self.assertEqual(db.execute('SELECT * FROM spatial WHERE source=? AND kind=? AND slot=?',
                                            row[:3]).fetchone(),row)


if __name__ == '__main__':
    unittest.main()
