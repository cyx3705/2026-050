"""DATA-057. Mutation, rollback, corruption, exact ranges and live affine placement."""
import sqlite3
import unittest
from pathlib import Path
from unittest.mock import patch
from storage import field_store
from contextlib import closing
from storage.field_sources import DATA, cache as products, stage_root
from storage.field_store import (CHUNK, SCHEMA, chunks, hash_bytes, ingest, reader, stored,
                         layout, window, detail_bytes)


class Storage(unittest.TestCase):
    def test_polity_projection_identity(self):
        from storage.point_names import polity_projection
        legacy = dict(version=1,plan='pointPolities',inputs={'key':'digest'})
        legacy['history'] = dict(composition='pointPolities',records=[])
        current = dict(legacy,plan='polities',history=dict(composition='polities',records=[]))
        self.assertEqual(polity_projection(legacy),current)
        self.assertEqual(legacy['plan'],'pointPolities')
        self.assertEqual(polity_projection(current),current)
        for invalid in (dict(legacy,version=2),dict(legacy,plan='provinces')):
            with self.assertRaises(ValueError):
                polity_projection(invalid)

    def test_point_projection_migration(self):
        import json
        import os
        from storage import migrate_point_names, point_projection as migration, pack_gc
        from storage.point_cache import store_cache
        from storage.field_sources import FieldPath
        old, new = field_store.LEGACY_POINT_PREFIX, field_store.POINT_PREFIX
        self.assertNotIn(field_store.POINT_FIELD,field_store.FIELDS)
        with self.assertRaisesRegex(ValueError,'Ambiguous'):
            field_store.logical_keys({old+'units.bin':'a',new+'units.bin':'b'})
        with products.temporary_directory() as tmp, patch.dict(os.environ,NOMOS_GRID_CACHE=str(Path(tmp)/'cache')):
            root = Path(tmp)/'live'
            root.mkdir()
            parent = hash_bytes(b'legacy')
            stage = products.workspace(root)/'projection'
            stage.parent.mkdir(parents=True,exist_ok=True)
            src = Path(tmp)/'input'
            with products.job_lease('test-projection'):
                with closing(sqlite3.connect(root/'catalog.sqlite')) as db,db:
                    db.executescript(SCHEMA)
                    db.execute('INSERT INTO revisions VALUES(?,NULL,1,?)',(parent,'{}'))
                    db.execute('INSERT INTO active VALUES(1,?)',(parent,))
                    src.write_bytes(b'x'*(CHUNK+32))
                    obj = store_cache(db,src)
                    src.write_bytes(json.dumps(dict(version=1,plan='pointPolities',history=dict(recordCount=0,records=[]),
                        inputs={old+'units.bin':obj})).encode())
                    plan = store_cache(db,src)
                    src.write_bytes(json.dumps(dict(version=2,regions=old+'composition.json',count=0)).encode())
                    index = ingest(db,root,src,migration.INDEX)
                    db.executemany('INSERT INTO files VALUES(?,?,?)',[(parent,old+'composition.json',plan),
                        (parent,old+'units.bin',obj),(parent,migration.INDEX,index)])
                    db.execute("INSERT INTO spatial VALUES(?,'fixture','0',?,0,1,0,0,1,1)",(plan,old+'units.bin'))
                before = pack_gc.state(root)
                identity = products.point_object(obj).stat().st_ino
                migration.prepare(root,stage,parent)
                self.assertEqual(pack_gc.state(root),before)
                for folder in (root,stage):
                    self.assertEqual((FieldPath(folder)/(new+'units.bin')).read_bytes(),b'x'*(CHUNK+32))
                migrate_point_names.activate(root,stage,projection=True)
                self.assertEqual(products.point_object(obj).stat().st_ino,identity)
                self.assertFalse((root/'内点政权场.pack').exists())
                with closing(reader(root)) as db:
                    self.assertEqual(stored(db,new+'units.bin',parent),obj)
                    self.assertEqual(stored(db,new+'units.bin'),obj)
                    self.assertEqual(db.execute('SELECT path FROM spatial').fetchone(),(new+'units.bin',))
                    self.assertFalse(db.execute('SELECT 1 FROM files JOIN active USING(rev) WHERE path GLOB ?',
                                                (old+'*',)).fetchone())
                    self.assertEqual(json.loads((FieldPath(root)/migration.INDEX).read_bytes())['regions'],
                                     new+'composition.json')

    def test_job_promotion_stays_inside_activation_rollback(self):
        import json
        import os
        from storage import migrate_point_names as migration, pack_gc
        for fail in (True,False):
            with self.subTest(fail=fail), products.temporary_directory() as tmp, \
                    patch.dict(os.environ,NOMOS_GRID_CACHE=str(Path(tmp)/'cache')):
                root = Path(tmp)/'live'
                stage = products.workspace(root)/'job'
                parent, rev = hash_bytes(b'original'), hash_bytes(b'compiled')
                for folder,version in ((root,parent),(stage,rev)):
                    folder.mkdir(parents=True)
                    with closing(sqlite3.connect(folder/'catalog.sqlite')) as db,db:
                        db.execute('CREATE TABLE active(rev)')
                        db.execute('INSERT INTO active VALUES(?)',(version,))
                    for name in migration.POINTS:
                        (folder/(name+'.pack')).write_bytes(version.encode())
                before = pack_gc.state(root)
                with products.job_lease('test'):
                    products.finish_job(root,stage,source=before,candidate=pack_gc.state(stage),
                                        parent=parent,rev=rev)
                    if fail:
                        with patch.object(migration.shutil,'copyfileobj',side_effect=lambda src,dst,_:
                                dst.write(b'bad' if src.name.endswith('.pack') else src.read())):
                            with self.assertRaisesRegex(ValueError,'checksum mismatch'):
                                migration.activate(root,stage)
                        self.assertEqual(pack_gc.state(root),before)
                        self.assertEqual(products.finished_job(root,stage)['status'],'finished')
                    else:
                        migration.activate(root,stage)
                        self.assertEqual(pack_gc.offline(root),rev)
                        receipt = json.loads((stage/'verified.json').read_bytes())
                        self.assertEqual(receipt['status'],'promoted')
                        for name,digest in receipt['digests'].items():
                            self.assertEqual(field_store.filehash(root/name),digest)

    def test_mixed_blocks_keep_offsets_and_detect_corruption(self):
        from os import urandom
        with products.temporary_directory() as tmp:
            root=Path(tmp)
            raw=bytes(CHUNK)+urandom(CHUNK)+b'abc'*500
            source=root/'fixture'
            source.write_bytes(raw)
            with closing(sqlite3.connect(field_store.catalog(root))) as db,db:
                db.executescript(SCHEMA)
                for layer in field_store.FIELDS:
                    obj=ingest(db,root,source,layer+'/test.bin')
                    self.assertEqual(obj,hash_bytes(raw))
                    sizes=[r[0] for r in db.execute('SELECT size FROM blocks WHERE layer=? ORDER BY pos',(layer,))]
                    self.assertLess(sizes[0],CHUNK)
                    self.assertEqual(sizes[1],CHUNK)
                    self.assertLess(sizes[2],1500)
                    for a,b in [(CHUNK-3,CHUNK+7),(0,len(raw)),(2*CHUNK-17,len(raw)-1)]:
                        self.assertEqual(b''.join(chunks(db,root,obj,a,b,layer=layer)),raw[a:b])
                    with field_store.pack_path(root,layer).open('r+b') as stream:
                        stream.write(b'bad!')
                    with self.assertRaises(ValueError):
                        list(chunks(db,root,obj,0,1,layer=layer))
                    self.assertEqual(b''.join(chunks(db,root,obj,CHUNK,CHUNK+9,layer=layer)),raw[CHUNK:CHUNK+9])

    def test_collection_preserves_shared_blocks_and_supports_rollback(self):
        from storage import pack_gc as gc
        from storage.field_store import catalog
        with products.temporary_directory() as temp, patch.object(field_store,'FIELDS',('事件场',)), \
                patch.object(field_store,'layout',return_value=({}, {}, {}, [])), patch.object(field_store,'RANKS',{}):
            root, stage = Path(temp).resolve()/'live', Path(temp).resolve()/'stage'
            root.mkdir()
            pack = root/'事件场.pack'
            src = root/'sample'
            payload = b'x'*CHUNK
            with closing(sqlite3.connect(catalog(root))) as db, db:
                db.executescript(SCHEMA)
                db.execute('PRAGMA journal_mode=WAL')
                for rev in ('old','new'):
                    src.write_bytes(payload+rev.encode())
                    obj=ingest(db,root,src,'事件场/a')
                    db.execute('INSERT INTO files VALUES(?,?,?)',(rev,'事件场/a',obj))
                    db.execute('INSERT INTO files VALUES(?,?,?)',(rev,'事件场/b',obj))
                db.execute("INSERT INTO active VALUES(1,'new')")
            with pack.open('ab') as out:
                out.write(b'uncommitted')
            before=pack.read_bytes()
            gc.prepare(root,stage)
            self.assertEqual(pack.read_bytes(),before)
            rename=Path.rename
            def interrupted(path,target):
                if path==catalog(stage):
                    raise OSError('interrupted')
                return rename(path,target)
            with patch.object(Path,'rename',interrupted), self.assertRaisesRegex(OSError,'interrupted'):
                gc.install(root,stage)
            self.assertEqual(pack.read_bytes(),before)
            gc.install(root,stage)
            compact = field_store.encode_block(payload)+b'new'
            self.assertEqual(pack.read_bytes(),compact)
            gc.install(root,stage,rollback=True)
            self.assertEqual(pack.read_bytes(),before)
            with closing(reader(root)) as db:
                self.assertEqual(stored(db,'事件场/a','old'),hash_bytes(payload+b'old'))
            gc.automatic(root)
            self.assertEqual(pack.read_bytes(),compact)
            clean=gc.state(root)
            gc.automatic(root)
            self.assertEqual(gc.state(root),clean)

    def test_timeline_half_open_epochs(self):
        from storage.pack_gc import select_pages
        def page(a,b,offset=0):
            return dict(start=a,end=b,offset=offset,size=1)
        old=page(-30000,-25567)
        replaced=page(-25567,10958,1)
        modern=page(-25567,10958)
        self.assertEqual(select_pages(dict(pages=[old,replaced]),dict(pages=[modern])),
                         [(0,old),(1,modern)])
        with self.assertRaisesRegex(ValueError,'Mixed'):
            select_pages(dict(pages=[page(-30000,0)]),dict(pages=[modern]))

    def test_split_divides_keeps_history_and_restores_after_interrupted_install(self):
        from storage.split_divides import prepare, install
        with products.temporary_directory() as tmp:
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
        with products.temporary_directory(staging=True) as tmp:
            stage=Path(tmp)/'stage'
            city=stage/'城市场'
            city.mkdir(parents=True)
            (city/'history-cities.json').write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError,'paired historical city'):
                field_store.sync(Path(tmp)/'catalogue',historical=stage)

    def test_administrative_imprint_requires_two_complete_layers(self):
        from storage.admin_imprint import FILES
        with products.temporary_directory(staging=True) as tmp:
            stage = Path(tmp)/'stage'
            for name in FILES[:-1]:
                (stage/name).parent.mkdir(parents=True,exist_ok=True)
                (stage/name).write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError,'isolated province and polity'):
                field_store.sync(Path(tmp)/'catalogue',admin_imprint=stage)
            (stage/FILES[-1]).write_bytes(b'{}')
            (stage/'省份归属场'/'points.json').write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError,'isolated province and polity'):
                field_store.sync(Path(tmp)/'catalogue',admin_imprint=stage)

    def test_topology_reader_and_reproduction_use_the_same_logical_bytes(self):
        from hashlib import sha256
        from regions.compile_topology import topology_digest
        with products.temporary_directory(staging=True) as tmp:
            parent, active = Path(tmp)/('a'*64), Path(tmp)/('b'*64)
            parent.mkdir()
            active.mkdir()
            tail = active/'topology.bin'
            def reproduce(requires=(parent.name,)):
                with patch.object(products,'asset',return_value=parent):
                    return topology_digest(tail,'region-units-v1',requires)
            tail.write_bytes(b'footer')
            self.assertEqual(reproduce(),sha256(b'footer').hexdigest())
            origin = parent/tail.name
            origin.write_bytes(b'prefix-old-footer')
            refs = active/'ranges.txt'
            refs.write_text('6 '+parent.name+'\n',encoding='ascii')
            with self.assertRaisesRegex(ValueError,'Unregistered'):
                reproduce(())
            expected = sha256(b'prefixfooter').hexdigest()
            self.assertEqual(reproduce(),expected)
            origin.write_bytes(b'PREFIX-old-footer')
            self.assertNotEqual(reproduce(),expected)
            origin.write_bytes(b'short')
            with self.assertRaisesRegex(ValueError,'segment'):
                reproduce()
            refs.write_text('6 '+'z'*64+'\n',encoding='ascii')
            with self.assertRaisesRegex(ValueError,'origin'):
                reproduce()

    def test_retired_partition_rejects_the_entire_historical_batch(self):
        with products.temporary_directory(staging=True) as tmp:
            stage, live = Path(tmp)/'stage', Path(tmp)/'catalogue'
            retired = stage/'政权分区场'
            retired.mkdir(parents=True)
            active = '省份归属场/province-history-CAN.json'
            (stage/active).parent.mkdir()
            (stage/active).write_bytes(b'{}')
            self.assertEqual(set(field_store.inventory(stage)), {active})
            (retired/'polity-subdivision-CAN.json').write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError,'Retired polity partition'):
                field_store.sync(live,historical=stage)
            self.assertFalse(field_store.catalog(live).exists())
            self.assertEqual((stage/active).read_bytes(),b'{}')
            (live/'政权分区场').mkdir()
            with self.assertRaisesRegex(ValueError,'Loose field'):
                field_store.check_pack_only(live)

    def test_retired_partition_pack_remains_readable_only_as_an_archive(self):
        from io import BytesIO
        with products.temporary_directory(staging=True) as tmp, closing(sqlite3.connect(':memory:')) as db:
            root, layer = Path(tmp), '政权分区场'
            self.assertNotIn(layer, field_store.FIELDS)
            db.executescript(SCHEMA)
            with field_store.pack_path(root,layer).open('xb') as f:
                obj=field_store.write_blocks(db,f,BytesIO(b'archived'))
            with self.assertRaisesRegex(ValueError,'Retired polity pack'):
                field_store.check_pack_only(root)
            with self.assertRaisesRegex(ValueError,'Retired polity partition'):
                field_store.inventory(root)
            self.assertEqual(b''.join(chunks(db,root,obj,layer=layer)),b'archived')

    def test_retired_region_pack_is_not_an_input(self):
        self.assertNotIn('区域场', field_store.FIELDS)
        with self.assertRaises(ValueError):
            field_store.pack_path(DATA, '区域场')
        with closing(reader(DATA)) as db:
            names = {p for p, in db.execute('SELECT path FROM files JOIN active USING(rev)')}
            self.assertFalse(any(p.startswith(('区域场/', '政权场/')) for p in names))
            for name in ('内点政权场/composition.json', '省份归属场/province-history.json',
                         '省份归属场/province-history-CAN.json', '省份归属场/province-history-BNA.json',
                         '内点政权场/history-state-changes.json', '事件场/treaty-history-CAN.json',
                         '事件场/westward-parcels.json'):
                self.assertEqual(hash_bytes((DATA/name).read_bytes()), stored(db, name))

    def test_source_payloads_and_offline_residents(self):
        import json
        from storage.compile_display import URBAN, build
        with closing(reader(DATA)) as db:
            paths = dict(db.execute('SELECT path,object FROM files JOIN active USING(rev)'))
            self.assertTrue(field_store.DERIVED.isdisjoint(paths))
            info = json.loads((DATA/'城市场/urban-2025.json').read_bytes())
            self.assertEqual(info['sha256'], paths['城市场/urban-2025.bin'])
            self.assertEqual((DATA/'城市场/urban-2025.bin').stat().st_size, 4*info['count'])
            self.assertFalse(any(row['file'].startswith(('人口场/', '人口密度场/')) for row in info['sources']))
            build(db, URBAN, True)

    def test_incremental(self):
        with products.temporary_directory() as tmp, closing(sqlite3.connect(':memory:')) as db:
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
        with products.temporary_directory() as tmp:
            root=Path(tmp)
            source=root/'fixture'
            source.write_bytes(bytes(CHUNK)+b'hello')
            with closing(sqlite3.connect(field_store.catalog(root))) as db,db:
                db.executescript(SCHEMA)
                db.execute("INSERT INTO active VALUES(1,'first')")
                for layer in ('交通场','省份归属场'):
                    name=layer+'/test.bin'
                    obj=ingest(db,root,source,name)
                    db.execute("INSERT INTO files VALUES('first',?,?)",(name,obj))
                    self.assertEqual(obj,ingest(db,root,source,name))
                    # Account for every physical byte and independently verify the logical payload.
                    size, = db.execute('SELECT sum(size) FROM blocks WHERE layer=?',(layer,)).fetchone()
                    self.assertEqual(field_store.pack_path(root,layer).stat().st_size, size)
                    self.assertEqual(b''.join(chunks(db,root,obj,layer=layer)),source.read_bytes())
                self.assertEqual(db.execute('SELECT count(*) FROM blocks').fetchone()[0],4)
            self.assertEqual({p.name for p in root.iterdir()}, {'fixture','catalog.sqlite','交通场.pack','省份归属场.pack'})
            field_store.pack_path(root,'省份归属场').unlink()
            self.assertEqual(FieldPath(root/'交通场/test.bin').read_bytes(),source.read_bytes())
            with self.assertRaises(FileNotFoundError):
                FieldPath(root/'省份归属场/test.bin').read_bytes()

    def test_reader_stays_on_last_verified_snapshot(self):
        with products.temporary_directory() as tmp, patch.object(field_store,'FIELDS',['事件场']), \
                patch.object(field_store,'RANKS',{}), patch.object(field_store,'layout',return_value=({}, {}, {}, [])):
            root = Path(tmp)
            stage = self.enterContext(products.temporary_directory())
            self.enterContext(patch.dict('os.environ', NOMOS_GRID_CACHE=stage))
            path = stage_root(root)/'事件场/sample.bin'
            path.parent.mkdir()
            path.write_bytes(b'first')
            one = field_store.sync(root)
            from storage.field_sources import FieldPath
            self.assertFalse((root/'事件场').exists())
            path.write_bytes(b'second')
            self.assertEqual(path.read_bytes(),b'second')
            self.assertEqual((FieldPath(root)/'事件场/sample.bin').read_bytes(),b'first')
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

    def test_city_and_event_writers_use_the_same_staging_root(self):
        from storage.field_sources import BUILD
        from history import prepare_historical_cities as cities
        from north_america import build_westward_events as events
        from demographics import build_osm_cities as osm
        for target, key in (
            (cities.OUT_BIN, '城市场/history-cities.bin'),
            (cities.OUT_JSON, '城市场/history-cities.json'),
            (osm.OUT_BIN, '城市场/minor-cities.bin'),
            (osm.OUT_META, '城市场/minor-cities.meta.json'),
            (events.FIELD, '事件场/historical-events.json'),
            (events.PARCEL_FIELD, '事件场/westward-parcels.json'),
        ):
            self.assertTrue(target.staged)
            self.assertEqual(target, BUILD/key)
            self.assertFalse(target.resolve().is_relative_to(Path(DATA).resolve()))
        self.assertTrue(osm.CITIES_PBF.is_relative_to(BUILD))

    def test_pack_only_gate(self):
        from storage.field_sources import BuildPath, FieldPath
        with products.temporary_directory() as tmp, products.temporary_directory() as cache, \
                patch.dict('os.environ',NOMOS_GRID_CACHE=cache):
            root=Path(tmp)
            name='事件场/historical-events.json'
            source=root/'source'
            source.write_bytes(b'packed')
            with closing(sqlite3.connect(root/'catalog.sqlite')) as db,db:
                db.executescript(SCHEMA)
                obj=ingest(db,root,source,name)
                db.execute("INSERT INTO files VALUES('test',?,?)",(name,obj))
                db.execute("INSERT INTO active VALUES(1,'test')")
            stage=stage_root(root)
            self.assertEqual(stage.drive.upper(),'F:')
            self.assertNotEqual(stage,stage_root(root/'other'))
            self.assertEqual((stage/name).read_bytes(),b'packed')
            (stage/name).parent.mkdir()
            (stage/name).write_bytes(b'pending')
            self.assertEqual((stage/name).read_bytes(),b'pending')
            self.assertEqual((FieldPath(root)/name).read_bytes(),b'packed')
            self.assertEqual(set(field_store.inventory(stage)),{name})
            field_store.check_pack_only(root)
            (root/'事件场').mkdir()
            (root/name).write_bytes(b'old mirror')
            self.assertEqual((BuildPath(root)/name).read_bytes(),b'packed')
            with self.assertRaises(PermissionError):
                (BuildPath(root)/name).write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError,'Loose field'):
                field_store.sync(root)
            for field in field_store.FIELDS:
                folder=root/field
                if folder.name=='事件场':
                    (root/name).unlink()
                else:
                    folder.mkdir()
                with self.assertRaisesRegex(ValueError,'Loose field'):
                    field_store.check_pack_only(root)
                folder.rmdir()
            mirror=root/'historical-events.json'
            mirror.write_bytes(b'packed')
            with self.assertRaisesRegex(ValueError,'Loose field object'):
                field_store.check_pack_only(root)
            mirror.unlink()
            (root/'源数据').mkdir()
            (root/'源数据/historical-events.json').write_bytes(b'original archive')
            field_store.check_pack_only(root)
            with self.assertRaises(ValueError):
                field_store.sync(root, historical=root/'源数据')
            with self.assertRaises(ValueError):
                stage/'..'/'escape'

    def test_cache_policy(self):
        with self.assertRaises(ValueError):
            products.require_staging('relative')
        if __import__('os').name=='nt':
            with self.assertRaises(ValueError):
                products.require_staging('C:/forbidden')
            with patch.dict('os.environ', NOMOS_GRID_CACHE='C:/forbidden'):
                with self.assertRaises(ValueError):
                    products.asset('display.tiles', 'global')
            with patch.dict('os.environ', NOMOS_GRID_CACHE=''):
                self.assertEqual(products.asset('display.tiles').drive.upper(), 'F:')
                with patch.object(Path, 'resolve', return_value=Path('C:/redirect')):
                    with self.assertRaisesRegex(ValueError, 'F:'):
                        products.asset('display.tiles')
        check_cache_location = products.check_data
        with products.temporary_directory() as tmp:
            check_cache_location(Path(tmp))
            (Path(tmp)/'display-v3').mkdir()
            with self.assertRaisesRegex(ValueError, 'forbidden'):
                check_cache_location(Path(tmp))

    def test_point_cache_is_external(self):
        from storage.point_cache import check_external
        from storage.field_store import ingest, physical_layer
        point_cache = products.point_object
        import os
        if os.name != 'nt' or not Path('F:/').is_dir():
            self.skipTest('F: is required')
        with self.assertRaises(ValueError):
            products.require_workspace('C:/not-cache')
        with products.temporary_directory() as tmp, patch.dict(os.environ,NOMOS_GRID_CACHE=tmp):
            root=Path(tmp)/'sources'
            root.mkdir()
            name='内点政权场/units.bin'
            raw=b'v'*(CHUNK+93)
            src=Path(tmp)/'compiled'
            src.write_bytes(raw)
            with closing(sqlite3.connect(':memory:')) as db:
                db.executescript(SCHEMA)
                obj=ingest(db,root,src,name)
                db.execute("INSERT INTO files VALUES('rev',?,?)",(name,obj))
                self.assertFalse((root/'省份归属场.pack').exists())
                self.assertEqual(check_external(db),1)
                layer=physical_layer(db,name)
                self.assertEqual(b''.join(chunks(db,root,obj,CHUNK-8,CHUNK+8,layer=layer)),b'v'*16)
                self.assertRaises(ValueError, point_cache, '../invalid')
                point_cache(obj).write_bytes(b'broken')
                self.assertRaises(ValueError,check_external,db)
                self.assertRaises(ValueError,ingest,db,root,src,name)
                db.execute("INSERT INTO blocks VALUES('省份归属场',?,1,0)",(obj,))
                point_cache(obj).write_bytes(raw)
                self.assertRaises(ValueError,check_external,db)

    def test_water_generators(self):
        import json
        from storage.field_sources import FieldPath
        from storage.field_store import inventory
        with products.temporary_directory() as tmp:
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
            from storage.point_names import check_names, check_calendar
            check_calendar(root)
            self.assertFalse(any(k.startswith(('政权属性场/','控制等级场/')) for k in current))
            from storage.political_assets import join_atlas, join_frontiers, territory_index, TERRITORIES
            def read(path):
                return json.loads((root/path).read_bytes())
            from storage.political_assets import check_levels
            self.assertNotIn('政权归属场/records.json',current)
            check_levels(current,read,root/'政权归属场/points.bin')
            self.assertTrue(join_atlas(read)['states'])
            self.assertEqual({f['kind'] for f in join_frontiers(read)['features']},{'dispute','boundary'})
            self.assertEqual((root/TERRITORIES).read_bytes(),territory_index(read('政权归属场/points.json')))
            check_names(lambda path:json.loads((root/path).read_bytes()))
            paths={'边界场/field.json','边界场/arcs.bin','边界场/edges.bin','边界场/exterior.bin','边界场/westward-frontiers.json'}
            self.assertEqual({p for p in current if p.startswith('边界场/')},paths)
            meta = json.loads((root/'边界场/field.json').read_bytes())
            self.assertEqual(meta['sha256'],current['边界场/edges.bin'])
            for layer in ('省份归属场','政权归属场'):
                points=json.loads((root/layer/'points.json').read_bytes())
                self.assertNotIn('historicalBoundary',points)
                self.assertEqual(points['boundary'],dict(edges=meta['sha256'],exterior=current['边界场/exterior.bin']))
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
                stored_row=db.execute('SELECT * FROM spatial WHERE source=? AND kind=? AND slot=?',
                                      row[:3]).fetchone()
                self.assertEqual((*stored_row[:3],field_store.logical_key(stored_row[3]),*stored_row[4:]),row)


if __name__ == '__main__':
    unittest.main()
