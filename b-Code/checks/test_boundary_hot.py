"""NOMOS-BOUNDARY-HOT-002. Exercise two successive releases on a private catalog."""
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase,main
from unittest.mock import patch
import io,sqlite3

import numpy as np
import shapely as sh
from storage import boundary_projection as bp, boundary_modern as modern, boundary_grades as bg
from storage import field_store as fs, boundary_publish as pub, boundary_ranges as br
from storage.field_sources import cache
from nomos_fields import FieldPath,physical_ranges


class Hot(TestCase):
    def test_projected_source_gate(self):
        """NOMOS-BOUNDARY-HOT-008. Keep both old receipts and shared pages honest."""
        import struct
        from storage import boundary_links as bl,boundary_products as products,compile_display as cd
        def page(folder,origin=bl.ZERO):
            index=bl.HEADER.pack(bl.MAGIC,1,0,1,0,0)+bl.PAGE.pack(origin,0,8,1)
            (folder/'index.bin').write_bytes(index)
            (folder/'links.bin').write_bytes(struct.pack('<II',1,0) if origin==bl.ZERO else b'')
        with cache.test_staging() as root:
            live=root/'live'
            live.mkdir()
            work=cache.workspace(live)
            stage=work/'boundary-publish-gate'
            source=work/'source'
            (source/'边界场').mkdir(parents=True)
            key=bl.INPUTS[0]
            updated=pub.encode(dict(pages=[dict(bounds=[0,0,1,1],offset=0,size=8)],exterior=dict(size=0)))
            (source/key).write_bytes(updated)
            with closing(sqlite3.connect(fs.catalog(live))) as db,db:
                db.executescript(fs.SCHEMA)
                files={name:fs.hash_bytes(name.encode()) for name in bl.INPUTS}
                with fs.pack_path(live,'边界场').open('wb') as stream:
                    files[key]=fs.intern(db,stream,io.BytesIO(b'old'))
                parent=pub.revision(files)
                db.execute('INSERT INTO revisions VALUES(?,NULL,1,?)',(parent,'{}'))
                db.execute('INSERT INTO active VALUES(1,?)',(parent,))
                db.executemany('INSERT INTO files VALUES(?,?,?)',[(parent,k,v) for k,v in files.items()])
                inputs,old,base=cd.display_revision(db,cd.LINKS)
            with cache.publication('display.tiles',cd.LINKS,old) as folder:
                page(folder)
                checks={name:cd.digest(folder/name) for name in ('index.bin','links.bin')}
                (folder/'manifest.json').write_bytes(pub.encode(dict(inputs=inputs,files=checks)))
            overlay=dict(draft=object(),sections={},revisions={})
            def compile_links(data,output,**args):
                self.assertEqual((live,base),(data,args['base']))
                self.assertIs(overlay,args['update'])
                self.assertEqual(fs.hash_bytes(updated),args['files'][key])
                page(output,old.encode())
                return {old}
            with patch.object(pub,'LIVE',live):
                state,files,edits=pub.candidate(source,dict(parent=parent,changes={key:fs.hash_bytes(updated)},
                                                             removed=[]),stage)
                with self.assertRaisesRegex(ValueError,'overlay'):
                    pub.seal(stage,parent,state,files,sources_only=True)
                # Without a reusable parent, request a full compile. An error
                # there must leave neither a product nor a finished receipt.
                base.rename(base.with_name('unavailable'))
                with patch.object(bl,'compile_links',side_effect=ValueError('failed compile')) as build:
                    with self.assertRaisesRegex(ValueError,'failed compile'):
                        pub.seal(stage,parent,state,files,overlay,sources_only=True)
                    self.assertIsNone(build.call_args.kwargs['base'])
                    self.assertIs(overlay,build.call_args.kwargs['update'])
                base.with_name('unavailable').rename(base)
                with patch.object(bl,'compile_links',side_effect=compile_links) as build:
                    pub.seal(stage,parent,state,files,overlay,sources_only=True)
                    build.assert_called_once()
                with closing(fs.reader(stage)) as db:
                    _,_,target=cd.display_revision(db,cd.LINKS)
                    cd.build(db,cd.LINKS,True,root=stage)
                with patch.object(edits,'install',side_effect=AssertionError('Early pack append')):
                    target.rename(target.with_name('missing'))
                    with self.assertRaisesRegex(ValueError,'Missing boundary-links'):
                        pub.activate(stage,files,edits)
                    target.with_name('missing').rename(target)
                    (base/'links.bin').write_bytes(bytes(8))
                    with self.assertRaisesRegex(ValueError,'origin digest'):
                        pub.activate(stage,files,edits)
                    page(base)
                with patch.object(products,'smoke',side_effect=ValueError('failed window')):
                    with self.assertRaisesRegex(ValueError,'failed window'):
                        pub.activate(stage,files,edits)
                with closing(fs.reader(live)) as db:
                    self.assertEqual(parent,pub.head(db))
                self.assertEqual('finished',cache.finished_job(live,stage)['status'])

    def test_history_index_follows_incremental_projection(self):
        with cache.temporary_directory(staging=True) as tmp:
            root=Path(tmp)
            live=root/'live'
            live.mkdir()
            key=pub.HISTORY_INDEX
            old=dict(version=2,count=1,geometry='point',regions=bp.PLAN)
            row=dict(bounds=[0,0,1,1],byteOffset=0,byteLength=4)
            plan=dict(version=1,plan='polities',history=dict(records=[row,row],recordCount=2),
                      periods=[dict(count=1),dict(count=1)],inputs={})
            with closing(sqlite3.connect(fs.catalog(live))) as db,db:
                db.executescript(fs.SCHEMA)
                with fs.pack_path(live,'政权归属场').open('wb') as stream:
                    base=fs.intern(db,stream,io.BytesIO(pub.encode(old)))
                parent=pub.revision({key:base})
                db.execute('INSERT INTO revisions VALUES(?,NULL,1,?)',(parent,'{}'))
                db.execute('INSERT INTO active VALUES(1,?)',(parent,))
                db.execute('INSERT INTO files VALUES(?,?,?)',(parent,key,base))
            def build(name):
                data=pub.encode(plan)
                (root/'projection').write_bytes(data)
                change=dict(parent=parent,changes={bp.PLAN:fs.hash_bytes(data)},removed=[])
                return pub.candidate(root/'source',change,root/name)
            with patch.object(pub,'LIVE',live),patch.object(cache,'point_object',return_value=root/'projection'):
                _,files,edits=build('valid')
                expected=pub.encode(dict(old,count=2))
                self.assertEqual((root/'source'/key).read_bytes(),expected)
                self.assertEqual(files[key],fs.hash_bytes(expected))
                self.assertEqual(edits.tails['政权归属场'].getvalue(),expected)
                self.assertEqual((FieldPath(live)/key).read_bytes(),pub.encode(old))
                plan['periods'][0]['count']=2
                with self.assertRaisesRegex(ValueError,'Inconsistent polity history counts'):
                    build('wrong-period')
                plan['periods'][0]['count']=1
                plan['history']['recordCount']=1
                with self.assertRaisesRegex(ValueError,'Inconsistent polity history counts'):
                    build('wrong-count')
                plan['history']['recordCount']=2
                plan['inputs']={'unknown':'unbound'}
                with self.assertRaisesRegex(ValueError,'Stale polity history inputs'):
                    build('wrong-input')

    def test_split_merge_partition(self):
        from storage.boundary_partition import Partition, PROVINCE, POLITY
        from storage.point_migration import POINT, POINT_V2
        # Two adjacent counties in one parent. A detached island must survive both operations.
        p,q,new=(1.,1.),(3.,1.),(1.5,1.5)
        island=sh.box(8,8,9,9)
        left=sh.union(sh.box(0,0,2,3),island)
        left=sh.orient_polygons(left)
        right=sh.box(2,0,4,3)
        both=sh.union(left,right)
        def setup(grouped):
            w=modern.World.__new__(modern.World)
            w.partition_checks=[]
            w.rows=[]
            w.cuts=bp.defaultdict(list)
            w.insert=bp.defaultdict(list)
            w.data=bp.Product.__new__(bp.Product)
            w.data.parts={}
            w.data.end=w.data.size=0
            def unit(level,xy,parent,area):
                raw=bp.payload(area)
                w.rows.append((0,100,level,17,*xy,*parent,*area.bounds,w.data.append(raw),len(raw)))
            unit(2,p,p,left)
            unit(2,q,p if grouped else q,right)
            unit(1,p,p,both if grouped else left)
            if not grouped:unit(1,q,q,right)
            county=np.array([(p,10,0,100),(q,10,0,100)],dtype=POINT)
            polity=np.zeros(2,POINT_V2)
            polity['xy']=[p,q]
            polity['id'],polity['flags'],polity['end']=17,1,100
            return Partition(w,{PROVINCE:{},POLITY:dict(codes={'ABC':'A'},polities=[dict(id='A',pointId=17)]),
                                (PROVINCE,'base'):county if grouped else county[:0],
                                (POLITY,'base'):polity[:1] if grouped else polity})
        seam=np.array([[2.,0.,2.,3.]])
        cut=np.array([[0.,1.25,2.,1.25]])
        for level in (1,2):
            for grouped in (False,True):
                solver=setup(grouped)
                request=dict(action='split',point=p,other=new,level=level)
                self.assertEqual(solver.apply((10,20,[],cut),request),('ABC',level))
                target=solver.province if level==2 else solver.polity
                self.assertTrue(any(xy==new for xy,_ in target.extra))
                if grouped and level==1:continue
                solver.apply((20,30,seam,[]),dict(action='merge',point=p,other=q,level=level))
                rows,_=solver.world.finish()
                for day,n in [(9,2),(10,3),(19,3),(20,1),(29,1),(30,2)]:
                    selected=[r for r in rows if r[0]<=day<r[1] and r[2]==2]
                    self.assertEqual(len(selected),n)
                    for r in selected:
                        for poly in bp.gl.polygons(solver.world.read(r)):
                            self.assertEqual(sh.is_ccw(poly.exterior),sh.is_ccw(left.geoms[0].exterior))
                    shapes=[bp.geometry(solver.world.read(r)) for r in selected]
                    self.assertEqual(sum(g.area for g in shapes),both.area)
                    self.assertTrue(sh.union_all(shapes).equals(both))
                    self.assertTrue(all(sh.contains_xy(g,*r[4:6]) for g,r in zip(shapes,selected)))
        # The last two visible counties share a parent with an invisible island.
        # Its source point keeps the group alive until that point expires.
        solver=setup(True)
        solver.province.rows=np.array([(p,10,0,100),(q,10,0,100),((8.5,8.5),10,0,15)],dtype=POINT)
        solver.apply((10,20,seam,[]),dict(action='merge',point=p,other=q,level=2))
        self.assertEqual(solver.province.cuts[0],[(15,20)])
        self.assertNotIn(2,solver.province.cuts)
        with self.assertRaisesRegex(ValueError,'complete shared'):
            setup(True).apply((10,20,np.array([[2.,0.,2.,1.]]),[]),
                              dict(action='merge',point=p,other=q,level=2))
        with self.assertRaisesRegex(ValueError,'opposite'):
            setup(False).apply((10,20,[],cut),dict(action='split',point=p,other=(1.2,.8),level=1))

    def test_early_split_then_merge(self):
        from storage.boundary_partition import Partition,PROVINCE,POLITY
        from storage.point_migration import POINT,POINT_V2
        a,b,c=map(bp.bf.day,['1846-01-01','1846-07-01','1847-01-01'])
        keep,other=(1.,2.),(2.,1.)
        seam=np.array([[0.,0.,3.,3.]])
        square=sh.box(0,0,3,3)
        for level in (1,2):
            units=bp.Units.__new__(bp.Units)
            units.data=bp.Product.__new__(bp.Product)
            units.data.parts={}
            units.data.end=units.data.size=0
            raw=bp.payload(square)
            pos=units.data.append(raw)
            units.rows=[(a,c,tier,17,*keep,*keep,*square.bounds,pos,len(raw)) for tier in (1,2)]
            def edit(op,start,polity,province):
                units.partition_checks=[]
                units.cuts=bp.defaultdict(list)
                units.insert=bp.defaultdict(list)
                records=np.zeros(len(polity),POINT_V2)
                records['xy']=polity
                records['id'],records['start'],records['end'],records['flags']=17,a,c,1
                solver=Partition(units,{PROVINCE:{},POLITY:{},(POLITY,'base'):records,
                                        (PROVINCE,'base'):np.array(province,dtype=POINT)})
                job=(start,c,[],seam) if op=='split' else (start,c,seam,[])
                self.assertEqual(solver.apply(job,dict(action=op,level=level,point=keep,other=other)),(None,level))
                units.rows,_=units.finish()
                return solver
            split=edit('split',a,[keep],[])
            if level==1:
                self.assertEqual(split.polity.extra[other,17],[(a,c)])
                merged=edit('merge',b,[keep,other],[])
                self.assertEqual(merged.polity.cuts[1],[(b,c)])
            else:
                records=[(xy,key,a,c) for xy,key in split.province.extra]
                self.assertEqual({r[0] for r in records},{keep,other})
                merged=edit('merge',b,[keep],records)
                self.assertEqual(len(merged.province.cuts),2)
            for day,n in [(a,2),(b-1,2),(b,1),(c-1,1)]:
                active=[r for r in units.rows if r[0]<=day<r[1] and r[2]==2]
                self.assertEqual(len(active),n)
                self.assertTrue(sh.union_all([bp.geometry(units.read(r)) for r in active]).equals(square))

    def test_province_requires_dated_parent(self):
        from storage import boundary_links as links, point_migration as mg, point_units as pu
        from types import SimpleNamespace
        t=pu.WORLD-50
        def unit(x,level):
            return (t,t+45,level,33,x,2.,x,2.,0,0,10,10,80,100)
        changes=SimpleNamespace(rows=np.array([((1.,2.),4,t+5,t+40)],dtype=mg.POINT),
                                cuts={0:[(t+10,t+20)]},extra={})
        sides=list(links.province_sides(None,[unit(1.,1),unit(2.,1),unit(1.,2)],changes))
        self.assertEqual([(a-t,b-t) for _,_,a,b,_ in sides],[(5,10),(20,40)])
        self.assertEqual(sides[0][0],(80|links.PROVINCE_SHAPE,100))
        self.assertEqual(sides[0][-1],33|links.PROVINCE_OWNER)
        self.assertEqual(list(links.intervals(0b1011,[0,1,3,9,15])),[(0,3),(9,15)])

    def test_dated_contacts(self):
        from storage.boundary_partition import audit_contacts
        checks=[(10,20,{1},{2,3},1)]
        periods={4:[(0,15)],5:[(15,30)]}
        old=[(1,4,0,4),(5,1,0,4)]
        new=[(2,3,0,1),(4,2,0,4),(5,3,0,4)]
        audit_contacts(checks,old,new,periods,periods)
        with self.assertRaisesRegex(ValueError,'external'):
            audit_contacts(checks,old,new[:-1],periods,periods)
        # Trading an edge for a different neighbour with the same segment count must fail.
        periods[6]=[(0,15)]
        with self.assertRaisesRegex(ValueError,'external'):
            audit_contacts(checks,old,[new[0],(6,2,0,4),new[2]],periods,periods)
        with self.assertRaisesRegex(ValueError,'half-edge'):
            audit_contacts(checks,old,new[1:],periods,periods)

    def test_point_extent_roundtrip(self):
        from storage.boundary_partition import Points,POLITY
        from storage.point_migration import POINT_V2
        rows=np.zeros(3,POINT_V2)
        rows['id'],rows['flags'],rows['xy'],rows['end']=1,[1,1,2],[(1,1),(2,2),(3,3)],100
        rows['level'][2]=1
        raw=rows.tobytes()
        key=POLITY+'/points.bin'
        with cache.temporary_directory(staging=True) as tmp:
            root=Path(tmp)
            live=root/'live'
            live.mkdir()
            pack=fs.pack_path(live,POLITY)
            with closing(sqlite3.connect(fs.catalog(live))) as db,db:
                db.executescript(fs.SCHEMA)
                with pack.open('wb') as stream:base=fs.intern(db,stream,io.BytesIO(raw))
                files={key:base}
                parent=pub.revision(files)
                db.execute('INSERT INTO revisions VALUES(?,NULL,1,?)',(parent,'{}'))
                db.execute('INSERT INTO active VALUES(1,?)',(parent,))
                db.execute('INSERT INTO files VALUES(?,?,?)',(parent,key,base))
            header=dict(count=3,sha256=base,baseCount=2,boundary={},levelMeta={'groups':[{'pointFirst':2}]})
            with patch.object(pub,'LIVE',live),patch.object(cache,'workspace',return_value=root),patch.object(br,'DATA',live):
                for i in range(2):
                    before=files.copy()
                    source=root/str(i)
                    (source/POLITY).mkdir(parents=True)
                    delta=Points(POLITY,{POLITY:header,(POLITY,'base'):rows[:header['baseCount']]})
                    delta.set((1,1),10+20*i,20+20*i,None)
                    header=delta.publish(source,files,'edge',True)
                    self.assertEqual((source/key).stat().st_size,2*POINT_V2.itemsize)
                    changes={k:h for k,h in files.items() if before.get(k)!=h}
                    stage=root/('version'+str(i))
                    state,files,edits=pub.candidate(source,dict(parent=parent,changes=changes,removed=before.keys()-files.keys()),stage)
                    parent=pub.revision(files)
                    cache.finish_job(live,stage,source=state,candidate=pub.pack_gc.state(stage),parent=pub.revision(before),rev=parent)
                    pub.activate(stage,files,edits)
                    current=fs.read_bound(FieldPath(live)/key,header['sha256'])
                    rows=np.frombuffer(current,POINT_V2)
                    self.assertEqual(header['levelMeta']['groups'][0]['pointFirst'],len(rows)-1)
                    self.assertEqual(rows[-1].tobytes(),raw[-POINT_V2.itemsize:])
                    for day in range(100):
                        active=rows[(rows['start']<=day)&(day<rows['end'])]
                        self.assertEqual(len(active),2 if 10<=day<20 or i and 30<=day<40 else 3)

    def test_shared_chain(self):
        old=np.array([[1,0],[1,2]],float)
        new=np.array([[1,0],[1.2,1],[1,2]],float)
        delta=np.array([sh.Polygon(new)])
        left=sh.box(0,0,1,2)
        right=sh.box(1,0,2,2)
        island=sh.box(-4,-4,-3,-3)
        a,_,ga=modern.replace(bp.payload(sh.MultiPolygon([left,island])),old,new,delta)
        b,_,gb=modern.replace(bp.payload(right),old,new,delta)
        self.assertTrue(ga[0] and not gb[0])
        x,y=map(bp.geometry,[a,b])
        self.assertTrue(x.covers(island))
        self.assertEqual(x.intersection(y).area,0)
        self.assertTrue(x.union(y).equals(sh.union_all([left,right,island])))

    def test_grade_parity(self):
        outer=sh.box(0,0,4,4)
        inner=sh.box(1,1,3,3)
        raw=bp.payload(outer)
        faces=np.array([outer.difference(inner),inner])
        block=bg.of.ring_index(raw,faces,np.array([2,3],'<u4'))
        area=sh.Polygon([(1,1),(0.5,2),(1,3)])
        out=bg.modified(raw,block,raw,SimpleNamespace(region=area,by_grade={3:area}))
        def check(data,expected):
            lengths,grades,xy=bg.of.decode_index(raw,data)
            result=np.zeros((4,4),bool)
            for grade,path in zip(grades,np.split(xy.view('<f4').reshape(-1,2),lengths.cumsum()[:-1].astype(int))):
                result[grade]^=sh.contains_xy(sh.Polygon(path),[.25,.75,2,3.5],2)
            self.assertEqual(result.sum(axis=0).tolist(),[1]*4)
            self.assertEqual(result.argmax(axis=0).tolist(),expected)
        check(block,[2,2,3,2])
        check(out,[2,3,3,2])

    def test_live_sources(self):
        """One running reader, two source switches, no installed or generated projection."""
        from contextlib import ExitStack
        import json,struct,subprocess
        from storage import boundary_edit as ed, boundary_field as bf
        from storage.field_sources import CORE
        from storage.point_migration import POINT,POINT_V2,ENCODING_V2
        with cache.temporary_directory(staging=True) as tmp,ExitStack() as stack:
            root=Path(tmp)
            live=root/'live'
            live.mkdir()
            path=FieldPath(live)
            for module in (ed,ed.mg,bp,br):
                stack.enter_context(patch.object(module,'DATA',path))
            stack.enter_context(patch.object(pub,'LIVE',live))
            stack.enter_context(patch.object(cache,'workspace',return_value=root))
            stack.enter_context(patch.object(bp,'directory_for',side_effect=AssertionError('Old selection')))
            files={}
            with closing(sqlite3.connect(fs.catalog(live))) as db,db:
                db.executescript(fs.SCHEMA)
                def save(key,data):
                    with fs.pack_path(live,key.split('/')[0]).open('ab') as stream:
                        files[key]=fs.intern(db,stream,io.BytesIO(data))
                    return files[key]
                shore=struct.pack('<II10d',1,5,0,0,10,0,10,10,0,10,0,0)
                coast=save(bf.COAST,shore)
                edge=[5,0,5,10]
                shell=[[0,0,5,0],[5,0,10,0],[10,0,10,10],[5,10,10,10],[0,10,5,10],[0,0,0,10]]
                (raw,page),=ed.encode_pages(np.array([(s,-10,20,1) for s in [edge,*shell]],bf.ROLE_RAW))
                lines=save('边界场/edges.bin',raw)
                save('边界场/field.json',pub.encode(dict(version=2,encoding=bf.ROLE_ENCODING,
                    historicalBefore='1900-01-01',crs='EPSG:3857',pages=[dict(page,offset=0)],
                    sha256=lines,exterior=dict(sha256=coast,size=len(shore)))))
                for name,dtype in zip(bp.pu.LAYERS,(POINT,POINT_V2)):
                    rows=np.zeros(2,dtype)
                    rows['xy']=[[2,5],[8,5]]
                    rows['start'],rows['end']=-10,20
                    rows['id']=[1,2]
                    header=dict(boundary=dict(edges=lines,exterior=coast),crs='EPSG:3857',
                                count=2,version=1,encoding='f64x2-u32-i32x2-le',coverage=[-719528,10958])
                    if dtype==POINT_V2:
                        rows['flags']=1
                        polities=[dict(pointId=i,id=n,name=n,names=[dict(name=n,start=-10,end=20)])
                                  for i,n in enumerate('AB',1)]
                        header.update(version=2,baseCount=2,levels=['base'],levelMeta=dict(groups=[]),
                                      polities=polities,codes={},aliases={},territories={},encoding=ENCODING_V2)
                    header['sha256']=save(name+'/points.bin',rows.tobytes())
                    save(name+'/points.json',pub.encode(header))
                parent=pub.revision(files)
                db.execute('INSERT INTO revisions VALUES(?,NULL,1,?)',(parent,'{}'))
                db.execute('INSERT INTO active VALUES(1,?)',(parent,))
                db.executemany('INSERT INTO files VALUES(?,?,?)',[(parent,k,v) for k,v in files.items()])
            code="""
              const {buildSync}=require('esbuild');
              const source=`
                import {HistoricalRegionStore} from './b-code-图引擎/server/historical-regions.ts';
                import {createInterface} from 'node:readline';
                const store=new HistoricalRegionStore(process.argv[1]);
                createInterface({input:process.stdin}).on('line',date=>{
                  store.getYearNmcc(1970,undefined,date);
                  console.log(JSON.stringify(store.drawableRecords(date).map(r=>[r.polityIndex,r.area]).sort()));
                }).on('close',()=>store.close());
              `;
              eval(buildSync({stdin:{contents:source,resolveDir:process.cwd(),loader:'ts'},
                define:{'import.meta.url':JSON.stringify('')},bundle:true,write:false,platform:'node',format:'cjs',logLevel:'silent'}).outputFiles[0].text);
            """
            reader=stack.enter_context(subprocess.Popen(['node','-e',code,str(live/'政权归属场')],
                cwd=CORE,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True))
            def check(expected,date='1970-01-03'):
                print(date,file=reader.stdin,flush=True)
                self.assertEqual(json.loads(reader.stdout.readline()),expected)
            check([[0,50],[1,50]])
            d=ed.active()
            args=dict(parent=parent,source=lines,bounds=[-1,-1,11,11],start='1970-01-01',until='1970-01-10',
                      remove=[edge],add=[[5,0,7,5],[7,5,5,10]],role=1)
            with self.assertRaisesRegex(ValueError,'Protected'):ed.command(d,dict(action='replace',**args))
            ed.command(d,dict(action='frontier',**args))
            folder=Path(ed.stage(d)['folder'])
            pub.publish(folder,install=True)
            check([[0,60],[1,40]])
            with self.assertRaisesRegex(ValueError,'Stale'):pub.publish(folder)
            d=ed.active()
            change=dict(point=[8,5],before=2,after=1,start='1970-01-02',until='1970-01-05')
            op=dict(action='reassign',source=d.meta['sha256'],parent=d.parent,points=[change])
            with self.assertRaisesRegex(ValueError,'predecessor'):
                ed.command(d,dict(op,points=[dict(change,before=3)]))
            staged=ed.command(d,op)
            pub.publish(Path(staged['folder']),install=True)
            check([[0,100]])
            check([[0,60],[1,40]],'1970-01-05')
            check([[0,50],[1,50]],'1970-01-10')
            check([[0,100]])
            reader.stdin.close()
            self.assertEqual(reader.wait(timeout=10),0)
            with closing(fs.reader(live)) as db:
                self.assertFalse(any(k.startswith(bp.P) for k in pub.logical_files(db)))
                fs.validate(db,live,pub.head(db))

    def test_successive_splices(self):
        with cache.temporary_directory(staging=True) as tmp:
            root=Path(tmp)
            live=root/'live'
            live.mkdir()
            with patch.object(pub,'LIVE',live),patch.object(cache,'workspace',return_value=root):
                key='边界场/edges.bin'
                pack=fs.pack_path(live,'边界场')
                with closing(sqlite3.connect(fs.catalog(live))) as db,db:
                    db.executescript(fs.SCHEMA)
                    with pack.open('wb') as stream:
                        base=fs.intern(db,stream,io.BytesIO(b'abcdef'))
                    files={key:base}
                    parent=pub.revision(files)
                    db.execute('INSERT INTO revisions VALUES(?,NULL,1,?)',(parent,'{}'))
                    db.execute('INSERT INTO active VALUES(1,?)',(parent,))
                    db.execute('INSERT INTO files VALUES(?,?,?)',(parent,key,base))
                original=pack.read_bytes()
                parts=[(0,base,0,6)]
                for i,(payload,expected) in enumerate([(b'12',b'ab12ef'),(b'34',b'ab134f'),(b'56',b'ab134f')]):
                    prev=dict(files)
                    source=root/str(i)
                    (source/'边界场').mkdir(parents=True)
                    (source/key).write_bytes(payload)
                    at=2+min(i,1)
                    parts=br.splice(parts,[(True,0,at),(False,0,2),(True,at+2,4-at)],fs.hash_bytes(payload))
                    br.bind(files,key,parts,fs.hash_bytes(payload))
                    changes={k:v for k,v in files.items() if prev.get(k)!=v}
                    stage=root/('view'+str(i))
                    state,files,edits=pub.candidate(source,dict(parent=parent,changes=changes,removed=prev.keys()-files.keys()),stage)
                    rev=pub.revision(files)
                    cache.finish_job(live,stage,source=state,candidate=pub.pack_gc.state(stage),parent=parent,rev=rev)
                    if i==2:
                        with patch.object(cache,'promote_bindings',side_effect=ValueError('abort')):
                            with self.assertRaisesRegex(ValueError,'abort'):pub.activate(stage,files,edits)
                    else:
                        pub.activate(stage,files,edits)
                        parent=rev
                    self.assertEqual((FieldPath(live)/key).read_bytes(),expected)
                    self.assertTrue(pack.read_bytes().startswith(original))
                    with closing(fs.reader(live)) as db:
                        self.assertEqual(pub.head(db),parent)
                        br_parts=physical_ranges(db,'边界场',fs.stored(db,key),6)
                        self.assertTrue(all(h!=files[key] for _,h,_,_ in br_parts))
                        fs.validate(db,live,parent)


if __name__=='__main__':
    main()
