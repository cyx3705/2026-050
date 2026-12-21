"""DATA-089. Merge certified North American point sources and global modern caches."""
import json
import os
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from hashlib import sha256

import numpy as np
from storage.field_sources import cache as products
from storage import boundary_field as edges
from storage.field_store import GRID, catalog, filehash, chunks, reader, ingest, physical_layer
from storage.point_migration import POINT
from storage.political_regions import encode


def date(day):
    return str(np.datetime64('1970-01-01')+np.timedelta64(int(day),'D'))


def assemble(work,root):
    products.require_workspace(work)
    source=work/'historical'
    graph=source/'topology'
    history_work=products.point_work(source)
    output=work/'release'
    output.mkdir(exist_ok=True)
    files=json.loads((work/'inputs.json').read_bytes())
    assets={}
    def read(name):
        return json.loads((work/name).read_bytes())
    def dest(name):
        path=output/name
        path.parent.mkdir(exist_ok=True,parents=True)
        assets[name]=path
        return path
    def save(name,value):
        dest(name).write_bytes(encode(value))
    def append(name,extra):
        with closing(reader(root)) as db,dest(name).open('wb') as f:
            for block in chunks(db,root,files[name],layer=physical_layer(db,name)):f.write(block)
            offset=f.tell()
            with extra.open('rb') as src:shutil.copyfileobj(src,f,8<<20)
        return offset

    dates=np.fromfile(graph/'dates.bin','<i4')
    if dates[0]!=edges.MIN_DAY or dates[-1]!=edges.HISTORICAL_END or (np.diff(dates)<=0).any():
        raise ValueError('Incomplete calendar')
    boundary=read('边界场/field.json')
    if boundary.get('historicalRegion')!='north-america':raise ValueError('Expected DATA-086')
    # Append the approved noded splits as dated pages. The original cleaned pages
    # and the entire modern network retain their exact coordinates.
    path=dest('边界场/edges.bin')
    shutil.copyfile(work/'边界场/edges.bin',path)
    if filehash(path)!=boundary['sha256']:raise ValueError('Source boundary changed')
    added=np.fromfile(graph/'added.raw',edges.RAW)
    with path.open('ab') as f:
        for i in range(0,len(added),65536):
            rows=added[i:i+65536]
            if rows['end'].max()>edges.HISTORICAL_END:raise ValueError('Split outside scope')
            page,skip=edges.compact(rows.copy())
            if page is None:continue
            data,item=edges.packed_page(*page)
            boundary['pages'].append(dict(item,offset=f.tell()))
            f.write(data)
            boundary['count']+=item['count']
            boundary['periods']+=item['periods']
    boundary['historicalSplits']=boundary['count']-read('边界场/field.json')['count']
    boundary['sha256']=filehash(path)
    save('边界场/field.json',boundary)
    cache='省份归属场/cache/'
    plan=read(cache+'composition.json')
    original=plan['periods']
    records={int(a):{} for a in dates[:-1]}
    owners=read('historical/政权归属场/index.json')['owners']
    shapeOffset=append(cache+'shapes.bin',graph/'shapes.bin')
    import struct
    with (graph/'shapes.bin').open('rb') as f:
        for start,code,pos,size in np.loadtxt(graph/'shapes.txt',dtype='i8',ndmin=2).tolist():
            f.seek(pos)
            bounds=struct.unpack('<4d',f.read(32)) if size else [0,0,0,0]
            if size and bounds[1]<400000:raise ValueError('South American face in historical cache')
            records[start][owners[code]]=dict(bounds=bounds,byteOffset=shapeOffset+pos,byteLength=size)
    periods=[dict(start=int(a),end=int(b),records=records[int(a)]) for a,b in zip(dates,dates[1:])]
    periods.extend(original)
    if any(a['end']!=b['start'] for a,b in zip(periods,periods[1:])):raise ValueError('Calendar gap')
    for name in ('region-field','region-perimeters'):
        key=cache+name+'.json'
        index=read(key)
        history=json.loads((history_work/(name+'.json')).read_bytes())
        binary=index['segments']
        offset=append(cache+binary,history_work/binary)
        index['chunks'].extend(dict(row,offset=row['offset']+offset) for row in history['chunks'])
        index['segmentSha256']=filehash(assets[cache+binary])
        save(key,index)
    for layer in ('省份归属场','政权归属场'):
        desc=read(layer+'/points.json')
        values=np.fromfile(source/layer/'points.bin',POINT)
        current=np.fromfile(work/layer/'points.bin',POINT)
        if len(values) and (values['end'].max()>dates[-1] or current['start'].min()<dates[-1]):
            raise ValueError('Overlapping epochs')
        if layer=='政权归属场':
            ids=desc['owners']
            for idx in np.unique(values['id']):
                if owners[idx] not in ids:ids.append(owners[idx])
            mapping=np.array([ids.index(k) if k in ids else 0 for k in owners],'<u4')
            values['id']=mapping[values['id']]
            if not values['id'].all():raise ValueError('Unmapped owner')
        path=dest(layer+'/points.bin')
        np.concatenate([current,values]).tofile(path)
        desc.update(count=len(current)+len(values),sha256=filehash(path),
            coverage=[int(dates[0]),11323],historicalRegion='north-america',
            historicalBoundary=dict(edges=boundary['sha256'],exterior=boundary['exterior']['sha256']))
        save(layer+'/points.json',desc)
    print('Merged source dates and geometry',len(periods),flush=True)
    # Keep dated names and control sources, never the atlas/modern polygon bundle.
    def rewrite(r):
        return dict(r,source=r['source'].replace('政权场/polity-subdivision','控制等级场/polity-subdivision'))
    levels=[rewrite(row) for row in read('控制等级场/records.json')]
    save('控制等级场/records.json',levels)
    claims=[rewrite(row) for row in read('政权归属场/records.json') if row['relation'] in ('observation','claim')]
    save('政权归属场/records.json',claims)
    for key in files:
        if key.startswith('政权场/polity-subdivision'):
            assets[key.replace('政权场/','控制等级场/')]=work/key
    from storage.political_assets import (attach_history, split_frontiers, split_atlas,
                                          territory_index, TERRITORIES, FOOTPRINTS)
    for name,value in split_frontiers(read('政权场/westward-frontiers.json')).items():
        save(name,value)
    for name,value in split_atlas(read('政权场/north-america-history.json'),
                                  read('省份归属场/province-history.json')).items():
        save(name,value)
    dest(FOOTPRINTS).write_bytes((work/'政权场/history-footprints.json').read_bytes())
    from storage.point_names import bind_owners, take_labels, MEMBERSHIP, PROVINCE
    directory=read('政权归属场/index.json')['directory']
    dated=directory.pop('dated')
    old=read('政权场/history-regions.json')
    relevant={k for period in periods for k in period['records']}
    preserved=relevant|{r['owner'] for r in levels+claims}|set(directory['codes'].values())
    directory['polities']=[p for p in directory['polities'] if p['id'] in preserved]
    directory['aliases']={k:v for k,v in directory['aliases'].items() if k in preserved or v in preserved}
    idx={row['id']:i for i,row in enumerate(directory['polities'])}
    oldRecords={old['polities'][r['polityIndex']]['id']:r for r in old['records'] if r['fromYear']==2000}
    if relevant-idx.keys():raise ValueError('Unregistered owners '+str(relevant-idx.keys()))
    prior={k for period in periods if period['start']<edges.HISTORICAL_END for k in period['records']}
    controlOwners={r['owner'] for r in levels+claims}
    retained=[]
    for row in dated:
        k=row['owner']
        if k not in preserved:continue
        if k not in prior and k not in controlOwners:
            if row['end']<=edges.HISTORICAL_END:continue
            row=dict(row,start=max(edges.HISTORICAL_END,row['start']))
        retained.append(row)
    entries=[]
    for p in periods:
        start,end=date(p['start']),date(p['end'])
        for owner,record in p['records'].items():
            a,b,c,d=record['bounds']
            rec=dict(polityIndex=idx[owner],area=(c-a)*(d-b),fromDate=start,untilDate=end,
                fromYear=int(start[:4]),toYear=int(date(p['end']-1)[:4]),**record)
            if p['start']>=10957 and oldRecords.get(owner,{}).get('name'):
                rec['name']=oldRecords[owner]['name']
            entries.append(rec)
    manifest=dict(schemaVersion=3,composition='pointPolities',minYear=0,maxYear=2000,
        binFile='shapes.bin',binSha256=filehash(assets[cache+'shapes.bin']),
        polityCount=len(idx),recordCount=len(entries),polities=directory['polities'],
        records=entries,changeYears=sorted({int(date(p['start'])[:4]) for p in periods}),
        countryCodes=directory['codes'],countryAliases=directory['aliases'],territories=old.get('territories',{}),
        source={k:v for k,v in old['source'].items() if k in ('name','license','doi','url','version')})
    membership=json.loads(assets[MEMBERSHIP].read_bytes())
    bind_owners(membership,directory,retained,manifest)
    rules=(work/'政权场/overseas.tsv').read_text(encoding='utf8').splitlines()
    membership['territoryRules']=[[r[0],r[1],*map(float,r[3:7]+r[8:])]
        for r in (line.split() for line in rules if line and not line.startswith('#'))]
    dest(TERRITORIES).write_bytes(territory_index(membership))
    save(MEMBERSHIP,membership)
    province=json.loads(assets[PROVINCE].read_bytes())
    for key in files:
        if key.startswith('省份归属场/province-history'):
            timeline=read(key)
            take_labels(province,key,timeline)
            save(key,timeline)
    save(PROVINCE,province)
    inputs=plan['inputs'].copy()
    for name in ['边界场/field.json','边界场/edges.bin',*assets]:
        if name.startswith(('事件场/', '边界场/westward-', '省份归属场/north-america-', '控制等级场/north-america-')) or name==FOOTPRINTS:
            continue
        inputs[name]=filehash(assets[name]) if name in assets else files[name]
    projection=dict(version=1,plan='pointPolities',inputs=inputs,periods=periods,historicalRegion='north-america')
    attach_history(projection,manifest,membership['polities'])
    save(cache+'composition.json',projection)
    save('政权归属场/index.json',dict(version=2,geometry='point',count=len(entries),
        regions='省份归属场/cache/composition.json'))
    return assets

def publish(work,root,*,backup=None,verified=None):
    """Publish only the pinned inputs. First run against an isolated copy without the old pack."""
    products.require_workspace(work)
    files=json.loads((work/'inputs.json').read_bytes())
    parent=(work/'revision').read_text()
    output=work/'release'
    assets={p.relative_to(output).as_posix():p for p in output.rglob('*') if p.is_file()}
    for key in files:
        if key.startswith('政权场/polity-subdivision'):
            assets[key.replace('政权场/','控制等级场/')]=work/key
    if not (output/'省份归属场/cache/composition.json').is_file():raise ValueError('Incomplete release')
    if backup is not None:
        backup.mkdir()
        with closing(reader(root)) as src,closing(sqlite3.connect(catalog(backup))) as dst:src.backup(dst)
    with closing(sqlite3.connect(catalog(root),timeout=60)) as db,db:
        db.execute('BEGIN IMMEDIATE')
        if db.execute('select rev from active').fetchone()!=(parent,):raise ValueError('Data revision changed')
        files={k:v for k,v in files.items() if not k.startswith('政权场/')}
        for name,path in sorted(assets.items()):
            layer=name.split('/')[0]
            if layer not in ('边界场','省份归属场','政权归属场','控制等级场','事件场'):raise ValueError(name)
            obj=ingest(db,root,path,name)
            layer=physical_layer(db,name)
            if layer!=products.POINT_LAYER:
                with (root/(layer+'.pack')).open('ab') as pack:
                    os.fsync(pack.fileno())
            check=sha256()
            for block in chunks(db,root,obj,layer=layer):check.update(block)
            if check.hexdigest()!=obj or obj!=filehash(path):raise ValueError(name)
            files[name]=obj
        manifest=json.loads(assets['省份归属场/cache/composition.json'].read_bytes())
        for name,obj in manifest['inputs'].items():
            if files.get(name)!=obj:raise ValueError('Stale input '+name)
        rev=sha256(json.dumps([GRID,sorted(files.items())],separators=(',',':')).encode()).hexdigest()
        if verified and rev!=verified:raise ValueError('Different from tested revision')
        if db.execute('INSERT OR IGNORE INTO revisions VALUES(?,?,1,?)',(rev,parent,json.dumps(GRID))).rowcount:
            db.executemany('INSERT INTO files VALUES(?,?,?)',((rev,n,o) for n,o in files.items()))
        if verified:
            index=json.loads((work/'validated-spatial.json').read_bytes())
            if index['revision']!=rev:raise ValueError('Spatial index revision mismatch')
            db.executemany('INSERT OR REPLACE INTO spatial VALUES(?,?,?,?,?,?,?,?,?,?)',index['rows'])
        db.execute('UPDATE active SET rev=?',(rev,))
    if backup:(backup/'switch.json').write_bytes(encode(dict(parent=parent,revision=rev)))
    return rev


def validate_layout(work,stage):
    from storage.field_store import layout,FieldPath
    checks,_,_,rows=layout(FieldPath(stage))
    with closing(sqlite3.connect(catalog(stage))) as db,db:
        revision,=db.execute('select rev from active').fetchone()
        files=dict(db.execute('select path,object from files join active using(rev)'))
        if any(k.startswith('政权场/') for k in files):raise ValueError('Old atlas is still active')
        keys=['边界场/field.json','省份归属场/cache/composition.json',
              '省份归属场/cache/region-field.json','省份归属场/cache/region-perimeters.json']
        sources={checks[k] for k in keys}
        if any(checks[k]!=files[k] for k in keys):raise ValueError('Stale index')
        updated=[r for r in rows if r[0] in sources]
        db.executemany('INSERT OR REPLACE INTO spatial VALUES(?,?,?,?,?,?,?,?,?,?)',updated)
        (work/'validated-spatial.json').write_bytes(encode(dict(revision=revision,rows=updated)))
        return len(updated)


def compile_history(root,base,proof):
    products.require_workspace(base)
    """Reconstruct the frozen DATA-086 migration from the pre-switch archive, offline."""
    if base.exists() or base.resolve().is_relative_to(root.resolve()):
        raise ValueError('Use a new work folder outside the input archive')
    base.mkdir(parents=True)
    from storage import boundary_field as b, political_regions as pr, point_migration as pm, point_release as rel
    from storage.operator_library import operators
    from storage.historical_shore import footprint
    g=base/'topology'
    bd=base/'边界场'
    def read(n):return json.loads((base/n).read_bytes())
    def save(n,data):(base/n).write_bytes(encode(data))
    out=base/'historical'
    q=out/'topology'
    ops=operators()
    with closing(reader(root)) as db:
        db.execute('begin')
        rev,=db.execute('select rev from active').fetchone()
        files=dict(db.execute('select path,object from files join active using(rev)'))
        save('inputs.json',files);(base/'revision').write_text(rev)
        def export(name):
            obj=files[name]
            path=base/name
            if path.exists() and filehash(path)==obj:return
            path.parent.mkdir(exist_ok=True,parents=True)
            with path.open('wb') as f:
                for block in chunks(db,root,obj,layer=physical_layer(db,name)):f.write(block)
            assert filehash(path)==obj
        for name in files:
            if name.startswith(('政权归属场/','控制等级场/','省份归属场/','政权场/')) and not name.endswith('.bin') or name in ['边界场/field.json','边界场/exterior.bin','边界场/edges.bin','政权归属场/points.bin','省份归属场/points.bin']:export(name)
        export('政权场/'+read('政权场/history-regions.json')['binFile'])
        print('extracted',flush=True)
    m=read('边界场/field.json')
    assert m['historicalRegion']=='north-america'
    p=bd/'prior'
    p.mkdir(exist_ok=True)
    pages=[]
    with (p/'edges.bin').open('wb') as f,(bd/'edges.bin').open('rb') as raw:
        for page in m['pages']:
            if page['start']>=b.HISTORICAL_END:continue
            assert page['end']<=b.HISTORICAL_END
            pages.append(dict(page,offset=f.tell()))
            raw.seek(page['offset']);f.write(raw.read(page['size']))
    m.update(count=sum(r['count'] for r in pages),periods=sum(r['periods'] for r in pages),pages=pages,sha256=filehash(p/'edges.bin'))
    assert m['count']==m['historicalCount']
    save('边界场/prior/field.json',m)
    shutil.copyfile(bd/'exterior.bin',p/'exterior.bin')
    pm.node_network(p,g)

    # Reapply only the reviewed intersections for the exact archived network.
    cert=json.loads((proof/'network.json').read_bytes())
    if cert['revision']!=rev or cert['refine']!=filehash(proof/'refine.bin') or cert['source']!=filehash(g/'edges.raw'):
        raise ValueError('Uncertified network: recheck geometry before migration')
    shutil.copyfile(proof/'refine.bin',g/'refine.bin')
    mesh=ops.vector('traceFaces',g,contacts=cert['contacts'])
    if any(mesh[k] for k in ('eulerDefect','missing','parityConflicts')):raise ValueError(mesh)
    import base64
    q.mkdir(exist_ok=True,parents=True)
    def evidence():
        for path in sorted((base/'省份归属场').glob('province-history*.json')):
            rec=json.loads(path.read_bytes())
            for item in rec['records']+rec.get('administrations',[]):
                for row in [item,*item.get('releases',[]),*item.get('temporary',[])]:
                    yield rec['countryCode'],1,np.frombuffer(base64.b64decode(row['edges']),'<f4').reshape(-1,4)+np.tile(rec['origin'],2)
    tags,_=ops.vector('edgeSources',np.fromfile(g/'xy.bin','<f8').reshape(-1,4),evidence())
    print('province segments',np.count_nonzero(tags))
    tags.tofile(g/'tags.bin')
    adj=ops.vector('faceAdjacency',g)
    xy=np.fromfile(g/'seeds.bin','<f8').reshape(-1,2)
    land=np.fromfile(g/'estimated.bin','i1')==1
    score=np.fromfile(g/'scores.bin','<f8')
    inside=footprint(np.tile(xy,(1,2)))&land
    eligible=inside.copy()
    eligible[adj[:,:2]]=True
    inc=np.flatnonzero(eligible&land)
    print('inside',inside.sum(),'adjacent',len(inc),'outside',xy[inc[~inside[inc]]][:8])
    ids=np.r_[0,inc]
    ids.tofile(q/'index.bin')
    lookup=np.zeros(len(xy),'<i4')
    lookup[ids]=np.arange(len(ids))
    adj=adj[land[adj[:,:2]].all(1)]
    adj[:,:2]=lookup[adj[:,:2]]
    assert adj[:,:2].min()>0
    adj.tofile(q/'adj.bin')
    for name,arr in [('estimated',land.astype('i1')),('scores',score),('seeds',xy),('inside',inside)]:
        arr[ids].tofile(q/(name+'.bin'))
    for name in ['trace.json','source.json']:(q/name).write_bytes((g/name).read_bytes())
    def mm(n,dtype):return np.memmap(g/(n+'.bin'),mode='r',dtype=dtype).reshape(-1,2)
    sides=mm('sides','<u4');links=mm('links','<u4')
    with (q/'sides.bin').open('wb') as sf,(q/'links.bin').open('wb') as lf:
        for i in range(0,len(sides),500000):
            pair=lookup[sides[i:i+500000]]
            keep=pair[:,0]!=pair[:,1]
            pair[keep].tofile(sf)
            links[i:i+500000][keep].tofile(lf)
    shutil.copyfile(g/'nodes.bin',q/'nodes.bin')
    print('complete',len(adj),np.unique(adj[:,4],return_counts=True))
    xy=np.fromfile(q/'seeds.bin','<f8').reshape(-1,2)
    inside=np.fromfile(q/'inside.bin','?')
    adj=np.fromfile(q/'adj.bin','<i4').reshape(-1,5)
    land=np.fromfile(q/'estimated.bin','i1')==1
    scores=np.fromfile(q/'scores.bin','<f8')
    end=b.HISTORICAL_END
    h=read('政权场/history-regions.json')
    extent=(-20037509,450000,-1000000,20037509)
    rows={}
    for item in read('政权归属场/records.json'):
        if item['relation']!='atlas' or item['start']>=end:continue
        key=item['source']
        rec=h['records'][int(key[5:])]
        if pr.intersects(rec['bounds'],extent):
            if key in rows:raise ValueError(key)
            rows[key]=item
    def shapes():
        with (base/'政权场'/h['binFile']).open('rb') as f:
            for key,r in rows.items():
                rec=h['records'][int(key[5:])]
                f.seek(rec['byteOffset'])
                data=f.read(rec['byteLength'])
                assert sha256(data[32:]).hexdigest()==r['region']
                yield key,pr.shape(data,32,extent)[0]
    dates=np.unique(np.r_[adj[:,2:4].ravel(),[item[k] for item in rows.values() for k in ['start','end']],b.MIN_DAY,end]).astype('<i4')
    dates=dates[dates<=end]
    print('periods',len(dates)-1,'faces',len(xy),'n',len(rows),'est MB',len(dates)*len(xy)*4/1e6)
    values,names=ops.vector('atlasWitnesses',xy,inside,shapes(),rows,dates)
    # Discard dates imported solely from the non-American parts of empires.
    use=np.r_[True,np.any(values[1:]!=values[:-1],axis=1)]|np.isin(dates[:-1],adj[:,2:4])
    dates=np.r_[dates[:-1][use],end].astype('<i4')
    values=values[use]
    print('owners',len(np.unique(values)),'calendar',len(dates)-1,'assigned',np.count_nonzero(values[-1]),'land',land.sum())
    print('early',[(str(np.datetime64('1970-01-01')+np.timedelta64(int(d),'D')),np.count_nonzero(v)) for d,v in zip(dates[:6],values[:6])])
    values.tofile(q/'assignments.bin')
    dates.tofile(q/'dates.bin')
    (q/'owners.json').write_bytes(pr.encode(names))
    print('offscope',xy[land&~inside][:6],len(xy[land&~inside]))

    land=np.fromfile(q/'estimated.bin','i1')==1
    dates=np.fromfile(q/'dates.bin','<i4')
    values=np.fromfile(q/'assignments.bin','<u2').reshape(len(dates)-1,-1)
    adj=np.fromfile(q/'adj.bin','<i4').reshape(-1,5)
    scores=np.fromfile(q/'scores.bin','<f8')
    nodes=np.memmap(q/'nodes.bin',mode='r',dtype='<f8').reshape(-1,2)
    links=np.memmap(q/'links.bin',mode='r',dtype='<u4').reshape(-1,2)
    sides=np.memmap(q/'sides.bin',mode='r',dtype='<u4').reshape(-1,2)
    # The Panama isthmus connects to an excluded continental face.
    foreign=np.unique(sides[nodes[links[:,0],1]<400000])
    foreign=foreign[foreign!=0]
    print('remove nonlocal faces',len(foreign),'old assignments',np.count_nonzero(values[:,foreign]),flush=True)
    values[:,foreign]=65534
    part=ops.vector('datedPartition',adj,land,scores)
    cuts=ops.vector('datedCuts',part,dates,values)
    values[:,foreign]=0
    values.tofile(q/'assignments.bin')
    print('supplemental intervals',len(cuts),flush=True)
    cuts.tofile(q/'dated.bin')
    np.vstack((adj,cuts)).tofile(q/'adj.bin')
    sides=np.memmap(q/'sides.bin',mode='r',dtype='<u4').reshape(-1,2)
    (sides==0).any(axis=1).astype('u1').tofile(q/'coastal.bin')
    additions=[]
    for lines,a,z in ops.vector('splitSegments',q,cuts):
        r=np.empty(len(lines),b.RAW)
        r['xy'],r['start'],r['end']=lines,a,z
        additions.append(r)
    restore=np.concatenate(additions) if additions else np.empty(0,b.RAW)
    print('segments',len(restore))
    restore.tofile(q/'added.raw')
    report=pm.emit_points(base,q,out/'sources')
    if any(p['contradictions'] or p['withoutWitness'] for p in report['periods']):raise ValueError('invalid geometry')
    a,bp=[np.fromfile(out/'sources'/n/'points.bin',pm.POINT) for n in ['省份归属场','政权归属场']]
    bound=ops.vector('pointBindings',q,a)
    with (q/'states.bin').open('wb') as stream:
        for i,row in enumerate(report['periods']):
            state=ops.evaluate_vector('pointPolities',dict(boundaries=bound,provincePoints=a,membership=bp),day=row['day'])
            if np.any(state[foreign,2]) or (state[values[i]!=0,2]!=values[i,values[i]!=0]).any():raise ValueError(row)
            if np.count_nonzero((state[:,0]==np.arange(len(state)))&(state[:,2]!=0))!=row['assigned']:raise ValueError(row)
            state.tofile(stream)
    print('replayed',len(dates)-1,flush=True)
    for n in ['省份归属场','政权归属场']:
        shutil.copytree(out/'sources'/n,out/n,dirs_exist_ok=True)
    rel.build_lines(out)
    print('done',flush=True)
    return assemble(base,root)
