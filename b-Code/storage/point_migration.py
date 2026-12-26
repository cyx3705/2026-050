"""DATA-084. Compile point ownership against a pinned, read-only Data revision."""
from contextlib import closing
from pathlib import Path
from hashlib import sha256
import argparse
import json
import struct
import shutil

import numpy as np
from storage.field_sources import logical_files, cache as products

from storage import boundary_field as edges
from storage.field_store import physical_layer, DATA, reader, chunks, filehash, write_blocks
from storage.operator_library import operators
from storage.political_regions import MODERN, encode

SIDES=np.dtype([('xy','<f4',4),('start','<i4'),('end','<i4'),('owner','<i4'),('left','?')])


def inventory(out):
    products.require_workspace(out)
    out.mkdir(parents=True,exist_ok=False)
    with closing(reader(DATA)) as db:
        db.execute('BEGIN')
        files=logical_files(db)
        rev,=db.execute('SELECT rev FROM active').fetchone()
        def copy(path,dest):
            obj=files[path]
            with (out/dest).open('xb') as f:
                for block in chunks(db,DATA,obj,layer=physical_layer(db,path)):
                    f.write(block)
            if filehash(out/dest)!=obj:
                raise ValueError(path)
        for path in ['边界场/field.json',edges.HISTORY,edges.ADMIN,edges.PERIMETER,
                     '政权归属场/index.json']:
            copy(path,Path(path).name)
        for name,layer,prop,dest in [('history-regions.json','内点政权场','binFile','atlas'),
                ('region-field.json','内点政权场','segments','admin'),
                ('region-perimeters.json','内点政权场','segments','perimeter')]:
            copy(layer+'/'+json.loads((out/name).read_bytes())[prop],dest)
        copy(edges.COAST,'coast')
        copy('边界场/edges.bin','edges')
        (out/'revision').write_text(rev,encoding='ascii')


def directed(data):
    n,=struct.unpack_from('<I',data,32)
    components=np.frombuffer(data,'<4f4,2u4',n,36)
    pos=36+24*n
    rings,total=struct.unpack_from('<II',data,pos)
    sizes=np.frombuffer(data,'<u4',rings,pos+8)
    points=np.frombuffer(data,'<f4',total*2,pos+8+4*rings).reshape(-1,2)
    shells=np.zeros(rings,bool)
    shells[components['f1'][:,0]]=True
    return operators().vector('directedSides',points,sizes,shells)


def distribute(data,folder):
    xy=data['xy'].astype('f8',copy=False)
    # Group by the original atlas precision so the two encodings meet.
    x,y=(xy[:,:2]+xy[:,2:]).T
    index=(np.floor(x/2e6).astype('i4')+64)*256+np.floor(y/2e6).astype('i4')+128
    order=np.argsort(index,kind='stable')
    keys=index[order]
    for ids in np.split(order,np.flatnonzero(np.diff(keys))+1):
        if len(ids):
            with (folder/str(index[ids[0]])).open('ab') as f:data[ids].tofile(f)


def extract_sides(root,folder):
    folder.mkdir()
    refs=json.loads((root/'history-regions.json').read_bytes())['records']
    rows=json.loads((root/'index.json').read_bytes())['atlas']
    selected=[r for r in rows if r['relation']=='atlas' and r['source'].startswith('NMHR/')
              and r['end']>edges.HISTORICAL_END and r['start']<MODERN]
    def record(r):return refs[int(r['source'][5:])]
    pending=[]
    owners={}
    with (root/'atlas').open('rb') as f:
        for i,row in enumerate(sorted(selected,key=lambda r:record(r)['byteOffset'])):
            r=record(row)
            f.seek(r['byteOffset'])
            blob=f.read(r['byteLength'])
            if sha256(blob[32:]).hexdigest()!=row['region']:raise ValueError(row['source'])
            xy,left=directed(blob)
            batch=np.empty(len(xy),SIDES)
            batch['xy'],batch['left']=xy,left
            batch['owner']=owners.setdefault(row['owner'],len(owners))
            batch['start']=max(row['start'],edges.HISTORICAL_END)
            batch['end']=min(row['end'],MODERN)
            pending.append(batch)
            if sum(map(len,pending))>=1000000 or i+1==len(selected):
                distribute(np.concatenate(pending),folder)
                pending.clear()
    print('Selected',len(selected),'dated assignments',len(owners),'owners',flush=True)


def source_pages(root):
    meta=json.loads((root/'field.json').read_bytes())
    with (root/'edges').open('rb') as f:
        for page in meta['pages']:
            if f.tell()!=page['offset']:raise ValueError('Invalid page offset')
            yield edges.verify_page(f.read(page['size']),page)


def split_network(root,out):
    meta=json.loads((root/'field.json').read_bytes())
    if 'pointSplits' in meta:raise ValueError('Already split')
    if meta.get('historicalBefore')!='1900-01-01':raise ValueError('Unexpected historical cutoff')
    sides=out/'sides'
    base=out/'base'
    out.mkdir()
    extract_sides(root,sides)
    base.mkdir()
    spool=edges.Spool(base)
    for xy,ends,times in source_pages(root):
        raw=np.empty(len(times),edges.RAW)
        raw['xy']=np.repeat(xy,np.diff(np.r_[0,ends]),axis=0)
        raw['start'],raw['end']=times.T
        raw=raw[raw['end']>edges.HISTORICAL_END]
        if len(raw):spool.write(raw)
    count=0
    for path in sorted(sides.iterdir()):
        rows=np.fromfile(path,SIDES)
        chunk=base/(path.name+'.raw')
        present=np.fromfile(chunk,edges.RAW) if chunk.exists() else np.empty(0,edges.RAW)
        existing=present['xy'][(present['start']<=edges.HISTORICAL_END)&(present['end']>=MODERN)]
        for xy,a,z in operators().vector('sharedFrontiers',rows,existing):
            raw=np.empty(len(xy),edges.RAW)
            raw['xy'],raw['start'],raw['end']=xy,a,z
            spool.write(raw)
            count+=len(raw)
    print('Shared side intervals',count,flush=True)
    meta.update(pointSplits=dict(base=meta['sha256'],first='1900-01-01',until='2000-01-01'),
                stagedCount=meta['periods']+count)
    (base/'inputs.json').write_bytes(encode(meta))
    return restore_contacts(root,out)


def restore_contacts(root,out):
    # A dated split can terminate in the next geographic partition.
    # Resolve aliases globally before the final spatial sort.
    base=out/'base'
    paths=sorted(base.glob('*.raw'))
    def rows():
        for p in paths:
            raw=np.fromfile(p,edges.RAW)
            select=(raw['start']>=edges.HISTORICAL_END)&(raw['end']<=MODERN)
            yield raw,select
    splits=np.concatenate([r[s] for r,s in rows()])
    targets=np.unique(splits['xy'].reshape(-1,2).astype('<f4').view('<u8').ravel())
    candidates=[]
    for r,select in rows():
        points=r['xy'][(~select)&(r['end']>edges.HISTORICAL_END)].reshape(-1,2)
        keys=points.astype('<f4').view('<u8').ravel()
        ix=np.searchsorted(targets,keys)
        hit=targets[np.minimum(ix,len(targets)-1)]==keys
        if hit.any():candidates.append(points[hit])
    if candidates:
        splits['xy']=operators().vector('restoreVertices',splits['xy'],np.vstack(candidates))
    resolved=out/'resolved'
    resolved.mkdir()
    spool=edges.Spool(resolved)
    for raw,select in rows():
        if not select.all():spool.write(raw[~select])
    if len(splits):spool.write(splits)
    shutil.copyfile(base/'inputs.json',resolved/'inputs.json')
    return resolved

def node_network(folder,work):
    products.require_workspace(work)
    from storage import boundary_cycles as cycles
    import subprocess
    work.mkdir(parents=True)
    exe=cycles.compile_tool(work)
    meta=cycles.unpack(folder,(folder/'exterior.bin').read_bytes(),work)
    subprocess.run([exe,'contacts'],cwd=work,check=True)
    cycles.intersection_cuts(work,arrangement=True)
    subprocess.run([exe,'node-all'],cwd=work,check=True)
    (work/'source.json').write_bytes(encode(dict(edges=meta['sha256'],exterior=meta['exterior']['sha256'])))

def recover_levels(root,graph):
    def sources():
        # Stronger evidence takes precedence on coincident submissions.
        for level in (2,1,0):
            name,meta,path=(('admin','region-field.json',edges.ADMIN) if level else
                            ('perimeter','region-perimeters.json',edges.PERIMETER))
            data=np.memmap(root/name,mode='r',dtype='<f8').reshape(-1,4)
            for p in json.loads((root/meta).read_bytes())['chunks']:
                if not edges.include_chunk(path,p) or p['level']!=level:continue
                start=p['offset']//32
                yield p['iso'],level,data[start:start+p['count']]
    xy=np.memmap(graph/'xy.bin',mode='r',dtype='<f8').reshape(-1,4)
    tags,labels=operators().vector('edgeSources',xy,sources())
    tags.tofile(graph/'tags.bin')
    (graph/'iso.json').write_bytes(encode(labels))
    print('Matched',np.bincount(tags[tags!=0]%4),'unmatched',int((tags==0).sum()),flush=True)

def since_1900(resolved,out,root):
    """Stage only the modern time slice. Never replace an all-time package with it."""
    out.mkdir()
    base=out/'raw'
    base.mkdir()
    meta=json.loads((resolved/'inputs.json').read_bytes())
    total=0
    for p in sorted(resolved.glob('*.raw')):
        raw=np.fromfile(p,edges.RAW)
        raw=raw[raw['end']>edges.HISTORICAL_END]
        raw['start']=np.maximum(raw['start'],edges.HISTORICAL_END)
        if len(raw):
            raw.tofile(base/p.name)
            total+=len(raw)
    meta.pop('northAmericanShore',None)
    meta.update(stagedCount=total,historicalCount=0,coverageStart='1900-01-01',
                counts={'since1900':total},candidateOnly=True)
    (base/'inputs.json').write_bytes(encode(meta))
    folder=out/'边界场'
    edges.compile_pages(base,folder)
    shutil.copyfile(root/'coast',folder/'exterior.bin')
    edges.verify(folder)

def atlas_records(root,rows):
    from storage.political_regions import shape,modern
    h=json.loads((root/'history-regions.json').read_bytes())
    extent=(-3e7,-3e7,3e7,3e7)
    with (root/'atlas').open('rb') as f:
        def read(record):
            f.seek(record['byteOffset'])
            raw=f.read(record['byteLength'])
            if len(raw)!=record['byteLength']:raise ValueError('Incomplete atlas')
            return raw
        for key in sorted(rows):
            if not key.startswith('NMHR/'):continue
            raw=read(h['records'][int(key[5:])])
            if sha256(raw[32:]).hexdigest()!=rows[key]['region']:raise ValueError(key)
            geometry,pos=shape(raw,32,extent)
            yield key,geometry
        raw=read(h['modernSnapshot'])
        refs=modern(raw,extent,with_ref=True)
        for (owner,_,geo),(name,_,ref) in zip(modern(raw,extent),refs,strict=True):
            key='NMCC/'+owner
            if owner!=name or ref!=rows[key]['region']:raise ValueError(key)
            yield key,geo


def point_sources(root,graph):
    from storage.political_regions import END
    rows=[r for r in json.loads((root/'index.json').read_bytes())['atlas']
          if r['end']>edges.HISTORICAL_END and r['relation']=='atlas']
    meta={r['source']:r for r in rows}
    if len(rows)!=len(meta):raise ValueError('Duplicate source keys')
    dates=np.array(sorted({max(edges.HISTORICAL_END,r[key]) for r in rows
                          for key in ('start','end')}),dtype='<i4')
    if dates[0]!=edges.HISTORICAL_END or dates[-1]!=END:raise ValueError('Coverage mismatch')
    xy=np.fromfile(graph/'seeds.bin','<f8').reshape(-1,2)
    land=np.fromfile(graph/'estimated.bin','i1')
    if land.min()<0 or land.max()>1:raise ValueError('Unclassified face')
    values,labels=operators().vector('atlasWitnesses',xy,land==1,atlas_records(root,meta),meta,dates)
    values.tofile(graph/'assignments.bin')
    dates.tofile(graph/'dates.bin')
    (graph/'owners.json').write_bytes(encode(labels))
    print('Atlas',len(rows),'records',len(labels)-1,'owners',len(dates)-1,'periods',flush=True)


POINT=np.dtype([('xy','<f8',2),('id','<u4'),('start','<i4'),('end','<i4')])


POINT_V2=np.dtype([('xy','<f8',2),('id','<u4'),('level','<u2'),('priority','<i2'),
                   ('flags','u1'),('reserved','u1',3),('start','<i4'),('end','<i4')])
ENCODING_V2='f64x2-u32-u16-i16-u8x4-i32x2-le'
OWNERSHIP, PAINT_ONLY, UNDERLAY, REQUIRES_OWNER, CONTACT=1,2,4,8,16


def point_records(meta,raw,*,ownership=False):
    """Validate the wire contract before selecting the sovereign graph."""
    version=meta.get('version')
    if version==1 and meta['encoding']=='f64x2-u32-i32x2-le':
        dtype=POINT
    elif version==2 and meta['encoding']==ENCODING_V2:
        dtype=POINT_V2
    else:raise ValueError('Unsupported point wire format')
    rows=np.frombuffer(raw,dtype)
    if (len(rows)!=meta['count'] or np.any(rows['start']>=rows['end']) or
            not np.isfinite(rows['xy']).all() or np.any(rows['end']>edges.POLITICAL_END)):
        raise ValueError('Invalid point records')
    if version==1:return rows
    levels=meta['levels']
    flags=rows['flags']
    ids=[p['pointId'] for p in meta['polities']]
    if (not levels or levels[0]!='base' or len(set(levels))!=len(levels)
            or not np.isin(rows['id'],ids).all() or np.any(rows['level']>=len(levels))
            or rows['reserved'].any() or np.any(flags>31) or not np.isin(flags&3,[1,2]).all()
            or np.any(((flags&CONTACT)!=0)&((flags&UNDERLAY)==0))
            or np.any(((flags&PAINT_ONLY)!=0)&(rows['level']==0))):
        raise ValueError('Invalid point role, level or reserved bytes')
    if not ownership:return rows
    # Subdivision witnesses annotate an existing sovereign parent.
    formal=rows[((flags&OWNERSHIP)!=0)&(rows['level']==0)]
    if len(formal)!=meta.get('baseCount',len(formal)):raise ValueError('Invalid sovereign witness count')
    result=np.empty(len(formal),POINT)
    for name in POINT.names:result[name]=formal[name]
    return result


def emit_points(root,graph,out):
    xy=np.fromfile(graph/'seeds.bin','<f8').reshape(-1,2)
    dates=np.fromfile(graph/'dates.bin','<i4')
    adj=np.fromfile(graph/'adj.bin','<i4').reshape(-1,5)
    land=np.fromfile(graph/'estimated.bin','i1')==1
    scores=np.fromfile(graph/'scores.bin','<f8')
    values=np.memmap(graph/'assignments.bin',dtype='<u2',mode='r',shape=(len(dates)-1,len(xy)))
    index=operators().vector('datedPartition',adj,land,scores)
    runs,stats=operators().vector('compilePoints',index,dates,values)
    out.mkdir()
    for label,data in zip(('省份归属场','政权归属场'),runs):
        folder=out/label
        folder.mkdir()
        points=np.empty(len(data),POINT)
        points['xy']=xy[data[:,0]]
        points['id'],points['start'],points['end']=data[:,1:].T
        if not np.isfinite(points['xy']).all():raise ValueError('Invalid point')
        points.tofile(folder/'points.bin')
        index=dict(version=1,coverage=[int(dates[0]),int(dates[-1])],count=len(points),
                   geometry='point',crs='EPSG:3857',epoch='1970-01-01',interval='[start,end)',
                   encoding='f64x2-u32-i32x2-le',sha256=filehash(folder/'points.bin'),
                   boundary=json.loads((graph/'source.json').read_bytes()),candidateOnly=True)
        if label=='政权归属场':
            index['owners']=json.loads((graph/'owners.json').read_bytes())
        (folder/'index.json').write_bytes(encode(index))
        print(label,len(points),flush=True)
    report=dict(revision=(root/'revision').read_text(),topology=json.loads((graph/'trace.json').read_bytes()),
                periods=stats,activated=False)
    (out/'report.json').write_bytes(encode(report))
    print(stats[0],stats[-1],flush=True)
    return report

def repair_periods(base,graph,target):
    dates=np.fromfile(graph/'dates.bin','<i4')
    adj=np.fromfile(graph/'adj.bin','<i4').reshape(-1,5)
    land=np.fromfile(graph/'estimated.bin','i1')==1
    scores=np.fromfile(graph/'scores.bin','<f8')
    values=np.memmap(graph/'assignments.bin',dtype='<u2',mode='r',shape=(len(dates)-1,len(land)))
    ops=operators()
    index=ops.vector('datedPartition',adj,land,scores)
    cuts=ops.vector('datedCuts',index,dates,values)
    target.mkdir()
    cuts.tofile(target/'reinstated.bin')
    print('Reinstated pairs',len(cuts),flush=True)
    raw=target/'raw'
    shutil.copytree(base/'raw',raw)
    spool=edges.Spool(raw)
    added=0
    for xy,start,end in ops.vector('splitSegments',graph,cuts):
        rows=np.empty(len(xy),edges.RAW)
        rows['xy'],rows['start'],rows['end']=xy,start,end
        spool.write(rows)
        added+=len(rows)
    meta=json.loads((raw/'inputs.json').read_bytes())
    meta['stagedCount']+=added
    meta['pointSplits']['supplementalIntervals']=added
    meta['pointSplits']['until']='2001-01-01'
    meta['counts']['reinstated']=added
    (raw/'inputs.json').write_bytes(encode(meta))
    folder=target/'边界场'
    edges.compile_pages(raw,folder)
    shutil.copyfile(base/'边界场/exterior.bin',folder/'exterior.bin')
    edges.verify(folder)
    print('Supplemental intervals',added,flush=True)

def pack_candidates(base,out):
    """Write isolated packs. This routine has no path for publishing to live Data."""
    from storage.field_store import catalog,SCHEMA
    import sqlite3
    inputs={'边界场':(base/'边界场',('field.json','edges.bin','exterior.bin')),
            **{label:(base/'candidate'/label,('index.json','points.bin'))
               for label in ['省份归属场','政权归属场']}}
    parent=json.loads((base/'candidate/report.json').read_bytes())['revision']
    paths={label+'/'+item:filehash(root/item) for label,(root,names) in inputs.items() for item in names}
    revision=sha256(encode([parent,paths])).hexdigest()
    out.mkdir()
    with closing(sqlite3.connect(catalog(out))) as db,db:
        db.executescript(SCHEMA)
        db.execute('INSERT INTO revisions VALUES(?,?,?,?)',(revision,parent,1,'{}'))
        for label,(root,names) in inputs.items():
            with (out/(label+'.pack')).open('xb') as stream:
                for name in names:
                    with (root/name).open('rb') as f:
                        key=write_blocks(db,stream,f)
                    if key!=paths[label+'/'+name]:raise ValueError(name)
                    db.execute('INSERT INTO files VALUES(?,?,?)',(revision,label+'/'+name,key))
        db.execute('INSERT INTO active VALUES(1,?)',(revision,))
    return revision,read_points(out,paths)


def read_points(out,paths):
    # New candidate layers are intentionally absent from the live allow-list.
    # Replay the physical blocks through the isolated directory and check both
    # object and individual block hashes before loading any point.
    points={}
    with closing(reader(out)) as db:
        for path,expected in paths.items():
            label,name=path.split('/')
            key,=db.execute('SELECT object FROM files JOIN active USING(rev) WHERE path=?',(path,)).fetchone()
            h=sha256()
            point_data=bytearray()
            for blob in chunks(db,out,key,layer=label):
                h.update(blob)
                if name=='points.bin':point_data.extend(blob)
            if key!=h.hexdigest() or key!=expected:raise ValueError('Corrupt object '+path)
            if name=='points.bin':points[label]=np.frombuffer(point_data,POINT)
    return [points['省份归属场'],points['政权归属场']]



def export_review(out,xy,review):
    """One row per interval, identified by an interior EPSG:3857 point."""
    import gzip
    epoch=np.datetime64('1970-01-01')
    dates={}
    with gzip.open(out/'review.csv.gz','wt',encoding='utf8',newline='') as all_rows, \
            (out/'review-connected.csv').open('w',encoding='utf8',newline='') as focus:
        header='start,end_exclusive,x_3857,y_3857,owner_missing,isolated_missing,province_deferred\n'
        all_rows.write(header)
        focus.write(header)
        for batch in review:
            for t in np.unique(batch[:,2:]):
                if t not in dates:dates[t]=str(epoch+np.timedelta64(int(t),'D'))
            for i,flag,start,end in batch.tolist():
                x,y=xy[i]
                line=f'{dates[start]},{dates[end]},{float(x)},{float(y)},{int(bool(flag&3))},{flag&1},{flag>>2}\n'
                all_rows.write(line)
                if flag!=1:focus.write(line)


def check_points(base,out,points):
    g=base/'topology'
    xy=np.fromfile(g/'seeds.bin','<f8').reshape(-1,2)
    land=np.fromfile(g/'estimated.bin','i1')==1
    dates=np.fromfile(g/'dates.bin','<i4')
    adj=np.fromfile(g/'adj.bin','<i4').reshape(-1,5)
    scores=np.fromfile(g/'scores.bin','<f8')
    vals=np.memmap(g/'assignments.bin',mode='r',dtype='<u2',shape=(len(dates)-1,len(land)))
    part=operators().vector('datedPartition',adj,land,scores)
    review=[]
    replay=operators().vector('replayPoints',part,dates,xy,points,vals,review=review)
    export_review(out,xy,review)
    return replay

def verify_candidates(base,out):
    from storage.planet_topology import Network
    g=base/'topology'
    report=json.loads((base/'candidate/report.json').read_bytes())
    rev,points=pack_candidates(base,out)
    xy=np.fromfile(g/'seeds.bin','<f8').reshape(-1,2)
    land=np.fromfile(g/'estimated.bin','i1')==1
    if not np.isfinite(xy).all():raise ValueError('Missing interior witness')
    coast=np.memmap(g/'coast.bin',mode='r',dtype='<f8').reshape(-1,4)
    terrain=Network(coast,g)
    errors=0
    try:
        for i in range(1,len(xy),100000):
            pts=xy[i:i+100000]
            errors+=int(((terrain.classify(np.tile(pts,(1,2)))!=3)!=land[i:i+len(pts)]).sum())
    finally:
        terrain.close()
    replay=check_points(base,out,points)
    for period,r in zip(report['periods'],replay,strict=True):
        if period['day']!=r['day'] or period['nationalPairs']!=r['borders']:
            raise ValueError('Border replay failed')
        period.update(r)
        period['date']=str(np.datetime64('1970-01-01')+np.timedelta64(period['day'],'D'))
    report.update(candidateRevision=rev,landDisagreements=errors,landAtoms=int(land.sum()),
                  provinceRecords=len(points[0]),ownershipRecords=len(points[1]))
    (out/'report.json').write_bytes(encode(report))
    if (errors or any(report['topology'][k] for k in ['missing','eulerDefect','parityConflicts'])
            or any(p['mismatch'] or p['contradictions'] or p['withoutWitness'] for p in report['periods'])):
        raise ValueError('Candidate topology or ownership is inconsistent')
    return report

def reconstruct(root,base):
    graph=base/'topology'
    node_network(base/'边界场',graph)
    stats=operators().vector('traceFaces',graph)
    if any(stats[k] for k in ('eulerDefect','parityConflicts','missing')):
        raise ValueError('Invalid planar arrangement')
    recover_levels(root,graph)
    operators().vector('faceAdjacency',graph).tofile(graph/'adj.bin')
    point_sources(root,graph)
    return graph


def main():
    parser=argparse.ArgumentParser(description='Isolated 1900–2000 closed-face trial. No publication.')
    parser.add_argument('work',type=Path,help='New scratch directory on a local disk')
    parser.add_argument('output',type=Path,help='New output directory for candidate packs')
    args=parser.parse_args()
    work=args.work.resolve()
    out=args.output.resolve()
    if work.exists() or out.exists() or any(p.is_relative_to(Path(DATA).resolve()) for p in [work,out]):
        raise ValueError('Use new directories outside live Data')
    work.mkdir(parents=True)
    root=work/'inputs'
    inventory(root)
    initial=work/'initial'
    resolved=split_network(root,work/'split')
    since_1900(resolved,initial,root)
    graph=reconstruct(root,initial)
    final=work/'replay'
    repair_periods(initial,graph,final)
    graph=reconstruct(root,final)
    emit_points(root,graph,final/'candidate')
    print('Verified isolated trial',verify_candidates(final,out)['candidateRevision'])


if __name__=='__main__':
    main()
