"""Build the dated point-derived display and selection caches outside live Data."""
from contextlib import ExitStack,closing
from pathlib import Path
import json
import numpy as np
from storage.field_sources import cache as products
from storage.field_store import DATA,FieldPath,filehash
from storage.operator_library import operators
from storage.political_regions import encode


def build_lines(base):
    products.require_workspace(base)
    g=base/'topology'
    cache=products.point_work(base)
    cache.mkdir(exist_ok=True)
    names=json.loads((base/'政权归属场/index.json').read_bytes())['owners']
    codes=json.loads((FieldPath(DATA)/'政权归属场/index.json').read_bytes())['directory']['codes']
    iso={owner:code for code,owner in reversed(list(codes.items()))}
    dates=np.fromfile(g/'dates.bin','<i4').astype('datetime64[D]')
    specs=[('region-perimeters','region-perimeters'),('region-field','region-segments')]
    with ExitStack() as stack:
        streams=[stack.enter_context((cache/(binary+'.bin')).open('wb')) for _,binary in specs]
        indexes=[[] for _ in streams]
        for level,owner,a,b,lod,bounds,xy in operators().vector('jurisdictionLines',g):
            k=int(level>0)
            f=streams[k]
            indexes[k].append(dict(iso=iso.get(names[owner],'UNK'),level=level,early=False,
                fromYear=int(str(dates[a])[:4]),toYear=int(str(dates[b]-1)[:4]),
                fromDate=str(dates[a]),untilDate=str(dates[b]),lod=lod,
                bounds=bounds,count=len(xy),offset=f.tell()))
            f.write(xy.tobytes())
    for k,(name,binary) in enumerate(specs):
        path=cache/(binary+'.bin')
        print(name,len(indexes[k]),path.stat().st_size)
        doc=dict(schemaVersion=2,crs='EPSG:3857',segments=path.name,
                 segmentSha256=filehash(path),chunks=indexes[k])
        (cache/(name+'.json')).write_bytes(encode(doc))

def prepare(base):
    products.require_workspace(base)
    import struct,shutil
    g=base/'topology'
    cache=products.point_work(base)
    owners=json.loads((base/'政权归属场/index.json').read_bytes())['owners']
    records={}
    dates=np.fromfile(g/'dates.bin','<i4')
    for day in dates[:-1]:records[int(day)]={}
    shutil.copyfile(g/'shapes.bin',cache/'shapes.bin')
    with (cache/'shapes.bin').open('rb') as f:
        for day,owner,offset,size in np.loadtxt(g/'shapes.txt',dtype='i8').tolist():
            # Some exact slivers are narrower than float32 display precision.
            # Keep the authoritative point, never enlarge it or use old ink.
            if not size:
                records[day][owners[owner]]=dict(bounds=[0,0,0,0],byteOffset=offset,byteLength=0)
                continue
            f.seek(offset)
            bounds=struct.unpack('<4d',f.read(32))
            records[day][owners[owner]]=dict(bounds=bounds,byteOffset=offset,byteLength=size)
    boundary=json.loads((base/'边界场/field.json').read_bytes())
    boundary.pop('candidateOnly',None)
    (base/'边界场/modern-field.json').write_bytes(encode(boundary))
    assets={'边界场/modern-field.json':base/'边界场/modern-field.json',
            '边界场/modern-edges.bin':base/'边界场/edges.bin',
            '省份归属场/points.bin':base/'省份归属场/points.bin',
            '政权归属场/points.bin':base/'政权归属场/points.bin'}
    for key in ['省份归属场','政权归属场']:
        meta=json.loads((base/key/'index.json').read_bytes())
        if meta['sha256']!=filehash(base/key/'points.bin'):raise ValueError(key)
        meta.pop('candidateOnly',None)
        path=base/key/'points.json'
        path.write_bytes(encode(meta))
        assets[key+'/points.json']=path
    for name in ['region-field.json','region-perimeters.json','region-perimeters.bin','region-segments.bin','shapes.bin']:
        assets['省份归属场/cache/'+name]=cache/name
    codes=json.loads((FieldPath(DATA)/'政权归属场/index.json').read_bytes())['directory']['codes']
    iso={owner:code for code,owner in reversed(list(codes.items()))}
    units=np.loadtxt(g/'units.txt',dtype='i8')
    with (cache/'units.idx').open('w',encoding='ascii') as f:
        for level,owner,offset,size in units.tolist():
            if owners[owner] in iso:
                print(level,iso[owners[owner]],offset,size,file=f)
    assets['省份归属场/cache/units.idx']=cache/'units.idx'
    assets['省份归属场/cache/units.bin']=g/'units.bin'
    inputs={k:filehash(v) for k,v in assets.items()}
    inputs['边界场/exterior.bin']=meta['boundary']['exterior']
    (cache/'composition.json').write_bytes(encode(dict(version=1,plan='pointPolities',inputs=inputs,
        periods=[dict(start=int(a),end=int(b),records=records[int(a)]) for a,b in zip(dates,dates[1:])])))
    assets['省份归属场/cache/composition.json']=cache/'composition.json'
    return assets


def install(base,root,expected,backup=None,*,verified=None):
    """Append-only install, including source sidecars and a single catalog transaction."""
    import sqlite3,hashlib,os
    from storage.field_store import catalog,GRID,chunks,reader,ingest,physical_layer
    with closing(reader(root)) as current:
        if current.execute("SELECT 1 FROM files JOIN active USING(rev) WHERE path='省份归属场/province-history.json'").fetchone():
            raise ValueError('The frozen 1900 trial cannot replace the unified timeline')
    assets=prepare(base)
    with closing(sqlite3.connect(catalog(root),timeout=60)) as db,db:
        if backup:
            backup.mkdir()
            with closing(sqlite3.connect(catalog(backup))) as dest:db.backup(dest)
        db.execute('BEGIN IMMEDIATE')
        parent,=db.execute('select rev from active').fetchone()
        if parent!=expected:raise ValueError('Data revision changed, verify 1900+ inputs again')
        files=dict(db.execute('select path,object from files join active using(rev)'))
        manifest=json.loads(assets['省份归属场/cache/composition.json'].read_bytes())
        if files['边界场/exterior.bin']!=manifest['inputs']['边界场/exterior.bin']:
            raise ValueError('Exterior mismatch')
        for path,source in assets.items():
            obj=ingest(db,root,source,path)
            layer=physical_layer(db,path)
            if layer!=products.POINT_LAYER:
                with (root/(layer+'.pack')).open('ab') as pack:
                    os.fsync(pack.fileno())
            files[path]=obj
            if obj!=(manifest['inputs'].get(path) or filehash(source)):raise ValueError('Invalid asset '+path)
            h=hashlib.sha256()
            for block in chunks(db,root,obj,layer=layer):h.update(block)
            if h.hexdigest()!=obj:raise ValueError('Readback mismatch '+path)
            print(path,obj,flush=True)
        rev=hashlib.sha256(json.dumps([GRID,sorted(files.items())],separators=(',',':')).encode()).hexdigest()
        if verified is not None and rev!=verified:
            raise ValueError('Release differs from the tested catalog')
        if db.execute('INSERT OR IGNORE INTO revisions VALUES(?,?,1,?)',(rev,parent,json.dumps(GRID))).rowcount:
            db.executemany('INSERT INTO files VALUES(?,?,?)',((rev,n,o) for n,o in files.items()))
        db.execute('update active set rev=?',(rev,))
        print('Installed',rev,flush=True)
        return rev

def compile_states(base,periods):
    """Resolve each change date in bulk. Only the calendar varies between batches."""
    from storage.point_migration import POINT
    graph=base/'topology'
    boundary=json.loads((graph/'source.json').read_bytes())
    def points(name):
        meta=json.loads((base/name/'index.json').read_bytes())
        values=np.fromfile(base/name/'points.bin',POINT)
        if (meta['boundary']!=boundary or meta['coverage']!=[-25567,11323]
                or len(values)!=meta['count'] or meta['sha256']!=filehash(base/name/'points.bin')):
            raise ValueError('Invalid point source '+name)
        return values
    provinces=points('省份归属场')
    ops=operators()
    inputs=dict(boundaries=ops.vector('pointBindings',graph,provinces),
                provincePoints=provinces,membership=points('政权归属场'))
    dates=np.array([p['day'] for p in periods]+[11323],'<i4')
    if dates[0]!=-25567 or (np.diff(dates)<=0).any():raise ValueError('Invalid point calendar')
    dates.tofile(graph/'dates.bin')
    with (graph/'states.bin').open('wb') as stream:
        for row in periods:
            state=ops.evaluate_vector('pointPolities',inputs,day=row['day'])
            if np.count_nonzero((state[:,0]==np.arange(len(state)))&(state[:,2]!=0))!=row['assigned']:
                raise ValueError('Ownership mismatch '+row['date'])
            state.tofile(stream)


def compile_candidate(trial,base):
    """Rebuild the derived files from the three isolated, verified candidate packs."""
    from storage.field_store import reader,chunks
    from storage.point_migration import node_network
    products.require_workspace(base)
    report=json.loads((trial/'report.json').read_bytes())
    if (base.exists() or base.is_relative_to(Path(DATA).resolve()) or report['landDisagreements']
            or any(p['contradictions'] or p['mismatch'] or p['withoutWitness'] for p in report['periods'])):
        raise ValueError('Use a verified trial and a new directory outside Data')
    with closing(reader(trial)) as db:
        db.execute('BEGIN')
        if db.execute('SELECT rev FROM active').fetchone()!=(report['candidateRevision'],):
            raise ValueError('Trial revision changed')
        files=dict(db.execute('SELECT path,object FROM files JOIN active USING(rev)'))
        for layer,names in [('边界场',['field.json','exterior.bin','edges.bin']),
                            ('省份归属场',['points.bin','index.json']),('政权归属场',['points.bin','index.json'])]:
            (base/layer).mkdir(parents=True)
            for name in names:
                path=base/layer/name
                obj=files[layer+'/'+name]
                with path.open('xb') as f:
                    for block in chunks(db,trial,obj,layer=layer):f.write(block)
                if filehash(path)!=obj:raise ValueError(path)
    graph=base/'topology'
    node_network(base/'边界场',graph)
    stats=operators().vector('traceFaces',graph)
    if any(stats[k] for k in ('missing','parityConflicts','eulerDefect')):
        raise ValueError('Invalid point topology')
    np.zeros((graph/'xy.bin').stat().st_size//32,'<u2').tofile(graph/'tags.bin')
    operators().vector('faceAdjacency',graph).tofile(graph/'adj.bin')
    compile_states(base,report['periods'])
    build_lines(base)
    prepare(base)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Compile point caches offline without activating them.')
    parser.add_argument('trial',type=Path,help='Verified storage.point_migration output')
    parser.add_argument('work',type=Path,help='New scratch directory outside Data')
    args=parser.parse_args()
    compile_candidate(args.trial.resolve(),args.work.resolve())
