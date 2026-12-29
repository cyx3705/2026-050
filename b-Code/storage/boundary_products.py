"""Materialize changed display directories without re-solving unaffected graphs."""
from contextlib import closing
import json,os,struct,subprocess
from pathlib import Path
from storage import boundary_links as bl,boundary_projection as bp,compile_display as cd,field_store as fs
from storage.field_sources import DATA,cache
from regions import compile_topology as ct

LIVE=Path(DATA).resolve()


def inherit(base,output,part,old,key):
    with (base/'topology.bin').open('rb') as f:
        f.seek(-88,2)
        footer=f.read(88)
    check,length,offset,count=struct.unpack('<64s3Q',footer)
    if check.decode()!=old:raise ValueError('Invalid topology origin')
    limit=length-88
    refs=base/'ranges.txt'
    inherited=refs.read_text('ascii').splitlines() if refs.exists() else []
    n=limit-sum(int(row.split()[0]) for row in inherited)
    if n<0 or n>(base/'topology.bin').stat().st_size-88:raise ValueError('Invalid parent slice')
    if n:inherited.append(f'{n} {old}')
    with cache.write_space(1<<20):
        (output/'ranges.txt').write_text(''.join(row+'\n' for row in inherited),'ascii')
        (output/'topology.bin').write_bytes(key.encode()+footer[64:])
        ct.verify(output/'topology.bin',key,part)
    return {row.split()[1] for row in inherited}


def mesh(after,base,output,key,inputs):
    previous=json.loads((base/'index.json').read_bytes())
    plan=json.loads(cache.point_object(inputs[bp.PLAN]).read_bytes())
    dirty={owner for owner,a,b in plan['boundaryUpdate']['grades'] if a<=10957<b}
    originals={(p.get('source',previous['revision']),p.get('ordinal',i)):p for i,p in enumerate(previous['pages'])}
    if dirty:
        cd.compile_mesh(after,LIVE,inputs,key,output,previous=previous,dirty=sorted(dirty))
    else:
        for i,p in enumerate(previous['pages']):
            if 'source' not in p:p.update(source=previous['revision'],ordinal=i)
        previous['revision']=key
        with cache.write_space(8<<20):(output/'index.json').write_bytes(bp.encode(previous))
    index=json.loads((output/'index.json').read_bytes())
    if index['revision']!=key:raise ValueError('Invalid mesh directory')
    required=set()
    end=0
    for page in index['pages']:
        if 'source' in page:
            ref=originals[page['source'],page['ordinal']]
            if any(ref.get(k)!=page.get(k) for k in ('owner','offset','size','hash','grade','palette','step')):
                raise ValueError('Unbound inherited mesh page')
            required.add(page['source'])
        else:
            if page['offset']!=end:raise ValueError('Gap in new mesh pages')
            end+=page['size']
    if end:
        with (output/'pages.bin').open('rb') as f:
            for page in index['pages']:
                if 'source' not in page and fs.hash_bytes(f.read(page['size']))!=page['hash']:
                    raise ValueError('Invalid mesh page')
            if f.read(1):raise ValueError('Unexpected mesh bytes')
    return required


def dependencies(files):
    # Source-only catalogs have no projected faces or contact tables.
    if any(k in files for k in (bl.arcs.KEY,bp.PLAN,bp.SHAPES,bp.ROWS)):
        missing=set(bl.INPUTS)-files.keys()
        if missing:raise ValueError('Incomplete boundary inputs '+str(sorted(missing)))
        yield cd.LINKS
    if bp.P+'units.idx' in files:
        yield ct.PRODUCTS['units']


def verify(db,product):
    inputs,key,target=cd.display_revision(db,product)
    if not target.is_dir():raise ValueError('Missing '+product+' '+key)
    manifest=cd.check_manifest(target,inputs)
    if product==cd.LINKS:
        names=['index.bin','links.bin']
        bl.verify_origins(target,manifest)
    else:
        path=target/'topology.bin'
        names=['topology.bin']
        if (target/'ranges.txt').exists():names.append('ranges.txt')
        ct.verify(path,key,'units')
        for origin,length in ct.inherited_ranges(path):
            if origin not in manifest.get('requires',()):raise ValueError('Unregistered topology origin')
            parent=cache.asset('display.tiles',product,origin)
            expected=json.loads((parent/'manifest.json').read_bytes())['files']['topology.bin']
            if (parent/'topology.bin').stat().st_size<length or cd.digest(parent/'topology.bin')!=expected:
                raise ValueError('Invalid topology origin')
    if manifest['files']!={name:cd.digest(target/name) for name in names}:
        raise ValueError('Incorrect display digest '+product)


def build_product(live,before,after,product,incidence):
    inputs,key,target=cd.display_revision(after,product)
    previous,old,base=cd.display_revision(before,product)
    if key==old and (target.exists() or product!=cd.LINKS):return
    part=cd.TOPOLOGY.get(product)
    if not target.exists():
        print('Updating',product,flush=True)
        with cache.publication('display.tiles',product,key) as output:
            required=set()
            if product==cd.LINKS:
                changed={k for k in inputs if inputs[k]!=previous[k]}
                if changed-{bp.PLAN} and not incidence:
                    raise ValueError('Missing candidate boundary overlay')
                if '省份归属场/points.bin' in changed and incidence.get('province') is None:
                    raise ValueError('Missing candidate province overlay')
                if bl.arcs.KEY in changed and not incidence['sections']:
                    raise ValueError('Missing candidate arcs')
                if bp.ROWS in changed and bp.ROWS not in incidence['revisions']:
                    raise ValueError('Missing candidate early units')
                if base.exists():verify(before,product)
                else:base=None
                required=bl.compile_links(live,output,base=base,
                                          update=incidence,files=fs.logical_files(after))
            elif part=='units':
                verify(before,product)
                if set(k for k in inputs if inputs[k]!=previous[k])!={'政权归属场/points.json'}:
                    raise ValueError('Changed static unit inputs')
                required=inherit(base,output,part,old,key)
            elif product==cd.POLITY:
                cd.check_manifest(base,previous)
                required=mesh(after,base,output,key,inputs)
            else:raise ValueError('Unknown dependency '+product)
            checks={f.name:cd.digest(f) for f in output.iterdir()}
            (output/'manifest.json').write_bytes(bp.encode(dict(inputs=inputs,files=checks,requires=sorted(required))))
    current=cd.check_manifest(target,inputs)['files']
    if part:ct.verify(target/'topology.bin',key,part)
    print('Verified',product,sum((target/k).stat().st_size for k in current),'new bytes',flush=True)


def products(live,stage,incidence,*,sources_only):
    with closing(fs.reader(live)) as before,closing(fs.reader(stage)) as after:
        before.execute('BEGIN')
        required=tuple(dependencies(fs.logical_files(after)))
        if set(dependencies(fs.logical_files(before)))-set(required):
            raise ValueError('Removed boundary dependencies')
        for product in required if sources_only else cd.PRODUCTS:
            build_product(live,before,after,product,incidence)
        for product in required:
            verify(after,product)
            if product==cd.LINKS:
                _,_,target=cd.display_revision(after,product)
                bl.validate(target,{'index.bin','links.bin'})


def smoke(live,required):
    """Read the switched packs with a fresh 052 reader, before recording promotion."""
    if cd.LINKS not in required:return
    def window(kind,payload=b'',**params):
        params=dict(kind=kind,date='2000-01-01',**{k:str(v) for k,v in params.items()})
        request=bp.encode(dict(version=1,id=1,operation='vector.window',params=params,payloadBytes=len(payload)))
        data=subprocess.run([ct.KERNEL/'build/NomosCompute.exe',live],
            input=struct.pack('<I',len(request))+request+payload,stdout=subprocess.PIPE,
            check=True,timeout=60,env=dict(os.environ,NOMOS_CPP_THREADS='2')).stdout
        size,=struct.unpack_from('<I',data)
        header=json.loads(data[4:4+size])
        body=data[4+size:]
        if header['outcome'] or not body or header['payloadBytes']!=len(body):
            raise ValueError(f'Failed {kind} boundary probe: {header} {body[:120]!r}')
        return body
    # Nonempty Balkan windows in Web Mercator metres and geographic radians.
    lines=window('boundary',west=2000000,south=5100000,east=2180000,north=5300000)
    # One temporary (arc word offset, tier) override exercises the edited path.
    regions=window('regions',struct.pack('<III',1,2,1),year=2000,lon=.341,lat=.754,
                   radius=.017,scale=120,format='bin')
    magic,version,_,count=struct.unpack_from('<4I',regions)
    if len(lines)%32 or magic!=0x4e4d5247 or version!=1 or not count or 32+24*count>len(regions):
        raise ValueError('Invalid boundary probe output')
