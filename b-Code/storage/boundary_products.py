"""Materialize changed display directories without re-solving unaffected graphs."""
from contextlib import closing
import json,struct
from pathlib import Path
from storage import boundary_projection as bp, compile_display as cd,field_store as fs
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


def build_product(stage,before,after,product,incidence):
    inputs,key,target=cd.display_revision(after,product)
    previous,old,base=cd.display_revision(before,product)
    if key==old:return
    part=cd.TOPOLOGY.get(product)
    if not target.exists():
        print('Updating',product,flush=True)
        with cache.publication('display.tiles',product,key) as output:
            required=set()
            cd.check_manifest(base,previous)
            if product==cd.LINKS:
                from storage.boundary_links import compile_links, INPUTS
                if any(inputs[k]!=previous[k] for k in INPUTS[2:]):
                    raise ValueError('Perimeter replacement requires new incidence')
                required=compile_links(LIVE,output,base=base,update=incidence)
            elif part=='units':
                if set(k for k in inputs if inputs[k]!=previous[k])!={'政权归属场/points.json'}:
                    raise ValueError('Changed static unit inputs')
                required=inherit(base,output,part,old,key)
            elif product==cd.POLITY:
                required=mesh(after,base,output,key,inputs)
            else:raise ValueError('Unknown dependency '+product)
            checks={f.name:cd.digest(f) for f in output.iterdir()}
            (output/'manifest.json').write_bytes(bp.encode(dict(inputs=inputs,files=checks,requires=sorted(required))))
    current=cd.check_manifest(target,inputs)['files']
    if part:ct.verify(target/'topology.bin',key,part)
    print('Verified',product,sum((target/k).stat().st_size for k in current),'new bytes',flush=True)


def products(stage,incidence):
    with closing(fs.reader(LIVE)) as before,closing(fs.reader(stage)) as after:
        for product in cd.PRODUCTS:
            build_product(stage,before,after,product,incidence)
