"""DATA-DISPLAY-001. Compile immutable, revision-specific display products from the active field packs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, ExitStack
import gzip
from hashlib import sha256, file_digest
import json
import os
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np

from regions import compile_topology
from storage.field_sources import cache, logical_keys
from storage.operator_library import operators
from storage.field_store import DATA, reader, stored, chunks
from nomos_fields import GLOBAL_CHANNELS, SOURCE_FOLDERS, POINT_PREFIX

ROOT = Path(DATA)
EXTERIOR=SOURCE_FOLDERS['boundaries']+'/exterior.bin'
LINKS = 'boundary-links-v1'
COAST = 'coast-index-v1'
EXACT = 'exterior-ranges-v1'
POLITY = 'polity-mesh-v1'
MESH_INPUTS = (POINT_PREFIX+'composition.json', SOURCE_FOLDERS['membership']+'/points.json', POINT_PREFIX+'shapes.bin')
GLOBAL = tuple(SOURCE_FOLDERS[channel['source']] for channel in GLOBAL_CHANNELS)
LAYERS = {'population': SOURCE_FOLDERS['populationDensity'], 'building': SOURCE_FOLDERS['building']}


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


TOPOLOGY = {product: part for part, product in compile_topology.PRODUCTS.items()}


URBAN = 'urban-residents-v1'
URBAN_INPUTS = ('城市场/urban-2025.bin', '人口密度场/tiles.bin', '人口密度场/field.json')


def compile_residents(root, dest):
    from storage.field_sources import FieldPath, native_array
    data = FieldPath(root)
    info = json.loads((data/'城市场/urban-2025.json').read_bytes())
    meta = json.loads((data/URBAN_INPUTS[2]).read_bytes())
    w, h, tile = 32768, 16384, 256
    if ((info['year'], info['width'], info['height']) != (2025, w, h)
            or (meta['year'], meta['width'], meta['height'], meta['tile'], meta['channels'])
            != (2025, w, h, tile, ['populationDensity', 'admin1'])):
        raise ValueError('Unaligned urban and density grids')
    raw = (data/URBAN_INPUTS[0]).read_bytes()
    cells = np.frombuffer(raw, '<u4')
    if (not len(cells) or len(cells) != info['count'] or sha256(raw).hexdigest() != info['sha256']
            or cells[-1] >= w*h or np.any(cells[1:] <= cells[:-1])):
        raise ValueError('Invalid urban cells')
    tiles = native_array(data/URBAN_INPUTS[1], '<f4', shape=(h//tile, w//tile, tile, tile, 2))
    y, x = np.divmod(cells, w)
    counts = operators().urban_residents(tiles[y//tile, x//tile, y%tile, x%tile, 0], y, 360/w)
    if np.any(counts < 0) or not np.isfinite(counts).all():
        raise ValueError('Invalid urban residents')
    with cache.write_space(int(counts.size)*4):
        counts.astype('<f4', copy=False).tofile(dest/'residents.bin')


def compile_coast(db, root, key, dest):
    core = os.environ.get('NOMOS_CORE_DIR') or Path(__file__).resolve().parents[3]/'2026-052-NomosCore'
    size, = db.execute('SELECT size FROM objects WHERE hash=?', (key,)).fetchone()
    command = ['node', Path(__file__).with_name('compile_coast.mjs'), core, str(size), key, dest/'index.bin']
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        with process.stdin as pipe:
            for block in chunks(db, root, key, layer=SOURCE_FOLDERS['boundaries']):
                pipe.write(block)
        if process.wait():
            raise RuntimeError('Failed to compile full-resolution coast index')


def compile_mesh(db, root, inputs, key, dest, *, previous=None, dirty=None):
    core = os.environ.get('NOMOS_CORE_DIR') or Path(__file__).resolve().parents[3]/'2026-052-NomosCore'
    command = ['node', Path(__file__).with_name('compile_polity_mesh.mjs'), core, key, dest]
    composition, points, shapes = inputs.values()
    record = json.loads(b''.join(chunks(db, root, composition)))
    if previous is None:
        names = b''.join(chunks(db, root, points)).decode('utf8')
    else:
        from storage.field_sources import DATA
        meta=json.loads((DATA/'政权归属场/points.json').read_bytes())
        meta['boundary']['edges']=record['inputs']['边界场/edges.bin']
        names=json.dumps(meta,ensure_ascii=False,separators=(',',':'))
        if sha256(names.encode()).hexdigest()!=points:raise ValueError('Unexpected polity names')
    identities = {name: stored(db, name) for name in logical_keys(record['inputs'])}
    identities['政权归属场/inks.json']=stored(db,'政权归属场/inks.json')
    ownership=json.loads(b''.join(chunks(db,root,identities['内点政权场/membership-levels.json'])))
    if ownership['version']!=3:raise ValueError('Missing owner face directory')
    world={w['owner']:w for w in ownership['windows'] if w['start']<=10957<w['end']}
    payload = json.dumps(dict(composition=record, points=names, inputs={**identities, **inputs},
                              world=world, levels=ownership['levels'],previous=previous,dirty=dirty),
                         ensure_ascii=False).encode('utf8')
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        with process.stdin as pipe:
            pipe.write(len(payload).to_bytes(4, 'little'))
            pipe.write(payload)
            pipe.flush()
            ranges = json.loads(process.stdout.readline())
            for start, length,owner in ranges:
                for block in chunks(db, root, shapes, start, start+length):
                    pipe.write(block)
                if owner in world:
                    row=world[owner]
                    if row['offset']!=start or row['length']!=length:raise ValueError('Mismatched ownership geometry')
                    pos=row['index']
                    for block in chunks(db,root,identities['内点政权场/ownership.idx'],pos,pos+row['size']):
                        pipe.write(block)
        if process.wait():
            raise RuntimeError('Failed to compile polity mesh')


def sources(db, product):
    if product == LINKS:
        from storage.boundary_links import INPUTS
        return {name: stored(db,name) for name in INPUTS}
    if product == POLITY:
        return {name: stored(db, name) for name in MESH_INPUTS}
    if product in (COAST, EXACT):
        return {EXTERIOR: stored(db, EXTERIOR)}
    if product == URBAN:
        return {name: stored(db, name) for name in URBAN_INPUTS}
    if product in TOPOLOGY:
        return compile_topology.inputs(db, TOPOLOGY[product])
    if product == 'ethnicity':
        from storage.ethnicity_display import sources as ethnicity_sources
        return ethnicity_sources(db)
    if product == 'global':
        names = [layer+'/'+name for layer,channel in zip(GLOBAL, GLOBAL_CHANNELS)
                 for name in ([channel['object']] if 'object' in channel else ['field.json','tiles.bin'])]
    else:
        layer = LAYERS[product.split('-')[0]]
        names = [layer+'/detail/index.json'] if product.endswith('-fine') else [layer+'/tiles.bin']
    return {name: stored(db, name) for name in names}


def compile_fine(db, product, inputs, dest, root=ROOT):
    import cupy as cp
    layer = LAYERS[product.split('-')[0]]
    index = json.loads(b''.join(chunks(db, root, next(iter(inputs.values())), layer=layer)))
    grid = index['grid']
    size = grid['tile']
    step = np.pi / (180*grid['pixelsPerDegree'])
    seconds = 3600 / grid['pixelsPerDegree']
    prefix = f'{seconds:g}-' if seconds.is_integer() else str(seconds)+'-'
    files = [(key, value) for key, value in index['tiles'].items()
             if key.startswith(prefix) and value != 'empty']
    if not files or grid['encoding'] != 'f32-le':
        raise ValueError('Missing float detail tiles')
    def decode(blob):
        raw = gzip.decompress(blob)
        if len(raw) != size*size*4:
            raise ValueError('Bad detail tile')
        return np.frombuffer(raw, '<f4')

    kernel = operators().kernel('encodeDetail')
    spans = {}
    with ThreadPoolExecutor(8) as pool, cache.binary_writer(dest/'fine.bin') as pack:
        for start in range(0, len(files), 24):
            batch = files[start:start+24]
            decoded, north = [], []
            for key, name in batch:
                obj = stored(db, f'{layer}/detail/{name}.f32.gz')
                if not obj.startswith(name):
                    raise ValueError('Detail checksum mismatch')
                decoded.append(pool.submit(decode, b''.join(chunks(db, root, obj, layer=layer))))
                north.append(np.deg2rad(index['north'])-int(key.split('-')[2])*size*step)
            raw = cp.asarray(np.stack([f.result() for f in decoded]))
            out = cp.empty(raw.shape, cp.uint8)
            kernel(((size*size+255)//256, len(batch)), (256,),
                   (raw, cp.asarray(north), np.float64(step), np.int32(size),
                    np.int32(layer == LAYERS['building']), out))
            encoded = pool.map(lambda row: gzip.compress(row, compresslevel=1, mtime=0), out.get())
            for (key, _), blob in zip(batch, encoded):
                token = sha256(blob).hexdigest()[:24]
                if token not in spans:
                    spans[token] = [pack.tell(), len(blob)]
                    pack.write(blob)
                index['tiles'][key] = token
            if start % 2400 == 0:
                print(product, start, '/', len(files), flush=True)
    index['displayEncoding'] = 'r8'
    for name, obj in [('index', index), ('ranges', spans)]:
        (dest/(name+'.json')).write_text(json.dumps(obj, separators=(',', ':')), 'utf8')



def exterior_land(raw):
    """Evaluate land parity on the GPU using the directed boundary cycles."""
    import cupy as cp
    import struct
    code = Path(__file__).with_name('display.cu').read_text('utf8')
    kernels = cp.RawModule(code=code, options=('--fmad=false',))
    cross = kernels.get_function('crossings')
    bits = cp.zeros((16384,1024),cp.uint32)
    pos = 4
    blocks = []
    count = 0
    def flush():
        if blocks:
            edges=cp.asarray(np.concatenate(blocks))
            cross(((len(edges)+255)//256,),(256,),(edges,np.int32(len(edges)),bits))
            blocks.clear()
    for _ in range(struct.unpack_from('<I',raw)[0]):
        n, = struct.unpack_from('<I',raw,pos)
        xy=np.frombuffer(raw,'<f8',n*2,pos+4).reshape(-1,2)
        if n<4 or not np.array_equal(xy[0],xy[-1]):
            raise ValueError('Open boundary cycle')
        pos+=4+16*n
        blocks.append(np.lib.stride_tricks.sliding_window_view(xy.reshape(-1),4)[::2])
        count+=n-1
        if count>=1000000 or len(blocks)>=40000:
            flush()
            count=0
    flush()
    if pos!=len(raw):
        raise ValueError('Invalid exterior size')
    land=cp.empty((16384,32768),cp.uint8)
    kernels.get_function('scanLand')((16384,),(1024,),(bits,land))
    return land


def exterior_bands(raw):
    import cupy as cp
    land=exterior_land(raw)
    code = Path(__file__).with_name('display.cu').read_text('utf8')
    kernels = cp.RawModule(code=code, options=('--fmad=false',))
    vertical=cp.empty_like(land)
    kernels.get_function('verticalDistance')((128,),(256,),(land,vertical))
    band=cp.empty(128*256*256,cp.float32)
    distance=kernels.get_function('distanceBand')
    for row in range(64):
        distance((128,256),(256,),(land,vertical,np.int32(row),band))
        yield band

def global_sizes():
    sizes = {f'{c}-{level}.bin': (32768 >> level)*(16384 >> level)*4
             for c in range(5) for level in range(5)}
    sizes.update({'overview.bin': 2048*1024*16, 'river.bin': 2048*1024*4})
    return sizes


def compile_grid(db, product, inputs, dest, root=ROOT, *, boundary_root=None):
    if product == 'global':
        cache.require_space(sum(global_sizes().values()),fresh=True)
    import cupy as cp
    code = Path(__file__).with_name('display.cu').read_text('utf8')
    scale = cp.RawKernel(code, 'scale', options=('--fmad=false',))
    density = operators().kernel('encodeOverview')
    overview = {}
    for name, obj in inputs.items():
        if name!=EXTERIOR and not name.endswith('/tiles.bin'):
            continue
        layer = name.split('/')[0]
        stride = 2 if layer == LAYERS['population'] else 1
        source = boundary_root if name==EXTERIOR and boundary_root is not None else root
        stream = iter(chunks(db, source, obj, layer=layer))
        if name==EXTERIOR:
            stream=exterior_bands(b''.join(stream))
        if product == 'global':
            channels = [GLOBAL.index(layer)]
            # Emit whole tile rows, including at lower resolutions. Only the
            # final, on-disk representation crosses back from the GPU.
            buffers = {(c, l): cp.empty((1 << l, 128, 256 >> l, 256 >> l), cp.float32)
                       for c in channels for l in range(5)}
        else:
            image = cp.empty((4096, 8192), cp.uint8)
        for row in range(64):
            if name==EXTERIOR:
                raw=next(stream)
            else:
                data = b''.join(next(stream) for _ in range(128*stride))
                if len(data) != 128*stride*256*256*4:
                    raise ValueError('Invalid source row '+name)
                raw = cp.asarray(np.frombuffer(data, '<f4'))
            if product != 'global':
                density((16, 128), (256,), (raw, np.int32(row*128), np.int32(product=='building'), image))
                continue
            for (c, level), band in buffers.items():
                n = 1 << level
                side = 256 >> level
                scale((16 if level==4 else side*side//256, 128), (256,),
                      (raw, band[row % n], np.int32(level), np.int32(c)))
                if (row+1) % n:
                    continue
                tiles = band.reshape(n, 128//n, n, side, side).transpose(1, 0, 3, 2, 4)
                with cache.write_space(int(tiles.nbytes)), (dest/f'{c}-{level}.bin').open('ab') as f:
                    f.write(cp.ascontiguousarray(tiles).get())
                if level == 4:
                    if c not in overview:
                        overview[c] = cp.empty((1024, 2048), cp.float32)
                    overview[c][row//16*256:row//16*256+256] = band.transpose(0,2,1,3).reshape(256,2048)
        if next(stream, None) is not None:
            raise ValueError('Excess tile data')
        print('Compiled', layer, flush=True)
    if product == 'global':
        with cache.write_space(sum(int(overview[i].nbytes) for i in range(5))):
            cp.stack([overview[i] for i in range(4)], axis=-1).get().tofile(dest/'overview.bin')
            overview[4].get().tofile(dest/'river.bin')
    else:
        raw = image.get().tobytes()
        encoded = gzip.compress(raw, compresslevel=5, mtime=0)
        with cache.write_space(len(raw)+len(encoded)):
            (dest/'density.bin').write_bytes(raw)
            (dest/'density.r8.gz').write_bytes(encoded)


def validate_files(product, directory, names, revision, *, db=None):
    if product == LINKS:
        from storage.boundary_links import validate
        return validate(directory, names)
    if product == 'ethnicity':
        from storage.ethnicity_display import validate
        return validate(directory, names, revision)
    if product == POLITY:
        index = json.loads((directory/'index.json').read_bytes())
        if index['revision'] != revision or not index['countries'] or index['steps'] != [0, 256, 1024]:
            raise ValueError('Invalid polity mesh')
        with ExitStack() as scope:
            sources={}
            local=0
            ranges = [[0]*3 for _ in index['countries']]
            labels = []
            for p in index['pages']:
                source=p.get('source',revision)
                if source not in sources:
                    base=directory if source==revision else cache.asset('display.tiles',product,source)
                    sources[source]=scope.enter_context((base/'pages.bin').open('rb'))
                f=sources[source]
                if 'source' in p:f.seek(p['offset'])
                else:local+=p['size']
                if not 0 <= p['owner'] < len(ranges) or p['offset'] != f.tell() or not 0 < p['size'] <= 64*1024**2:
                    raise ValueError('Invalid polity page range')
                block = f.read(p['size'])
                if sha256(block).hexdigest() != p['hash']:
                    raise ValueError('Polity page digest mismatch')
                raw = gzip.decompress(block)
                if len(raw) != p['bytes']:
                    raise ValueError('Invalid polity page length')
                if p['step'] == -1:
                    labels.append(p['owner'])
                else:
                    count = int.from_bytes(raw[:4], 'little')
                    vertices = int.from_bytes(raw[4:8], 'little')
                    if len(raw) != 8+count*24+vertices*8:
                        raise ValueError('Invalid parity block')
                    ranges[p['owner']][index['steps'].index(p['step'])] += count
            if labels != list(range(len(ranges))):
                raise ValueError('Missing original label geometry')
            sizes = {'index.json': None}
            if local:sizes['pages.bin']=local
            if not sources or any(r != [level['nRings'] for level in c['levels']]
                                   for r, c in zip(ranges, index['countries'])):
                raise ValueError('Missing parity ranges')
    elif product == EXACT:
        from storage.exterior_ranges import validate
        validate(directory/'ranges.bin', revision)
        sizes = {'ranges.bin': None}
    elif product == COAST:
        with (directory/'index.bin').open('rb') as stream:
            header = json.loads(stream.read(4096).split(b'\0', 1)[0])
        length = (header['size']*header['nodeHeight']+header['width']*header['height'])*16
        if (header['format'] != 1 or header['key'] != revision or header['metrics']['bytes'] != length
                or header['metrics']['sourceEdges'] <= 0):
            raise ValueError('Invalid coast index')
        sizes = {'index.bin': 4096+length}
    elif product == URBAN:
        size, = db.execute('SELECT size FROM objects WHERE hash=?', (stored(db, URBAN_INPUTS[0]),)).fetchone()
        sizes = {'residents.bin': size}
    elif product == 'global':
        sizes = global_sizes()
    elif product.endswith('-fine'):
        sizes = dict.fromkeys(('index.json', 'ranges.json', 'fine.bin'))
        index = json.loads((directory/'index.json').read_bytes())
        spans = json.loads((directory/'ranges.json').read_bytes())
        seconds = 3600/index['grid']['pixelsPerDegree']
        expected = {v for k, v in index['tiles'].items()
                    if float(k.split('-')[0]) == seconds and v != 'empty'}
        if not expected or set(spans) != expected or index.get('displayEncoding') != 'r8':
            raise ValueError('Invalid display tile index')
        with (directory/'fine.bin').open('rb') as pack:
            for token, (start, length) in spans.items():
                if start != pack.tell() or not 0 < length <= 8*1024**2:
                    raise ValueError('Invalid display tile range')
                raw = pack.read(length)
                if len(raw) != length or sha256(raw).hexdigest()[:24] != token:
                    raise ValueError('Invalid tile payload')
            if pack.read(1):
                raise ValueError('Trailing tile data')
    else:
        sizes = {'density.bin': 8192*4096, 'density.r8.gz': None}
        if gzip.decompress((directory/'density.r8.gz').read_bytes()) != (directory/'density.bin').read_bytes():
            raise ValueError('Density transport bytes differ')
    if set(names) != sizes.keys():
        raise ValueError('Invalid display product inventory')
    for name, size in sizes.items():
        if size and (directory/name).stat().st_size != size:
            raise ValueError('Invalid display file size '+name)


PRODUCTS = (LINKS, COAST, EXACT, POLITY, URBAN, 'global', 'ethnicity', *LAYERS, *(key+'-fine' for key in LAYERS), *TOPOLOGY)


def display_revision(db, product):
    inputs = sources(db, product)
    key = ''.join(inputs.values())
    if len(inputs) > 1:
        key = sha256(key.encode()).hexdigest()
    target = cache.asset('display.tiles', product, key)
    return inputs, key, target


def check_manifest(target, inputs):
    if any(entry.is_symlink() or entry.resolve().parent != target for entry in target.iterdir()):
        raise ValueError('Invalid display cache link')
    manifest = json.loads((target/'manifest.json').read_bytes())
    if logical_keys(manifest['inputs']) != inputs or not manifest['files']:
        raise ValueError('Incorrect display revision')
    for name in manifest['files']:
        if not name or Path(name).name != name or not (target/name).is_file():
            raise ValueError('Invalid display file '+name)
    return manifest


def build(db, product, check, *, root=ROOT, boundary_root=None):
    # Publication workflows that request only the WebGL coast still need
    # the original-double range index for native selection.
    if product == COAST:
        build(db, EXACT, check, root=root)
    if product in TOPOLOGY:
        return compile_topology.build(root, TOPOLOGY[product], check)
    inputs, key, target = display_revision(db, product)
    start = perf_counter()
    if target.exists() or check:
        manifest = check_manifest(target, inputs)
        validate_files(product, target, manifest["files"], key, db=db)
        if product == LINKS:
            from storage.boundary_links import verify_origins
            verify_origins(target, manifest)
        for name, checksum in manifest['files'].items():
            if digest(target/name) != checksum:
                raise ValueError('Incorrect display digest '+name)
    else:
        with cache.publication('display.tiles', product, key) as stage:
            if product == LINKS:
                from storage.boundary_links import compile_links
                compile_links(root,stage)
            elif product == POLITY:
                compile_mesh(db, root, inputs, key, stage)
            elif product == EXACT:
                from storage.exterior_ranges import compile_ranges
                compile_ranges(chunks(db, root, key, layer=Path(EXTERIOR).parts[0]), key, stage/'ranges.bin')
            elif product == COAST:
                compile_coast(db, root, key, stage)
            elif product == URBAN:
                compile_residents(root, stage)
            elif product == 'ethnicity':
                from storage.ethnicity_display import compile_pages
                compile_pages(db, inputs, stage, key)
            elif product.endswith('-fine'):
                compile_fine(db, product, inputs, stage, root)
            else:
                compile_grid(db, product, inputs, stage, root, boundary_root=boundary_root)
            manifest = dict(inputs=inputs, files={p.name: digest(p) for p in stage.iterdir()})
            validate_files(product, stage, manifest["files"], key, db=db)
            (stage/'manifest.json').write_text(json.dumps(manifest, indent=2), 'utf8')
            if sources(db, product) != inputs:
                raise ValueError('Source changed during compilation')
    print(product, key, sum(p.stat().st_size for p in target.iterdir()), 'bytes',
          round(perf_counter()-start, 3), 's', flush=True)


if __name__ == '__main__':
    products = PRODUCTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--only', choices=products, nargs='+')
    args = parser.parse_args()
    with closing(reader(ROOT)) as db:
        for product in args.only or products:
            build(db, product, args.check)
