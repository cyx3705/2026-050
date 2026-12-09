"""Pack the prepared global fields into a display overview and bordered tiles."""
from contextlib import ExitStack
import hashlib
import json
import struct
import tempfile
from pathlib import Path

import numpy as np

from field_sources import DATA, RASTER_FIELDS, SHARED_DISPLAY
from height_field_install import install
from raster_tiles import pack_writer, read_tile

FIELDS = {'height': '<f4', 'landscape': 'u1', 'coast-sdf': '<f4', 'economy': 'u1'}
TILE = 256
HALO = 2


def pack(root):
    flat = (root / RASTER_FIELDS['height'] / 'field.json').is_file()
    if flat:
        paths = {field: root/folder/'field.json' for field, folder in RASTER_FIELDS.items()}
        width = round(360 / json.loads(paths['height'].read_bytes())['sampleSpacing'])
        height = width // 2
        identity = hashlib.sha256(b''.join(paths[field].read_bytes() for field in RASTER_FIELDS)).hexdigest()
    else:
        catalog = root / 'fields/index.json'
        if not catalog.exists():
            return pack_legacy(root)
        meta = json.loads(catalog.read_bytes())
        width, height = meta['gridSize']
        paths = {field: root/path for field,path in meta['fields'].items()}
        identity = meta['revision']
    revision = hashlib.sha256(('global-tiles-v2:' + identity).encode()).hexdigest()[:24]
    with tempfile.TemporaryDirectory(dir=root) as work:
        inputs = np.memmap(Path(work)/'data.bin', mode='w+', dtype='<f4', shape=(height,width,5))
        for i, field in enumerate(('height','landscape','coast','economy')):
            path = paths[field]
            hashes = json.loads(path.read_text(encoding='utf8'))['sha256']
            for y in range(height//TILE):
                for x in range(width//TILE):
                    name = f'{y}-{x}.bin'
                    raw = read_tile(path.parent, y, x, width//TILE, TILE*TILE*4*(2 if field == 'coast' else 1))
                    if hashlib.sha256(raw).hexdigest() != hashes[name]:
                        raise ValueError(f'Corrupt {field}/{name}')
                    block = np.frombuffer(raw,'<f4').reshape(TILE,TILE,-1)
                    target = inputs[y*TILE:(y+1)*TILE,x*TILE:(x+1)*TILE]
                    target[:,:,i] = block[:,:,0]
                    if field == 'coast':
                        target[:,:,4] = block[:,:,1]
        write_pack(Path(work) if flat else root, revision, width, height, [inputs[:,:,i] for i in range(5)], 2, 'mapzen-terrarium-z7')
        del target, inputs
        if flat:
            staged = Path(work)/'tiles'/revision
            (staged/'tiles.bin').rename(staged/'display.bin')
            (staged.parent/'index.json').rename(staged/'display.json')
            products = []
            for owner, names in [(SHARED_DISPLAY, ('display.bin','overview.bin')),
                                 (RASTER_FIELDS['coast'], ('rivers.bin','overview-river.bin')),
                                 (SHARED_DISPLAY, ('display.json',))]:
                (staged/owner).mkdir(exist_ok=True)
                (root/owner).mkdir(exist_ok=True)
                for name in names:
                    relative = Path(owner)/name
                    (staged/name).rename(staged/relative)
                    products.append(relative)
            install(staged, root, products)


def pack_legacy(root):
    metadata = json.loads((root / 'dataset.json').read_text(encoding='utf8'))
    width, height = metadata['gridSize']
    if (width, height) not in ((8192, 4096), (32768, 16384)):
        raise ValueError('Unsupported global grid size')
    identity = hashlib.sha256(b'global-tiles-v1')
    inputs = []
    for field, dtype in FIELDS.items():
        path = root / f'global-{field}.bin'
        with path.open('rb') as stream:
            if struct.unpack('<II', stream.read(8)) != (width, height):
                raise ValueError(f'Grid dimensions disagree: {path.name}')
            stream.seek(0)
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != metadata['files'][path.name]['sha256']:
            raise ValueError(f'Grid provenance disagrees: {path.name}')
        identity.update(bytes.fromhex(digest))
        inputs.append(np.memmap(path, dtype=dtype, mode='r', offset=8, shape=(height, width)))
    revision = identity.hexdigest()[:24]
    write_pack(root, revision, width, height, inputs, 1, metadata['elevationSource'])


def write_pack(root, revision, width, height, inputs, version, elevation):
    target = root / 'tiles' / revision
    target.mkdir(parents=True, exist_ok=True)

    def write(path, values):
        temp = path.with_suffix('.tmp')
        values.astype('<f4', copy=False).tofile(temp)
        temp.replace(path)

    overview = np.empty((1024, 2048, 4), dtype='<f4')
    step = width // 2048
    for row in range(1024):
        for i, source in enumerate(inputs[:4]):
            values = source[row * step:(row + 1) * step].reshape(step, 2048, step)
            if i == 0 and version == 2:
                count = np.isfinite(values).sum(axis=(0,2))
                overview[row,:,i] = np.divide(np.nansum(values,axis=(0,2)), count,
                                              out=np.full(2048,np.nan,np.float32), where=count>0)
            else:
                overview[row, :, i] = values.mean(axis=(0, 2), dtype=np.float32) / (255 if version == 1 and i in (1, 3) else 1)
    write(target / 'overview.bin', overview)
    with ExitStack() as stack:
        out = stack.enter_context(pack_writer(target / 'tiles.bin'))
        if version == 2:
            rivers = stack.enter_context(pack_writer(target / 'rivers.bin'))
        for y in range(height // TILE):
            rows = np.clip(np.arange(y*TILE-HALO, (y+1)*TILE+HALO), 0, height-1)
            for x in range(width // TILE):
                cols = np.arange(x*TILE-HALO, (x+1)*TILE+HALO) % width
                tile = np.empty((TILE+2*HALO, TILE+2*HALO, 4), dtype='<f4')
                for i, source in enumerate(inputs[:4]):
                    tile[:, :, i] = source[np.ix_(rows, cols)] / (255 if version == 1 and i in (1, 3) else 1)
                out.write(tile.tobytes())
                if version == 2:
                    rivers.write(inputs[4][np.ix_(rows,cols)].astype('<f4', copy=False).tobytes())
    if version == 2:
        river = np.empty((1024,2048),np.float32)
        for row in range(1024):
            river[row] = inputs[4][row*step:(row+1)*step].reshape(step,2048,step).mean(axis=(0,2))
        write(target/'overview-river.bin',river)
    manifest = dict(version=version, revision=revision, gridSize=[width, height], tileSize=TILE,
                    halo=HALO, overviewSize=[2048, 1024], channels=list(FIELDS),
                    encoding='rgba-f32-le', elevationSource=elevation)
    if version == 2:
        manifest['riverEncoding'] = 'f32-le'
    temp = root / 'tiles' / 'index.tmp'
    temp.write_text(json.dumps(manifest) + '\n', encoding='utf8', newline='\n')
    temp.replace(temp.with_suffix('.json'))
    print(f'{revision}: {width//TILE}x{height//TILE} tiles, 2048x1024 overview')


if __name__ == '__main__':
    pack(DATA)
