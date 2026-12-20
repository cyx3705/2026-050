"""Compare final CUDA encodings to published artifacts without writing any Data files."""
from contextlib import closing
import gzip
import json
import numpy as np

from storage.field_sources import cache as products
from storage.compile_display import LAYERS, ROOT, sources
from storage.field_store import chunks, reader, stored
from storage.operator_library import operators


def compare(db, product):
    import cupy as cp
    layer = LAYERS[product]
    building = np.int32(product == 'building')
    revision, = sources(db, product).values()
    grid = products.asset('display.tiles')/product/revision/'density.bin'
    expected = np.memmap(grid, dtype='u1', mode='r', shape=(4096, 8192))
    # All longitudes at three latitudes, with missing values and both strides.
    row_bytes = 128*256*256*4*(1 if building else 2)
    out = cp.empty(expected.shape, cp.uint8)
    for row in (0, 23, 32):
        blob = b''.join(chunks(db, ROOT, revision, row*row_bytes, (row+1)*row_bytes, layer=layer))
        raw = cp.asarray(np.frombuffer(blob, '<f4'))
        operators().kernel('encodeOverview')((16, 128), (256,), (raw, np.int32(row*128), building, out))
        band = slice(row*64, (row+1)*64)
        np.testing.assert_array_equal(out[band].get(), expected[band])

    revision, = sources(db, product+'-fine').values()
    folder = products.asset('display.tiles')/(product+'-fine')/revision
    index = json.loads(b''.join(chunks(db, ROOT, revision, layer=layer)))
    tiles = json.loads((folder/'index.json').read_bytes())['tiles']
    spans = json.loads((folder/'ranges.json').read_bytes())
    size = index['grid']['tile']
    step = np.pi/(180*index['grid']['pixelsPerDegree'])
    items = [(k, v) for k, v in index['tiles'].items() if v != 'empty' and tiles[k] in spans and tiles[k] != v]
    if not items:
        raise ValueError('No compiled fine tiles')
    samples = [items[i] for i in (0, len(items)//2, -1)]
    raw, north, wanted = [], [], []
    with (folder/'fine.bin').open('rb') as stream:
        for key, name in samples:
            obj = stored(db, f'{layer}/detail/{name}.f32.gz')
            blob = gzip.decompress(b''.join(chunks(db, ROOT, obj, layer=layer)))
            raw.append(np.frombuffer(blob, '<f4'))
            north.append(np.deg2rad(index['north'])-int(key.split('-')[2])*size*step)
            offset, length = spans[tiles[key]]
            stream.seek(offset)
            wanted.append(np.frombuffer(gzip.decompress(stream.read(length)), 'u1'))
    out = cp.empty((len(samples), size*size), cp.uint8)
    operators().kernel('encodeDetail')(((size*size+255)//256, len(samples)), (256,),
        (cp.asarray(np.stack(raw)), cp.asarray(north), np.float64(step), np.int32(size), building, out))
    np.testing.assert_array_equal(out.get(), np.stack(wanted))
    print(product, 3*64*8192+out.size, 'CUDA output bytes identical')


if __name__ == '__main__':
    with closing(reader(ROOT)) as database:
        for kind in LAYERS:
            compare(database, kind)
