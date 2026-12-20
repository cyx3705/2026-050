"""Independent pixel and geometry checks. Does not participate in display compilation."""
from contextlib import closing
from hashlib import sha256
import gzip
import io
import json

import numpy as np
from PIL import Image

from storage.field_sources import cache as products
from storage.compile_display import ROOT, build
from storage.ethnicity_display import FIELD, US, LAYER, operators, ordered_parts, sources
from storage.field_store import reader, chunks, stored


def census_rings(raw, meta):
    # Independent check from the compact point-query pack. The original GeoJSON
    # uses counterclockwise outer rings. Its ring roles are implicit here.
    values = np.frombuffer(gzip.decompress(raw), dtype='<i4')
    k = 0
    while k < len(values):
        end = k+int(values[k])
        counts = list(values[k+3:k+11])
        key = {2:'XAK', 15:'XHI', 72:'PRI'}.get(values[k+1], 'USA')
        i, k = k+15, end
        best = max(counts)
        if not best:
            continue
        color = meta['colors'][counts.index(best)] if counts.count(best)==1 else '#978e7f'
        while i < end:
            n = int(values[i])
            xy = values[i+1:i+1+n*2].reshape(-1,2).astype('float64')/1e5
            area = np.dot(xy[:-1,0],xy[1:,1])-np.dot(xy[1:,0],xy[:-1,1])
            yield meta['boxes'][key], int(color[1:]+'da',16) if area>=0 else 0, xy.tolist()
            i += 1+n*2


def verify(db):
    build(db, 'ethnicity', True)
    inputs = sources(db)
    key = sha256(''.join(inputs.values()).encode()).hexdigest() if US in inputs else inputs[FIELD]
    folder = products.asset('display.tiles')/'ethnicity'/key
    index = json.loads((folder/'index.json').read_bytes())
    ranges = json.loads((folder/'ranges.json').read_bytes())
    pack = (folder/'fine.bin').read_bytes()

    def source(name):
        return b''.join(chunks(db, ROOT, stored(db,name), layer=LAYER))

    doc = json.loads(source(FIELD))
    geometry = json.loads(gzip.decompress((folder/'geometry.json.gz').read_bytes()))
    assert geometry == {k: doc[k] for k in ('regions', 'context', 'usCensus') if k in doc}
    ops = operators()
    for name, levels in index['layers'].items():
        with Image.open(folder/'settlements.png' if name == 'world' else io.BytesIO(source(US))) as image:
            reference = np.asarray(image)
        assert reference.shape == (4096, 8192, 4)
        if name == 'world':
            rebuilt = ops.polygon_atlas(ordered_parts(doc))
        else:
            rebuilt = ops.polygon_atlas(census_rings(source(LAYER+'/us-tracts.bin.gz'), doc['usCensus']), cropped=True)
        assert np.array_equal(reference, rebuilt.get()), name+' CUDA reconstruction differs'
        del rebuilt
        for level, tokens in enumerate(levels):
            h, w = reference.shape[:2]
            for i, token in enumerate(tokens):
                offset, size = ranges[token]
                actual = np.frombuffer(gzip.decompress(pack[offset:offset+size]), np.uint8).reshape(258,258,4)
                y, x = divmod(i, w//256)
                rows = np.clip(y*256+np.arange(-1,257), 0, h-1)
                cols = x*256+np.arange(-1,257)
                cols = cols%w if name == 'world' else np.clip(cols, 0, w-1)
                if not np.array_equal(actual, reference[rows[:, None], cols]):
                    raise AssertionError((name, level, x, y))
            if level+1 < len(levels):
                total = reference.reshape(h//2, 2, w//2, 2, 4).sum(axis=(1,3), dtype=np.uint16)
                reference = ((total+2)//4).astype(np.uint8)
        print(name, sum(map(len, levels)), 'pages matched including halos and pole padding')


if __name__ == '__main__':
    with closing(reader(ROOT)) as db:
        verify(db)
