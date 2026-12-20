"""DATA-DISPLAY-002. Immutable settlement and census display pages."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import gzip
import importlib.util
import io
import json
import os
from pathlib import Path

from storage.field_store import DATA, chunks, stored

LAYER = '民族场'
FIELD = LAYER+'/field.json'
US = LAYER+'/us-tracts.png'
SIZE = 256
LEVELS = 6


def sources(db):
    result = {FIELD: stored(db, FIELD)}
    try:
        result[US] = stored(db, US)
    except FileNotFoundError:
        pass
    return result


def operators():
    core = Path(os.environ.get('NOMOS_CORE_DIR', Path(__file__).resolve().parents[3]/'2026-052-NomosCore'))
    path = core/'b-算子库/src/offline.py'
    spec = importlib.util.spec_from_file_location('nomos_offline', path)
    if not path.is_file() or not spec or not spec.loader:
        raise RuntimeError('Set NOMOS_CORE_DIR to the 052 operator library owner')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ordered_parts(doc):
    for level, kind in enumerate(('statewide', 'heg', None), 1):
        groups = doc['regions'] if kind is None else doc.get('context', [])
        for group in groups:
            if kind is not None and group.get('kind') != kind:
                continue
            color = group['color']
            if len(color) != 7 or color[0] != '#':
                raise ValueError('Invalid settlement palette')
            for part in group['parts']:
                yield level, int(color[1:], 16), part['rings']


def compile_pages(db, inputs, directory, revision):
    import numpy as np
    from PIL import Image
    ops = operators()

    def blob(name):
        return b''.join(chunks(db, DATA, inputs[name], layer=LAYER))

    doc = json.loads(blob(FIELD))
    if doc['id'] != 'ethnicity' or doc['crs'] != 'EPSG:4326':
        raise ValueError('Invalid settlement field')
    if bool(doc.get('usCensus')) != (US in inputs):
        raise ValueError('Inconsistent US census inputs')
    meta = {k: doc[k] for k in ('regions', 'context', 'usCensus') if k in doc}
    (directory/'geometry.json.gz').write_bytes(gzip.compress(
        json.dumps(meta, separators=(',', ':'), ensure_ascii=False).encode(), compresslevel=5, mtime=0))
    index = dict(version=1, size=SIZE, halo=1, width=8192, height=4096, levels=LEVELS,
                 layers={})
    index['revision'] = revision
    ranges = {}
    with (directory/'fine.bin').open('wb') as pack, ThreadPoolExecutor(8) as pool:
        def store_layer(name, image):
            table = []
            for level, tiles in ops.rgba_pyramid(image, name=='world', SIZE, LEVELS):
                row = []
                for buf in pool.map(lambda t: gzip.compress(memoryview(t).cast('B'), compresslevel=5, mtime=0), tiles):
                    key = sha256(buf).hexdigest()[:24]
                    if key not in ranges:
                        ranges[key] = [pack.tell(), len(buf)]
                        pack.write(buf)
                    row.append(key)
                table.append(row)
            index['layers'][name] = table

        world = ops.polygon_atlas(ordered_parts(doc))
        # Compatibility PNG is an independent final output. No PNG feeds the pyramid.
        Image.fromarray(world.get()).save(directory/'settlements.png', compress_level=4)
        store_layer('world', world)
        if US in inputs:
            with Image.open(io.BytesIO(blob(US))) as image:
                if image.mode != 'RGBA' or image.size != (8192,4096):
                    raise ValueError('Expected native RGBA census atlas')
                store_layer('us', np.asarray(image))
    (directory/'index.json').write_text(json.dumps(index,separators=(',',':')), 'utf8')
    (directory/'ranges.json').write_text(json.dumps(ranges,separators=(',',':')), 'utf8')


def validate(directory, names, revision):
    if set(names) != {'index.json','ranges.json','fine.bin','geometry.json.gz','settlements.png'}:
        raise ValueError('Invalid settlement inventory')
    index = json.loads((directory/'index.json').read_bytes())
    ranges = json.loads((directory/'ranges.json').read_bytes())
    meta = json.loads(gzip.decompress((directory/'geometry.json.gz').read_bytes()))
    expected = {'world','us'} if meta.get('usCensus') else {'world'}
    if index['revision'] != revision or set(index['layers']) != expected or not meta['regions'] or (
            index['width'],index['height'],index['size'],index['halo'],index['levels'],index['version']
            ) != (8192,4096,SIZE,1,LEVELS,1):
        raise ValueError('Invalid settlement descriptor')
    used = set()
    for layers in index['layers'].values():
        if len(layers) != LEVELS:
            raise ValueError('Incomplete settlement levels')
        for level, table in enumerate(layers):
            if len(table) != (32 >> level)*max(1,16 >> level):
                raise ValueError('Incomplete settlement pages')
            used.update(table)
    if used != ranges.keys():
        raise ValueError('Settlement index and ranges differ')
    with (directory/'fine.bin').open('rb') as f:
        for token,(offset,size) in ranges.items():
            if offset != f.tell() or not 0 < size < 1024*1024:
                raise ValueError('Invalid settlement range')
            data = f.read(size)
            if len(data)!=size or sha256(data).hexdigest()[:24]!=token or len(gzip.decompress(data))!=(SIZE+2)**2*4:
                raise ValueError('Invalid settlement page')
        if f.read(1):
            raise ValueError('Trailing settlement data')
