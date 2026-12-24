"""NOMOS-MAP-LABEL-004. Offline, bilingual, georeferenced vector lettering."""
import argparse
import ctypes as c
import gzip
import json
import math
import subprocess
from contextlib import closing
from hashlib import sha256
from pathlib import Path

from storage.field_sources import BUILD, CORE, DATA, cache
from storage.field_store import reader
from storage.map_fonts import MapFonts
from storage.point_names import COMPOSITION
from nomos_fields import POINT_PREFIX

PROVINCE = '省份归属场'
POLITY = '政权归属场'
SHAPES = POINT_PREFIX+'shapes.bin'
LAYERS = (PROVINCE, POLITY)
META, INK = 'name-ink.json', 'name-paths.json.gz'
FILES = tuple(layer+'/'+key for layer in LAYERS for key in (META, INK))


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()


def outline(fonts, key):
    # GDI+ shapes the entire name, including ligatures, kerning and mixed scripts.
    text = key[2:]
    family = fonts.fonts[int(key[:2]=='zh')][0]
    path = c.c_void_p()
    fonts.call('GdipCreatePath', 1, c.byref(path))
    try:
        rect = (c.c_float*4)()
        fonts.call('GdipAddPathString', path, text, -1, family, 1, c.c_float(96), rect, None)
        fonts.call('GdipGetPathWorldBounds', path, rect, None, None)
        x, y, width, height = rect
        count = c.c_int()
        fonts.call('GdipGetPointCount', path, c.byref(count))
        n = count.value
        if not n or min(width, height)<=0:
            raise ValueError('No glyph outlines for '+key)
        pts, tags = (c.c_float*(2*n))(), (c.c_ubyte*n)()
        fonts.call('GdipGetPathPoints', path, pts, n)
        fonts.call('GdipGetPathTypes', path, tags, n)
        # Store eighths of a design pixel, centered on the geographic anchor.
        ox, oy = x+width/2, y+height/2
        commands = []
        i = 0
        while i<n:
            kind = tags[i]&7
            end = i+(3 if kind==3 else 1)
            if kind not in (0, 1, 3) or end>n:
                raise ValueError('Invalid GDI+ contour')
            commands.append({0:'M',1:'L',3:'C'}[kind]+' '.join(
                f'{round((pts[2*j]-ox)*8)} {round((pts[2*j+1]-oy)*8)}' for j in range(i,end)))
            if tags[end-1]&128:
                commands.append('Z')
            i = end
        return [math.ceil(width), max(72, math.ceil(height)), ''.join(commands)]
    finally:
        fonts.call('GdipDeletePath', path)


def sources(files, province):
    return {key:files[key] for key in [COMPOSITION, SHAPES, PROVINCE+'/points.json',
            POLITY+'/points.json', *(PROVINCE+'/'+s for s in province['history'])]}


def bake(folder):
    with closing(reader(DATA)) as db:
        files = dict(db.execute('SELECT path,object FROM files WHERE rev=(SELECT rev FROM active)'))
    def load(key):
        raw = (DATA/key).read_bytes()
        if sha256(raw).hexdigest()!=files[key]:
            raise ValueError('Source changed '+key)
        return json.loads(raw)
    province = load(PROVINCE+'/points.json')
    deps = sources(files, province)
    request = dict(core=str(CORE), composition=load(COMPOSITION), province=province,
                   polity=load(POLITY+'/points.json'), objects=dict(deps),
                   histories={k:load(PROVINCE+'/'+k) for k in province['history']},
                   shapes=str(cache.point_object(files[SHAPES])))
    for key,digest in request['composition']['inputs'].items():
        request['objects'][key] = files[key]
        if files[key]!=digest:
            raise ValueError('Composition changed '+key)
    compiler = ['node', str(Path(__file__).with_suffix('.mjs'))]
    def compile_step(mode):
        return json.loads(subprocess.run([*compiler, mode], input=encode(request),
                                         stdout=subprocess.PIPE, check=True).stdout)
    texts = compile_step('names')
    fonts = MapFonts(size=96)
    try:
        runs = {key:outline(fonts,key) for key in texts}
    finally:
        fonts.close()
    request['metrics'] = {key:v[:2] for key,v in runs.items()}
    print('Shaped',len(runs),'unique runs',flush=True)
    for layer, result in zip(LAYERS,compile_step('place'),strict=True):
        keys = result.pop('keys')
        paths = gzip.compress(encode([runs[key][2] for key in keys]),compresslevel=5,mtime=0)
        meta = dict(encoding='AIP1',sources=deps,sha256=sha256(paths).hexdigest(),
                    runs=[[key,*runs[key][:2]] for key in keys],**result)
        (folder/layer).mkdir(exist_ok=True,parents=True)
        (folder/layer/INK).write_bytes(paths)
        (folder/layer/META).write_bytes(encode(meta))
        print(layer,len(keys),len(result['rows']),len(paths),flush=True)


def check(folder, source):
    province = json.loads((source/(PROVINCE+'/points.json')).read_bytes())
    with closing(reader(source)) as db:
        files = dict(db.execute('SELECT path,object FROM files WHERE rev=(SELECT rev FROM active)'))
    deps = sources(files, province)
    result = {}
    for layer in LAYERS:
        raw, ink = ((folder/layer/name).read_bytes() for name in (META,INK))
        meta = json.loads(raw)
        paths = json.loads(gzip.decompress(ink))
        if (meta['encoding']!='AIP1' or meta['sources']!=deps or not paths
                or meta['sha256']!=sha256(ink).hexdigest() or len(paths)!=len(meta['runs'])
                or not all(p.startswith('M') and 'Z' in p for p in paths)):
            raise ValueError('Stale or damaged imprint '+layer)
        rows = meta['rows']
        for name,area,en,zh in rows:
            if not name or not math.isfinite(area) or area<0 or not (en and zh):
                raise ValueError('Invalid administrative name '+name)
            for lang,entry in zip(('en','zh'),(en,zh)):
                run,box = entry
                key,w,h = meta['runs'][run]
                if (run<0 or not key.startswith(lang) or min(w,h,box['size'])<=0
                        or not all(math.isfinite(box[k]) for k in ('x','y','size','sin','cos'))
                        or abs(box['sin']**2+box['cos']**2-1)>1e-6):
                    raise ValueError('Invalid run '+name)
        if layer==PROVINCE:
            count = len(rows)
            if count<len(province['labels']) or len({row[0] for row in rows})!=count:
                raise ValueError('Incomplete province imprints')
        else:
            calendar = json.loads((source/COMPOSITION).read_bytes())['history']['records']
            if (len(meta['children'])!=len(rows) or any(not 0<=i<count
                    for group in meta['children'] for lang in group for i in lang)
                    or not meta['periods']):
                raise ValueError('Invalid ownership index')
            polities = json.loads((source/(POLITY+'/points.json')).read_bytes())['polities']
            if sorted((day,rows[i][0]) for day,ids in meta['periods'] for i in ids)!=sorted(
                    (r['fromDate'],polities[r['polityIndex']]['id']) for r in calendar):
                raise ValueError('Incomplete political calendar')
        result[layer+'/'+META]=sha256(raw).hexdigest()
        result[layer+'/'+INK]=sha256(ink).hexdigest()
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    stage = Path(BUILD)/'administrative-imprint'
    if not args.check:
        bake(stage)
    print(stage)
    print(check(stage,DATA))
