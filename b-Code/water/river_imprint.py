"""DATA-012-RIVER-003. Typeset river names once in the inland-water line tiles."""
import argparse
from bisect import bisect_right
import cmath
from collections import defaultdict
from contextlib import closing
import ctypes as c
from hashlib import sha256, file_digest
from io import BytesIO
import json
import math
from pathlib import Path
import sqlite3
import struct
import tempfile

from PIL import Image
from storage.field_sources import INLAND_WATER

# RIM2 records are instances of the water mask's eight-float line ABI.
# Each consecutive pair of stations shares exactly the same bank normal.
HEADER = struct.Struct('<4sII')
RECORD = struct.Struct('<8f')
EDGE = struct.Struct('<ffff')
RANK = struct.Struct('<f')
BLOB = 'water-line-ink.bin'
ROW = 40
WIDTH = 4096


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()


class Lettering:
    """Windows GDI+ does text shaping and font fallback, Pillow only encodes PNG."""
    def __init__(self):
        self.dll = c.WinDLL('gdiplus')
        self.token = c.c_void_p()
        self.call('GdiplusStartup', c.byref(self.token), c.byref((c.c_size_t * 4)(1)), None)
        self.fonts = []
        for choices in [('Georgia',), ('Noto Serif SC', 'Source Han Serif SC', 'SimSun')]:
            family, font = c.c_void_p(), c.c_void_p()
            for face in choices:
                if not self.dll.GdipCreateFontFamilyFromName(face, None, c.byref(family)):
                    break
            else:
                raise ValueError('Missing Nomos map typeface')
            self.call('GdipCreateFont', family, c.c_float(26), 1, 2, c.byref(font))
            self.fonts.append((family,font,face))
        self.brush = c.c_void_p()
        self.call('GdipCreateSolidFill', 0xffffffff, c.byref(self.brush))

    def call(self, method, *args):
        status = getattr(self.dll, method)(*args)
        if status:
            raise RuntimeError(f'{method} failed: {status}')

    def close(self):
        self.call('GdipDeleteBrush', self.brush)
        for family, font, _ in self.fonts:
            self.call('GdipDeleteFont', font)
            self.call('GdipDeleteFontFamily', family)
        self.dll.GdiplusShutdown(self.token)

    def page(self, items, origin):
        # A single texture per line tile. Each word is shaped only offline.
        pitch = 8192 if len(items)>1800 else WIDTH
        # Estimate space for wrapping before measuring the actual glyph advances.
        height = min(16384//ROW, len(items), 2+sum(48*len(n)+64 for _,_,n in items)//(pitch//2))*ROW
        buf = c.create_string_buffer(pitch*height*4)
        bitmap, graphics = c.c_void_p(), c.c_void_p()
        self.call('GdipCreateBitmapFromScan0', pitch, height, pitch*4, 0x26200a, buf, c.byref(bitmap))
        rows = bytearray()
        x = y = used_width = 0
        rect = c.c_float * 4
        try:
            self.call('GdipGetImageGraphicsContext', bitmap, c.byref(graphics))
            self.call('GdipSetTextRenderingHint', graphics, 4)
            for scale, curve, name in items:
                font = self.fonts[int(any('㐀'<=ch<='鿿' for ch in name))][1]
                box = rect()
                self.call('GdipMeasureString', graphics, name, -1, font, c.byref(rect()),
                          None, c.byref(box), None, None)
                width = math.ceil(box[2])+4
                if width >= WIDTH:
                    raise ValueError('Oversized river name')
                if x+width > pitch:
                    y += ROW
                    x = 0
                if y >= height:
                    raise ValueError('River tile exceeds texture capacity')
                pos = rect(x+2, y+(ROW-box[3])/2, 0, 0)
                self.call('GdipDrawString', graphics, name, -1, font, c.byref(pos), None, self.brush)
                rows.extend(ribbon(curve, origin, scale, x, y, width))
                x += width
                used_width = max(used_width, x)
        finally:
            if graphics.value:
                self.call('GdipDeleteGraphics', graphics)
            self.call('GdipDisposeImage', bitmap)
        png = BytesIO()
        image = Image.frombuffer('RGBA', (used_width, y+ROW), buf, 'raw', 'BGRA', pitch*4, 1)
        image.save(png, 'PNG', compress_level=2)
        return HEADER.pack(b'RIM2', len(items),len(rows)//RECORD.size)+rows+png.getvalue()


def ribbon(curve, origin, scale, x, y, width):
    points = [p-complex(*origin) for p in curve]
    vectors = [b-a for a,b in zip(points, points[1:])]
    arc = -sum(map(abs,vectors[:len(vectors)//2]))
    # Do not allow either end to crop the spelling. Preserve powers of two
    # so the renderer can load a single contiguous prefix of atlas rows.
    available = min(-arc, sum(map(abs,vectors))+arc)
    while scale*width/4 > available:
        scale /= 2
    if scale < 1/16:
        raise ValueError('Insufficient baseline')
    dirs = [v/abs(v) for v in vectors]
    angles = [round(cmath.phase(a+b)*4096/math.tau)%4096
              for a,b in zip([dirs[0]]+dirs,dirs+[dirs[-1]])]
    packed = bytearray()
    for i, (a,b) in enumerate(zip(points,points[1:])):
        packed.extend(RECORD.pack(a.real,a.imag,b.real,b.imag,arc,angles[i]+4096*angles[i+1],
                                  x+8192*(y//ROW), -(width+4096*(int(math.log2(scale))+5))))
        arc += abs(b-a)
    return packed


def baseline(points, span):
    # Sample arc length on one connected reach. Prefer a gentle bend near
    # the middle over a hairpin. Keep the central station on the source.
    distances = [0.]
    for a,b in zip(points,points[1:]):
        distances.append(distances[-1]+abs(b-a))
    length = distances[-1]
    radius = min(span,length*.47)
    if radius < 2:
        return
    def sample(s):
        i = max(0,min(len(points)-2,bisect_right(distances,s)-1))
        return points[i]+(points[i+1]-points[i])*((s-distances[i])/(distances[i+1]-distances[i]))
    center = length/2
    def score(at):
        return abs(sample(at+radius)-sample(at-radius))-.08*abs(at-center)
    c = max((center+f*(center-radius) for f in (0,-.4,.4,-.9,.9)),key=score)
    pts = [sample(c+radius*j/6) for j in range(-6,7)]
    if pts[-1].real < pts[0].real:
        pts.reverse()
    # Limit local turns to keep the two sides of a glyph from folding.
    axis = cmath.phase(pts[-1]-pts[0])
    angles = [cmath.phase((b-a)*cmath.exp(-1j*axis)) for a,b in zip(pts,pts[1:])]
    for _ in range(3):
        angles = [(a+2*b+d)/4 for a,b,d in zip([angles[0]]+angles,angles,angles[1:]+[angles[-1]])]
    direction = [max(-.65,min(.65,a)) for a in angles]
    for i in range(1,len(direction)):
        direction[i]=max(direction[i-1]-.17,min(direction[i-1]+.17,direction[i]))
    step = max(radius*.7,abs(pts[-1]-pts[0])/2)/6
    for i in range(6,12):
        pts[i+1]=pts[i]+cmath.rect(step,axis+direction[i])
    for i in range(5,-1,-1):
        pts[i]=pts[i+1]-cmath.rect(step,axis+direction[i])
    return tuple(pts)


def candidates(db, tile, lines, ranks):
    start = tile['offset']
    end = start+tile['count']
    runs = db.execute("""SELECT r.start,r.count,w.name FROM runs r JOIN ways w ON w.id=r.way_id
        WHERE r.start>=? AND r.start<? AND r.overview=0 AND w.kind='river' AND w.name IS NOT NULL
        ORDER BY r.start""", (start, end))
    by_name = defaultdict(list)
    for first, length, name in runs:
        name = ' '.join(name.split())
        if name:
            by_name[name].append((first,length))
    if not by_name:
        return
    base = min(r[0][0] for r in by_name.values())
    lines.seek(base*24)
    ranks.seek(base*4)
    data = lines.read((end-base)*24)
    weights = ranks.read((end-base)*4)
    origin = complex(*tile['origin'])
    for name, parts in by_name.items():
        # OSM splits long rivers into ways. Continue through unambiguous
        # endpoints only. Never connect separate waterways by spelling.
        ends = defaultdict(list)
        for first, length in parts:
            a,b,_,_=EDGE.unpack_from(data,(first-base)*24)
            _,_,u,v=EDGE.unpack_from(data,(first-base+length-1)*24)
            ends[a,b].append((first,length,1))
            ends[u,v].append((first,length,-1))
        first, length = max(parts,key=lambda r:r[1])
        rank, = RANK.unpack_from(weights,(first-base+length//2)*4)
        used = {first}
        def trace(first,length,step):
            while True:
                begin = first-base+(length-1 if step<0 else 0)
                for i in range(begin,begin+step*length,step):
                    a,b,u,v = EDGE.unpack_from(data,i*24)
                    pt = (u,v) if step>0 else (a,b)
                    yield origin+complex(*pt)
                links = ends[pt]
                if len(links)!=2:
                    return
                first,length,step = next((t for t in links if t[0] not in used),(None,0,0))
                if first is None:
                    return
                used.add(first)
        points = list(reversed(list(trace(first,length,-1))))
        # The seed belongs to both traversals. Retain it just once.
        points = points[:len(points)-length+1]+list(trace(first,length,1))
        points = [p for i,p in enumerate(points) if not i or p!=points[i-1]]
        limit = min(6500, rank/max(135, 10*len(name))) * math.cosh(origin.imag/6378137)
        if limit < 1 or len(points)<2:
            continue
        half = 10+max(7*len(name),sum(9 if ord(ch)>10000 else 5 for ch in name))
        curve = baseline(points,limit*half)
        if curve:
            site=curve[len(curve)//2]
            limit=min(limit,abs(curve[1]-curve[0])*6/(half*.68))
            yield limit,site.real,site.imag,curve,name


def sheets(meta, db, folder):
    overview = {tuple(t['bounds'][:2]): t['offset'] for t in meta['overviewTiles']}
    reaches = []
    with (folder/'water-lines.bin').open('rb') as lines, (folder/'water-ranks.bin').open('rb') as ranks:
        for tile in meta['tiles']:
            key = tuple(int(a//10)*10 for a in tile['bounds'][:2])
            for item in candidates(db, tile, lines, ranks):
                reaches.append((*item, tile['offset'], overview.get(key)))
    groups = defaultdict(list)
    # Resolve competing names once across sheet boundaries. Each finer
    # print scale retains the exact same sites from the coarser editions.
    pending = sorted(reaches,key=lambda r:r[0],reverse=True)
    printed = []
    for scale in (16384,8192,4096,2048,1024,512,256,128,64,32,16,8,4,2,1):
        cell = 200*scale
        grid = defaultdict(list)
        for x, y, label in printed:
            grid[x//cell, y//cell].append((x,y,label))
        later = []
        for limit, x, y, curve, name, offset, coarse in pending:
            col, row = x//cell, y//cell
            if limit < scale or any(math.hypot(x-u,y-v) < scale*(200 if name == label else 108)
                    for i in (-1,0,1) for j in (-1,0,1) for u,v,label in grid.get((col+i,row+j), ())):
                later.append((limit, x, y, curve, name, offset, coarse))
                continue
            printed.append((x,y,name))
            grid[col,row].append((x,y,name))
            item = (scale, curve, name)
            groups[offset].append(item)
            if coarse is not None and scale >= 256:
                groups[coarse].append(item)
        pending = later
    return groups


def bake(folder):
    from water.build_osm_river_names import catalog
    meta = catalog(folder)
    field = meta['waterField']
    index = field['riverNames']
    src = (folder/index['file']).read_bytes()
    if sha256(src).hexdigest() != index['sha256'] or index['linesSha256'] != meta['sha256']:
        raise ValueError('Wrong river index')
    with (folder/'water-ranks.bin').open('rb') as ranks:
        if file_digest(ranks, 'sha256').hexdigest() != field['assets']['water-ranks.bin']['sha256']:
            raise ValueError('Wrong river ranks')
    with closing(sqlite3.connect(':memory:')) as db:
        db.deserialize(src)
        del src
        db.execute('PRAGMA temp_store=MEMORY')
        groups = sheets(meta, db, folder)
    print('Water tiles', len(groups), 'impressions', sum(map(len, groups.values())), flush=True)
    origins = {t['offset']:t['origin'] for t in meta['tiles']+meta['overviewTiles']}
    positions = {}
    count = 0
    with tempfile.TemporaryDirectory(dir=folder, prefix='ink-') as tmp, closing(Lettering()) as text:
        path = Path(tmp)/BLOB
        digest = sha256()
        with path.open('wb') as out:
            for i, (offset, items) in enumerate(sorted(groups.items())):
                start = out.tell()
                items.sort(key=lambda row:row[0],reverse=True)
                data = text.page(items,origins[offset])
                digest.update(data)
                out.write(data)
                count += len(items)
                positions[str(offset)] = [start, out.tell()-start]
                if i % 100 == 0:
                    print(i, count, out.tell(), flush=True)
        imprint = dict(encoding='RIM2', fonts=[f[2] for f in text.fonts], file=BLOB, sha256=digest.hexdigest(), bytes=path.stat().st_size,
                       namesSha256=index['sha256'], ranksSha256=field['assets']['water-ranks.bin']['sha256'],
                       count=count, tiles=positions)
        if json.loads((folder/'water-lines.json').read_bytes()) != meta:
            raise ValueError('Water field changed while typesetting')
        field['lines']['imprint'] = imprint
        del field['revision']
        field['revision'] = sha256(encode(field)).hexdigest()
        desc = Path(tmp)/'water-lines.json'
        desc.write_bytes(encode(meta)+b'\n')
        check(Path(tmp))
        path.replace(folder/BLOB)
        desc.replace(folder/desc.name)


def check(folder):
    meta = json.loads((folder/'water-lines.json').read_bytes())
    field = meta['waterField']
    ink = field['lines']['imprint']
    offsets = {t['offset'] for t in meta['tiles']+meta['overviewTiles']}
    digest = sha256()
    total = 0
    with (folder/BLOB).open('rb') as stream:
        for key, (start, size) in ink['tiles'].items():
            if int(key) not in offsets or stream.tell() != start:
                raise ValueError('Invalid tile address')
            page = stream.read(size)
            digest.update(page)
            magic,count,n = HEADER.unpack_from(page)
            if magic!=b'RIM2' or not count or n!=12*count:
                raise ValueError('Invalid water ribbon')
            with Image.open(BytesIO(page[HEADER.size+n*RECORD.size:])) as png:
                png.verify()
                for j in range(n):
                    a,b,u,v,s,t,uv,style = RECORD.unpack_from(page,HEADER.size+j*RECORD.size)
                    if (not all(map(math.isfinite,(a,b,u,v,s,t,uv,style))) or (a,b)==(u,v)
                            or uv%8192+(-style)%4096>png.width or (uv//8192+1)*ROW>png.height
                            or not 0<=t<2**24 or style>=0):
                        raise ValueError('Invalid river ribbon')
                    if j%12 and (previous!=(a,b) or int(t)%4096!=tangent):
                        raise ValueError('Disconnected bank')
                    previous,tangent=(u,v),int(t)//4096
            total += count
            if stream.tell() != start+size:
                raise ValueError('Invalid tile length')
        if stream.tell() != ink['bytes'] or stream.read(1) or total != ink['count'] or digest.hexdigest() != ink['sha256']:
            raise ValueError('River imprint checksum mismatch')
    print('Verified', total, 'impressions in', len(ink['tiles']), 'tiles, bytes', ink['bytes'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    (check if args.check else bake)(INLAND_WATER)
