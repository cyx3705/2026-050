"""Bake fixed map-space city markers and captions for modern and historical catalogues."""
import argparse
from bisect import bisect_right
from collections import defaultdict
from contextlib import closing
import ctypes as c
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import struct
import tempfile

from PIL import Image
from storage.field_sources import BUILD
from storage.map_fonts import MapFonts

META = 'city-ink.json'
BLOB = 'city-ink.bin'
SOURCES = ('minor-cities.bin', 'history-cities.bin')
MAJOR = ('europe-cities.json','global-cities.json')
# B uses the same fixed world size for every winning major stamp.
MAJOR_SCALE = 750
# Keep existing town spacing independent of the large caption size.
TOWN_FIT_SCALE = 450
WIDTH, HEIGHT, ROW = 2048, 1024, 80
ANCHOR = 16


def records(raw, history, timeline=None):
    magic, version, size = struct.unpack_from('<4sII', raw)
    if magic != (b'NMHC' if history else b'NMCT') or version != 1:
        raise ValueError('Unknown city file')
    pos = 16 if history else 12
    for index in range(size):
        if history:
            lon, lat, start, end, n, zh, eras, caps, samples = struct.unpack_from('<ffhhBBBBH', raw, pos)
            pos += 18
            names = [raw[pos:pos+n].decode()]
            pos += n+zh
            rules = []
            for _ in range(eras):
                first, last, n, zh = struct.unpack_from('<hhBB', raw, pos)
                pos += 6
                names.append(raw[pos:pos+n].decode())
                rules.append((first,last,names[-1]))
                pos += n+zh
            if timeline is not None:
                seats = list(struct.iter_unpack('<hhB',raw[pos:pos+5*caps]))
                series = list(struct.iter_unpack('<hI',raw[pos+5*caps:pos+5*caps+6*samples]))
                years,pops = zip(*series) if series else ((),())
                timeline.append((start,end,names[0],rules,seats,years,pops))
            pos += caps*5+samples*6
            pop = 0
        else:
            lon, lat, pop, _, n = struct.unpack_from('<ffIBB', raw, pos)
            pos += 14
            names = [raw[pos:pos+n].decode()]
            pos += n
        for name in dict.fromkeys(names):
            yield [index, lon, lat, pop, name]
    if pos != len(raw):
        raise ValueError('Invalid city file size')


def major_rows(folder, sources, capitals=None):
    # Keep the exact concatenation order of the published modern catalogue.
    result = []
    for name in MAJOR:
        raw = (folder/name).read_bytes()
        sources[name] = sha256(raw).hexdigest()
        for city in json.loads(raw)['cities']:
            if 'lon' in city:
                lon, lat = city['lon'], city['lat']
            else:
                lon = math.degrees(city['x']/6378137)
                lat = math.degrees(math.atan(math.sinh(city['y']/6378137)))
            if capitals is not None and city.get('capital'):
                capitals.add(len(result))
            result.append([len(result),lon,lat,city.get('pop',city.get('population',0)),city['name']])
    return result


def placements(rows):
    # Resolve sizes once across page boundaries. Each pair of overlapping
    # horizontal captions shares the same upper bound, independent of order.
    grid = defaultdict(list)
    spans = {}
    points = []
    for _, lon, lat, _, name in rows:
        x = math.radians(lon)*6378137
        y = math.asinh(math.tan(math.radians(max(-85.051129,min(85.051129,lat)))))*6378137
        point = (x,y)
        points.append(point)
        width = 24+sum(24 if ord(ch)>10000 else 15 for ch in name)
        spans[point] = max(width,spans.get(point,0))
    scales = dict.fromkeys(spans,300.)
    cell = 300*max(spans.values(), default=1)
    for (x,y), width in spans.items():
        a,b = math.floor(x/cell), math.floor(y/cell)
        for i in range(a-1,a+2):
            for j in range(b-1,b+2):
                for u,v in grid.get((i,j),()):
                    if abs(y-v)>40*300:
                        continue
                    gap = max(abs(y-v)/40,abs(x-u)/(width if x<u else spans[u,v]))
                    bound = max(1, math.floor(gap))
                    scales[x,y] = min(scales[x,y],bound)
                    scales[u,v] = min(scales[u,v],bound)
        grid[a,b].append((x,y))
    for row,point in zip(rows,points):
        row.append(scales[point])
    # Nearby cities share pages, including the variants of historical names.
    rows.sort(key=lambda r:(math.floor(r[1]/5),math.floor(r[2]/5),r[2],r[1]))


def fit_ink(meta):
    # Compare the actual ink rectangles in projected metres, including the
    # point on the left. Ordinary towns yield to larger, already placed
    # cities. No subsequent camera layout is needed.
    def fit(rows, history):
        grid = defaultdict(list)
        cell = max(r[9] for r in rows)*TOWN_FIT_SCALE
        limits = []
        for i,r in enumerate(rows):
            lon,lat = r[1:3]
            x = 6378137*math.radians(lon)
            y = 6378137*math.asinh(math.tan(math.radians(max(-85.051129,min(85.051129,lat)))))
            scale = r[5]*(1.5 if history else 1)
            width = max(8,r[9]/2-10)
            a,b = math.floor(x/cell),math.floor(y/cell)
            limits.append(1.)
            for col in range(a-1,a+2):
                for line in range(b-1,b+2):
                    for j,u,v,t,w in grid.get((col,line),()):
                        if abs(y-v)>=15*(scale+t) or (x==u and y==v):
                            continue
                        span = width*scale+4*t if x<u else w*t+4*scale
                        ratio = max(abs(x-u)/span,abs(y-v)/(15*(scale+t)))
                        if ratio<1 and not history and i>=len(meta['major'])>j:
                            # Preserve at least 80% of the original major size
                            # when only a secondary place competes with it.
                            prior = min(limits[j],max(.8,ratio))
                            small = max((abs(x-u)-(4 if x<u else w)*t*prior)/((width if x<u else 4)*scale),
                                        (abs(y-v)/15-t*prior)/scale)
                            limits[i] = min(limits[i],small)
                            limits[j] = prior
                        elif ratio<1:
                            limits[i] = min(limits[i],ratio)
                            limits[j] = min(limits[j],ratio)
            grid[a,b].append((i,x,y,scale,width))
        for row,limit in zip(rows,limits):
            row[5] = max(1,math.floor(row[5]*limit))
    fit(meta['major']+meta['modern'],False)
    fit(meta['history'],True)


def footprint(row,scale):
    x = math.radians(row[1])*6378137
    y = math.asinh(math.tan(math.radians(max(-85.051129,min(85.051129,row[2])))))*6378137
    return (x-ANCHOR*scale/2,y-ROW*scale/4,x+(row[9]-ANCHOR)*scale/2,y+ROW*scale/4)


def winners(candidates):
    """Only earlier winners occupy space. Small labels never displace a large one."""
    grid = defaultdict(list)
    world = math.tau*6378137
    cell = world/512
    for _,index,(left,bottom,right,top) in sorted(candidates):
        cells = [(x%512,y) for x in range(math.floor(left/cell),math.floor(right/cell)+1)
                 for y in range(math.floor(bottom/cell),math.floor(top/cell)+1)]
        if any(bottom<t and b<top and ((l-left)%world<right-left or (left-l)%world<r-l)
               for key in cells for l,b,r,t in grid.get(key,())):
            continue
        yield index
        for key in cells:
            grid[key].append((left,bottom,right,top))


def history_sizes(folder,meta,timeline):
    # Resolve time-dependent population order offline. Merge consecutive dates
    # with identical stamps. The host only looks up the stored date interval.
    raw = (folder/'history-cities.json').read_bytes()
    meta['sources']['history-cities.json'] = sha256(raw).hexdigest()
    manifest = json.loads(raw)
    changes = defaultdict(set)
    def periods(key):
        result = defaultdict(list)
        for rule in manifest.get(key,[]):
            a,b = (int(rule[k].replace('-','')) for k in ('start','until'))
            result[rule['city']].append((a,b))
            for day in (a,b):
                changes[day//10000].add(day)
        return result
    capital,present = periods('capitalPeriods'),periods('presencePeriods')
    limit = max(150,manifest.get('majorCap',650))
    first,last = manifest['minYear'],manifest['maxYear']
    starts,ends = defaultdict(list),defaultdict(list)
    for i,(start,end,*_) in enumerate(timeline):
        starts[max(start,first)].append(i)
        ends[end+1].append(i)
    lookup = {(r[0],r[4]):i for i,r in enumerate(meta['history'])}
    bounds = [footprint(r,MAJOR_SCALE) for r in meta['history']]
    active = set()
    spans = defaultdict(list)
    for year in range(first,last+1):
        active.difference_update(ends[year])
        active.update(starts[year])
        dates = sorted({year*10000+101,(year+1)*10000+101,*changes[year]})
        for date,until in zip(dates,dates[1:]):
            counted,other = [],[]
            seats = 0
            for i in active:
                _,_,base,rules,caps,years,pops = timeline[i]
                if i in present and not any(a<=date<b for a,b in present[i]):
                    continue
                pop = 0
                if years:
                    j = bisect_right(years,year)
                    if j==0 or j==len(years):
                        pop = pops[0 if not j else -1]
                    else:
                        t = (year-years[j-1])/(years[j]-years[j-1])
                        pop = math.floor(pops[j-1]+(pops[j]-pops[j-1])*t+.5)
                    if not pop:
                        continue
                kind = next((k for a,b,k in caps if a<=year<=b),0) if caps else 0
                if i in capital and any(a<=date<b for a,b in capital[i]):
                    kind = 1
                regular = years or i>=manifest.get('windowOnlyFrom',len(timeline))
                if regular and kind:
                    seats += 1
                if kind==1 or (regular and not kind and not pop):
                    continue
                (counted if regular and not kind else other).append((-pop,i))
            candidates = []
            for rank,i in sorted(counted)[:max(0,limit-seats)]+other:
                _,_,base,rules,*_ = timeline[i]
                name = next((n for a,b,n in rules if a<=year<=b),base) if rules else base
                idx = lookup[i,name]
                candidates.append((rank,idx,bounds[idx]))
            for idx in winners(candidates):
                periods_for_name = spans[idx]
                if periods_for_name and periods_for_name[-1][1]==date:
                    periods_for_name[-1][1] = until
                else:
                    periods_for_name.append([date,until,MAJOR_SCALE])
    meta['historyLarge'] = dict(spans)


class Atlas(MapFonts):
    def __init__(self, bold=False):
        super().__init__(45.6, bold)
        self.bold = bold
        self.buf = c.create_string_buffer(WIDTH*HEIGHT*4)
        self.bitmap, self.graphics = c.c_void_p(), c.c_void_p()
        self.call('GdipCreateBitmapFromScan0',WIDTH,HEIGHT,WIDTH*4,0x26200a,self.buf,c.byref(self.bitmap))
        self.call('GdipGetImageGraphicsContext',self.bitmap,c.byref(self.graphics))
        self.call('GdipSetSmoothingMode',self.graphics,4)
        self.pen = c.c_void_p()
        self.call('GdipCreatePen1',0xff00ff00,c.c_float(4.8),2,c.byref(self.pen))
        self.call('GdipSetPenLineJoin',self.pen,2)

    def close(self):
        self.call('GdipDeletePen',self.pen)
        self.call('GdipDeleteGraphics',self.graphics)
        self.call('GdipDisposeImage',self.bitmap)
        super().close()

    def measure(self,name):
        family,font,_ = self.fonts[int(any('㐀'<=ch<='鿿' for ch in name))]
        rect = c.c_float*4
        box = rect()
        self.call('GdipMeasureString',self.graphics,name,-1,font,c.byref(rect()),None,c.byref(box),None,None)
        return family,box[3],math.ceil(box[2])+42

    def write(self, rows, stream, pages):
        g = self.graphics
        rect = c.c_float*4
        x = y = 0
        def flush():
            image = Image.frombuffer('RGBA',(WIDTH,y+ROW),self.buf,'raw','BGRA',WIDTH*4,1)
            at = stream.tell()
            image.convert('RGB').save(stream,'PNG',compress_level=2)
            pages.append([at,stream.tell()-at])
        self.call('GdipGraphicsClear',g,0xff000000)
        for row in rows:
            name = row[4]
            family,height,width = self.measure(name)
            if width>WIDTH:
                raise ValueError(name)
            if x+width>WIDTH:
                if y+2*ROW>HEIGHT:
                    flush()
                    self.call('GdipGraphicsClear',g,0xff000000)
                    y = 0
                else:
                    y += ROW
                x = 0
            row.extend((len(pages),x,y,width))
            # RGB coverage for the caption, keyline and centre of the dot.
            for color,r in ((0xff00ff00,5),(0xff0000ff,3)):
                self.call('GdipSetSolidFillColor',self.brush,color)
                self.call('GdipFillEllipseI',g,self.brush,x+ANCHOR-r,y+ROW//2-r,2*r,2*r)
            path = c.c_void_p()
            self.call('GdipCreatePath',1,c.byref(path))
            try:
                pos = rect(x+21, y+(ROW-height)/2+1, 0, 0)
                self.call('GdipAddPathString',path,name,-1,family,int(self.bold),c.c_float(45.6),c.byref(pos),None)
                self.call('GdipDrawPath',g,self.pen,path)
                self.call('GdipSetSolidFillColor',self.brush,0xffff0000)
                self.call('GdipFillPath',g,self.brush,path)
            finally:
                self.call('GdipDeletePath',path)
            x += width
        if x:
            flush()


def bake(folder):
    folder.mkdir(parents=True,exist_ok=True)
    meta = dict(encoding='CIM3', sources={}, pages=[], anchor=ANCHOR, row=ROW, majorScale=MAJOR_SCALE)
    with tempfile.TemporaryDirectory(dir=folder,prefix='city-') as tmp, closing(Atlas()) as atlas:
        path = Path(tmp)/BLOB
        meta['fonts'] = [f[2] for f in atlas.fonts]
        with path.open('wb') as stream:
            for i,key in enumerate(('modern','history')):
                raw = (folder/SOURCES[i]).read_bytes()
                meta['sources'][SOURCES[i]] = sha256(raw).hexdigest()
                timeline = []
                rows = list(records(raw,bool(i),timeline))
                placements(rows)
                atlas.write(rows,stream,meta['pages'])
                meta[key] = rows
                print(key,len(rows),len(meta['pages']),stream.tell(),flush=True)
            capitals = set()
            rows = major_rows(folder,meta['sources'],capitals)
            rows.sort(key=lambda r:(math.floor(r[1]/15),math.floor(r[2]/15),r[2],r[1]))
            meta['major'] = rows
            with closing(Atlas(bold=True)) as large:
                for r in rows:
                    r.extend((TOWN_FIT_SCALE,0,0,0,large.measure(r[4])[2]))
                fit_ink(meta)
                for r in rows:
                    r[5] = MAJOR_SCALE
                keep = set(winners((-r[3],r[0],footprint(r,r[5])) for r in rows if r[0] not in capitals))
                normal,bold = [],[]
                for r in rows:
                    del r[6:]
                    if r[0] in capitals or r[0] in keep:
                        bold.append(r)
                    else:
                        r[5] = 300
                        normal.append(r)
                large.write(bold,stream,meta['pages'])
                atlas.write(normal,stream,meta['pages'])
                for r in normal:
                    r.append(1)
                print('Major',len(keep),'capital',len(capitals),'small style',len(normal),flush=True)
            history_sizes(folder,meta,timeline)
        meta['sha256'] = sha256(path.read_bytes()).hexdigest()
        manifest = Path(tmp)/META
        manifest.write_text(json.dumps(meta,separators=(',',':'),ensure_ascii=False,allow_nan=False),'utf8')
        check(Path(tmp),folder)
        path.replace(folder/BLOB)
        manifest.replace(folder/META)


def check(folder, source):
    data = (folder/META).read_bytes()
    meta = json.loads(data)
    digest = sha256()
    sizes = []
    with (folder/BLOB).open('rb') as stream:
        for at,size in meta['pages']:
            if stream.tell()!=at:
                raise ValueError('City ink offset')
            page = stream.read(size)
            digest.update(page)
            with Image.open(BytesIO(page)) as png:
                sizes.append(png.size)
                png.verify()
        if stream.read(1) or meta['encoding'] not in ('CIM1','CIM2','CIM3') or digest.hexdigest()!=meta['sha256']:
            raise ValueError('City ink digest')
    for i,key in enumerate(('modern','history')):
        raw = (source/SOURCES[i]).read_bytes()
        if meta['sources'][SOURCES[i]]!=sha256(raw).hexdigest():
            raise ValueError('Stale city imprint')
        expected = set(map(tuple,records(raw,bool(i))))
        for row in meta[key]:
            expected.remove(tuple(row[:5]))
            scale,page,x,y,w = row[5:]
            if not (0<scale<=300 and page>=0 and x>=0 and y>=0 and w>0 and
                    x+w<=sizes[page][0] and y+ROW<=sizes[page][1]):
                raise ValueError('Invalid city stamp')
        if expected:
            raise ValueError('Missing city names')
    # CIM3 also has archived atlases with a variable major scale.
    fixed = meta['encoding']=='CIM3' and meta['majorScale']==MAJOR_SCALE
    if meta['encoding']=='CIM3':
        if meta['sources']['history-cities.json']!=sha256((source/'history-cities.json').read_bytes()).hexdigest():
            raise ValueError('Stale historical city dates')
        for key,spans in meta['historyLarge'].items():
            end = 0
            for a,b,scale in spans:
                if not 0<=int(key)<len(meta['history']) or not end<=a<b:
                    raise ValueError('Invalid historical stamp interval')
                expected_scale = MAJOR_SCALE if fixed else max(360,meta['history'][int(key)][5]*1.5)*1.5
                if scale!=expected_scale:
                    raise ValueError('Invalid historical stamp interval')
                end = b
    if meta['encoding'] in ('CIM2','CIM3'):
        sources = {}
        capitals = set()
        expected = major_rows(source,sources,capitals)
        if (not fixed and meta['majorScale']!=450) or any(meta['sources'][k]!=v for k,v in sources.items()):
            raise ValueError('Stale major city imprint')
        if len(meta['major'])!=len(expected):
            raise ValueError('Missing major cities')
        kept = []
        for r,original in zip(sorted(meta['major']),expected):
            scale,page,x,y,w = r[5:10]
            if r[10:] and (r[10:]!=[1] or scale!=300):
                raise ValueError("Invalid small city style")
            if meta['encoding']=='CIM3' and not r[10:] and r[0] not in capitals:
                if (fixed and scale!=MAJOR_SCALE) or (not fixed and not 540<=scale<=675):
                    raise ValueError('Invalid major stamp size')
                kept.append((-r[3],r[0],footprint(r,scale)))
            if (r[:5]!=original or not 0<scale<=MAJOR_SCALE or min(page,x,y)<0 or w<=0
                    or x+w>sizes[page][0] or y+ROW>sizes[page][1]):
                raise ValueError('Invalid major city stamp')
        if len(list(winners(kept)))!=len(kept):
            raise ValueError('Overlapping major stamps')
    print('Verified',meta['encoding'],len(meta['modern']),len(meta['history']),len(meta.get('major',[])),len(sizes),flush=True)
    return {'城市场/'+META:sha256(data).hexdigest(),'城市场/'+BLOB:digest.hexdigest()}


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    folder = BUILD/'城市场'
    args = parser.parse_args()
    if args.check:
        check(folder,folder)
    else:
        bake(folder)
