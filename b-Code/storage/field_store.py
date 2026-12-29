"""DATA-057. Transactional snapshot writer for the kernel's content-addressed pack."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import argparse
import gzip
import json
import math
import os
import re
import sqlite3
from storage.field_sources import DATA, FieldPath, stage_root, require_staging
from nomos_fields import BLOCK as CHUNK, POINT_PREFIX, cache, decode_block
from nomos_fields import LEGACY_POINT_PREFIX, POINT_FIELD, logical_key, logical_keys, logical_files


def encode_block(raw):
    """DATA-092. Preserve the original block hash and independently seekable offsets."""
    if len(raw)<32:
        return raw
    from compression import zstd
    option = zstd.CompressionParameter
    packed = zstd.compress(raw, options={option.compression_level:3, option.checksum_flag:1})
    return packed if len(packed)<len(raw) else raw

DB = 'catalog.sqlite'
GRID = dict(crs='EPSG:4326', width=32768, height=16384, tile=256, west=-180, north=90,
            step=360/32768, wrapX=True, pixel='centre', direction='east,south')
_SOURCES = json.loads(Path(__file__).with_name('source-fields.json').read_text('utf8'))
# Multi-plane formats retain their physical channel names independently of pack paths.
_SPECIAL_CHANNELS = {'river': ['river-coverage'], 'populationDensity': ['populationDensity', 'admin1']}
RASTERS = {row['file'].split('/')[0]: _SPECIAL_CHANNELS.get(row['id'], [row['id']])
           for row in _SOURCES if row['geometry']=='raster'}
FIELDS = tuple(row['file'].split('/')[0] for row in _SOURCES)
RANKS = {'内水场/water-ranks.bin':'内水场/water-lines.bin',
         '内水场/water-lake-ranks.bin':'内水场/water-lakes.bin'}
DERIVED = {'省份归属场/history-state-changes.json', '内水场/hydro-rivers.csv.gz',
           '民族场/settlements.png','内水场/rivers.bin', '内水场/overview-river.bin',
           '人口密度场/density.r8.gz'}
DIVIDES = ('global-divides.json', 'global-divides.bin')


def divide_path(name):
    layer, _, item = name.partition('/')
    if layer == '高度场' and item in DIVIDES:
        return '分水岭场/'+item
    if layer == '分水岭场' and item not in DIVIDES:
        raise ValueError('Invalid divide payload '+name)
    return name


def physical_layer(db, name):
    # Preserve the original names and hashes of revisions predating the split.
    if logical_key(name).startswith(POINT_PREFIX):
        return cache.POINT_LAYER
    if name.startswith('高度场/') and divide_path(name)!=name and db.execute(
            "SELECT 1 FROM blocks WHERE layer='分水岭场' LIMIT 1").fetchone():
        return '分水岭场'
    return name.split('/')[0]


SCHEMA = """
CREATE TABLE IF NOT EXISTS blocks(layer TEXT NOT NULL, hash TEXT NOT NULL, size INTEGER NOT NULL,
    pos INTEGER NOT NULL, PRIMARY KEY(layer,hash)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS objects(hash TEXT PRIMARY KEY, size INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS pieces(object TEXT, pos INTEGER, block TEXT NOT NULL,
    PRIMARY KEY(object,pos)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS revisions(id TEXT PRIMARY KEY, parent TEXT, schema INTEGER, grid TEXT);
CREATE TABLE IF NOT EXISTS files(rev TEXT, path TEXT, object TEXT NOT NULL,
    PRIMARY KEY(rev,path)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS filesByObject ON files(object);
CREATE TABLE IF NOT EXISTS spatial(source TEXT, kind TEXT, slot TEXT, path TEXT, pos INTEGER, size INTEGER,
    west REAL,south REAL,east REAL,north REAL, PRIMARY KEY(source,kind,slot)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS geo ON spatial(source,kind,west,east,south,north);
CREATE TABLE IF NOT EXISTS active(id INTEGER PRIMARY KEY CHECK(id=1), rev TEXT NOT NULL);
"""

def hash_bytes(b):
    return sha256(b).hexdigest()


def read_bound(path,expected):
    """The catalog verifies the extent directory and every physical block on read."""
    from nomos_fields import Source
    with path.open('rb',buffering=0) as stream:
        data=stream.read()
        identity=stream.obj if isinstance(stream,Source) else hash_bytes(data)
        if identity!=expected:raise ValueError('Stale source '+str(path))
        return data


def filehash(path):
    import hashlib
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def catalog(root):
    return root / DB


def reader(root):
    return sqlite3.connect(catalog(root).resolve().as_uri()+'?mode=ro', uri=True)


def pack_path(root, layer):
    # DATA-089. Read archived revisions for migration without registering an active atlas.
    if layer not in FIELDS and layer not in ('政权场','人口场','政权分区场'): raise ValueError('Invalid layer '+layer)
    return Path(root)/(layer+'.pack')


def chunks(db, root, obj, start=0, end=None, *, layer=None, revision=None, physical=False):
    if layer is None:
        row=db.execute('SELECT path FROM files WHERE object=? '
                       'ORDER BY rev=(SELECT rev FROM active) DESC LIMIT 1',(obj,)).fetchone()
        if not row: raise ValueError('Unknown field object')
        layer=physical_layer(db,row[0])
    size, = db.execute('SELECT size FROM objects WHERE hash=?',(obj,)).fetchone()
    if end is None: end=size
    if not 0<=start<=end<=size: raise ValueError('Invalid byte range')
    if not physical:
        from nomos_fields import physical_ranges
        parts=physical_ranges(db,POINT_PREFIX[:-1] if layer==cache.POINT_LAYER else layer,obj,size,revision)
        if parts:
            for pos,key,offset,n in parts:
                lo,hi=max(pos,start),min(pos+n,end)
                if lo<hi:
                    yield from chunks(db,root,key,offset+lo-pos,offset+hi-pos,layer=layer,physical=True)
            return
    cursor=start
    sql="""SELECT p.pos,b.pos,b.hash,b.size FROM pieces p JOIN blocks b ON b.hash=p.block AND b.layer=?
           WHERE p.object=? AND p.pos>=? AND p.pos<? ORDER BY p.pos"""
    if layer==cache.POINT_LAYER:
        source=cache.point_object(obj)
        rows=db.execute('SELECT pos,pos,block,min(?,?-pos) FROM pieces WHERE object=? AND pos>=? AND pos<? ORDER BY pos',
                        (CHUNK,size,obj,start//CHUNK*CHUNK,end))
    else:
        source=pack_path(root,layer)
        rows=db.execute(sql,(layer,obj,start//CHUNK*CHUNK,end))
    with source.open('rb') as stream:
        for pos,addr,key,stored_size in rows:
            n=min(CHUNK,size-pos)
            if not 0<stored_size<=n or addr<0:
                raise ValueError('Invalid field block bounds')
            stream.seek(addr)
            data=stream.read(stored_size)
            if len(data)!=stored_size or not pos<=cursor<pos+n:
                raise ValueError(f'Invalid field block {key}')
            raw=decode_block(data,n,key)
            yield raw[cursor-pos:end-pos]
            cursor=min(end,pos+n)
    if cursor!=end: raise ValueError(f'Truncated field {obj}')


def stored(db, path, revision=None):
    key = logical_key(path)
    if key.startswith(POINT_PREFIX):
        legacy = LEGACY_POINT_PREFIX+key[len(POINT_PREFIX):]
        rows = db.execute('SELECT object FROM files WHERE path IN (?,?) AND rev=coalesce(?,(SELECT rev FROM active))',
                          (key, legacy, revision)).fetchall()
        if len(rows)>1:
            raise ValueError('Ambiguous point projection key '+key)
        if not rows:
            raise FileNotFoundError(path)
        return rows[0][0]
    row = db.execute('SELECT object FROM files WHERE path=? AND rev=coalesce(?,(SELECT rev FROM active))',
                     (path, revision)).fetchone()
    if not row:
        raise FileNotFoundError(path)
    return row[0]


def detail_bytes(folder, name):
    path = folder / name
    if path.is_file():
        data = path.read_bytes()
    else:
        root = folder.resolve().parents[1]
        with closing(reader(root)) as db:
            data = b''.join(chunks(db, root, stored(db, path.resolve().relative_to(root).as_posix())))
    if not hash_bytes(data).startswith(name.split('.')[0]):
        raise ValueError(f'Damaged detail tile {name}')
    return data


def intern(db, pack, stream, raster=None):
    """Append under the catalog write lock. Uncommitted tails are invisible to readers."""
    layer=Path(pack.name).stem
    if layer not in FIELDS: raise ValueError(layer)
    return write_blocks(db,pack,stream,raster)


def write_blocks(db,pack,stream,raster=None):
    """Shared content-addressed block writer for live and isolated candidate catalogs."""
    layer=Path(pack.name).stem
    total, refs, size = sha256(), [], 0
    while data := stream.read(CHUNK*(len(raster['channels']) if raster else 1)):
        total.update(data)
        if raster:
            i=len(refs)//len(raster['channels'])
            if hash_bytes(data)!=raster['sha256'][f'{i//128}-{i%128}.bin']:
                raise ValueError(f'Native tile checksum {i}')
            if layer=='建筑场':
                import numpy as np
                values=np.frombuffer(data,'<f4')
                if not (values.min()>=0 and values.max()<=1):
                    raise ValueError(f'Invalid building coverage tile {i}')
        for i in range(0,len(data),CHUNK):
            raw=data[i:i+CHUNK]
            key=hash_bytes(raw)
            if not db.execute('SELECT 1 FROM blocks WHERE layer=? AND hash=?',(layer,key)).fetchone():
                packed=encode_block(raw)
                db.execute('INSERT INTO blocks VALUES(?,?,?,?)',(layer,key,len(packed),pack.tell()))
                pack.write(packed)
            refs.append((size,key))
            size+=len(raw)
    obj=total.hexdigest()
    if db.execute('INSERT OR IGNORE INTO objects VALUES(?,?)',(obj,size)).rowcount:
        db.executemany('INSERT INTO pieces VALUES(?,?,?)',((obj,pos,key) for pos,key in refs))
    return obj


def ingest(db, root, path, relative, expected=None, raster=None):
    stat=path.stat()
    if relative.startswith(LEGACY_POINT_PREFIX) or not valid_file(relative):
        raise ValueError('Retired point projection path '+relative)
    if relative.startswith(POINT_PREFIX):
        from storage.point_cache import store_cache
        return store_cache(db,path,expected)
    with pack_path(root,relative.split('/')[0]).open('ab') as pack, path.open('rb') as stream:
        obj=intern(db,pack,stream,raster)
    if (expected and obj!=expected) or path.stat().st_mtime_ns!=stat.st_mtime_ns:
        raise ValueError(f'Changed or damaged source {relative}')
    return obj


def save_detail_tile(folder, tiles, seconds, x, y, pixels, *, compression=None):
    """Store one native float32 or display uint8 tile under its content hash."""
    native = pixels.dtype.str=='<f4'
    if not native and pixels.dtype.str!='|u1':
        raise ValueError('Invalid detail tile type')
    name = f'{seconds}-{x}-{y}'
    if native and not pixels.any():
        tiles[name] = 'empty'
        return
    level = compression if compression is not None else (1 if native else 3)
    data = gzip.compress(pixels.tobytes(), compresslevel=level, mtime=0)
    key = hash_bytes(data)[:24]
    tiles[name] = key
    (folder / (key+('.f32.gz' if native else '.r8.gz'))).write_bytes(data)


def detail_slots(m, prefix):
    levels = m.get('levels', [{'seconds':s,'tile':t} for s,t in [(3,1200),(12,600),(30,1200),(60,600)]])
    spans = {str(level['seconds']):level['seconds']*level['tile']/3600 for level in levels}
    fine = str(levels[0]['seconds'])
    local = set(list(spans)[:2])
    for slot,token in m['tiles'].items():
        level,col,row = slot.split('-')
        x,y = int(col),int(row)
        step = spans[level]
        if not (0<=x<round(360/step) and 0<=y<round(180/step) and slot==f'{level}-{x}-{y}'):
            raise ValueError(slot)
        w = m['fineWest' if level in local else 'west']+x*step
        n = m['north']-y*step
        path = None
        if token!='empty':
            if not re.fullmatch('[a-f0-9]{24}',token):
                raise ValueError(slot)
            path = prefix+token+('.f32.gz' if level==fine else '.r8.gz')
        yield slot,path,token,(w,n-step,w+step,n)


def layout(root, economy=None, building=None, historical=None, boundaries=None, river_imprint=None, capitals=None):
    checks, rasters, detail, spatial = {}, {}, {}, []
    overrides = {'经济场': economy, '建筑场': building, '边界场': boundaries}
    def read(name):
        folder = overrides.get(name.split('/')[0])
        if capitals is not None and name in ('城市场/global-cities.json','城市场/europe-cities.json'):
            folder=capitals/'城市场'
        if name=='内水场/water-lines.json' and river_imprint is not None:
            folder=river_imprint
        path = folder/name.split("/",1)[1] if folder else root/name
        raw = path.read_bytes()
        checks[name] = hash_bytes(raw)
        return json.loads(raw)
    def add(src, kind, slot, path, pos, size, bounds):
        w,s,e,n = bounds
        if not all(math.isfinite(v) for v in bounds) or e<w or n<s or pos<0 or size<0:
            raise ValueError((src,kind,slot))
        spatial.append((checks[src],kind,str(slot),path,pos,size,w,s,e,n))
    for field,channels in RASTERS.items():
        src = field+'/field.json'
        binary = field+'/tiles.bin'
        selected = overrides.get(field)
        tiles = selected/'tiles.bin' if selected else root/binary
        if field=='建筑场' and not selected and not (root/src).exists() and not tiles.exists():
            continue  # Snapshots before DATA-065.
        m = read(src)
        if field=='人口密度场' and (m['id'],m['units'],m['year'])!=('populationDensity',['people/km^2','index'],2025):
            raise ValueError('Invalid population density')
        if field=='内水场':
            expected = ('river',['1'])
            if (m['id'],m['units'])!=expected:
                raise ValueError(f'Invalid water grid {field}')
        if field=='建筑场' and (m['year']!=2026 or m['units']!=['1'] or m['id']!='building'
                or m['coverage']!=[-180,-90,180,90] or not m['statistics']['footprints']
                or m['statistics']['missingNodes'] or not 0 < m['statistics']['maximum'] <= 1):
            raise ValueError('Invalid building coverage')
        if field=='建筑场' and (selected or 'detail' in m):
            stats=m['detailStatistics']
            if set(m['detail'])!={'detail/index.json'} or not math.isclose(
                    stats['areaKm2'],m['statistics']['areaKm2'],rel_tol=1e-7):
                raise ValueError('Invalid building detail totals')
        if field=='经济场' and (selected or 'detail' in m):
            if (m['year']!=2023 or m['units']!=['USD2015/km²'] or set(m['detail'])!={'detail.json','detail.bin'}
                    or not math.isclose(m['sourceTotal'], m['total'], rel_tol=1e-7)):
                raise ValueError('Invalid GDP snapshot')
            for key, digest in m['detail'].items():
                checks[field+'/'+key] = digest
        stride = CHUNK*len(channels)
        if (m['channels']!=channels or m['sampleSpacing']!=GRID['step'] or m['encoding']!='f32-le'
                or m['noData']!='0x7fc00000' or len(m['sha256'])!=8192
                or any(m.get(k, GRID[k])!=GRID[k] for k in ('width','height','tile'))
                or tiles.stat().st_size!=8192*stride):
            raise ValueError(f'Unaligned {field}')
        rasters[binary] = m
        for i in range(8192):
            x,y = i%128,i//128
            step = GRID['step']*256
            add(src,'grid',f'{x}-{y}',binary,i*stride,stride,
                (-180+x*step,90-(y+1)*step,-180+(x+1)*step,90-y*step))
    for field in ('人口密度场','建筑场'):
        raster = rasters.get(field+'/tiles.bin')
        if field=='建筑场' and (not raster or 'detail' not in raster):
            continue
        prefix = field+'/detail/'
        src = prefix+'index.json'
        m = read(src)
        g = m['grid']
        if field=='人口密度场' and (m['year'],g['units'])!=(2025,'people/km^2'):
            raise ValueError('Invalid population density grid')
        width,tile = (432000,1200) if field=='人口密度场' else (393216,1024)
        if (g['width'],g['height'],g['tile'],g['pixelsPerDegree'],g['west'],g['north'],g['crs'],g['encoding']) != (
                width,width//2,tile,width/360,m['fineWest'],m['north'],'EPSG:4326','f32-le'):
            raise ValueError('Misaligned detail grid '+field)
        if field=='建筑场':
            if (checks[src]!=raster['detail']['detail/index.json'] or
                    (m['version'],m['year'],m['west'],m['fineWest'],m['north'],g['units'])!=(1,2026,-180,-180,90,'1') or
                    [(l['seconds'],l['tile']) for l in m['levels']]!=[(1296000/width*f,t) for f,t in [(1,1024),(4,768),(12,1024),(24,512)]] or
                    len(m['tiles'])!=384*192+128*64+2*32*16 or
                    sum(t!='empty' for t in m['tiles'].values())!=raster['detailStatistics']['pages']):
                raise ValueError('Invalid building detail index')
        for slot,path,token,bounds in detail_slots(m,prefix):
            if path:
                detail[path] = token
            add(src,'detail',slot,path,0,0,bounds)
    lines=('内点政权场/region-field.json',)
    for src in ['内水场/water-lines.json','分水岭场/global-divides.json',*lines, *sorted('交通场/'+p.name for p in (root/'交通场').glob('transport-*.json'))]:
        m = read(src)
        if m['crs']!='EPSG:3857':
            raise ValueError(src)
        if src=='内水场/water-lines.json':
            field=m.get('waterField',{})
            ink=field.get('lines',{}).get('imprint')
            if ink:
                if (ink['encoding']!='RIM2' or ink['file']!='water-line-ink.bin' or
                        ink['namesSha256']!=field['riverNames']['sha256'] or
                        ink['ranksSha256']!=field['assets']['water-ranks.bin']['sha256']):
                    raise ValueError('Stale water lettering')
                checks['内水场/water-line-ink.bin']=ink['sha256']
                checks['内水场/water-ranks.bin']=ink['ranksSha256']
        for kind in ('tiles','overviewTiles','lakeTiles','overviewLakeTiles','chunks'):
            if kind not in m:
                continue
            if kind=='chunks':
                binary, checksum = src.rsplit('/',1)[0]+'/'+m['segments'],m['segmentSha256']
                if '/' in m['segments'] or '\\' in m['segments']:
                    raise ValueError(f'Invalid segment name: {binary}')
            elif 'lake' in kind.lower():
                binary, checksum = '内水场/water-lakes.bin',m['lakeSha256']
            else:
                binary, checksum = src[:-5]+'.bin',m['sha256']
            checks[binary] = checksum
            length = (root/binary).stat().st_size
            for i,t in enumerate(m[kind]):
                pos = t['offset']*(1 if kind=='chunks' else 24)
                size = t['count']*(32 if kind=='chunks' else 24)
                if pos+size>length:
                    raise ValueError((src,kind,i))
                add(src,kind,i,binary,pos,size,t['bounds'])
    rev = read('交通场/latest.json')['revision']
    if '交通场/transport-'+rev+'.bin' not in checks:
        raise ValueError('Missing selected traffic revision')
    src = '内点政权场/composition.json'
    plan = read(src)
    if 'pointUnits' in plan:
        from storage.point_units import MEMBERS, validate_mapping
        validate_mapping(plan, plan['inputs'])
        checks.update({key:plan['inputs'][key] for key in MEMBERS})
    hist = plan['history']
    binary = '内点政权场/'+hist['binFile']
    checks[binary] = hist['binSha256']
    def geographic(x,y):
        return math.degrees(x/6378137), math.degrees(math.atan(math.sinh(y/6378137)))
    if boundaries is not None or (root/'边界场/field.json').is_file():
        source = '边界场/field.json'
        edges = '边界场/edges.bin'
        index = read(source)
        from storage.boundary_field import check_encoding
        check_encoding(index)
        if (index['crs']!='EPSG:3857' or index['interval']!='[start,end)'
                or index['unit']!='day'
                or index['epoch']!='1970-01-01' or not index['pages']):
            raise ValueError('Invalid boundary field')
        checks[edges] = index['sha256']
        pos = 0
        for i,page in enumerate(index['pages']):
            x0,y0,x1,y1 = page['bounds']
            if page.get('version',1)!=index['version'] or page['offset']!=pos or page['start']>=page['end'] or page['size']<=0:
                raise ValueError('Invalid boundary page')
            add(source,'boundary',i,edges,pos,page['size'],(*geographic(x0,y0),*geographic(x1,y1)))
            pos += page['size']
        face = index['exterior']
        outer = '边界场/exterior.bin'
        payload = boundaries/'exterior.bin' if boundaries else root/outer
        if (face['file']!='exterior.bin' or face['offset'] or face['size']!=payload.stat().st_size
                or face['tolerance'] or face['minSpan']):
            raise ValueError('Invalid boundary exterior')
        checks[outer] = face['sha256']
        add(source,'exterior',0,outer,0,face['size'],(-180,-90,180,90))
        if pos!=(boundaries/'edges.bin' if boundaries else root/edges).stat().st_size:
            raise ValueError('Incorrect boundary payload length')
    for i,t in enumerate(hist['records']):
        x0,y0,x1,y1 = t['bounds']
        add(src,'history',i,binary,t['byteOffset'],t['byteLength'],(*geographic(x0,y0),*geographic(x1,y1)))
    for src in ['城市场/global-cities.json','城市场/europe-cities.json','城市场/urban-2025.json',
                '事件场/historical-events.json','民族场/field.json']:
        meta = read(src)
        if src == '城市场/urban-2025.json':
            binary = '城市场/urban-2025.bin'
            if (root/binary).stat().st_size != meta['count']*4:
                raise ValueError('Expected only uint32 urban cell IDs')
            checks[binary] = meta['sha256']
        for kind in ('cities','names','events','regions','context'):
            for i,t in enumerate(meta.get(kind,())):
                if kind in ('regions','context'):
                    for j,part in enumerate(t['parts']):
                        xx,yy = zip(*part['rings'][0])
                        add(src,kind,f'{i}-{j}',src,0,0,(min(xx),min(yy),max(xx),max(yy)))
                    continue
                if kind=='events':
                    if 'coordinates' not in t:
                        continue
                    x,y = t['coordinates']
                elif kind=='names':
                    x,y = t[2:4]
                elif 'lon' in t:
                    x,y = t['lon'],t['lat']
                else:
                    x,y = geographic(t['x'],t['y'])
                add(src,kind,i,src,0,0,(x,y,x,y))
    import struct
    city_source = capitals or historical
    for binary in ('城市场/history-cities.bin','城市场/minor-cities.bin'):
        staged = city_source and (city_source/binary).is_file()
        raw = ((city_source if staged else root)/binary).read_bytes()
        if staged and binary.endswith('history-cities.bin'):
            meta = json.loads((city_source/'城市场/history-cities.json').read_bytes())
            if meta['binSha256']!=hash_bytes(raw) or meta['binFile']!='history-cities.bin':
                raise ValueError('Mismatched historical city manifest')
        src = binary
        checks[src] = hash_bytes(raw)
        magic,version,count = struct.unpack_from('<4sII',raw)
        if version!=1 or magic not in (b'NMHC',b'NMCT'):
            raise ValueError(src)
        pos = 16 if magic==b'NMHC' else 12
        for i in range(count):
            start = pos
            if magic==b'NMCT':
                x,y,_,_,n = struct.unpack_from('<ffIBB',raw,pos)
                pos += 14+n
            else:
                x,y,_,_,n,m,eras,caps,samples = struct.unpack_from('<ffhhBBBBH',raw,pos)
                pos += 18+n+m
                for _ in range(eras):
                    a,b = struct.unpack_from('<BB',raw,pos+4)
                    pos += 6+a+b
                pos += caps*5+samples*6
            add(src,'point',i,binary,start,pos-start,(x,y,x,y))
        if pos!=len(raw):
            raise ValueError(f'Trailing city bytes: {src}')
    return checks,rasters,detail,spatial


def check_pack_only(root):
    cache.check_data(root)
    # NOMOS-STAGE-001. Inspect physical names, including empty and broken links.
    folder = Path(root)
    if not folder.exists():
        return
    if any((folder/name).exists() for name in ('政权属性场.pack','控制等级场.pack','政权分区场.pack',POINT_FIELD+'.pack')):
        raise ValueError('Retired polity pack in live Data')
    reserved = set(FIELDS) | {POINT_FIELD,'人口场','政权场','区域场','政权属性场','控制等级场','政权分区场'}
    reserved.update(p.stem for p in folder.glob('*.pack'))
    extra = set()
    for item in folder.iterdir():
        if item.name in reserved:
            raise ValueError('Loose field directory forbidden in live Data: '+str(item))
        if item.is_file() and item.suffix != '.pack' and item.name not in (DB, DB+'-wal', DB+'-shm'):
            extra.add(item.name.casefold())
    # Also catch a payload copied directly to the root without its field directory.
    if extra and catalog(folder).is_file():
        with closing(reader(folder)) as db:
            for name, in db.execute('SELECT path FROM files JOIN active USING(rev)'):
                if name.rsplit('/', 1)[-1].casefold() in extra:
                    raise ValueError('Loose field object forbidden in live Data: '+name)


def legacy_snapshot(db):
    # Source-only sync and pack collection must not silently switch namespace.
    return db.execute('SELECT 1 FROM files JOIN active USING(rev) WHERE path GLOB ? LIMIT 1',
                      (LEGACY_POINT_PREFIX+'*',)).fetchone() is not None


def snapshot_keys(files, legacy):
    if not legacy:
        return files
    return {LEGACY_POINT_PREFIX+k[len(POINT_PREFIX):] if k.startswith(POINT_PREFIX) else k:v
            for k,v in files.items()}


def migrate_spatial(db):
    # Spatial spans are shared by source digest. Only the path spelling changes.
    db.execute('UPDATE spatial SET path=? || substr(path,?) WHERE path GLOB ?',
               (POINT_PREFIX,len(LEGACY_POINT_PREFIX)+1,LEGACY_POINT_PREFIX+'*'))


def valid_file(name):
    return name.split('/',1)[0] in FIELDS or (
        name.startswith(POINT_PREFIX) and name[len(POINT_PREFIX):] not in ('','.','..')
        and '/' not in name[len(POINT_PREFIX):] and '\\' not in name)


def inventory(root):
    root = Path(root)
    # Older builds created empty directories for every layer. Reject any actual
    # retired input before iterating FIELDS, or a mixed batch would be truncated.
    retired = root/'政权分区场'
    if os.path.lexists(root/'政权分区场.pack') or (os.path.lexists(retired) and
            (retired.is_symlink() or retired.is_junction() or not retired.is_dir() or any(retired.iterdir()))):
        raise ValueError('Retired polity partition in staging: '+str(retired))
    paths = {}
    for field in (*FIELDS,POINT_FIELD):
        for p in (root/field).rglob('*'):
            rel = p.relative_to(root).as_posix()
            if not p.is_file() or rel in DERIVED or p.name=='history-blocks.sqlite' or rel.endswith(('-wal','-shm')):
                continue
            if not valid_file(rel) or rel.startswith(LEGACY_POINT_PREFIX):
                raise ValueError('Invalid projection path '+rel)
            if rel != divide_path(rel):
                raise ValueError(f'Misplaced staging file {rel}, expected {divide_path(rel)}')
            if p.name=='exterior.bin' and rel!='边界场/exterior.bin':
                raise ValueError('Expected 边界场/exterior.bin')
            if p.is_symlink() or not p.resolve().is_relative_to(root.resolve()):
                raise ValueError(rel)
            if rel.endswith('.tmp'):
                raise ValueError(f'Concurrent build? {rel}')
            s = p.stat()
            paths[rel] = (s.st_ino,s.st_size,s.st_mtime_ns)
    return paths


def validate(db, root, rev):
    if db.execute('PRAGMA quick_check').fetchone()[0]!='ok':
        raise ValueError('Database integrity check failed')
    from nomos_fields import physical_ranges
    count = 0
    seen=set()
    for path,obj,size in db.execute("SELECT path,object,size FROM files JOIN objects ON object=hash WHERE rev=?",(rev,)):
        layer=physical_layer(db,path)
        if physical_ranges(db,path.split('/')[0],obj,size,rev):
            # The descriptor hash binds every byte range. Each backing object
            # has its own file entry and is verified once below.
            count+=1
            continue
        if (layer,obj) in seen:continue
        seen.add((layer,obj))
        h = sha256()
        for data in chunks(db,root,obj,layer=layer,physical=True):
            h.update(data)
        if h.hexdigest()!=obj:
            raise ValueError('Object checksum '+obj)
        count += 1
    print('Verified',count,'objects',rev,flush=True)


def validate_river_index(root, files):
    """The verified field object is the sole river name index."""
    name='内水场/water-lines.json'
    if name not in files: return
    meta=json.loads((root/name).read_bytes())
    info=meta.get('waterField',{}).get('riverNames')
    if not info: return
    key=info['sha256']
    path='内水场/'+info['file']
    if (not re.fullmatch('[a-f0-9]{64}',key) or path!='内水场/water-rivers-'+key+'.sqlite'
            or files.get(path)!=key or info['linesSha256']!=files.get('内水场/water-lines.bin')):
        raise ValueError('Stale river index')


def sync(root, *, economy=None, building=None, historical=None, boundaries=None, river_imprint=None, city_imprint=None, admin_imprint=None, capitals=None):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    check_pack_only(root)
    workspace = stage_root(root)
    for candidate in (economy, building, historical, boundaries, river_imprint, city_imprint, admin_imprint, capitals):
        if candidate is not None:
            require_staging(candidate)
    # Isolated replacements must not publish loose work from unrelated builds.
    if sum(x is not None for x in (economy, building, historical or boundaries, river_imprint, city_imprint, admin_imprint, capitals)) > 1:
        raise ValueError('Select one replacement at a time')
    replacement = capitals or boundaries or historical or building or economy or river_imprint or city_imprint or admin_imprint
    def inputs():
        staged = {}
        if capitals is not None:
            from storage.polity_capitals import FILES
            entries = inventory(capitals)
            if set(entries)!=FILES:
                raise ValueError('Expected only the city catalogue and polity appointments')
            return entries
        if admin_imprint is not None:
            from storage.admin_imprint import FILES
            entries = inventory(admin_imprint)
            if set(entries)!=set(FILES):
                raise ValueError('Expected isolated province and polity imprints')
            return entries
        if city_imprint is not None:
            from demographics.city_imprint import META, BLOB
            return {'城市场/'+name:(city_imprint/name).stat().st_mtime_ns for name in (META,BLOB)}
        if river_imprint is not None:
            return {'内水场/'+name:(river_imprint/name).stat().st_mtime_ns
                    for name in ('water-lines.json','water-line-ink.bin')}
        if boundaries is not None:
            # Recheck before activation too. Older offline jobs can still
            # finish after the coast-preserving build has been restored.
            incoming=json.loads((boundaries/'field.json').read_bytes())
            if catalog(root).is_file() and incoming.get('version') != 2:
                current=FieldPath(root)/'边界场/field.json'
                if current.exists() and json.loads(current.read_bytes()).get('version')==2:
                    raise ValueError('Cannot downgrade dated boundary roles')
            if 'cycleCleanup' in incoming:
                raise ValueError('Global cycle pruning loses coastal borders. '
                                 'Use the pre-pruning output or rebuild with buildBoundaryField.')
            staged = {'边界场/'+name:(boundaries/name).stat().st_mtime_ns
                    for name in ('field.json','edges.bin','exterior.bin')}
            if (boundaries/'arcs.bin').is_file():
                staged['边界场/arcs.bin']=(boundaries/'arcs.bin').stat().st_mtime_ns
            if historical is None:
                return staged
        if historical is not None:
            entries = inventory(historical)
            pair={'城市场/history-cities.json','城市场/history-cities.bin'}
            if pair.intersection(entries) and not pair.issubset(entries):
                raise ValueError('Expected paired historical city files')
            if not entries or any(not (p=='政权归属场/inks.json' or p.startswith('省份归属场/province-history-') or
                                       p.startswith('事件场/treaty-history-')) or
                                  not p.endswith('.json') for p in entries if p not in pair):
                raise ValueError('Expected isolated historical fields')
            if staged and pair.intersection(entries):
                raise ValueError('City data cannot be bundled with boundaries')
            return {**staged, **entries}
        if building is not None:
            names = ['field.json','tiles.bin','detail/index.json']
            index = json.loads((building/'detail/index.json').read_bytes())
            names.extend({path for _,path,_,_ in detail_slots(index,'detail/') if path})
            return {'建筑场/'+name:(building/name).stat().st_mtime_ns for name in names}
        if economy is None: return inventory(workspace)
        return {'经济场/'+name:(economy/name).stat().st_mtime_ns
                for name in ('field.json','tiles.bin','detail.json','detail.bin')}
    before=inputs()
    source = workspace if replacement is None else FieldPath(root)
    with closing(sqlite3.connect(catalog(root),uri=True)) as db:
        db.executescript(SCHEMA)
        # BuildPath still reads the active revision while large snapshots are
        # ingested. A rollback journal can lock those readers on page spill.
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('PRAGMA temp_store=MEMORY')
        db.execute('BEGIN IMMEDIATE')
        checks,rasters,detail,spatial=layout(source, economy, building, historical, boundaries,river_imprint,capitals)
        parent=db.execute('SELECT rev FROM active').fetchone()
        files=logical_files(db)
        if capitals is not None:
            from storage.polity_capitals import check as check_capitals
            checks.update(check_capitals(capitals,source))
        if admin_imprint is not None:
            from storage.admin_imprint import check as check_admin
            checks.update(check_admin(admin_imprint,source))
        if city_imprint is not None:
            from demographics.city_imprint import check as check_city
            checks.update(check_city(city_imprint,source/'城市场'))
        if river_imprint is not None:
            from water.river_imprint import check, encode
            check(river_imprint)
            def original(path):
                data=json.loads(path.read_bytes())
                field=data['waterField']
                if field.pop('revision')!=hash_bytes(encode(field)):
                    raise ValueError('Invalid water revision')
                field['lines'].pop('imprint',None)
                return data
            if (original(river_imprint/'water-lines.json')!=original(source/'内水场/water-lines.json')
                    or '内水场/water-line-ink.bin' not in checks):
                raise ValueError('Water source changed during typesetting')
            validate_river_index(source,files)
        if boundaries is not None:
            from storage.boundary_field import inputs as boundary_inputs
            deps = logical_keys(json.loads((boundaries/'field.json').read_bytes())['inputs'])
            if historical is not None and any(k not in deps for k in before if not k.startswith('边界场/')):
                raise ValueError('Unrelated input in boundary revision')
        if any(divide_path(name)!=name for name in files):
            raise ValueError('Split the height and divide pack before syncing')
        if any(not valid_file(name) for name in files):
            raise ValueError('Unknown field in active revision')
        old_count=db.execute('SELECT count(*) FROM blocks').fetchone()[0]
        if building is not None:
            files={n:o for n,o in files.items() if not n.startswith('建筑场/')}
        for name in sorted(before):
            path = (capitals/name if capitals is not None else
                    admin_imprint/name if admin_imprint is not None else
                    historical/name if historical is not None and not name.startswith('边界场/') else
                    Path(workspace)/name if replacement is None else replacement/name.split("/",1)[1])
            obj=ingest(db,root,path,name,checks.get(name),rasters.get(name))
            if name in detail and not obj.startswith(Path(name).name.split('.')[0]):
                raise ValueError(name)
            files[name]=obj
        if boundaries is not None:
            # Check the actual ingested source hashes before switching the
            # historical packages and their derived boundary pages together.
            if not set(boundary_inputs(files)).issubset(deps) or any(files.get(k)!=v for k,v in deps.items()):
                raise ValueError('Boundary inputs changed during extraction')
            from storage import boundary_arcs as ba
            if ba.KEY in files:
                ba.sections(b''.join(chunks(db,root,files[ba.KEY],layer='边界场')),files)
        if '政权归属场/inks.json' in before or '政权归属场/inks.json' in files:
            from storage.political_assets import INKS, check_inks
            def read_asset(key):
                return json.loads(b''.join(chunks(db,root,files[key],layer=physical_layer(db,key))))
            check_inks(read_asset(INKS),read_asset('政权归属场/points.json'),
                       b''.join(chunks(db,root,files['政权归属场/points.bin'],layer='政权归属场')))
        if boundaries is not None and '政权归属场/index.json' in files:
            from storage.political_release import refresh_boundary_dependencies
            refresh_boundary_dependencies(db,root,files)
        if replacement is None: validate_river_index(workspace,files)
        if '城市场/city-ink.json' in files:
            meta = json.loads(b''.join(chunks(db,root,files['城市场/city-ink.json'],layer='城市场')))
            if (meta['encoding'] not in ('CIM1','CIM2','CIM3') or meta['sha256']!=files.get('城市场/city-ink.bin')
                    or any(files.get('城市场/'+name)!=meta['sources'][name]
                           for name in meta['sources'])):
                raise ValueError('Rebake city imprints after updating city sources')
        if '政权归属场/capitals.json' in files:
            meta = json.loads(b''.join(chunks(db,root,files['政权归属场/capitals.json'],layer='政权归属场')))
            if any(files.get(k)!=v for k,v in logical_keys(meta['sources']).items()):
                raise ValueError('Rebind polity appointments after changing the city catalogue')
        if capitals is None and admin_imprint is None and any(k.startswith(('省份归属场/','政权归属场/','人口密度场/field.json')) for k in before):
            from storage.point_names import COMPOSITION, sync_names
            previous = files.get(COMPOSITION)
            sync_names(db,root,files,before)
            if previous and previous != files[COMPOSITION]:
                # Metadata edits repin unchanged geometry. Keep prior revisions independently queryable.
                checks[COMPOSITION] = files[COMPOSITION]
                spatial = [(files[COMPOSITION],*row[1:]) if row[0]==previous else row for row in spatial]
        if any(layer+'/name-ink.json' in files for layer in ('省份归属场','政权归属场')):
            from storage.admin_imprint import LAYERS, META, INK
            for layer in LAYERS:
                meta = json.loads(b''.join(chunks(db,root,files[layer+'/'+META],layer=layer)))
                if (meta['encoding']!='AIP1' or files.get(layer+'/'+INK)!=meta['sha256']
                        or any(files.get(k)!=v for k,v in logical_keys(meta['sources']).items())):
                    raise ValueError('Rebake administrative names after changing point sources')
        for name,token in detail.items():
            if not files[name].startswith(token): raise ValueError(name)
        for name,geometry in RANKS.items():
            if name not in before and stored(db,geometry)!=files[geometry]:
                raise ValueError(f'Rebuild ranks in Core for changed geometry: {geometry}')
            n,=db.execute('SELECT size FROM objects WHERE hash=?',(files[name],)).fetchone()
            if n*6!=(source/geometry).stat().st_size:
                raise ValueError(f'Rank/geometry count mismatch: {name}')
        for name,expected in checks.items():
            if files.get(name)!=expected: raise ValueError(f'Missing or mismatched input {name}')
        for name in rasters:
            if name not in files: raise ValueError(name)
            if name not in before and name.replace('tiles.bin','field.json') in before:
                with FieldPath(root/name).open('rb') as stream:
                    stride=CHUNK*len(rasters[name]['channels'])
                    for i in range(8192):
                        if hash_bytes(stream.read(stride))!=rasters[name]['sha256'][f'{i//128}-{i%128}.bin']:
                            raise ValueError(name)
        for layer in {physical_layer(db,key) for key in before} - {cache.POINT_LAYER}:
            with pack_path(root,layer).open('ab') as pack:
                os.fsync(pack.fileno())
        published = snapshot_keys(files, legacy_snapshot(db))
        rev = hash_bytes(json.dumps([GRID,sorted(published.items())],separators=(',',':')).encode())
        if db.execute('INSERT OR IGNORE INTO revisions VALUES(?,?,1,?)',(rev,parent and parent[0],json.dumps(GRID))).rowcount:
            db.executemany('INSERT INTO files VALUES(?,?,?)',((rev,n,o) for n,o in published.items()))
        db.executemany('INSERT OR IGNORE INTO spatial VALUES(?,?,?,?,?,?,?,?,?,?)',spatial)
        print('New unique blocks',db.execute('SELECT count(*) FROM blocks').fetchone()[0]-old_count,flush=True)
        validate(db,root,rev)
        if before!=inputs():
            raise ValueError('Data changed before activation')
        check_pack_only(root)
        previous_exterior = files.get('边界场/exterior.bin')
        changed = boundaries is not None and stored(db,'边界场/exterior.bin')!=previous_exterior
        db.execute('INSERT OR REPLACE INTO active VALUES(1,?)',(rev,))
        if capitals is not None:
            # The native index must already match the candidate, before commit.
            from storage.compile_display import display_revision, check_manifest, digest
            from regions.compile_topology import verify
            inputs_used,revision,target=display_revision(db,'city-index-v1')
            index=target/'topology.bin'
            if check_manifest(target,inputs_used)['files']!={'topology.bin':digest(index)}:
                raise ValueError('Missing or stale city index')
            verify(index,revision,'cities')
        if '内点政权场/composition.json' in files:
            from storage.compile_display import MESH_INPUTS, POLITY, build
            previous = logical_files(db,parent[0]) if parent else {}
            if any(previous.get(k) != files[k] for k in MESH_INPUTS):
                build(db,POLITY,False,root=root)
        if changed:
            from storage.compile_display import COAST, build
            build(db,COAST,False,root=root)
            build(db,'global',False,root=root)
        db.commit()
        # Restore the standalone read-only format when there are no concurrent readers.
        try:
            db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
            db.execute('PRAGMA journal_mode=DELETE')
        except sqlite3.OperationalError:
            pass  # A concurrent reader still holds a snapshot.
        print('Active',rev,len(files),'paths',len(spatial),'spatial records',flush=True)
    # Readers can retain physical offsets. Collect only after the writer closes.
    if capitals is None and admin_imprint is None and river_imprint is None and city_imprint is None and '内点政权场/composition.json' in files and set(before) != {'政权分区场/inks.json'}:
        from storage.pack_gc import automatic
        automatic(root)
    return rev


def check(root):
    check_pack_only(root)
    root=FieldPath(root)
    with closing(reader(root)) as db:
        rev,=db.execute('SELECT rev FROM active').fetchone()
        validate(db,root,rev)
        checks,rasters,detail,spatial=layout(root)
        current=logical_files(db,rev)
        from storage import boundary_arcs as ba
        if ba.KEY in current:
            ba.sections(b''.join(chunks(db,root,current[ba.KEY],layer='边界场')),current)
        if '省份归属场/name-ink.json' in current:
            from storage.admin_imprint import check as check_admin
            checks.update(check_admin(root,root))
        if '政权归属场/capitals.json' in current:
            from storage.polity_capitals import check as check_capitals
            checks.update(check_capitals(root,root))
        elif '城市场/city-ink.json' in current:
            from demographics.city_imprint import check as check_city
            checks.update(check_city(root/'城市场',root/'城市场'))
        if '内点政权场/composition.json' in current:
            from storage.point_names import check_names, check_calendar
            from storage.political_assets import check_levels
            def read_json(path):
                return json.loads((root/path).read_bytes())
            check_names(read_json)
            check_calendar(root)
            print('Verified membership witnesses',check_levels(current,read_json,root/'政权归属场/points.bin'))
        if any(not valid_file(name) for name in current):
            raise ValueError('Unknown field in active revision')
        if any(divide_path(name)!=name for name in current):
            raise ValueError('Height and divide objects are mixed')
        for name,value in checks.items():
            if current.get(name)!=value: raise ValueError(f'Out of date: {name}')
        for name,meta in rasters.items():
            with (root/name).open('rb') as stream:
                stride=CHUNK*len(meta['channels'])
                for i in range(8192):
                    if hash_bytes(stream.read(stride))!=meta['sha256'][f'{i//128}-{i%128}.bin']:
                        raise ValueError((name,i))
        for name in RANKS:
            if name not in current: raise ValueError(name)
        for name,token in detail.items():
            if not current[name].startswith(token): raise ValueError(name)
        for entry in spatial:
            row=db.execute('SELECT * FROM spatial WHERE source=? AND kind=? AND slot=?',entry[:3]).fetchone()
            if row is None or (*row[:3],logical_key(row[3]),*row[4:])!=entry: raise ValueError(entry)
        print('Aligned',len(spatial),'native spatial entries and',len(detail),'detail files')


def refresh_spatial(root):
    """Re-index unchanged geometry without writing another payload generation."""
    checks,_,_,spatial = layout(FieldPath(root))
    with closing(sqlite3.connect(catalog(root))) as db, db:
        db.execute('BEGIN IMMEDIATE')
        for name,digest in checks.items():
            if stored(db,name)!=digest:
                raise ValueError(f'Sync required: {name}')
        db.executemany('INSERT OR IGNORE INTO spatial VALUES(?,?,?,?,?,?,?,?,?,?)',spatial)
        db.execute('CREATE INDEX IF NOT EXISTS geo ON spatial(source,kind,west,east,south,north)')
        print('Indexed',len(spatial),'geographic entries')


def window(db,src,kind,x,y,w,h,revision=None):
    """Select intersecting native spans in a zero-level global grid window, including seam crossings."""
    if not 0<w<=GRID['width'] or not 0<=y<y+h<=GRID['height']:
        raise ValueError('Invalid query')
    digest = stored(db,src,revision)
    # The spatial index is shared by source hash. Its paths are current, but
    # a caller inspecting a pre-split revision needs that revision's names.
    legacy = None
    if revision is not None:
        if divide_path(src)!=src:
            legacy = ('分水岭场/', '高度场/')
    step = GRID['step']
    west = (x%GRID['width'])*step-180
    north = 90-y*step
    for shift in (-360,0,360):
        rows = db.execute("""SELECT slot,path,pos,size,west,south,east,north FROM spatial
          WHERE source=? AND kind=? AND west<? AND (east>? OR (west=east AND west=?)) AND (south<? OR (south=north AND north=?)) AND north>?""",
          (digest,kind,west+w*step+shift,west+shift,west+shift,north,north,north-h*step))
        if legacy:
            for slot,path,*values in rows:
                yield (slot,path.replace(*legacy, 1),*values)
        else:
            for slot,path,*values in rows:
                yield (slot,logical_key(path),*values)


def restore(root, revision, name, output):
    """Export an exact version to a new file outside the live dataset."""
    if output.resolve().is_relative_to(root.resolve()):
        raise ValueError('Restore outside live data')
    with closing(reader(root)) as db:
        obj = stored(db,name,revision)
        h = sha256()
        with output.open('xb') as target:
            for raw in chunks(db,root,obj,layer=physical_layer(db,name)):
                h.update(raw)
                target.write(raw)
        if h.hexdigest()!=obj:
            raise ValueError('Restored object digest mismatch')


def split_pair(root, output, original, separate, owner):
    """Prepare the two replacement packs and their catalog offline. Never modify the source."""
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.is_relative_to(root):
        raise ValueError('Stage the replacement outside the live dataset')
    output.mkdir(parents=True, exist_ok=False)
    with closing(reader(root)) as src, closing(sqlite3.connect(catalog(output))) as db:
        src.backup(db)
        db.execute('PRAGMA journal_mode=DELETE')
        parent, = db.execute('SELECT rev FROM active').fetchone()
        if db.execute("SELECT 1 FROM blocks WHERE layer=?", (separate,)).fetchone():
            raise ValueError('Already split')
        # Preserve every reachable block, including inactive files and compressed
        # historical baselines. Identical bytes are local to each receiving pack.
        objects = {original: set(), separate: set()}
        for path,obj in db.execute("SELECT DISTINCT path,object FROM files WHERE path LIKE ?", (original+'/%',)):
            objects[owner(path).split('/')[0]].add(obj)
        if not all(objects.values()):
            raise ValueError('Incomplete source pack')
        db.execute('BEGIN IMMEDIATE')
        db.execute("UPDATE blocks SET layer='legacy' WHERE layer=?", (original,))
        with pack_path(root,original).open('rb') as source:
            for layer, keys in objects.items():
                blocks = {}
                for obj in keys:
                    for key,n in db.execute('SELECT block,min(?,size-pos) FROM pieces JOIN objects '
                                            'ON hash=object WHERE object=?',(CHUNK,obj)):
                        if blocks.setdefault(key,n)!=n:
                            raise ValueError('Inconsistent source block '+key)
                with pack_path(output,layer).open('xb') as target:
                    for key,pos,size in db.execute("SELECT hash,pos,size FROM blocks WHERE layer='legacy' ORDER BY pos"):
                        if key not in blocks:
                            continue
                        source.seek(pos)
                        raw=source.read(size)
                        if len(raw)!=size:
                            raise ValueError('Corrupt source block '+key)
                        decode_block(raw,blocks[key],key)
                        db.execute('INSERT INTO blocks VALUES(?,?,?,?)',(layer,key,size,target.tell()))
                        target.write(raw)
                        del blocks[key]
                    target.flush()
                    os.fsync(target.fileno())
                if blocks:
                    raise ValueError('Missing source blocks')
                for obj in keys:
                    digest=sha256()
                    for raw in chunks(db,output,obj,layer=layer):
                        digest.update(raw)
                    if digest.hexdigest()!=obj:
                        raise ValueError('Split object mismatch '+obj)
                print('Verified',layer,len(keys),'objects',flush=True)
        db.execute("DELETE FROM blocks WHERE layer='legacy'")
        files = [(owner(p),obj) for p,obj in db.execute('SELECT path,object FROM files JOIN active USING(rev)')]
        rev = hash_bytes(json.dumps([GRID,sorted(files)],separators=(',',':')).encode())
        db.execute('INSERT INTO revisions VALUES(?,?,1,?)',(rev,parent,json.dumps(GRID)))
        db.executemany('INSERT INTO files VALUES(?,?,?)',((rev,p,obj) for p,obj in files))
        for path, in db.execute("SELECT DISTINCT path FROM spatial WHERE path LIKE ?", (original+'/%',)).fetchall():
            if owner(path)!=path:
                db.execute('UPDATE spatial SET path=? WHERE path=?',(owner(path),path))
        db.execute('UPDATE active SET rev=?',(rev,))
        if db.execute('PRAGMA quick_check').fetchone()!=('ok',):
            raise ValueError('Catalog integrity check failed')
        if src.execute('SELECT rev FROM active').fetchone()!=(parent,):
            raise ValueError('Active revision changed during migration')
        db.commit()
        print('Prepared',parent,'->',rev,flush=True)


if __name__=='__main__':
    actions = {'sync':sync,'check':check,'index':refresh_spatial}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=(*actions,'restore'))
    parser.add_argument('--revision')
    parser.add_argument('--path')
    parser.add_argument('--output',type=Path)
    isolated = parser.add_mutually_exclusive_group()
    isolated.add_argument('--river-imprint',type=Path)
    isolated.add_argument('--city-imprint',type=Path)
    isolated.add_argument('--admin-imprint',type=Path)
    isolated.add_argument('--capitals',type=Path)
    args = parser.parse_args()
    if args.capitals is not None:
        if args.mode!='sync':
            parser.error('--capitals requires sync')
        sync(DATA,capitals=args.capitals)
    elif args.admin_imprint is not None:
        if args.mode!='sync':
            parser.error('--admin-imprint requires sync')
        sync(DATA,admin_imprint=args.admin_imprint)
    elif args.city_imprint is not None:
        if args.mode!='sync':
            parser.error('--city-imprint requires sync')
        sync(DATA,city_imprint=args.city_imprint)
    elif args.river_imprint is not None:
        if args.mode!='sync':
            parser.error('--river-imprint requires sync')
        sync(DATA,river_imprint=args.river_imprint)
    elif args.mode=='restore':
        if not args.path or not args.output:
            parser.error('Specify --path and --output')
        restore(DATA,args.revision,args.path,args.output)
    else:
        actions[args.mode](DATA)
