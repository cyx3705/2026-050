"""DATA-057. Transactional snapshot writer for the kernel's content-addressed pack."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import argparse
import json
import math
import os
import re
import sqlite3
from storage.field_sources import DATA, FieldPath, BuildPath
from nomos_fields import BLOCK as CHUNK

DB = 'catalog.sqlite'
GRID = dict(crs='EPSG:4326', width=32768, height=16384, tile=256, west=-180, north=90,
            step=360/32768, wrapX=True, pixel='centre', direction='east,south')
RASTERS = {'高度场': ['height'], '景观场': ['landscape'], '经济场': ['economy'],
           '水系场': ['coast-sdf', 'river-coverage'], '人口场': ['population', 'admin1']}
FIELDS = (*RASTERS, '区域场', '交通场', '城市场', '民族场', '事件场')
DETAIL = '人口场/detail/'
RANKS = {'水系场/water-ranks.bin':'水系场/water-lines.bin',
         '水系场/water-lake-ranks.bin':'水系场/water-lakes.bin'}
DERIVED = {'民族场/settlements.png','水系场/rivers.bin', '水系场/overview-river.bin', '水系场/water-coast-index.bin',
           '人口场/density.r8.gz'}
# Do not ingest a legacy version database as a field payload.
NESTED = '区域场/history-blocks.sqlite'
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


def filehash(path):
    import hashlib
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def catalog(root):
    return root / DB


def reader(root):
    return sqlite3.connect(catalog(root).resolve().as_uri()+'?mode=ro', uri=True)


def pack_path(root, layer):
    if layer not in FIELDS: raise ValueError('Invalid layer '+layer)
    return Path(root)/(layer+'.pack')


def chunks(db, root, obj, start=0, end=None, *, layer=None):
    if layer is None:
        row=db.execute('SELECT path FROM files WHERE object=? LIMIT 1',(obj,)).fetchone()
        if not row: raise ValueError('Unknown field object')
        layer=row[0].split('/')[0]
    size, = db.execute('SELECT size FROM objects WHERE hash=?',(obj,)).fetchone()
    if end is None: end=size
    if not 0<=start<=end<=size: raise ValueError('Invalid byte range')
    cursor=start
    sql="""SELECT p.pos,b.pos,b.hash,b.size FROM pieces p JOIN blocks b ON b.hash=p.block AND b.layer=?
           WHERE p.object=? AND p.pos>=? AND p.pos<? ORDER BY p.pos"""
    with pack_path(root,layer).open('rb') as stream:
        for pos,addr,key,n in db.execute(sql,(layer,obj,start//CHUNK*CHUNK,end)):
            stream.seek(addr)
            raw=stream.read(n)
            if len(raw)!=n or hash_bytes(raw)!=key or not pos<=cursor<pos+n:
                raise ValueError(f'Invalid field block {key}')
            yield raw[cursor-pos:end-pos]
            cursor=min(end,pos+n)
    if cursor!=end: raise ValueError(f'Truncated field {obj}')


def stored(db, path, revision=None):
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
            data = b''.join(chunks(db, root, stored(db, DETAIL+name)))
    if not hash_bytes(data).startswith(name.split('.')[0]):
        raise ValueError(f'Damaged population tile {name}')
    return data


def intern(db, pack, stream, raster=None):
    """Append under the catalog write lock. Uncommitted tails are invisible to readers."""
    layer=Path(pack.name).stem
    if layer not in FIELDS: raise ValueError(layer)
    total, refs, size = sha256(), [], 0
    while data := stream.read(CHUNK*(len(raster['channels']) if raster else 1)):
        total.update(data)
        if raster:
            i=len(refs)//len(raster['channels'])
            if hash_bytes(data)!=raster['sha256'][f'{i//128}-{i%128}.bin']:
                raise ValueError(f'Native tile checksum {i}')
        for i in range(0,len(data),CHUNK):
            raw=data[i:i+CHUNK]
            key=hash_bytes(raw)
            if db.execute('INSERT OR IGNORE INTO blocks VALUES(?,?,?,?)',(layer,key,len(raw),pack.tell())).rowcount:
                pack.write(raw)
            refs.append((size,key))
            size+=len(raw)
    obj=total.hexdigest()
    if db.execute('INSERT OR IGNORE INTO objects VALUES(?,?)',(obj,size)).rowcount:
        db.executemany('INSERT INTO pieces VALUES(?,?,?)',((obj,pos,key) for pos,key in refs))
    return obj


def ingest(db, root, path, relative, expected=None, raster=None):
    stat=path.stat()
    with pack_path(root,relative.split('/')[0]).open('ab') as pack, path.open('rb') as stream:
        obj=intern(db,pack,stream,raster)
    if (expected and obj!=expected) or path.stat().st_mtime_ns!=stat.st_mtime_ns:
        raise ValueError(f'Changed or damaged source {relative}')
    return obj


def layout(root):
    checks, rasters, detail, spatial = {}, {}, {}, []
    def read(name):
        raw = (root/name).read_bytes()
        checks[name] = hash_bytes(raw)
        return json.loads(raw)
    def add(src, kind, slot, path, pos, size, bounds):
        w,s,e,n = bounds
        if not all(math.isfinite(v) for v in bounds) or e<w or n<s or pos<0 or size<0:
            raise ValueError((src,kind,slot))
        spatial.append((checks[src],kind,str(slot),path,pos,size,w,s,e,n))
    for field,channels in RASTERS.items():
        src = field+'/field.json'
        m = read(src)
        binary = field+'/tiles.bin'
        stride = CHUNK*len(channels)
        if (m['channels']!=channels or m['sampleSpacing']!=GRID['step'] or m['encoding']!='f32-le'
                or m['noData']!='0x7fc00000' or len(m['sha256'])!=8192
                or any(m.get(k, GRID[k])!=GRID[k] for k in ('width','height','tile'))
                or (root/binary).stat().st_size!=8192*stride):
            raise ValueError(f'Unaligned {field}')
        rasters[binary] = m
        for i in range(8192):
            x,y = i%128,i//128
            step = GRID['step']*256
            add(src,'grid',f'{x}-{y}',binary,i*stride,stride,
                (-180+x*step,90-(y+1)*step,-180+(x+1)*step,90-y*step))
    src = DETAIL+'index.json'
    m = read(src)
    g = m['grid']
    if (g['width'],g['height'],g['tile'],g['pixelsPerDegree'],g['west'],g['north'],g['crs'],g['encoding']) != (
            432000,216000,1200,1200,m['fineWest'],m['north'],'EPSG:4326','f32-le'):
        raise ValueError('Misaligned population detail grid')
    for slot, token in m['tiles'].items():
        level,x,y = map(int,slot.split('-'))
        step = {3:1,12:2,30:10,60:10}[level]
        if not (0<=x<360//step and 0<=y<180//step):
            raise ValueError(slot)
        w = m['fineWest' if level<=12 else 'west']+x*step
        n = m['north']-y*step
        path = None
        if token!='empty':
            if not re.fullmatch('[a-f0-9]{24}',token):
                raise ValueError(slot)
            path = DETAIL+token+('.f32.gz' if level==3 else '.r8.gz')
            detail[path] = token
        add(src,'detail',slot,path,0,0,(w,n-step,w+step,n))
    for src in ['水系场/water-lines.json','高度场/global-divides.json','区域场/region-field.json',
                '区域场/region-perimeters.json', *sorted('交通场/'+p.name for p in (root/'交通场').glob('transport-*.json'))]:
        m = read(src)
        if m['crs']!='EPSG:3857':
            raise ValueError(src)
        for kind in ('tiles','overviewTiles','lakeTiles','overviewLakeTiles','chunks'):
            if kind not in m:
                continue
            if kind=='chunks':
                binary, checksum = '区域场/'+m['segments'],m['segmentSha256']
            elif 'lake' in kind.lower():
                binary, checksum = '水系场/water-lakes.bin',m['lakeSha256']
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
    hist = read('区域场/history-regions.json')
    checks['区域场/'+hist['binFile']] = hist['binSha256']
    def geographic(x,y):
        return math.degrees(x/6378137), math.degrees(math.atan(math.sinh(y/6378137)))
    src = '区域场/history-regions.json'
    binary = '区域场/'+hist['binFile']
    for i,t in enumerate(hist['records']):
        x0,y0,x1,y1 = t['bounds']
        add(src,'history',i,binary,t['byteOffset'],t['byteLength'],(*geographic(x0,y0),*geographic(x1,y1)))
    for src in ['城市场/global-cities.json','城市场/europe-cities.json','城市场/urban-2025.json',
                '事件场/historical-events.json','民族场/field.json']:
        meta = read(src)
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
    for binary in ('城市场/history-cities.bin','城市场/minor-cities.bin'):
        raw = (root/binary).read_bytes()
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


def inventory(root):
    root = Path(root)
    paths = {}
    for field in FIELDS:
        for p in (root/field).rglob('*'):
            rel = p.relative_to(root).as_posix()
            if not p.is_file() or rel in DERIVED or rel.startswith(NESTED) or rel.endswith(('-wal','-shm')):
                continue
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
    count = 0
    for layer,obj in db.execute("SELECT DISTINCT substr(path,1,instr(path,'/')-1),object FROM files WHERE rev=?",(rev,)):
        h = sha256()
        for data in chunks(db,root,obj,layer=layer):
            h.update(data)
        if h.hexdigest()!=obj:
            raise ValueError('Object checksum '+obj)
        count += 1
    print('Verified',count,'objects',rev,flush=True)


def update_river_index(db, root, files):
    """Keep the searchable index and its original byte image on one activation boundary."""
    name='水系场/water-lines.json'
    if name not in files: return
    meta=json.loads((BuildPath(root)/name).read_bytes())
    info=meta.get('waterField',{}).get('riverNames')
    if not info: return
    key=info['sha256']
    path='水系场/'+info['file']
    if (not re.fullmatch('[a-f0-9]{64}',key) or path!='水系场/water-rivers-'+key+'.sqlite'
            or files.get(path)!=key or info['linesSha256']!=files.get('水系场/water-lines.bin')):
        raise ValueError('Stale river index')
    db.execute('CREATE TABLE IF NOT EXISTS river_source(path TEXT PRIMARY KEY,object TEXT)')
    if db.execute('SELECT 1 FROM river_source WHERE path=? AND object=?',(path,key)).fetchone():
        return
    if not (root/path).is_file(): raise ValueError('Missing staged river index')
    db.execute('ATTACH DATABASE ? AS river',((root/path).resolve().as_uri()+'?mode=ro',))
    tables={'relations','members','ways','runs','metadata'}
    schema=dict(db.execute("SELECT name,sql FROM river.sqlite_master WHERE type='table'"))
    if set(schema)!=tables: raise ValueError('Unexpected river tables')
    for table in sorted(tables):
        db.execute('DROP TABLE IF EXISTS main.'+table)
        db.execute(schema[table])
        db.execute(f'INSERT INTO main.{table} SELECT * FROM river.{table}')
    for sql, in db.execute("SELECT sql FROM river.sqlite_master WHERE type='index' AND sql IS NOT NULL").fetchall():
        db.execute(sql)
    db.execute('DELETE FROM river_source')
    db.execute('INSERT INTO river_source VALUES(?,?)',(path,key))


def sync(root):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    before=inventory(root)
    checks,rasters,detail,spatial=layout(BuildPath(root))
    with closing(sqlite3.connect(catalog(root),uri=True)) as db:
        db.executescript(SCHEMA)
        db.execute('PRAGMA temp_store=MEMORY')
        db.execute('BEGIN IMMEDIATE')
        parent=db.execute('SELECT rev FROM active').fetchone()
        files=dict(db.execute('SELECT path,object FROM files JOIN active USING(rev)'))
        old_count=db.execute('SELECT count(*) FROM blocks').fetchone()[0]
        for name in sorted(before):
            obj=ingest(db,root,root/name,name,checks.get(name),rasters.get(name))
            if name.startswith(DETAIL) and name.endswith('.gz') and not obj.startswith(Path(name).name.split('.')[0]):
                raise ValueError(name)
            files[name]=obj
        update_river_index(db,root,files)
        for name,token in detail.items():
            if not files[name].startswith(token): raise ValueError(name)
        for name,geometry in RANKS.items():
            if name not in before and stored(db,geometry)!=files[geometry]:
                raise ValueError(f'Rebuild ranks in Core for changed geometry: {geometry}')
            n,=db.execute('SELECT size FROM objects WHERE hash=?',(files[name],)).fetchone()
            if n*6!=BuildPath(root/geometry).stat().st_size:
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
        for layer in {key.split('/')[0] for key in before}:
            with pack_path(root,layer).open('ab') as pack:
                os.fsync(pack.fileno())
        rev = hash_bytes(json.dumps([GRID,sorted(files.items())],separators=(',',':')).encode())
        if db.execute('INSERT OR IGNORE INTO revisions VALUES(?,?,1,?)',(rev,parent and parent[0],json.dumps(GRID))).rowcount:
            db.executemany('INSERT INTO files VALUES(?,?,?)',((rev,n,o) for n,o in files.items()))
        db.executemany('INSERT OR IGNORE INTO spatial VALUES(?,?,?,?,?,?,?,?,?,?)',spatial)
        print('New unique blocks',db.execute('SELECT count(*) FROM blocks').fetchone()[0]-old_count,flush=True)
        validate(db,root,rev)
        if before!=inventory(root):
            raise ValueError('Data changed before activation')
        db.execute('INSERT OR REPLACE INTO active VALUES(1,?)',(rev,))
        db.commit()
        # Restore the standalone read-only format when there are no concurrent readers.
        try:
            db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
            db.execute('PRAGMA journal_mode=DELETE')
        except sqlite3.OperationalError:
            pass  # A concurrent reader still holds a snapshot.
        print('Active',rev,len(files),'paths',len(spatial),'spatial records',flush=True)
        return rev


def check(root):
    root=FieldPath(root)
    with closing(reader(root)) as db:
        rev,=db.execute('SELECT rev FROM active').fetchone()
        validate(db,root,rev)
        checks,rasters,detail,spatial=layout(root)
        current=dict(db.execute('SELECT path,object FROM files WHERE rev=?',(rev,)))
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
            if row!=entry: raise ValueError(entry)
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
    step = GRID['step']
    west = (x%GRID['width'])*step-180
    north = 90-y*step
    for shift in (-360,0,360):
        yield from db.execute("""SELECT slot,path,pos,size,west,south,east,north FROM spatial
          WHERE source=? AND kind=? AND west<? AND (east>? OR (west=east AND west=?)) AND (south<? OR (south=north AND north=?)) AND north>?""",
          (digest,kind,west+w*step+shift,west+shift,west+shift,north,north,north-h*step))


def restore(root, revision, name, output):
    """Export an exact version to a new file outside the live dataset."""
    if output.resolve().is_relative_to(root.resolve()):
        raise ValueError('Restore outside live data')
    with closing(reader(root)) as db:
        obj = stored(db,name,revision)
        h = sha256()
        with output.open('xb') as target:
            for raw in chunks(db,root,obj,layer=name.split('/')[0]):
                h.update(raw)
                target.write(raw)
        if h.hexdigest()!=obj:
            raise ValueError('Restored object digest mismatch')


if __name__=='__main__':
    actions = {'sync':sync,'check':check,'index':refresh_spatial}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=(*actions,'restore'))
    parser.add_argument('--revision')
    parser.add_argument('--path')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if args.mode=='restore':
        if not args.path or not args.output:
            parser.error('Specify --path and --output')
        restore(DATA,args.revision,args.path,args.output)
    else:
        actions[args.mode](DATA)
