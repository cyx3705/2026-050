"""DATA-101. Move national appointments to the polity field without reordering cities."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import subprocess

from storage.field_sources import BUILD, CORE, DATA, cache
from storage.field_store import reader
from storage.admin_imprint import COMPOSITION, SHAPES, encode
from demographics import city_imprint as ink

CITY = '城市场'
SEATS = '政权归属场/capitals.json'
POINTS = '政权归属场/points.json'
SOURCES = (*ink.MAJOR, 'history-cities.json', *ink.SOURCES)
FILES = {CITY+'/'+name for name in (*SOURCES, ink.META, ink.BLOB)} | {SEATS}
STAGE = Path(BUILD)/'polity-capitals'


def digest(data):
    return sha256(data).hexdigest()


def separate_history(manifest, raw):
    """Accept the original source encoding only at import. Preserve every other byte."""
    magic, version, count = struct.unpack_from('<4sII', raw)
    if (magic, version, count) != (b'NMHC', 1, manifest['cityCount']):
        raise ValueError('Invalid NMHC source')
    if digest(raw) != manifest['binSha256']:
        raise ValueError('Historical city source changed')
    seats = [dict(row, owner='United States of America') for row in manifest.pop('capitalPeriods', [])]
    major = set(manifest.get('majorCities', [])) | {row['city'] for row in seats}
    result = bytearray(raw[:16])
    pos = 16
    for i in range(count):
        start = pos
        _,_,first,last,n,z,eras,rules,samples = struct.unpack_from('<ffhhBBBBH',raw,pos)
        pos += 18+n+z
        for _ in range(eras):
            pos += 6+raw[pos+4]+raw[pos+5]
        header = bytearray(raw[start:pos])
        body = bytearray()
        for _ in range(rules):
            a,b,kind = struct.unpack_from('<hhB',raw,pos)
            if kind == 1:
                major.add(i)
                a,b = max(a,first,0),min(b,last,1999)
                if a<=b:
                    seats.append(dict(city=i,start=f'{a:04}-01-01',until=f'{b+1:04}-01-01'))
            elif kind == 2:
                body.extend(raw[pos:pos+5])
            else:
                raise ValueError('Unexpected NMHC tier')
            pos += 5
        header[15] = len(body)//5
        result.extend(header+body+raw[pos:pos+samples*6])
        pos += samples*6
    if pos != len(raw):
        raise ValueError('Invalid NMHC record sizes')
    manifest.update(majorCities=sorted(major),binSha256=digest(result))
    return bytes(result),seats


def separate_modern(catalogue, offset):
    seats = []
    for index,row in enumerate(catalogue['cities'],offset):
        if row.pop('capital',False):
            seats.append(dict(city=index,start='2000-01-01',until='2001-01-01'))
    if 'selection' in catalogue:
        catalogue['selection']='Major cities and retained scenario locations'
    return seats


def stage_appointments(group,rows):
    folder=Path(BUILD)/'polity-appointments'
    folder.mkdir(parents=True,exist_ok=True)
    (folder/(group+'.json')).write_bytes(encode(rows))


def from_build(stage):
    # Full source imports use the same binding checks as the one-time migration.
    folder=stage/CITY
    folder.mkdir(parents=True,exist_ok=True)
    for name in SOURCES:
        (folder/name).write_bytes((BUILD/CITY/name).read_bytes())
    raw={key:json.loads((Path(BUILD)/'polity-appointments'/(key+'.json')).read_bytes())
         for key in ('history','modern')}
    (stage/'appointments.json').write_bytes(encode(raw))
    ink.bake(folder)


def migration(stage, source):
    folder = stage/CITY
    folder.mkdir(parents=True,exist_ok=True)
    seats = []
    offset = 0
    for name in ink.MAJOR:
        data = json.loads((source/CITY/name).read_bytes())
        seats.extend(separate_modern(data,offset))
        offset += len(data['cities'])
        (folder/name).write_bytes(encode(data))
    manifest = json.loads((source/CITY/'history-cities.json').read_bytes())
    raw,historical = separate_history(manifest,(source/CITY/'history-cities.bin').read_bytes())
    if not seats or not historical:
        raise ValueError('Migration needs the original city tables')
    (folder/'history-cities.bin').write_bytes(raw)
    (folder/'history-cities.json').write_bytes(encode(manifest))
    (folder/'minor-cities.bin').write_bytes((source/CITY/'minor-cities.bin').read_bytes())
    (stage/'appointments.json').write_bytes(encode(dict(modern=seats,history=historical)))
    print('Source appointments',len(seats),len(historical),flush=True)
    ink.bake(folder)


def stage_index(stage):
    """Build a minimal, private two-input catalogue for the native city compiler."""
    import sqlite3
    from storage import field_store as fs
    from regions.compile_topology import build
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=stage,prefix='index-') as tmp:
        root=Path(tmp)
        with closing(sqlite3.connect(fs.catalog(root))) as db:
            db.executescript(fs.SCHEMA)
            names=[CITY+'/global-cities.json',CITY+'/minor-cities.bin']
            files={key:fs.ingest(db,root,stage/key,key) for key in names}
            rev=digest(encode(files))
            db.execute('INSERT INTO revisions VALUES(?,NULL,1,?)',(rev,json.dumps(fs.GRID)))
            db.executemany('INSERT INTO files VALUES(?,?,?)',[(rev,k,v) for k,v in files.items()])
            db.execute('INSERT INTO active VALUES(1,?)',(rev,))
            db.commit()
        build(root,'cities',False)


def bindings(folder):
    return {CITY+'/'+n:digest((folder/n).read_bytes()) for n in SOURCES}


def calendar(stage,source):
    folder = stage/CITY
    original = json.loads((stage/'appointments.json').read_bytes())
    modern = ink.major_rows(folder,{})
    history = {}
    for row in ink.records((folder/'history-cities.bin').read_bytes(),True):
        history.setdefault(row[0],row)
    rows = []
    for group,source_rows in [('modern',modern),('history',history)]:
        for rule in original[group]:
            i = rule['city']
            _,lon,lat,_,name = source_rows[i]
            x = 6378137*math.radians(lon)
            y = 6378137*math.asinh(math.tan(math.radians(lat)))
            rows.append(dict(rule,city=group+':'+str(i),x=x,y=y,name=name))
    with closing(reader(source)) as db:
        objects = dict(db.execute('SELECT path,object FROM files JOIN active USING(rev)'))
    composition = json.loads((source/COMPOSITION).read_bytes())
    request = dict(core=str(CORE),rows=rows,composition=composition,objects={k:objects[k] for k in [COMPOSITION,*composition['inputs']]},
                   polity=json.loads((source/POINTS).read_bytes()),shapes=str(cache.point_object(objects[SHAPES])))
    response = subprocess.run(['node',str(Path(__file__).with_suffix('.mjs'))],input=encode(request),
                              stdout=subprocess.PIPE,check=True)
    records = json.loads(response.stdout)
    data = dict(version=1,sources=bindings(folder),records=records)
    path=stage/SEATS
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(encode(data))
    print('Calendar',len(records),'unresolved',sum(not r['owner'] for r in records),flush=True)


def check(stage,source):
    folder=stage/CITY
    data=json.loads((stage/SEATS).read_bytes())
    if data['version']!=1 or bindings(folder)!=data['sources'] or not data['records']:
        raise ValueError('Mismatched capital calendar')
    for name in ink.MAJOR:
        if any('capital' in r for r in json.loads((folder/name).read_bytes())['cities']):
            raise ValueError('City catalogue still contains national roles')
    manifest=json.loads((folder/'history-cities.json').read_bytes())
    raw=(folder/'history-cities.bin').read_bytes()
    if 'capitalPeriods' in manifest or separate_history(dict(manifest),raw)[1]:
        raise ValueError('Historical city catalogue still contains national roles')
    major=set(manifest['majorCities'])
    counts={'modern':len(ink.major_rows(folder,{})),'history':manifest['cityCount']}
    prior={}
    for row in data['records']:
        group,key=row['city'].split(':')
        if (not 0<=int(key)<counts[group] or group=='history' and int(key) not in major or
            not prior.get(row['city'],'')<=row['start']<row['until'] or
            (not row['owner'] and (group!='history' or row['until']>'1900-01-01'))):
            raise ValueError('Invalid appointment '+str(row))
        prior[row['city']]=row['until']
    if stage!=source and not (source/SEATS).is_file():
        # A migration may not replace unrelated demographic inputs.
        original=[]
        offset=0
        for name in ink.MAJOR:
            cat=json.loads((source/CITY/name).read_bytes())
            original.extend(dict(r,city='modern:'+str(r['city'])) for r in separate_modern(cat,offset))
            offset+=len(cat['cities'])
            if cat!=json.loads((folder/name).read_bytes()):
                raise ValueError('Modern city changed')
        old=json.loads((source/CITY/'history-cities.json').read_bytes())
        before,annual=separate_history(old,(source/CITY/'history-cities.bin').read_bytes())
        original.extend(dict(r,city='history:'+str(r['city'])) for r in annual)
        def coverage(records):
            intervals={}
            for r in sorted(records,key=lambda r:(r['city'],r['start'])):
                seq=intervals.setdefault(r['city'],[])
                if seq and seq[-1][1]==r['start']:
                    seq[-1][1]=r['until']
                else:
                    seq.append([r['start'],r['until']])
            return intervals
        if coverage(original)!=coverage(data['records']):
            raise ValueError('Lost or extended capital tenure')
        if (before!=raw or old!=manifest or
            (folder/'minor-cities.bin').read_bytes()!=(source/CITY/'minor-cities.bin').read_bytes()):
            raise ValueError('Historical or minor city changed')
    return {**data['sources'],SEATS:digest((stage/SEATS).read_bytes()),**ink.check(folder,folder)}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--calendar',action='store_true')
    parser.add_argument('--from-build',action='store_true')
    parser.add_argument('--index',type=Path)
    args=parser.parse_args()
    if args.index:
        stage_index(cache.require_staging(args.index))
    elif not args.check:
        if args.from_build:
            from_build(STAGE)
        elif not args.calendar:
            migration(STAGE,DATA)
        calendar(STAGE,DATA)
    if not args.index:
        print(STAGE,flush=True)
        print(check(STAGE,DATA))
