"""DATA-DISPLAY-001. A page row addresses dated contacts by ID, never by screen coordinates."""
from contextlib import ExitStack
from hashlib import sha256
from itertools import groupby
import json
import math
import struct
import subprocess
import zlib
import numpy as np
from regions.compile_topology import compiler
from storage import boundary_arcs as arcs, boundary_edit as ed, point_units
from storage.field_sources import FieldPath, POINT_PREFIX as P, cache

INPUTS=('边界场/field.json',arcs.KEY,P+'region-perimeters.json',P+'region-perimeters.bin')
HEADER=struct.Struct('<4I')
PAGE=struct.Struct('<64sQII')
ZERO=bytes(64)


def directory(base):
    raw=(base/'index.bin').read_bytes()
    claims,capacity,count,pages=HEADER.unpack_from(raw)
    ids=np.frombuffer(raw,'<u4',count,HEADER.size)
    entries=list(PAGE.iter_unpack(raw[HEADER.size+4*count:]))
    if len(entries)!=pages or claims>capacity or (count and (ids.max()>=capacity or ids.min()<claims)):
        raise ValueError('Invalid incidence directory')
    return claims,capacity,ids,entries


def validate(base,names):
    if set(names)!={'index.bin','links.bin'}:raise ValueError('Invalid links inventory')
    _,capacity,_,entries=directory(base)
    with (base/'links.bin').open('rb') as stream:
        for origin,offset,size,count in entries:
            if origin!=ZERO:continue
            if stream.tell()!=offset:raise ValueError('Discontinuous incidence page')
            words=np.frombuffer(stream.read(size),'<u4').tolist()
            i=end=0
            while i<len(words):
                until,n=words[i:i+2]
                if until<=end or (n and max(words[i+2:i+2+n])>=capacity):
                    raise ValueError('Invalid incidence run')
                i+=2+n
                end=until
            if i!=len(words) or end!=count:raise ValueError('Incomplete incidence page')
        if stream.read(1):raise ValueError('Excess incidence bytes')


def intersects(a,b):
    return a[0]<=b[2]+4 and b[0]<=a[2]+4 and a[1]<=b[3]+4 and b[1]<=a[3]+4


def projected(bounds):
    west,south,east,north=map(math.radians,bounds)
    return (6378137*west,6378137*math.asinh(math.tan(south)),
            6378137*east,6378137*math.asinh(math.tan(north)))


def compile_links(root,out,*,base=None,update=None):
    data=FieldPath(root)
    original=ed.Draft(data/'边界场',None)
    draft=update['draft'] if update else original
    spec=json.loads((data/INPUTS[2]).read_bytes())
    claims=[c for c in spec['chunks'] if c['lod']==0 and c['level']==0]
    previous=(data/arcs.KEY).read_bytes()
    _,w,_,*_=arcs.HEADER.unpack_from(previous)
    sections=[previous[arcs.HEADER.size:arcs.HEADER.size+w],previous[arcs.HEADER.size+w:]]
    count=len(claims)
    capacity=count
    known={}
    reuse={}
    if base:
        old,capacity,ids,entries=directory(base)
        if old!=count:raise ValueError('Changed perimeter source')
        keys=((era,*row) for era,part in enumerate(sections) for row in arcs.unpack(part))
        known=dict(zip(keys,ids,strict=True))
        reuse={p['sha256']:entry for p,entry in zip(original.pages,entries,strict=True)}
    groups=[]
    mapping=[]
    changed=set()
    for era,part in enumerate(sections):
        key=P+('early' if era else 'world')+'-units.idx'
        revision=update and update['revisions'].get(key)
        rows=revision[1] if revision else point_units.ROW.iter_unpack((data/key).read_bytes())
        faces={arcs.face(r[-2],bool(r[2]&8)):r for r in rows if r[2]&3==2}
        if update:part=update['sections'].get(era,part)
        for a,group in groupby(arcs.unpack(part),lambda row:row[0]):
            batch=[]
            r=faces[a]
            for row in group:
                tag=known.get((era,*row))
                if tag is None:
                    tag=capacity
                    capacity+=1
                    if base:changed.add(tuple(r[8:12]))
                batch.append((tag,*row[2:]))
                mapping.append(tag)
            groups.append((era,r,batch,revision))
    entries=[]
    required=set()
    dirty=[]
    for i,p in enumerate(draft.pages):
        entry=reuse.get(p['sha256'])
        if entry and not any(intersects(p['bounds'],box) for box in changed):
            origin=entry[0] if entry[0]!=ZERO else base.name.encode()
            required.add(origin.decode())
            entries.append((origin,*entry[1:]))
        else:
            dirty.append(i)
            entries.append(None)
    print('Link pages',len(dirty),'of',len(entries),'contacts',len(mapping),flush=True)
    with cache.binary_writer(out/'links.bin') as dest:
        if dirty:
            with subprocess.Popen([compiler('links')],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
                with proc.stdin as pipe, ExitStack() as stack:
                    def send(*args):
                        pipe.write(struct.pack('<'+'I'*len(args),*args))
                    send(count,len(dirty))
                    pipe.write(np.cumsum([draft.pages[i]['count'] for i in dirty],dtype='<u4').tobytes())
                    for i in dirty:
                        p=draft.pages[i]
                        blob=draft.blob(i)
                        if sha256(blob).hexdigest()!=p['sha256']:raise ValueError('Stale boundary page')
                        raw=zlib.decompress(blob)
                        pipe.write(np.frombuffer(raw,'u1',32*p['count']).reshape(32,-1).T.tobytes())
                    boxes=[draft.pages[i]['bounds'] for i in dirty]
                    with (data/INPUTS[3]).open('rb') as f:
                        for tag,c in enumerate(claims):
                            if base:
                                bounds=projected(c['bounds'])
                                if not any(intersects(bounds,b) for b in boxes):continue
                            f.seek(c['offset'])
                            send(c['count'],tag)
                            pipe.write(f.read(c['count']*32))
                    send(0)
                    banks=[stack.enter_context((data/name).open('rb')) for name in arcs.SOURCES[1:]]
                    for era,r,batch,revision in groups:
                        if base and not any(intersects(r[8:12],b) for b in boxes):continue
                        pos,n=r[-2:]
                        if revision and not r[2]&8:
                            raw=revision[0].data.read(pos,n)
                        else:
                            f=banks[0 if r[2]&8 else era+1]
                            f.seek(pos)
                            raw=f.read(n)
                        if len(raw)!=n or n%4:raise ValueError('Missing contact source')
                        send(n//4)
                        pipe.write(raw)
                        send(len(batch))
                        pipe.write(np.asarray(batch,'<u4').tobytes())
                    send(0)
                for i in dirty:
                    n,=struct.unpack('<I',proc.stdout.read(4))
                    entries[i]=(ZERO,dest.tell(),n*4,draft.pages[i]['count'])
                    dest.write(proc.stdout.read(n*4))
                if proc.wait():raise ValueError('Link compilation failed')
    header=HEADER.pack(count,capacity,len(mapping),len(entries))
    index=header+np.asarray(mapping,'<u4').tobytes()+b''.join(PAGE.pack(*entry) for entry in entries)
    with cache.write_space(len(index)):(out/'index.bin').write_bytes(index)
    validate(out,{'index.bin','links.bin'})
    return required
