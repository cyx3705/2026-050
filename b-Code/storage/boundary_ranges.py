"""NOMOS-BOUNDARY-HOT-002. Immutable slices, addressed by ordered extent descriptors."""
from contextlib import closing
from hashlib import sha256
from storage.field_sources import DATA,cache
from storage import field_store as fs
from nomos_fields import physical_ranges,layout_id,extent_key


def append(parts,key,offset,n):
    if not n:return
    if parts:
        pos,h,start,size=parts[-1]
        if h==key and offset==start+size:
            parts[-1]=pos,h,start,size+n
            return
        pos+=size
    else:pos=0
    parts.append((pos,key,offset,n))


def original(key,identity,size):
    with closing(fs.reader(DATA)) as db:
        if fs.stored(db,key)!=identity:raise ValueError('Stale extent base '+key)
        return physical_ranges(db,key.split('/')[0],identity,size) or [(0,identity,0,size)]


def splice(base,refs,delta):
    from bisect import bisect_right
    starts=[p[0] for p in base]
    parts=[]
    for inherited,pos,n in refs:
        if not inherited:
            append(parts,delta,pos,n)
            continue
        i=bisect_right(starts,pos)-1
        while n:
            x,key,at,count=base[i]
            size=min(n,x+count-pos)
            if size<=0 or pos<x:raise ValueError('Out of range source slice')
            append(parts,key,at+pos-x,size)
            pos+=size
            n-=size
            i+=1
    return parts


def bind(files,key,parts,delta):
    if not parts:raise ValueError('Empty range directory')
    prev=files[key]
    layer=key.split('/')[0]
    digest=layout_id(parts)
    if digest==prev:return
    files[key]=digest
    if prev not in files.values():
        for name in list(files):
            if name.startswith(extent_key(layer,prev)):del files[name]
    for pos,obj,offset,n in parts:
        files[extent_key(layer,digest)+f'{pos:016d}-{offset}-{n}']=obj
    return digest


def tail(files,key,base_size,blocks):
    total=sha256()
    size=0
    for raw in blocks:
        total.update(raw)
        size+=len(raw)
    if not size:return files[key]
    delta=total.hexdigest()
    cache.publish_point(iter(blocks),delta)
    parts=original(key,files[key],base_size)
    append(parts,delta,0,size)
    return bind(files,key,parts,delta)


def piece(files,key,pos,n):
    """Read one complete appended row without flattening the candidate."""
    prefix=extent_key(key.split('/')[0],files[key])
    for name,physical in files.items():
        if not name.startswith(prefix):continue
        start,offset,length=map(int,name[len(prefix):].split('-'))
        if start<=pos and pos+n<=start+length:
            with cache.point_object(physical).open('rb') as f:
                f.seek(offset+pos-start)
                return f.read(n)
    raise ValueError('Row straddles an immutable extent')


def directory(files,key,prior,rows,origins):
    """Keep maximal consecutive runs in place, pack split dates and new faces only."""
    from storage.point_units import ROW
    refs=[]
    body=bytearray()
    for row,i in zip(rows,origins,strict=True):
        inherit=i>=0 and prior[i]==row
        pos=i*ROW.size if inherit else len(body)
        if not inherit:body.extend(ROW.pack(*row))
        if refs and refs[-1][0]==inherit and refs[-1][1]+refs[-1][2]==pos:
            refs[-1][2]+=ROW.size
        else:refs.append([inherit,pos,ROW.size])
    if refs==[[True,0,len(prior)*ROW.size]]:return
    delta=sha256(body).hexdigest()
    if body:cache.publish_point(iter([bytes(body)]),delta)
    base=original(key,files[key],len(prior)*ROW.size)
    bind(files,key,splice(base,refs,delta),delta)
