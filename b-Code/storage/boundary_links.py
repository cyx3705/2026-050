"""DATA-DISPLAY-001. A page row addresses dated contacts by ID, never by screen coordinates."""
from contextlib import ExitStack
from hashlib import sha256
from itertools import groupby
from functools import lru_cache
import json
import struct
import subprocess
import zlib
import numpy as np
from regions.compile_topology import compiler
from storage import boundary_arcs as arcs, boundary_edit as ed, point_units
from storage.field_sources import FieldPath, POINT_PREFIX as P, cache

INPUTS=('边界场/field.json',arcs.KEY,P+'composition.json',P+'shapes.bin','省份归属场/points.bin',P+'early-units.idx')
PROVINCE_SHAPE=1<<63
PROVINCE_OWNER=1<<31
HEADER=struct.Struct('<6I')
MAGIC=0x324c4d4e
SHAPE=struct.Struct('<QII')
TERM=struct.Struct('<iiII')
PAGE=struct.Struct('<64sQII')
ZERO=bytes(64)


def directory(base):
    raw=(base/'index.bin').read_bytes()
    magic,capacity,count,pages,n,m=HEADER.unpack_from(raw)
    pos=HEADER.size+count*4
    ids=np.frombuffer(raw,'<u4',count,HEADER.size)
    shapes={(x,y):i for x,y,i in SHAPE.iter_unpack(raw[pos:pos+n*SHAPE.size])}
    pos+=n*SHAPE.size
    terms=list(TERM.iter_unpack(raw[pos:pos+m*TERM.size]))
    entries=list(PAGE.iter_unpack(raw[pos+m*TERM.size:]))
    slots=set(shapes.values())
    if (magic!=MAGIC or len(entries)!=pages or len(shapes)!=n or len(slots)!=n or
        any(not size or not count or size%4 or offset%4 for _,offset,size,count in entries) or
        any(i>=capacity for i in slots) or (count and ids.max()>=capacity) or
        len(terms)!=m or any(a>=b or i not in slots for a,b,owner,i in terms)):
        raise ValueError('Invalid incidence directory')
    return shapes,capacity,ids,entries,terms


def validate(base,names):
    if set(names)!={'index.bin','links.bin'}:raise ValueError('Invalid links inventory')
    _,capacity,_,entries,_=directory(base)
    with (base/'links.bin').open('rb') as stream:
        for origin,offset,size,count in entries:
            if origin!=ZERO:continue
            if stream.tell()!=offset:raise ValueError('Discontinuous incidence page')
            raw=stream.read(size)
            if len(raw)!=size:raise ValueError('Truncated incidence page')
            words=np.frombuffer(raw,'<u4').tolist()
            i=end=0
            while i<len(words):
                until,n=words[i:i+2]
                if until<=end or (n and max(words[i+2:i+2+n])>=capacity):
                    raise ValueError('Invalid incidence run')
                i+=2+n
                end=until
            if i!=len(words) or end!=count:raise ValueError('Incomplete incidence page')
        if stream.read(1):raise ValueError('Excess incidence bytes')


def verify_origins(base,manifest):
    """Every shared page must identify a local page of its original product."""
    from storage import compile_display as cd
    origins={}
    for origin,offset,size,count in directory(base)[3]:
        if origin==ZERO:continue
        key=origin.decode('ascii')
        if any(c not in '0123456789abcdef' for c in key) or key==base.name:
            raise ValueError('Invalid incidence origin')
        origins.setdefault(key,set()).add((ZERO,offset,size,count))
    if sorted(origins)!=sorted(manifest.get('requires',())):
        raise ValueError('Incorrect incidence dependencies')
    for key,needed in origins.items():
        parent=cache.asset('display.tiles',cd.LINKS,key)
        inputs=cd.logical_keys(json.loads((parent/'manifest.json').read_bytes())['inputs'])
        if set(inputs)!=set(INPUTS) or sha256(''.join(inputs[k] for k in INPUTS).encode()).hexdigest()!=key:
            raise ValueError('Incorrect incidence origin revision')
        files=cd.check_manifest(parent,inputs)['files']
        if files!={name:cd.digest(parent/name) for name in ('index.bin','links.bin')}:
            raise ValueError('Incorrect incidence origin digest')
        length=(parent/'links.bin').stat().st_size
        if not needed.issubset(directory(parent)[3]) or any(o+n>length for _,o,n,_ in needed):
            raise ValueError('Missing original incidence page')


def intersects(a,b):
    return a[0]<=b[2]+4 and b[0]<=a[2]+4 and a[1]<=b[3]+4 and b[1]<=a[3]+4


def province_sides(data,rows,changes=None):
    """A province with a real parent witness can border a non-selectable face.
    A standalone polity witness is never sufficient to create a province."""
    from collections import defaultdict
    from storage.point_migration import POINT
    witnesses=defaultdict(list)
    points=changes.rows if changes else np.frombuffer((data/INPUTS[4]).read_bytes(),POINT)
    for i in np.flatnonzero(points['start']<point_units.WORLD):
        xy,_,a,b=points[i].tolist()
        cuts=changes.cuts.get(i,()) if changes else ()
        witnesses[tuple(xy)].extend(ed.bf.subtract((a,b),cuts))
    if changes:
        for (xy,_),intervals in changes.extra.items():witnesses[xy].extend(intervals)
    for r in rows:
        if r[2]!=1:continue
        for a,b in witnesses.get(r[4:6],()):
            start,end=max(a,r[0]),min(b,r[1])
            if start<end:
                yield (r[-2]|PROVINCE_SHAPE,r[-1]),tuple(r[8:12]),start,end,r[3]|PROVINCE_OWNER


def compile_links(root,out,*,base=None,update=None,files=None):
    """Bind line IDs to point projection addresses; no tier or colour is stored."""
    from storage import boundary_ranges as br
    data=FieldPath(root)
    original=ed.Draft(data/'边界场',None)
    draft=update['draft'] if update else original
    plan=data/INPUTS[2]
    if files:
        # Routine source edits keep the packed projection. An offline point
        # object is only necessary when the candidate changes that projection.
        candidate=cache.point_object(files[INPUTS[2]])
        if candidate.is_file():plan=candidate
    raw=plan.read_bytes()
    if files and sha256(raw).hexdigest()!=files[INPUTS[2]]:raise ValueError('Stale projection')
    spec=json.loads(raw)
    records=spec['history']['records']
    if files and spec['history']['binSha256']!=files[INPUTS[3]]:raise ValueError('Stale point geometry')
    previous=(data/arcs.KEY).read_bytes()
    _,w,_,*_=arcs.HEADER.unpack_from(previous)
    sections=[previous[arcs.HEADER.size:arcs.HEADER.size+w],previous[arcs.HEADER.size+w:]]
    capacity=0
    old={}
    known={}
    reuse={}
    if base:
        old,capacity,ids,entries,_=directory(base)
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
        if era:
            rows=list(rows)
            provinces=list(province_sides(data,rows,update.get('province') if update else None))
            early=revision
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
    shapes={}
    bounds={}
    terms=[]
    def bind(addr,box,start,end,owner):
        nonlocal capacity
        if addr not in shapes:
            bounds[addr]=box
            if addr in old:shapes[addr]=old[addr]
            else:
                shapes[addr]=capacity
                capacity+=1
                if base:changed.add(bounds[addr])
        terms.append((start,end,owner,shapes[addr]))
    for r in records:
        if r['byteLength']:
            bind((r['byteOffset'],r['byteLength']),tuple(r['bounds']),ed.bf.day(r['fromDate']),
                 ed.bf.day(r['untilDate']),r['polityIndex'])
    for side in provinces:bind(*side)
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
                    send(len(dirty))
                    pipe.write(np.cumsum([draft.pages[i]['count'] for i in dirty],dtype='<u4').tobytes())
                    for i in dirty:
                        p=draft.pages[i]
                        blob=draft.blob(i)
                        if sha256(blob).hexdigest()!=p['sha256']:raise ValueError('Stale boundary page')
                        raw=zlib.decompress(blob)
                        pipe.write(np.frombuffer(raw,'u1',32*p['count']).reshape(32,-1).T.tobytes())
                    boxes=[draft.pages[i]['bounds'] for i in dirty]
                    original_size=(data/INPUTS[3]).stat().st_size
                    local=stack.enter_context((data/arcs.SOURCES[3]).open('rb'))
                    with (data/INPUTS[3]).open('rb') as f:
                        for j,((pos,n),slot) in enumerate(sorted(shapes.items())):
                            if base and not any(intersects(bounds[pos,n],b) for b in boxes):continue
                            if pos&PROVINCE_SHAPE:
                                address=pos^PROVINCE_SHAPE
                                if early and address>=early[0].data.size:raw=early[0].data.read(address,n)
                                else:
                                    local.seek(address)
                                    raw=local.read(n)
                            elif pos>=original_size:
                                raw=br.piece(files,INPUTS[3],pos,n)
                            else:
                                f.seek(pos)
                                raw=f.read(n)
                            if len(raw)!=n or n%4:raise ValueError('Missing point shape')
                            send(n//4)
                            pipe.write(raw)
                            send(slot)
                            if j%200==0:print('Bound point shapes',j,len(shapes),flush=True)
                    send(0)
                    banks=[stack.enter_context((data/name).open('rb')) for name in arcs.SOURCES[1:]]
                    for era,r,batch,revision in groups:
                        if base and not any(intersects(r[8:12],b) for b in boxes):continue
                        pos,n=r[-2:]
                        if revision and not r[2]&8 and pos>=revision[0].data.size:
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
    header=HEADER.pack(MAGIC,capacity,len(mapping),len(entries),len(shapes),len(terms))
    index=(header+np.asarray(mapping,'<u4').tobytes()+
           b''.join(SHAPE.pack(*addr,k) for addr,k in shapes.items())+
           b''.join(TERM.pack(*r) for r in terms)+b''.join(PAGE.pack(*entry) for entry in entries))
    with cache.write_space(len(index)):(out/'index.bin').write_bytes(index)
    validate(out,{'index.bin','links.bin'})
    return required


def runs(target,entry):
    from storage import compile_display as cd
    origin,off,length,count=entry
    root=target if origin==ZERO else cache.asset('display.tiles',cd.LINKS,origin.decode())
    with (root/'links.bin').open('rb') as stream:
        stream.seek(off)
        words=np.frombuffer(stream.read(length),'<u4').tolist()
    j=start=0
    while j<len(words):
        end,n=words[j:j+2]
        if end<=start or j+2+n>len(words):raise ValueError('Invalid incidence span')
        yield start,end,words[j+2:j+2+n]
        j+=2+n
        start=end
    if start!=count:raise ValueError('Incomplete boundary page')


def calendars(data,target,files,*,cuts=()):
    """One bit for each interval between adjacent point changes. Line dates are
    intersected separately so subperiods are never rounded to a year."""
    from collections import defaultdict
    from storage import boundary_field as bf
    shapes,capacity,ids,entries,terms=directory(target)
    plan=json.loads(cache.point_object(files[INPUTS[2]]).read_bytes())
    periods=plan['periods']
    if any(r['end']!=s['start'] for r,s in zip(periods,periods[1:])):
        raise ValueError('Discontinuous polity calendar')
    expected=[(bf.day(r['fromDate']),bf.day(r['untilDate']),r['polityIndex'],
               shapes[r['byteOffset'],r['byteLength']]) for r in plan['history']['records'] if r['byteLength']]
    rows=point_units.ROW.iter_unpack((data/INPUTS[5]).read_bytes())
    expected.extend((a,b,i,shapes[addr]) for addr,_,a,b,i in province_sides(data,rows))
    if expected!=terms:raise ValueError('Stale dated point references')
    dates={v for a,b,_,_ in terms for v in (a,b)}
    dates.update(cuts)
    dates.update(p['start'] for p in periods)
    dates.add(periods[-1]['end'])
    faces=[]
    for era in ('world','early'):
        rows=defaultdict(list)
        for r in point_units.ROW.iter_unpack((data/(P+era+'-units.idx')).read_bytes()):
            if r[2]&3!=2:continue
            key=arcs.face(r[-2],bool(r[2]&8))
            rows[key].append((*r[:2],r[3],*r[6:8]))
            dates.update(r[:2])
        for history in rows.values():
            history.sort()
            if any(u[1]>v[0] for u,v in zip(history,history[1:])):
                raise ValueError('Multiple point owners')
        faces.append(rows)
    dates=sorted(dates)
    index={d:i for i,d in enumerate(dates)}
    @lru_cache(None)
    def mask(a,b):
        return (1<<index[b])-(1<<index[a])
    national=[0]*capacity
    assigned=[0]*capacity
    for a,b,owner,slot in terms:
        span=mask(a,b)
        if assigned[slot]&span:raise ValueError('Ambiguous point surface')
        if not owner&PROVINCE_OWNER:national[slot]|=span
        assigned[slot]|=span
    parts=arcs.sections((data/arcs.KEY).read_bytes(),files)
    offset=0
    for rows,part in zip(faces,parts):
        for left,right,*_ in arcs.unpack(part):
            slot=int(ids[offset])
            offset+=1
            for a,b,i,x,y in rows[left]:
                for u,v,j,r,s in rows[right]:
                    if b<=u:break
                    if a>=v:continue
                    span=mask(max(a,u),min(b,v))
                    assigned[slot]|=span
                    if i!=j:national[slot]|=span
            if not assigned[slot]:raise ValueError(('Dead point contact',left,right))
    if offset!=len(ids):raise ValueError('Incorrect point contact count')
    return dates,national,assigned,entries


def intervals(bits,dates):
    while bits:
        start=(bits&-bits).bit_length()-1
        high=bits+(1<<start)
        end=(high&-high).bit_length()-1
        yield dates[start],dates[end]
        bits&=high


@lru_cache(maxsize=1)
def protection_index(data,target,parent):
    from contextlib import closing
    from storage import field_store as fs
    from storage.field_sources import logical_files
    with closing(fs.reader(data)) as db:
        db.execute('BEGIN')
        if db.execute('SELECT rev FROM active WHERE id=1').fetchone()[0]!=parent:
            raise ValueError('Stale boundary protection source')
        files=logical_files(db)
    dates,national,_,entries=calendars(data,target,files)
    return dates,national,entries


def protected(draft,a,b,bounds):
    """Return original boundary coordinates where dated point IDs separate."""
    from contextlib import closing
    from storage import compile_display as cd,field_store as fs
    from storage.field_sources import DATA
    from bisect import bisect_left,bisect_right
    with closing(fs.reader(DATA)) as db:
        _,key,target=cd.display_revision(db,cd.LINKS)
    dates,national,entries=protection_index(DATA,target,draft.parent)
    live=(1<<bisect_left(dates,b))-(1<<max(0,bisect_right(dates,a)-1))
    for j,p in enumerate(draft.pages):
        if p['end']<=a or b<=p['start'] or not intersects(p['bounds'],bounds):continue
        xy,ends,times,role=ed.bf.verify_page(draft.blob(j),p,roles=True)
        inside=ed.window(xy,bounds)
        for first,last,tags in runs(target,entries[j]):
            visible=0
            for k in tags:visible|=national[k]
            if not visible&live or not inside[first:last].any():continue
            for m in range(first,last):
                if not inside[m]:continue
                for t in range(ends[m-1] if m else 0,ends[m]):
                    if not role[t]&1:continue
                    x,y=times[t]
                    if x>=b or a>=y:continue
                    for lo,hi in intervals(visible&live,dates):
                        start,end=max(a,x,lo),min(b,y,hi)
                        if start<end:yield int(start),int(end),xy[m]


def source_dates(data,draft,files):
    """Include changes that leave the projected shapes and selections identical."""
    from storage.publish_point_delta import KEY
    from storage.point_migration import point_records
    dates=set()
    if KEY in files:
        edits=json.loads(cache.point_object(files[KEY]).read_bytes())
        if edits['base']!=files[INPUTS[2]]:raise ValueError('Stale point edit baseline')
        dates.update(e[k] for p in edits['periods'] for e in p['edits'] for k in ('start','end'))
    for layer in point_units.LAYERS:
        meta=json.loads((data/layer/'points.json').read_bytes())
        if meta['sha256']!=files[layer+'/points.bin']:raise ValueError('Stale point source')
        pts=point_records(meta,(data/layer/'points.bin').read_bytes())
        for k in ('start','end'):dates.update(map(int,np.unique(pts[k])))
    for j,p in enumerate(draft.pages):
        _,_,times,_=ed.bf.verify_page(draft.blob(j),p,roles=True)
        dates.update(map(int,np.unique(times)))
    return dates


def audit(data,target,files):
    """Exhaust every active segment interval, without creating a global map per date."""
    from collections import Counter
    from bisect import bisect_left,bisect_right
    draft=ed.Draft(data/'边界场',None)
    dates,national,assigned,entries=calendars(data,target,files,cuts=source_dates(data,draft,files))
    totals=Counter()
    inactive=[]
    @lru_cache(None)
    def mask(x,y):
        return (1<<bisect_left(dates,y))-(1<<max(0,bisect_right(dates,x)-1))
    union=0
    for j,(p,entry) in enumerate(zip(draft.pages,entries,strict=True)):
        xy,ends,times,flags=ed.bf.verify_page(draft.blob(j),p,roles=True)
        if entry[-1]!=len(xy):raise ValueError('Point link row count')
        if len(times)==len(xy) and np.all(times==times[0]) and p['roles']==1:
            one=mask(*map(int,times[0]))
        else:one=None
        totals['segments']+=len(xy)
        totals['pages']+=1
        missed=[]
        for a,b,slots in runs(target,entry):
            have=outer=0
            for k in slots:
                have|=assigned[k]
                outer|=national[k]
            if outer&~have:raise ValueError('International line without owner')
            if one is not None:
                if not one&have:missed.append((a,b))
                if one&outer:totals['national']+=b-a
                union|=one&have
                if one&have and one&~have:totals['partial']+=b-a
                continue
            for m in range(a,b):
                live=0
                for t in range(int(ends[m-1]) if m else 0,int(ends[m])):
                    if flags[t]&1:live|=mask(int(times[t,0]),int(times[t,1]))
                if not live:totals['paint']+=1;continue
                if not live&have:missed.append((m,m+1))
                if live&outer:totals['national']+=1
                union|=live&have
                if live&have and live&~have:totals['partial']+=1
        if missed:
            group='early' if p['start']<ed.bf.HISTORICAL_END else 'world'
            rows=np.concatenate([np.arange(a,b) for a,b in missed])
            totals[group+'Unassigned']+=len(rows)
            size=np.linalg.norm(xy[rows,:2]-xy[rows,2:],axis=1)
            sample=int(rows[np.argmax(size)])
            inactive.append((float(size.max()),j,sample,xy[sample].tolist()))
        if j%150==0:print('Audited pages',j+1,dict(totals),flush=True)
    print('Longest unassigned lines',sorted(inactive,reverse=True)[:3])
    totals.update(periods=len(dates)-1,periodsWithLinks=union.bit_count())
    print('Global boundary audit',dict(totals),flush=True)
    if totals['periodsWithLinks']!=totals['periods']:raise ValueError('Empty point interval')
    return totals
