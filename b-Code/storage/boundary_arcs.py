"""Boundary half-edges. One adjacency list per packed face, independent of dated owners."""
from collections import defaultdict
from itertools import groupby
import struct

import numpy as np

from storage.field_sources import POINT_PREFIX as P, cache
from storage.operator_library import operators

KEY = '边界场/arcs.bin'
SOURCES = ('边界场/edges.bin', P+'units.bin', P+'world-units.bin', P+'early-units.bin')
HEADER = struct.Struct('<8sII32s32s32s32s')
MAGIC = b'NOMARC01'


def face(offset, formal=False):
    # Both banks store aligned polygon records. Bit zero selects units.bin.
    if offset < 0 or offset >= 2**32 or offset % 4:
        raise ValueError('Invalid boundary face address')
    return offset | int(formal)


class Incidence:
    """In-memory handoff from the ring writer. h and h^1 are the two original sides."""
    def __init__(self):
        self.final = {}
        self.shapes = {}
        self.address = {}
        self.periods = defaultdict(int)

    def bind(self, seq, offset, formal, period):
        addr = face(offset, formal)
        if self.address.setdefault(seq,addr) != addr:
            raise ValueError('One arc sequence points to different polygons')
        # A float32 polygon can survive a change of native half-edges. Pair
        # only sides which were actually opposite in the same graph state.
        self.periods[seq] |= 1 << period

    def arcs(self):
        opposite = defaultdict(list)
        for seq in self.address:
            for h, pos, n in self.shapes[seq]:
                if h & 1:
                    opposite[h ^ 1].append(seq)
        for seq, addr in self.address.items():
            for h, pos, n in self.shapes[seq]:
                if h & 1:
                    continue
                for right in opposite.get(h, ()):
                    other = self.address[right]
                    if addr != other and self.periods[seq] & self.periods[right]:
                        yield addr, other, pos, n


def simultaneous(a, b):
    return any(x < v and u < y for x, y in a for u, v in b)


def calendars(rows):
    result = defaultdict(list)
    for row in rows:
        if row[2] & 3 == 2:
            result[face(row[-2], bool(row[2] & 8))].append(row[:2])
    for periods in result.values():
        periods.sort()
        if any(x[1] > y[0] for x, y in zip(periods, periods[1:])):
            raise ValueError('Multiple active owners for one boundary face')
    return result


def emitted_faces(rows, read, changed=None):
    """GEOS emits polygons without half-edge IDs. Bind each new shape once at emission."""
    active = calendars(rows)
    shapes = {face(r[-2],bool(r[2]&8)):r for r in rows if r[2] & 3 == 2}
    if changed is not None:
        if not changed:
            return
        bounds = np.array([r[8:12] for r in shapes.values()])
        addresses=list(shapes)
        near = np.zeros(len(shapes),bool)
        for addr in changed:
            w,s,e,n = shapes[addr][8:12]
            hits=np.flatnonzero((bounds[:,0]<=e)&(bounds[:,1]<=n)&(bounds[:,2]>=w)&(bounds[:,3]>=s))
            for i in hits:
                if simultaneous(active[addr],active[addresses[i]]):near[i]=True
        shapes = {k:r for (k,r),keep in zip(shapes.items(),near) if keep}
    if len(shapes)<2:
        return
    blocks = []
    for addr in sorted(shapes):
        raw = read(shapes[addr])
        head = 36+24*struct.unpack_from('<I',raw,32)[0]
        nr,n = struct.unpack_from('<II',raw,head)
        if not nr or not n or head+8+4*nr+8*n != len(raw):
            raise ValueError('Invalid historical face')
        ends = np.frombuffer(raw,'<u4',nr,head+8).cumsum(dtype='i8')
        if ends[-1]!=n:
            raise ValueError('Invalid historical ring lengths')
        xy = np.frombuffer(raw,'<u8',n,head+8+4*nr)
        block = np.empty((n,4),'<u8')
        block[:,0] = xy
        block[:-1,1] = xy[1:]
        block[ends-1,1] = xy[np.r_[0,ends[:-1]]]
        block[:,2] = len(blocks)
        block[:,3] = np.arange(n)
        blocks.append(block)
    addresses = sorted(shapes)
    fresh = None if changed is None else np.array([k in changed for k in addresses])
    for a,b,start,n in operators().vector('jurisdictionLines',np.concatenate(blocks),
                                           periods=[active[k] for k in addresses],fresh=fresh):
        left,right = addresses[a],addresses[b]
        yield left,right,int(start),int(n)


def encode(arcs):
    # Left face, degree, then (opposite face, first vertex, segment count).
    # Repeated calendar entries never duplicate an arc or store coordinates.
    words = []
    for left, group in groupby(sorted(set(arcs)),key=lambda e:e[0]):
        block = list(group)
        words.extend((left,len(block)))
        for _,right,start,n in block:
            if left==right or start<0 or n<=0:
                raise ValueError('Invalid directed boundary')
            words.extend((right,start,n))
    return np.asarray(words,dtype='<u4').tobytes()


def unpack(raw):
    values = np.frombuffer(raw,'<u4').tolist()
    i = 0
    while i<len(values):
        left,count = values[i:i+2]
        i+=2
        if not count or i+3*count>len(values):
            raise ValueError('Truncated boundary field')
        for _ in range(count):
            right,pos,n = values[i:i+3]
            yield left,right,pos,n
            i+=3


def sections(raw, files):
    magic,w,e,*sources = HEADER.unpack_from(raw)
    if magic!=MAGIC or HEADER.size+w+e!=len(raw) or sources!=pins(files):
        raise ValueError('Boundary field and polygon geometry do not match')
    return raw[HEADER.size:HEADER.size+w],raw[HEADER.size+w:]


def pins(files):
    return [bytes.fromhex(files[k]) for k in SOURCES]


def write(root, files, world, early):
    path = cache.require_staging(root/KEY)
    with cache.write_space(HEADER.size+len(world)+len(early)):
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('wb') as out:
            out.write(HEADER.pack(MAGIC,len(world),len(early),*pins(files)))
            out.write(world)
            out.write(early)
    return path

def revise(root, files, source, revisions):
    """Keep untouched arcs, including their addresses across splits in time."""
    from storage.field_sources import DATA
    from storage import boundary_ranges as br, field_store as fs
    with (DATA/KEY).open('rb') as stream:
        magic,w,e,*sources=HEADER.unpack(stream.read(HEADER.size))
        if magic!=MAGIC or sources!=pins(source):raise ValueError('Stale boundary half-edges')
        sections_out={}
        for key in revisions:
            era=int(key==P+'early-units.idx')
            stream.seek(HEADER.size+(w if era else 0))
            sections_out[era]=stream.read(e if era else w)
    originals=sections_out.copy()
    for key,(units,rows,origins) in revisions.items():
        era = int(key==P+'early-units.idx')
        active = calendars(rows)
        changed = {face(r[-2],bool(r[2]&8)) for r,i in zip(rows,origins,strict=True)
                   if i<0 and r[2]&3==2}
        kept = [(a,b,k,n) for a,b,k,n in unpack(sections_out[era])
                if a in active and b in active and a not in changed and b not in changed
                and simultaneous(active[a],active[b])]
        with (DATA/(P+'units.bin')).open('rb') as base:
            def read(row):
                pos,size = row[-2:]
                if not row[2]&8:
                    return units.data.read(pos,size)
                base.seek(pos)
                return base.read(size)
            if units.contacts is not None:
                for left,right,pos,n in units.contacts:
                    if left not in changed or right not in changed or not simultaneous(active[left],active[right]):
                        raise ValueError('Inactive new provincial incidence')
                    kept.append((left,right,pos,n))
            elif era==0 and units.dissolves:
                # A dissolved district inherits every surviving half-edge from
                # the source graph. Rounded coordinates do not imply adjacency.
                from storage.boundary_dissolve import inherited
                kept.extend(inherited(units,rows,unpack(originals[era]),changed))
            else:
                kept.extend(emitted_faces(rows,read,changed))
        if units.dissolves:
            from storage.boundary_dissolve import audit
            audit(units,rows,unpack(originals[era]),kept)
        if units.partition_checks:
            from storage.boundary_partition import audit_contacts
            audit_contacts(units.partition_checks,unpack(originals[era]),kept,calendars(units.rows),active)
        sections_out[era] = encode(kept)
    # Prefixes in each list are face addresses. Reuse unchanged directed
    # adjacency lists even if a different face changed their byte positions.
    def blocks(raw):
        at=0
        while at<len(raw):
            left,count=struct.unpack_from('<II',raw,at)
            end=at+8+count*12
            if not count or end>len(raw):raise ValueError('Invalid half-edge block')
            yield left,at,end
            at=end
    sizes=[len(sections_out[i]) if i in sections_out else n for i,n in enumerate((w,e))]
    delta=bytearray(HEADER.pack(MAGIC,*sizes,*pins(files)))
    refs=[[False,0,HEADER.size]]
    for era,(start,size) in enumerate(((HEADER.size,w),(HEADER.size+w,e))):
        if era not in sections_out:
            refs.append([True,start,size])
            continue
        old,new=originals[era],sections_out[era]
        positions={addr:(i,j) for addr,i,j in blocks(old)}
        for addr,i,j in blocks(new):
            x,y=positions.get(addr,(0,0))
            same=old[x:y]==new[i:j]
            at=start+x if same else len(delta)
            if not same:delta.extend(new[i:j])
            if refs[-1][0]==same and refs[-1][1]+refs[-1][2]==at:
                refs[-1][2]+=j-i
            else:refs.append([same,at,j-i])
    digest=fs.hash_bytes(delta)
    with cache.write_space(len(delta)):cache.require_staging(root/KEY).write_bytes(delta)
    base=br.original(KEY,files[KEY],HEADER.size+w+e)
    br.bind(files,KEY,br.splice(base,refs,digest),digest)
    return sections_out
