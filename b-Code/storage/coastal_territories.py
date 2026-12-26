"""DATA-095-B. Remove nearshore islands while preserving each owner's last land."""
from collections import defaultdict
import json
import struct
from pathlib import Path

import numpy as np
from storage import near_islands as islands
from storage.field_sources import DATA, BUILD, cache, logical_keys
from storage.modern_gaps import calendar, parent, read, states, START
from storage.point_names import PROVINCE, MEMBERSHIP, COMPOSITION, encode, polity_projection
from storage.point_migration import POINT

LIMIT = 100.


def previous():
    return cache.require_workspace(Path(BUILD)/'near-islands-01')


def verify_sources(work, *, refresh=False):
    from cache_jobs import read_job
    from storage.field_store import filehash
    revision = parent()
    old = previous()
    receipt = read_job(cache.require_staging(old.with_name(old.name+'-candidate')))
    if receipt['status']!='promoted':
        raise ValueError('Unverified previous graph')
    # Other layers may migrate independently. Reuse a graph only when its
    # boundary, dated witnesses, polygons and polity identities still match.
    original = old/'release'
    for k in ['边界场/field.json',PROVINCE,MEMBERSHIP]:
        if json.loads((original/k).read_bytes())!=read(k):
            raise ValueError('Source changed '+k)
    old_plan = polity_projection(json.loads((original/COMPOSITION).read_bytes()))
    plan = polity_projection(read(COMPOSITION))
    for doc in (old_plan,plan):
        doc['inputs'] = logical_keys(doc['inputs'])
    if old_plan['periods']!=plan['periods'] or old_plan['history']!=plan['history']:
        raise ValueError('New historical projection')
    for key in ['边界场/exterior.bin','边界场/edges.bin','政权归属场/points.bin','省份归属场/points.bin']:
        if plan['inputs'][key]!=old_plan['inputs'][key]:
            raise ValueError('Graph inputs changed')
    if refresh:
        if work.with_name(work.name+'-candidate').exists():
            raise ValueError('Cannot rebase a sealed job')
        def geometry(inputs):
            return {k:v for k,v in inputs.items() if not k.startswith(('控制等级场/','政权分区场/'))
                    and k!='政权归属场/records.json'}
        if geometry(old_plan['inputs'])!=geometry(plan['inputs']):
            raise ValueError('Projection inputs changed outside the partition migration')
        release = work/'release'
        result = json.loads((release/COMPOSITION).read_bytes())
        result['inputs'] = {k:filehash(release/k) if (release/k).is_file() else v
                            for k,v in plan['inputs'].items()}
        if parent()!=revision:
            raise ValueError('Concurrent promotion')
        (release/COMPOSITION).write_bytes(encode(polity_projection(result)))
        (work/'parent').write_text(revision,encoding='ascii')
    if parent()!=revision or revision!=(work/'parent').read_text('ascii'):
        raise ValueError('Parent changed during preparation')


def last_land(owners, labels, areas):
    """For an island-only owner retain its largest island, even for a short reign."""
    present = np.bincount(owners)
    outside = np.bincount(owners[labels==0],minlength=len(present))
    need = np.flatnonzero((present>0)&(outside==0))
    for owner in need[need!=0]:
        options = np.unique(labels[owners==owner])-1
        yield int(owner),int(options[np.argmax(areas[options])]),len(options)


def protect(work):
    verify_sources(work)
    src = previous()/'topology'
    mask = islands.Deleted(work,'near')
    rows,parts = islands.joined_areas(mask.raw,mask.offsets,mask.rows)
    canonical = np.arange(len(rows)+1,dtype='<i4')
    for group in parts:
        canonical[np.array(group)+1] = group[0]+1
    saved = defaultdict(list)
    def check(day, owners, labels):
        for owner,i,n in last_land(owners,labels,rows[:,0]):
            saved[i].append([int(day),owner,n])
    seeds = np.fromfile(src/'seeds.bin','<f8').reshape(-1,2)
    faces = canonical[mask.hits(seeds,labels=True)]
    dates = calendar()
    for day,st in zip(dates[:-1],states(src,'states.bin',dates),strict=True):
        check(day,st[:,2],faces)
    # There are no pre-1900 province points or internal political boundaries
    # in the selected rings. Each such island has a direct membership point.
    pts = np.frombuffer((DATA/MEMBERSHIP.replace('.json','.bin')).read_bytes(),POINT)
    pts = pts[pts['end']<=START]
    xy,inv = np.unique(pts['xy'],axis=0,return_inverse=True)
    labels = canonical[mask.hits(xy,labels=True)][inv]
    for period in read(COMPOSITION)['periods']:
        d = period['start']
        if d>=START:
            break
        active = (pts['start']<=d)&(d<pts['end'])
        check(d,pts['id'][active],labels[active])
    drop = mask.drop.copy()
    drop[list(saved)] = False
    for group in parts:
        drop[list(group)] = drop[list(group)].all()
    if np.any(drop&((rows[:,0]>=LIMIT)|(rows[:,0]<=0))):
        raise ValueError('Area threshold violated')
    np.save(work/'remove.npy',drop)
    (work/'preserved.json').write_bytes(encode({str(i):items for i,items in saved.items()}))
    print('Preserved',int((mask.drop&~drop).sum()),'removed',int(drop.sum()),
          'area',round(float(mask.rows[drop,0].sum()),3),flush=True)

def vertices(work):
    # No historical internal borders on these islands (enforced in clean).
    # A historical island is a complete shell; compare its original outline
    # vertices in the float32 precision of the display representation.
    raw,offsets,_ = islands.load(work)
    ids = np.flatnonzero(np.load(work/'remove.npy'))
    keys = np.empty(int(((np.diff(offsets)[ids]-4)//16-1).sum()),'<u8')
    pos = 0
    for start in range(0,len(ids),1024):
        xy = np.concatenate([islands.ring(raw,offsets,i)[:-1] for i in ids[start:start+1024]])
        keys[pos:pos+len(xy)] = xy.astype('<f4').view('<u8').ravel()
        pos += len(xy)
    keys.sort()
    return keys


def filter_shape(raw,keys):
    n, = struct.unpack_from('<I',raw,32)
    comps = np.frombuffer(raw,'<4f4,2u4',n,36)
    count,total = struct.unpack_from('<II',raw,36+24*n)
    sizes = np.frombuffer(raw,'<u4',count,44+24*n)
    xy = np.frombuffer(raw,'<u8',total,44+24*n+4*count)
    first,k = comps['f1'].T
    if (k.sum()!=count or sizes.sum()!=total or not np.array_equal(first,np.r_[0,k.cumsum()[:-1]])
            or 44+24*n+4*count+8*total!=len(raw)):
        raise ValueError('Non-contiguous political component table')
    start = np.r_[0,sizes.cumsum(dtype=np.int64)][first]
    def matches(points):
        pos = np.searchsorted(keys,points)
        return keys[np.minimum(pos,len(keys)-1)]==points
    # Only whole outer shells can be removed. A rounded coordinate shared
    # between two neighbouring islands does not imply shared membership.
    sample = start[:,None]+sizes[first,None]*np.arange(5)//5
    candidates = np.flatnonzero(matches(xy[sample]).any(1))
    keep = np.ones(n,bool)
    if len(candidates):
        lengths = sizes[first[candidates]]
        spans = np.repeat(start[candidates],lengths)+np.arange(lengths.sum(),dtype='i8')
        spans -= np.repeat(np.r_[0,lengths.cumsum(dtype='i8')[:-1]],lengths)
        count_hits = np.add.reduceat(matches(xy[spans]),np.r_[0,lengths.cumsum(dtype='i8')[:-1]])
        keep[candidates[count_hits==lengths]] = False
        if ((count_hits<lengths)&(count_hits>lengths/2)).any():
            raise ValueError('Ambiguous coastal shell')
    if keep.all():
        return raw,0
    if not keep.any():
        raise ValueError('Lost the final territory of a polity')
    table = comps[keep].copy()
    table['f1'][:,0] = np.r_[0,k[keep].cumsum()[:-1]]
    rings = np.repeat(keep,k)
    lengths = sizes[rings]
    points = xy[np.repeat(rings,sizes)]
    bounds = table['f0']
    return b''.join([struct.pack('<4dI',*bounds[:,:2].min(0),*bounds[:,2:].max(0),len(table)),
                     table.tobytes(),struct.pack('<II',len(lengths),len(points)),
                     lengths.tobytes(),points.tobytes()]), int((~keep).sum())


def history(work,periods,source,target):
    keys = vertices(work)
    replaced = {}
    count = 0
    with source.open('rb') as src,target.open('wb') as out:
        for period in periods:
            for owner,item in period['records'].items():
                pair = item['byteOffset'],item['byteLength']
                if pair not in replaced:
                    src.seek(pair[0])
                    data,dropped = filter_shape(src.read(pair[1]),keys)
                    replaced[pair] = dict(bounds=struct.unpack_from('<4d',data),
                                          byteOffset=out.tell(),byteLength=len(data))
                    out.write(data)
                    count += dropped
                period['records'][owner] = replaced[pair]
    print('Historical outlines',len(replaced),'removed components',count,flush=True)


def project(work):
    from storage.gap_projection import project as generate
    owners = {p['pointId']:p['id'] for p in read(MEMBERSHIP)['polities']}
    generate(work,['']+[owners[k] for k in range(1,len(owners)+1)],filter_history=history)


def compare(work):
    from storage.field_store import filehash
    base = previous()/'release'
    release = work/'release'
    old = json.loads((base/COMPOSITION).read_bytes())
    plan = json.loads((release/COMPOSITION).read_bytes())
    def intervals(p):
        return [(r['fromDate'],r['untilDate'],r['polityIndex']) for r in p['history']['records']]
    if old['periods']!=plan['periods'] or sorted(intervals(old))!=sorted(intervals(plan)):
        raise ValueError('A polity lost its last territory')
    def empty(p):
        return sorted((r['fromDate'],r['untilDate'],r['polityIndex'])
                      for r in p['history']['records'] if not r['byteLength'])
    if empty(old)!=empty(plan):
        raise ValueError('Changed empty political footprints')
    shapes = release/'内点政权场/shapes.bin'
    size = shapes.stat().st_size
    with shapes.open('rb') as src:
        for row in plan['history']['records']:
            offset,length = row['byteOffset'],row['byteLength']
            if not length:
                continue
            if offset<0 or length<72 or offset+length>size:
                raise ValueError('Missing political geometry')
            src.seek(offset)
            *bounds,count = struct.unpack('<4dI',src.read(36))
            if not count or bounds!=row['bounds']:
                raise ValueError('Political shape header differs from its index')
    for key in (PROVINCE,MEMBERSHIP):
        desc = json.loads((release/key).read_bytes())
        binary = release/key.replace('.json','.bin')
        if desc['sha256']!=filehash(binary) or binary.stat().st_size!=desc['count']*POINT.itemsize:
            raise ValueError('Point source mismatch')
        if key==MEMBERSHIP and desc['polities']!=json.loads((base/key).read_bytes())['polities']:
            raise ValueError('Changed owner identities')
    dates = calendar()
    g = work/'topology'
    ids = np.fromfile(g/'survivors.bin','<i8')
    before = states(previous()/'topology','states.bin',dates)
    after = states(g,'states.bin',dates)
    for x,y in zip(before,after,strict=True):
        if not np.array_equal(x[ids,1:],y[:,1:]) or not np.array_equal(np.unique(x[:,2]),np.unique(y[:,2])):
            raise ValueError('Political change on retained land')
    print('Retained',len(plan['periods']),'periods,',len(intervals(plan)),
          'records including',len(empty(plan)),'pre-existing empty records',flush=True)
