"""DATA-094. Replay actual point sources on dated land faces. No live writes."""
from contextlib import closing
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from storage.field_sources import DATA, BUILD, cache
from storage.field_store import filehash, reader
from storage.operator_library import operators
from storage.point_migration import POINT, node_network
from storage.point_names import PROVINCE, MEMBERSHIP, COMPOSITION, encode

START, END = -25567, 11323
R = 6378137.


def read(key):
    return json.loads((DATA/key).read_bytes())


def parent():
    with closing(reader(Path(DATA))) as db:
        return db.execute('SELECT rev FROM active').fetchone()[0]


def network(work):
    g = work/'topology'
    folder = work/'source'
    folder.mkdir(parents=True)
    meta = read('边界场/field.json')
    pages = [p for p in meta['pages'] if p['start'] >= START]
    if any(p['start'] < START < p['end'] for p in meta['pages']):
        raise ValueError('Mixed time page')
    with (DATA/'边界场/edges.bin').open('rb') as f, (folder/'edges.bin').open('xb') as out:
        for p in pages:
            f.seek(p['offset'])
            p['offset'] = out.tell()
            out.write(f.read(p['size']))
    meta.update(pages=pages, count=sum(p['count'] for p in pages),
                periods=sum(p['periods'] for p in pages), sha256=filehash(folder/'edges.bin'))
    (folder/'field.json').write_bytes(encode(meta))
    (folder/'exterior.bin').write_bytes((DATA/'边界场/exterior.bin').read_bytes())
    node_network(folder, g)
    ops = operators()
    stats = ops.vector('traceFaces', g)
    if any(stats[k] for k in ('missing', 'parityConflicts', 'eulerDefect')):
        raise ValueError(stats)
    np.zeros((g/'xy.bin').stat().st_size//32, '<u2').tofile(g/'tags.bin')
    ops.vector('faceAdjacency', g).tofile(g/'adj.bin')


def areas(g, *, land_only=False):
    # Integrate -sin(latitude) d(longitude) around every left-hand face.
    # Exact integral on a straight Mercator segment, authalic radius, km².
    def pairs(name, dtype):
        return np.memmap(g/(name+'.bin'), dtype=dtype, mode='r').reshape(-1, 2)
    nodes = pairs('nodes', '<f8')
    links, sides = pairs('links', '<u4'), pairs('sides', '<u4')
    result = np.zeros((g/'estimated.bin').stat().st_size)
    for i in range(0, len(links), 500000):
        a, b = nodes[links[i:i+500000]].transpose(1, 2, 0)
        mid = (a[1]+b[1])/(2*R)
        slope = np.tanh(mid)
        dy = (b[1]-a[1])/(2*R)
        long = np.abs(dy) > 1e-6
        slope[long] = np.arctanh(slope[long]*np.tanh(dy[long]))/dy[long]
        val = (a[0]-b[0]) * slope * (6371.00718**2/R)
        left, right = sides[i:i+len(val)].T
        np.add.at(result, left, val)
        np.subtract.at(result, right, val)
    # Removing whole islands leaves some water faces with incomplete contours.
    # Only land contours are certified on the reduced coastal graph.
    if land_only:
        result[np.fromfile(g/'estimated.bin','i1')!=1] = 0.
    if result[1:].min() < -0.001:
        raise ValueError('Negative bounded area')
    result[0] = 0.
    np.maximum(result, 0., out=result)
    result.tofile(g/'area.bin')


def calendar():
    ps = [p for p in read(COMPOSITION)['periods'] if p['start'] >= START]
    dates = np.array([p['start'] for p in ps]+[END], '<i4')
    if dates[0] != START or any(p['end'] != d for p, d in zip(ps, dates[1:], strict=True)):
        raise ValueError('Unexpected calendar')
    return dates


def sources():
    result = []
    for key in (PROVINCE, MEMBERSHIP):
        rows = np.frombuffer((DATA/key.replace('.json', '.bin')).read_bytes(), POINT)
        if np.any((rows['start'] < START) & (rows['end'] > START)):
            raise ValueError('Straddling point')
        result.append(rows[rows['start'] >= START])
    return result


def replay(g, dates, points, target):
    ops = operators()
    inputs = dict(boundaries=ops.vector('pointBindings', g, points[0]),
                  provincePoints=points[0], membership=points[1])
    with target.open('wb') as stream:
        for day in dates[:-1]:
            state = ops.evaluate_vector('pointPolities', inputs, day=int(day))
            state.tofile(stream)


def lonlat(xy):
    x, y = xy.T/R
    return np.degrees(np.column_stack((x, np.arctan(np.sinh(y)))))


def states(g, name, dates):
    return np.memmap(g/name, mode='r', dtype='<u4').reshape(len(dates)-1, -1, 3)


def scan(work):
    g = work/'topology'
    stats = json.loads((g/'trace.json').read_bytes())
    if any(stats[k] for k in ('missing', 'parityConflicts', 'eulerDefect')):
        raise ValueError(stats)
    (work/'parent').write_text(parent(), encoding='ascii')
    dates = calendar()
    dates.tofile(g/'dates.bin')
    replay(g, dates, sources(), g/'before.bin')
    print('Replayed', len(dates)-1, 'periods', flush=True)
    areas(g)
    rank(work)

def rank(work, *, minimum=None):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    g = work/'topology'
    dates = calendar()
    data = states(g, 'before.bin', dates)
    land = np.fromfile(g/'estimated.bin', 'i1') == 1
    area = np.fromfile(g/'area.bin', '<f8')
    xy = lonlat(np.fromfile(g/'seeds.bin','<f8').reshape(-1, 2))
    blank = (data[:, :, 2] == 0) & land
    # Same footprint across periods is one case. Connect only through a shared
    # land edge for which both atoms are simultaneously uncovered.
    pairs = np.fromfile(g/'adj.bin', '<i4').reshape(-1, 5)[:, :2]
    i, j = pairs.T
    use = (blank[:, i] & blank[:, j]).any(0)
    graph = coo_matrix((np.ones(use.sum(), 'u1'), (i[use], j[use])), shape=(len(area),)*2)
    n, ids = connected_components(graph, directed=False)
    peak = np.zeros(n)
    for row in blank:
        np.maximum(peak, np.bincount(ids, weights=row*area, minlength=n), out=peak)
    order = np.argsort(-peak, kind='stable')
    order = order[:200] if minimum is None else order[peak[order]>=minimum]
    rows = []
    for idx in order:
        atoms = np.flatnonzero(ids == idx)
        atoms = atoms[np.argsort(-area[atoms])]
        days = np.flatnonzero(blank[:, atoms].any(1))
        rows.append(dict(km2=round(float(peak[idx]), 3), atoms=atoms.tolist(),
                         xy=xy[atoms[0]].round(5).tolist(),
                         periods=days.tolist()))
    (work/'rank.json').write_bytes(encode(rows))


def scan_large(work):
    """DATA-094-C. Reuse the verified, post-island graph, preserving its face IDs."""
    import shutil
    from cache_jobs import read_job
    source = cache.require_workspace(Path(BUILD)/'near-islands-02')
    receipt = read_job(cache.require_staging(source.with_name(source.name+'-candidate')))
    revision = parent()
    if (receipt['status']!='promoted' or receipt['rev']!=revision
            or any(filehash(Path(DATA)/p)!=value for p,value in receipt['digests'].items())):
        raise ValueError('The active release does not match the reduced graph')
    g = work/'topology'
    g.mkdir(parents=True)
    for name in ('adj','estimated','seeds','scores','links','sides','nodes'):
        shutil.copyfile(source/'topology'/(name+'.bin'),g/(name+'.bin'))
    (work/'parent').write_text(revision,encoding='ascii')
    dates = calendar()
    dates.tofile(g/'dates.bin')
    replay(g, dates, sources(), g/'before.bin')
    if (parent()!=revision or filehash(g/'before.bin')!=filehash(source/'topology/states.bin')):
        raise ValueError('Changed baseline during replay')
    areas(g,land_only=True)
    rank(work,minimum=100.)


# Ranked footprints, polity directory and both point sources, in that order.
LARGE_RANK = '678060119ba796b2d9bf01f2435f1abf6ebaef2a8e87a820578d484e70872dbf'
LARGE_BOUNDARY = dict(edges='e8b91e005f55d29d0e59621b29d453814b6491799a41a9c223ebe8b404f049c4',
                      exterior='85b442d2b245eb3ce5a52d545e7137f064ab7e8f07f6082caadf601b4f1b35b4')
INPUTS = {
    'large': ('372910999c7ce82033e8bba06fd19aaffc0dbdc548e81ffb546b8afe405aeb32',
              '23c84a7c69da474c76892b72816b64f1aefbf1600bedd8631d5d002ff0269148',
              '726268f8e59e6f2cb7b50a38b0847ceda968d50bc7e423e83f941c2206e081b5',
              'b825e3ffee01e6722f89a378c7d73f48af0464f1a23f5970ea68799f1ca71b5c'),
    1: ('713e6a4f5998873aa105f46be7dbc38a1292bd4abc6fc94ebdb98c0098d1b4f8',
        'b657e44061f653dd54e1ca61139b9a77a28db7eaac60d6d0fee87abb8740e5e2',
        '05b791d68c9606e6e36b86b86e6df2b308a795af860d6287cda7833caad00852',
        '07c0f5488cbe73c78d99da69bd81a92aae052fcd273fd036dd304b6b805e8e20'),
    101: ('0c6f0661ddab0e551a20cb7d5b3bae23f17abde956d59ab4f31d5a7049a79cfe',
          '815b5cfb7d2e2a008aa09e10a433f3dd7659a2daaadc54d6ce32f16234fa9505',
          'ab5bd2560e24aae23a74301bcaf7714cc166b728826d2cde9cf902cb7449fdc1',
          'ad5d8e6dc9193261ba9fff229244a1eeca17994f829ff3ea1b22bac60cb7e32d'),
}


def review(work, *, promoted=False):
    from history.gap_regions import rules, second_rules, resolve, arabia, PROVINCES, SECOND_PROVINCES
    g = work/'topology'
    dates = calendar()
    data = states(g, 'before.bin', dates)
    rows = json.loads((work/'rank.json').read_bytes())[:100]
    identities = [(p['pointId'],p['id']) for p in read(MEMBERSHIP)['polities']]
    owner_ids = {i for i,_ in identities}
    digest = sha256(encode([r['atoms'] for r in rows])).hexdigest()
    start = next((k for k,pins in INPUTS.items() if digest==pins[0]), None)
    source = (sha256(encode(identities)).hexdigest(),read(PROVINCE)['sha256'],read(MEMBERSHIP)['sha256'])
    large = start=='large'
    boundary = LARGE_BOUNDARY if large else dict(
                edges='a5e5a7dd08fb3ed62f9f1b8d17be591c7ff3d421121ff9216487260c872682a0',
                exterior='e2721c8a85e8c7c54095a1b02a492dbeb7bd04cd97d2e9a8fb2f2951e988ade0')
    if (start is None or (not promoted and source!=INPUTS[start][1:])
            or read(MEMBERSHIP)['boundary'] != boundary):
        raise ValueError('Source or ranking changed. Review the case mappings again.')
    if large:
        from history.gap_regions import large_rules
        if filehash(work/'rank.json')!=LARGE_RANK:
            raise ValueError('Changed area-based gap list')
        mapping, provinces, start = large_rules(), {}, 1
    elif start == 1:
        area = np.fromfile(g/'area.bin', '<f8')
        rows.append(dict(atoms=[414668], km2=round(float(area[414668]),3)))
        mapping, provinces = rules(), PROVINCES
    else:
        mapping, provinces = second_rules(), SECOND_PROVINCES
    expected = {}
    for rank_id, row in enumerate(rows, start):
        rule = mapping[rank_id]
        if len(rule)>4 and not set(map(int,rule[4])).issubset(row['atoms']):
            raise ValueError(('Foreign atom override',rank_id))
        row.update(rank=rank_id, location=rule[0], evidence=rule[2], link=rule[3])
        for atom in row['atoms']:
            for k in np.flatnonzero(data[:,atom,2]==0):
                face, province, _ = map(int, data[k,atom])
                year = int(str(np.datetime64(int(dates[k]),'D'))[:4])
                owner = (arabia(year, province, int(data[-1,face,2]), face)
                         if rank_id == 2 and not large else resolve(rule, atom, year))
                if not owner or large and owner not in owner_ids:
                    raise ValueError(('Unknown polity',rank_id,owner))
                target = provinces.get(rank_id)
                if not province and target and data[k,target,1] == target and data[k,target,2] == owner:
                    province = target
                key = int(k), face
                if expected.setdefault(key, (owner,province,rank_id)) != (owner,province,rank_id):
                    raise ValueError(('Conflicting face', key, owner, expected[key]))
    return rows, expected


def intervals(entries, dates, seeds):
    rows = []
    for atom, values in sorted(entries.items()):
        for k, value in sorted(values.items()):
            if rows and rows[-1][0]==atom and rows[-1][1]==value and rows[-1][3]==dates[k]:
                rows[-1][3] = dates[k+1]
            else:
                rows.append([atom, value, dates[k], dates[k+1]])
    return np.array([(seeds[i],v,s,e) for i,v,s,e in rows], dtype=POINT)


def edit(work):
    from collections import defaultdict
    from history.gap_regions import EXTRA
    g = work/'topology'
    dates = calendar()
    old = states(g, 'before.bin', dates)
    seeds = np.fromfile(g/'seeds.bin','<f8').reshape(-1,2)
    rows, changes = review(work)
    large = filehash(work/'rank.json')==LARGE_RANK
    p, m = sources()
    new_provinces, new_members = defaultdict(dict), defaultdict(dict)
    targets = defaultdict(list)
    needed = defaultdict(set)
    for (k,face),(owner,province,j) in changes.items():
        needed[owner].add(k)
        if province and old[k,face,1] == 0:
            new_provinces[face][k] = province
        elif province:
            targets[k,province,owner].append(face)
        else:
            new_members[face][k] = owner
    # Two assignments in the same former blank group require separate anchors.
    # Keep the original ID on the subset containing its old anchor.
    replacements = {}
    for (k,province,owner), faces in targets.items():
        anchor = province if province in faces else min(faces)
        # Province identifiers survived the coastal compaction, unlike face
        # ordinals. Keep the original group and bind its witness directly.
        if anchor != province and not large:
            for face in faces:
                replacements[k,face] = anchor
                new_provinces[face][k] = anchor
        new_members[anchor][k] = owner
    if replacements:
        atom = operators().vector('pointBindings', g, p)[1]
        keep = np.ones(len(p), bool)
        revised = []
        for k in sorted({k for k,_ in replacements}):
            ids = np.flatnonzero((p['start']<=dates[k]) & (dates[k]<p['end']))
            faces = old[k,atom[ids],0]
            keep[ids[np.isin(faces,[i for t,i in replacements if t==k])]] = False
        for i in np.flatnonzero(~keep):
            for k in np.flatnonzero((p[i]['start']<=dates[:-1]) & (dates[:-1]<p[i]['end'])):
                if (k,old[k,atom[i],0]) not in replacements:
                    revised.append((p[i]['xy'],p[i]['id'],dates[k],dates[k+1]))
        p = np.concatenate((p[keep],np.array(revised,dtype=POINT)))
    p = np.concatenate((p,intervals(new_provinces,dates,seeds)))
    m = np.concatenate((m,intervals(new_members,dates,seeds)))
    replay(g, dates, (p,m), g/'states.bin')
    data = states(g, 'states.bin', dates)
    for k, (before,after) in enumerate(zip(old,data,strict=True)):
        wanted = before[:,2].copy()
        patch = [(f,v[0]) for (t,f),v in changes.items() if t==k]
        for face,owner in patch:
            wanted[face] = owner
        if not np.array_equal(before[:,0],after[:,0]) or not np.array_equal(wanted[before[:,0]],after[:,2]):
            raise ValueError(('Unexpected ownership change',k))
        if np.any((before[:,2]!=0)&(before[:,1]!=after[:,1])):
            raise ValueError('Altered assigned province')
        if large and not np.array_equal(before[:,1],after[:,1]):
            raise ValueError('Changed a province during polity-only completion')
    release = work/'release'
    for key, pts in ((PROVINCE,p),(MEMBERSHIP,m)):
        meta = read(key)
        binary = key.replace('.json','.bin')
        src = np.frombuffer((DATA/binary).read_bytes(),POINT)
        target = release/binary
        target.parent.mkdir(parents=True,exist_ok=True)
        np.concatenate([pts,src[src['end']<=START]]).tofile(target)
        meta.update(count=target.stat().st_size//POINT.itemsize,sha256=filehash(target))
        if key == MEMBERSHIP:
            ids = {row['pointId']:row for row in meta['polities']}
            for code,(name,zh) in EXTRA.items():
                if code in ids:
                    if ids[code]['id'] != name:
                        raise ValueError('Polity directory changed')
                    continue
                if code not in needed:
                    continue
                item = dict(id=name,name=name,zhName=zh,pointId=code,names=[])
                meta['polities'].append(item)
                ids[code] = item
                meta['historicalNames'][name] = zh
            for code, periods in needed.items():
                item = ids[code]
                names = item['names']
                added = None
                for k in sorted(periods):
                    start,end = int(dates[k]), int(dates[k+1])
                    if any(t['start']<=start and end<=t['end'] for t in names):
                        continue
                    label = {219:'科威特酋长国',189:'英属亚丁',146:'卡塔尔',352:'圣多美和普林西比'}.get(code,item.get('zhName',item['name']))
                    if code in (311,334,355):
                        label = item['modernName']
                    if code == 293:
                        label = '南极洲'
                    if large and code == 407 and end <= int(np.datetime64('1908-01-01','D').astype(int)):
                        label = '南桑威奇群岛（未定属）'
                    if code == 587 and start < -23376:
                        label = '新赫布里底群岛（英法联合海军委员会）'
                    if added and added['end']==start and added['name']==label:
                        added['end'] = end
                    else:
                        added = dict(start=start,end=end,name=label)
                        names.append(added)
                names.sort(key=lambda n:n['start'])
        (release/key).write_bytes(encode(meta))
    for row in rows:
        ix = row['atoms']
        if np.any(data[:,ix,2]==0):
            raise ValueError('Remaining gap '+row['location'])
    print('Verified',len(changes),'face intervals,',len(p),'province and',len(m),'modern owner points',flush=True)
    return ['']+[ids[k]['id'] for k in range(1,len(ids)+1)]


def projected(work, *, promoted=False):
    """Check the actual drawing polygons at a witness per case and period."""
    from storage.political_regions import shape
    from shapely import Point, LineString, polygonize, get_parts
    release = work/'release'
    g = work/'topology'
    dates = calendar()
    old, new = (states(g,name,dates) for name in ('before.bin','states.bin'))
    rows, _ = review(work, promoted=promoted)
    pts = json.loads((release/MEMBERSHIP).read_bytes())['polities']
    index = json.loads((release/COMPOSITION).read_bytes())['history']
    records = {(r['fromDate'],pts[r['polityIndex']]['pointId']):r for r in index['records']}
    selected = set()
    for row in rows:
        for before,after in zip(old,new,strict=True):
            missing = [i for i in row['atoms'] if before[i,2]==0]
            for owner in set(after[missing,2]):
                selected.add(next(i for i in missing if after[i,2]==owner))
    small = {}
    areas_km2 = np.fromfile(g/'area.bin','<f8')

    def keep_small_face(i, coords):
        # Retain original rings for sub-hectare coastal remnants only.
        if areas_km2[i] < 0.01:
            parts = get_parts(polygonize([LineString(c) for c in coords]))
            small[i] = next(p for p in parts if p.covers(Point(xy_seeds[i])))

    xy_seeds = np.memmap(g/'seeds.bin',mode='r',dtype='<f8').reshape(-1,2)
    xy = interior_samples(g, selected, keep_small_face)
    checked = {}
    errors = []
    offsets = []
    count = 0
    with (release/'省份归属场/cache/shapes.bin').open('rb') as f:
        for row in rows:
            for k, day in enumerate(dates[:-1]):
                missing = [i for i in row['atoms'] if old[k,i,2]==0]
                if not missing:
                    continue
                for owner in set(new[k,missing,2]):
                    i = next(i for i in missing if new[k,i,2]==owner)
                    x,y = xy[i]
                    if i==414668:
                        x,y = R*np.radians(.55),R*np.arcsinh(np.tan(np.radians(51.38)))
                    rec = records[str(np.datetime64(int(day),'D')),owner]
                    pos,size = rec['byteOffset'],rec['byteLength']
                    if (pos,i) not in checked:
                        f.seek(pos)
                        window = small[i].bounds if i in small else (x,y,x,y)
                        poly,_ = shape(f.read(size),32,window)
                        p = Point(x,y)
                        status = poly.covers(p)
                        if not status and i in small:
                            # No reliable single witness when the entire face is
                            # narrower than the renderer's 40 m simplification.
                            raw = small[i]
                            if (raw.buffer(-40).is_empty and poly.buffer(40).covers(raw)
                                    and poly.intersection(raw).area >= raw.area/2):
                                status = (i,round(poly.distance(p),3))
                        checked[pos,i] = status
                    count += 1
                    if not checked[pos,i]:
                        errors.append((row['rank'],i,int(owner),int(day)))
                    elif isinstance(checked[pos,i],tuple):
                        offsets.append(checked[pos,i])
    print('Projection probes',count,'exact',count-len(errors)-len(offsets),
          'narrow face overlaps',len(offsets),sorted(set(offsets)),
          'failures',len(errors),errors[:10],flush=True)
    return count, errors


def interior_samples(g, atoms, inspect=None):
    """Midpoint of a wide interior section in each original, unsimplified face."""
    nodes = np.memmap(g/'nodes.bin',mode='r',dtype='<f8').reshape(-1,2)
    path = np.memmap(g/'path.bin',mode='r',dtype='<u4')
    arcs = np.fromfile(g/'arcs.bin','<u4').reshape(-1,4)
    touches = {i:[] for i in atoms}
    for left,right,start,n in arcs[np.isin(arcs[:,:2],list(atoms)).any(1)].tolist():
        for i in (left,right):
            if i in touches:
                touches[i].append((start,n))
    samples = {}
    for i, spans in touches.items():
        coords = [nodes[path[j:j+n]] for j,n in spans]
        if inspect is not None:
            inspect(i, coords)
        a,b = (np.concatenate([p[s] for p in coords]) for s in (slice(None,-1),slice(1,None)))
        low,high = a[:,1].min(),a[:,1].max()
        best = 0.
        for frac in (.48371,.23871,.74123):
            y = low + frac*(high-low)
            use = (a[:,1]>y)!=(b[:,1]>y)
            x0,y0 = a[use].T
            x1,y1 = b[use].T
            xs = np.sort(x0+(x1-x0)*(y-y0)/(y1-y0)).reshape(-1,2)
            if not len(xs):
                continue
            l,r = xs[np.argmax(xs[:,1]-xs[:,0])]
            if r-l>best:
                samples[i] = ((l+r)/2,y)
                best = r-l
    return samples


def topology_products(work, *, check):
    """Compile changed topology against the candidate catalog and inherited coast."""
    import shutil
    from storage import field_store as fs, compile_display as display
    from cache_jobs import read_job
    work = cache.require_workspace(work)
    stage = cache.require_staging(work.with_name(work.name+'-candidate'))
    receipt = read_job(stage)
    if check:
        with closing(reader(stage)) as db:
            for product in display.TOPOLOGY:
                display.build(db,product,True,root=stage)
        return
    # The sealed two-pack job deliberately excludes the unchanged boundary
    # pack. The face compiler needs all three in a private read-only snapshot.
    if receipt['parent']!=parent() or receipt['status']!='finished':
        raise ValueError('Topology sources changed before compilation')
    with cache.TemporaryDirectory(dir=work) as tmp:
        snapshot = cache.require_workspace(Path(tmp))
        for name in (fs.DB, '省份归属场.pack', '政权归属场.pack', '边界场.pack'):
            path = (stage if name!= '边界场.pack' else Path(DATA))/name
            shutil.copyfile(path,snapshot/name)
            if filehash(path)!=filehash(snapshot/name):
                raise ValueError('Changed snapshot member '+name)
        with closing(reader(snapshot)) as db:
            for product in display.TOPOLOGY:
                display.build(db,product,False,root=Path(DATA) if product=='city-index-v1' else snapshot)
    if parent()!=receipt['parent']:
        raise ValueError('Topology sources changed during compilation')


def verify(work):
    from storage import field_store as fs, pack_gc
    stage = work.with_name(work.name+'-candidate')
    from cache_jobs import read_job
    receipt = read_job(cache.require_staging(stage))
    promoted = receipt['status']=='promoted'
    if (receipt['parent']!=(work/'parent').read_text(encoding='ascii')
            or pack_gc.state(stage)!=receipt['candidate']):
        raise ValueError('Candidate or parent has changed')
    if promoted:
        if parent()!=receipt['rev'] or any(filehash(Path(DATA)/p)!=h for p,h in receipt['digests'].items()):
            raise ValueError('Active database differs from promoted candidate')
    elif (receipt['status']!='finished' or pack_gc.state(Path(DATA))!=receipt['source']
          or parent()!=receipt['parent']):
        raise ValueError('Candidate parent has changed')
    dates = calendar()
    g = work/'topology'
    expected = states(g,'states.bin',dates)
    with closing(reader(stage)) as db:
        files = dict(db.execute('SELECT path,object FROM files JOIN active USING(rev)'))
        for path in (work/'release').rglob('*'):
            if path.is_file() and filehash(path)!=files[path.relative_to(work/'release').as_posix()]:
                raise ValueError('Changed projection input '+path.name)
        def read_back(path):
            raw = b''.join(fs.chunks(db,stage,files[path],layer=fs.physical_layer(db,path)))
            if fs.hash_bytes(raw)!=files[path]:
                raise ValueError('Candidate content mismatch '+path)
            return raw
        points = []
        for key in (PROVINCE,MEMBERSHIP):
            all_points = np.frombuffer(read_back(key.replace('.json','.bin')),POINT)
            if len(all_points)!=json.loads(read_back(key))['count']:
                raise ValueError('Incorrect point count')
            points.append(all_points[all_points['start']>=START])
        plan = json.loads(read_back(COMPOSITION))
        for name, digest in plan['inputs'].items():
            if files[name]!=digest:
                raise ValueError('Stale projection dependency '+name)
    ops = operators()
    inputs = dict(boundaries=ops.vector('pointBindings',g,points[0]),
                  provincePoints=points[0],membership=points[1])
    for k,day in reversed(list(enumerate(dates[:-1]))):
        if not np.array_equal(expected[k],ops.evaluate_vector('pointPolities',inputs,day=int(day))):
            raise ValueError('Reverse replay mismatch '+str(day))
    rows, changes = review(work, promoted=promoted)
    if filehash(work/'rank.json')==LARGE_RANK:
        old = states(g,'before.bin',dates)
        if not np.array_equal(old[:,:,:2],expected[:,:,:2]):
            raise ValueError('Changed face or province')
        wanted = np.zeros(old.shape[:2],bool)
        for row in rows:
            atoms = row['atoms']
            wanted[:,atoms] = old[:,atoms,2]==0
        if (not np.array_equal(wanted,old[:,:,2]!=expected[:,:,2])
                or np.any(expected[:,:,2][wanted]==0)):
            raise ValueError('Missing or unrequested changes')
        topology_products(work,check=True)
    for (k,face),(owner,_,_) in changes.items():
        if expected[k,face,2]!=owner:
            raise ValueError('Review mismatch')
    count,errors = projected(work, promoted=promoted)
    if errors:
        raise ValueError('Missing projected samples')
    print('Verified',rows[0]['rank'],'through',rows[min(99,len(rows)-1)]['rank'],'plus Medway' if len(rows)>100 else '',
          len(changes),'face intervals,',
          count,'interior samples, candidate',receipt['rev'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',default='modern-gaps-01')
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    if not args.job.startswith('modern-gaps-') or not args.job[12:].isdigit():
        raise ValueError('Use modern-gaps- followed by a new numeric job number')
    work = cache.require_workspace(Path(BUILD)/args.job)
    if args.check:
        return verify(work)
    from storage.gap_projection import project
    from storage.gap_candidate import build
    if work.exists() or work.with_name(work.name+'-candidate').exists():
        raise FileExistsError('Select a fresh --job')
    initial = parent()
    large = read(MEMBERSHIP)['boundary']==LARGE_BOUNDARY
    if large:
        scan_large(work)
    else:
        network(work)
        scan(work)
    if parent()!=initial:
        raise ValueError('Source changed while scanning')
    owners = edit(work)
    project(work, owners)
    if projected(work)[1]:
        raise ValueError('Incomplete projected coverage')
    build(work)
    if large:
        topology_products(work,check=False)
    verify(work)


if __name__=='__main__':
    main()
