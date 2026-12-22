"""Partition the historical compiler output by its owning input field."""

ATLAS = '事件场/north-america-history.json'
STATES = '省份归属场/north-america-states.json'
PARTITIONS = '政权分区场/polity-subdivision.json'
INKS = '政权分区场/inks.json'
FRONTIERS = '边界场/westward-frontiers.json'
DISPUTES = '事件场/westward-disputes.json'
TERRITORIES = '省份归属场/cache/overseas.tsv'
FOOTPRINTS = '省份归属场/cache/history-footprints.json'


def territory_index(points):
    """Native split index. Preserve rule order and source overrides at enclaves."""
    lines = []
    for rule in points['territoryRules']:
        source, code, *coords = rule
        row = points['territories'][code]
        if (len(coords) not in (4, 6) or len(code) != 3 or len(source) != 3 or
                not coords[0] < coords[2] or not coords[1] < coords[3] or
                len(row['name'].split()) != 1):
            raise ValueError('Invalid territory rule '+code)
        lines.append(' '.join(map(str, [source, code, row['parent'], *coords[:4],
                                        row['name'], *coords[4:]])))
    if not lines:
        raise ValueError('Missing territory rules')
    return ('\n'.join(lines)+'\n').encode()


def by_state(rows):
    return {(r['code'], r['start']):r for r in rows}


def split_atlas(atlas, timeline):
    source = by_state(timeline['records'])
    states = []
    for row in atlas['states']:
        base = source[row['code'], row['start']]
        if row['label'][3:5] != base['label'][3:5]:
            raise ValueError('Unmatched state label '+row['code'])
        state = {k:v for k,v in row.items() if k in ('code','start') or v != base.get(k)}
        if 'label' in state:
            state['label'] = row['label'][:3]+row['label'][5:]
        states.append(state)
    return {ATLAS:{k:v for k,v in atlas.items() if k not in ('states','polity')},
            STATES:states}


def join_atlas(read):
    # The point dictionary owns names once the compiler has ingested the timeline.
    timeline = read('省份归属场/province-history.json')
    base = by_state(timeline['records'])
    names = None
    states = []
    for row in read(STATES):
        ref = base[row['code'], row['start']]
        label = ref['label']
        if len(label) == 4:
            if names is None:
                names = read('省份归属场/points.json')['history']['province-history.json']['records']
            pair = names[row['code']+'/'+row['start']]['names']
        else:
            pair = label[3:5]
        pos = row.get('label', label)
        state = {k:row[k] if k in row else ref[k] for k in ('code','start','until','geometry','edges')}
        state['label'] = pos[:3]+pair+pos[-1:]
        states.append(state)
    return dict(read(ATLAS), states=states)


def split_frontiers(claims):
    borders, disputes = [], []
    for slot, row in enumerate(claims['features']):
        if row['kind']=='boundary':
            borders.append(row)
        elif row['kind']=='dispute':
            disputes.append([slot,row])
        else:
            raise ValueError('Unknown frontier kind')
    return {FRONTIERS:dict(claims, features=borders), DISPUTES:disputes}


def join_frontiers(read):
    result = read(FRONTIERS)
    rows = list(result['features'])
    for index, row in read(DISPUTES):
        if not 0 <= index <= len(rows) or row['kind']!='dispute':
            raise ValueError('Invalid dispute slot')
        rows.insert(index,row)
    return dict(result, features=rows)


def attach_history(plan, history, polities):
    """Check the offline projection and retain just one set of shape ranges in slot order."""
    from storage.boundary_field import day
    periods = {p['start']:p for p in plan['periods']}
    if history['recordCount'] != len(history['records']) or history['binSha256'] != plan['inputs']['省份归属场/cache/shapes.bin']:
        raise ValueError('Invalid shape index')
    seen = set()
    for record in history['records']:
        start = day(record['fromDate'])
        owner = polities[record['polityIndex']]['id']
        period = periods[start]
        shape = period['records'][owner]
        if ((start,owner) in seen or period['end'] != day(record['untilDate']) or
                any(record[k] != shape[k] for k in ('byteOffset','byteLength','bounds'))):
            raise ValueError('Mismatched shape '+owner)
        seen.add((start,owner))
    if len(seen) != sum(len(p['records']) for p in plan['periods']):
        raise ValueError('Missing shapes')
    plan['history'] = history
    plan['periods'] = [dict(start=p['start'],end=p['end'],count=len(p['records'])) for p in plan['periods']]


def check_inks(doc, points, meshes):
    """NOMOS-MAP-BLEND-011. Every owner and every dated class has an explicit pigment."""
    owners = doc['owners']
    if doc['version'] != 1 or set(owners) != {row['id'] for row in points['polities']}:
        raise ValueError('Partition owner directory mismatch')
    if doc['aliases'] != {k:v for k,v in (points['aliases'] | points['codes']).items() if k not in owners}:
        raise ValueError('Partition aliases mismatch')
    if set(doc['aliases'].values()) - owners.keys():
        raise ValueError('Unknown partition alias target')
    def pigment(row):
        rgb = row['rgb']
        if len(rgb)!=3 or any(type(c) is not int or not 0<=c<=255 for c in rgb) or not 0<=row['alpha']<=1:
            raise ValueError('Invalid partition pigment')
    pigment(doc['unassigned'])
    for owner, row in owners.items():
        palette = row['palette']
        if row['base'] not in palette or not 0<=row['alpha']<=1 or row.get('legend',{}).keys()-palette.keys():
            raise ValueError('Invalid partition base or legend '+owner)
        for ink in palette.values():
            pigment(ink)
    for mesh in meshes:
        row = owners[mesh['owner']]
        if {s['ink'] for s in mesh['spans']}-row['palette'].keys():
            raise ValueError('Missing dated pigment '+mesh['owner'])


def check_partitions(files, read):
    """The dated triangle spans are the sole source of partition semantics."""
    from base64 import b64decode
    from hashlib import sha256
    from storage.boundary_field import day
    from storage.point_names import COMPOSITION
    from re import fullmatch

    names = {k for k in files if k.startswith('政权分区场/')} - {INKS}
    check_inks(read(INKS), read('政权归属场/points.json'), (read(k) for k in names))
    pins = read(COMPOSITION)['inputs']
    if (PARTITIONS not in names or '政权归属场/records.json' in files or
            {k for k in pins if k.startswith('政权分区场/')} != names):
        raise ValueError('Invalid partition directory')
    count = 0
    for key in sorted(names):
        if not fullmatch(r'政权分区场/polity-subdivision(?:-[A-Z0-9_]+)*\.json',key) or files[key]!=pins[key]:
            raise ValueError('Stale partition '+key)
        mesh = read(key)
        if not mesh['owner'] or not mesh['spans'] or {'palette','legend','baseInk','contactLand','contact','underlay'} & mesh.keys():
            raise ValueError('Invalid partition source '+key)
        raw = b64decode(mesh['vertices'],validate=True)
        offset = 0
        for r in mesh['spans']:
            if (r['first']!=offset or r['count']<=0 or r['count']%3 or not r['ink'] or
                    type(r['priority']) is not int or day(r['start'])>=day(r['until']) or
                    mesh.get('first',r['start'])>r['start'] or r['until']>mesh.get('until',r['until'])):
                raise ValueError('Invalid partition interval or range '+key)
            offset += r['count']
        if offset*8!=len(raw) or sha256(raw).hexdigest()!=mesh['sha256']:
            raise ValueError('Corrupt partition vertices '+key)
        count += len(mesh['spans'])
    return count
