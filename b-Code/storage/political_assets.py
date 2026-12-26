"""Partition the historical compiler output by its owning input field."""

ATLAS = '事件场/north-america-history.json'
STATES = '省份归属场/north-america-states.json'
PARTITIONS = '政权分区场/polity-subdivision.json'
INKS = '政权归属场/inks.json'
FRONTIERS = '边界场/westward-frontiers.json'
DISPUTES = '事件场/westward-disputes.json'
TERRITORIES = '内点政权场/overseas.tsv'
FOOTPRINTS = '内点政权场/history-footprints.json'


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
    if history['recordCount'] != len(history['records']) or history['binSha256'] != plan['inputs']['内点政权场/shapes.bin']:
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


def shared_inks(doc):
    """DATA-069A. Expand each palette from one owner, retaining the v1 reader layout."""
    from datetime import date
    from math import isfinite
    owners = doc['owners']
    updates = {}
    cutoffs = {}
    for source, group in doc.get('sharedPalettes', {}).items():
        members = group['members']
        if source not in members or group.get('remap', {}).keys() - members.keys():
            raise ValueError('Invalid palette group '+source)
        master = owners[source]
        legend = master['legend']
        colors = {ink: master['palette'][ink] for ink in legend}
        if len({tuple(v['rgb']) for v in colors.values()}) != len(colors):
            raise ValueError('Indistinguishable palette levels '+source)
        for owner, base in members.items():
            if owner not in owners or owner in updates or base not in colors:
                raise ValueError('Invalid shared palette member '+owner)
            aliases = group.get('remap', {}).get(owner, {})
            if colors.keys() & aliases.keys() or set(aliases.values()) - colors.keys():
                raise ValueError('Invalid partition level mapping '+owner)
            palette = colors | {k:colors[v] for k,v in aliases.items()}
            updates[owner] = dict(base=base, alpha=colors[base]['alpha'], palette=palette, legend=legend)
        for period in group.get('periods', []):
            owner = period['owner']
            start, until = date.fromisoformat(period['start']), date.fromisoformat(period['until'])
            if (owner not in owners or period['ink'] not in colors or start >= until or
                    start < cutoffs.get(owner, date.min)):
                raise ValueError('Invalid or overlapping palette interval '+owner)
            cutoffs[owner] = until
            if 'windows' in period:
                if not period['windows']:
                    raise ValueError('Missing palette window '+owner)
                for box in period['windows']:
                    if (len(box) != 4 or not all(map(isfinite, box)) or
                            not (box[0] < box[2] and box[1] < box[3])):
                        raise ValueError('Invalid palette window '+owner)
    if updates.keys() & cutoffs.keys():
        raise ValueError('Both permanent and dated palette bindings')
    return updates


def check_inks(doc, points, raw):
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
    for owner, expected in shared_inks(doc).items():
        if owners[owner] != expected:
            raise ValueError('Divergent shared palette '+owner)
    for owner, row in owners.items():
        palette = row['palette']
        if row['base'] not in palette or not 0<=row['alpha']<=1 or row.get('legend',{}).keys()-palette.keys():
            raise ValueError('Invalid partition base or legend '+owner)
        for ink in palette.values():
            pigment(ink)
    import numpy as np
    from storage.point_migration import point_records
    rows=point_records(points,raw)
    directory={r['pointId']:r['id'] for r in points['polities']}
    for key in np.unique(rows['id'].astype('uint64')*65536+rows['level']):
        pid,index=divmod(int(key),65536)
        owner=directory[pid]
        if index and points['levels'][index] not in owners[owner]['palette']:
            raise ValueError('Missing dated pigment '+owner)


def check_levels(files, read, path):
    """Validate the membership points and their single shared face index."""
    from storage.field_store import read_bound
    from storage.point_names import COMPOSITION
    from storage.ownership_faces import HEADER, validate_header
    meta=read('政权归属场/points.json')
    raw=read_bound(path,meta['sha256'])
    if meta['version']!=2 or files['政权归属场/points.bin']!=meta['sha256']:
        raise ValueError('Stale membership')
    check_inks(read(INKS),meta,raw)
    validate_header(read(HEADER),files,read(COMPOSITION),meta)
    return meta['count']-meta['baseCount']
