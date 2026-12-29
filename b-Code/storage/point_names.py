"""DATA-093. Names are source metadata of the two point fields."""
from hashlib import sha256
import json
from storage.field_sources import logical_keys, POINT_PREFIX

PROVINCE = '省份归属场/points.json'
MEMBERSHIP = '政权归属场/points.json'
DENSITY = '人口密度场/field.json'
COMPOSITION = POINT_PREFIX+'composition.json'
HISTORY_INDEX = '政权归属场/index.json'


def polity_projection(plan):
    """Validate immutable v1 input and use the single field ID for new writes."""
    if plan.get('version') != 1 or plan.get('plan') not in ('polities','pointPolities'):
        raise ValueError('Unknown polity projection')
    current = dict(plan, plan='polities')
    history = plan.get('history', {})
    if history.get('composition') == 'pointPolities':
        current['history'] = dict(history, composition='polities')
    return current


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode()


def history_index(index, plan):
    """The membership index counts projected records, including repeated historical spans."""
    history = plan['history']
    count = len(history['records'])
    if (index['version'] != 2 or index['geometry'] != 'point' or index['regions'] != COMPOSITION
            or type(index['count']) is not int or index['count'] < 0):
        raise ValueError('Invalid polity history index')
    if (type(history['recordCount']) is not int or history['recordCount'] != count
            or any(type(p['count']) is not int or p['count'] < 0 for p in plan['periods'])
            or sum(p['count'] for p in plan['periods']) != count):
        raise ValueError('Inconsistent polity history counts')
    return dict(index, count=count)


def bind_admin(province, density, units):
    # Grid slot 0 is missing. These are statistical units, not topology face IDs.
    if not units or units[0] is not None or any(not (u['id'] and u['name']) for u in units[1:]):
        raise ValueError('Invalid ADM1 names')
    if len({u['id'] for u in units[1:]}) != len(units)-1:
        raise ValueError('Duplicate ADM1 id')
    province['admin1'] = dict(year=density['year'], tiles=sha256(encode(density['sha256'])).hexdigest(),
                              units=units)


def take_labels(points, path, timeline):
    """Keep geometry in its original file. Key labels by source, series, code and start."""
    table = dict(referenceNames=timeline.pop('referenceNames'))
    for series in ('records', 'administrations'):
        if series not in timeline:
            continue
        names = table[series] = {}
        for row in timeline[series]:
            key = row['code'] + '/' + row['start']
            if key in names or len(row['label']) != 6:
                raise ValueError('Invalid province label '+key)
            names[key] = dict(until=row['until'], names=row['label'][3:5])
            del row['label'][3:5]
    points.setdefault('history', {})[path.split('/')[-1]] = table


def bind_owners(points, directory, dated, history):
    if (history.pop('polities') != directory['polities'] or
            history.pop('countryAliases') != directory['aliases'] or
            history.pop('countryCodes') != directory['codes']):
        raise ValueError('Conflicting polity sources')
    owners = points.pop('owners')
    indices = {key:i for i,key in enumerate(owners)}
    rows = directory['polities']
    if owners[0] or len(owners)!=len(rows)+1 or set(owners[1:])!={p['id'] for p in rows}:
        raise ValueError('Unmatched polity ID')
    by_id = {}
    for p in rows:
        p.update(pointId=indices[p['id']], names=[])
        by_id[p['id']] = p
    for prop in sorted(dated,key=lambda r:r['start']):
        names = by_id[prop['owner']]['names']
        label = prop['name']
        if not label or prop['start']>=prop['end'] or names and names[-1]['end']>prop['start']:
            raise ValueError('Invalid name interval '+prop['owner'])
        names.append(dict(start=prop['start'],end=prop['end'],name=label))
    if any(not p['names'] for p in rows):
        raise ValueError('Missing polity names')
    for record in history['records']:
        if 'name' in record:
            row = rows[record['polityIndex']]
            name = record.pop('name')
            if record['fromYear']!=2000 or row.setdefault('modernName',name)!=name:
                raise ValueError('Inconsistent modern name')
    points.update(polities=rows, codes=directory['codes'], aliases=directory['aliases'],
                  territories=history.pop('territories'))
    history['schemaVersion'] = 4


def check_calendar(root):
    """NOMOS-HISTORY-2000-001. Check stored dates independently of advertised coverage."""
    import numpy as np
    from storage.boundary_field import POLITICAL_END, UNTIL_DATE
    from storage.point_migration import point_records

    def read(path):
        return json.loads((root/path).read_bytes())

    boundary = read('边界场/field.json')
    if max(p['end'] for p in boundary['pages']) != POLITICAL_END:
        raise ValueError('Boundary coverage differs from the political calendar')
    for source in (PROVINCE, MEMBERSHIP):
        meta = read(source)
        binary = source.removesuffix('.json')+'.bin'
        from storage.field_store import read_bound
        raw = read_bound(root/binary,meta['sha256'])
        points = point_records(meta,raw)
        if (len(points) != meta['count']
                or meta['boundary'] != dict(edges=boundary['sha256'],exterior=boundary['exterior']['sha256'])
                or int(points['end'].max()) != POLITICAL_END or np.any(points['start'] >= points['end'])):
            raise ValueError('Invalid point calendar or boundary reference '+source)
    for key in read(PROVINCE)['history']:
        timeline = read('省份归属场/'+key)
        if timeline.get('until', '') > UNTIL_DATE or any(
                not r['start'] < r['until'] <= UNTIL_DATE
                for series in ('records','administrations') for r in timeline.get(series, [])):
            raise ValueError('Invalid province timeline '+key)
    for key in ('region-field.json','region-perimeters.json'):
        if any(r['toYear'] > 2000 or r.get('untilDate','') > UNTIL_DATE
               or (r['toYear']==2000 and not r.get('untilDate'))
               for r in read(POINT_PREFIX+key)['chunks']):
            raise ValueError('Invalid administrative calendar '+key)
    plan = polity_projection(read(COMPOSITION))
    index = read(HISTORY_INDEX)
    if index != history_index(index, plan):
        raise ValueError('Stale polity history index')
    if 'pointUnits' in plan:
        from storage.point_units import ROW, WORLD
        for era, lower, upper in [('world', WORLD, POLITICAL_END), ('early', plan['periods'][0]['start'], WORLD)]:
            raw = (root/(POINT_PREFIX+era+'-units.idx')).read_bytes()
            if not raw or any(not lower <= a < b <= upper for a,b,*_ in ROW.iter_unpack(raw)):
                raise ValueError('Out-of-range point unit '+era)
    if any(not r['fromDate'] < r['untilDate'] <= UNTIL_DATE for r in plan['history']['records']):
        raise ValueError('Invalid projected date')


def check_names(read):
    province, membership = read(PROVINCE), read(MEMBERSHIP)
    density, plan = read(DENSITY), polity_projection(read(COMPOSITION))
    pins = logical_keys(plan['inputs'])
    history = plan['history']
    from storage.boundary_field import POLITICAL_END
    if (history['maxYear'] != 2000 or plan['periods'][-1]['end'] != POLITICAL_END
            or any(m['coverage'][1] != POLITICAL_END for m in (membership, province))
            or any(n['end'] > POLITICAL_END for row in membership['polities'] for n in row['names'])):
        raise ValueError('Political calendar must end after 2000-01-01')
    if 'divisions' in density or {'polities','countryCodes','countryAliases','territories'} & history.keys():
        raise ValueError('Name table outside points')
    if history['schemaVersion']!=4 or any('name' in row for row in history['records']):
        raise ValueError('Legacy polity name')
    if (history['recordCount'] != len(history['records']) or
            history['recordCount'] != sum(p['count'] for p in plan['periods']) or
            any('records' in p for p in plan['periods']) or
            history['binSha256'] != pins[POINT_PREFIX+'shapes.bin']):
        raise ValueError('Invalid history projection')
    admin = province['admin1']
    if admin['year']!=density['year'] or admin['tiles']!=sha256(encode(density['sha256'])).hexdigest():
        raise ValueError('Stale ADM1 index')
    for path, table in province['history'].items():
        timeline = read('省份归属场/'+path)
        if 'referenceNames' in timeline:
            raise ValueError('Legacy province names')
        for series in ('records','administrations'):
            for r in timeline.get(series,[]):
                entry = table[series][r['code']+'/'+r['start']]
                if len(r['label'])!=4 or entry['until']!=r['until'] or len(entry['names'])!=2:
                    raise ValueError('Mismatched province name')
    if not province['labels'] or not membership['territoryNames'] or not membership['historicalNames']:
        raise ValueError('Missing bilingual map labels')
    from storage.political_assets import territory_index, TERRITORIES
    if sha256(territory_index(membership)).hexdigest()!=pins[TERRITORIES]:
        raise ValueError('Stale territory index')
    rows = membership['polities']
    if 'owners' in membership or len({p['id'] for p in rows})!=len(rows):
        raise ValueError('Duplicate owner directory')
    for row in rows:
        dates = row['names']
        if not dates or any(not n['name'] or n['start']>=n['end'] or
                            (i and dates[i-1]['end']>n['start']) for i,n in enumerate(dates)):
            raise ValueError('Invalid polity name interval '+row['id'])
    if sorted(p['pointId'] for p in rows)!=list(range(1,len(rows)+1)) or len(rows)!=history['polityCount']:
        raise ValueError('Invalid point dictionary')
    print('Point names:',len(admin['units'])-1,'ADM1,',sum(len(t.get(s,{})) for t in province['history'].values()
          for s in ('records','administrations')),'historical labels,',len(rows),'polities,',
          sum(len(p['names']) for p in rows),'dated names')


def sync_names(db, root, files, before):
    """Normalize archive labels and repin the projection only for metadata edits."""
    from io import BytesIO
    from pathlib import Path
    import tempfile
    from storage import field_store as fs
    from storage.field_sources import stage_root

    if COMPOSITION not in files:
        return
    def read(path, key=None):
        return json.loads(b''.join(fs.chunks(db,root,key or files[path],layer=fs.physical_layer(db,path))))
    def put(path, value):
        with fs.pack_path(root,path.split('/')[0]).open('ab') as pack:
            files[path] = fs.intern(db,pack,BytesIO(encode(value)))

    province = read(PROVINCE)
    changed = False
    for path in before:
        if path.startswith('省份归属场/province-history') and path.endswith('.json'):
            timeline = read(path)
            take_labels(province,path,timeline)
            put(path,timeline)
            changed = True
    if changed:
        put(PROVINCE,province)
    check_names(read)
    plan = polity_projection(read(COMPOSITION))
    plan['inputs'] = logical_keys(plan['inputs'])
    dirty = False
    for path, digest in list(plan['inputs'].items()):
        if digest==files.get(path):
            continue
        if path not in (PROVINCE,MEMBERSHIP):
            raise ValueError('Recompile point composition for '+path)
        old, new = read(path,digest), read(path)
        if path==PROVINCE:
            for item in (old,new):
                item.pop('labels',None)
                item.pop('history',None)
                item.pop('admin1',None)
        else:
            for item in (old,new):
                item['polities'] = [(r['pointId'],r['id']) for r in item['polities']]
                item.pop('aliases',None)
        if old!=new:
            raise ValueError('Point identity changed, recompile point composition')
        plan['inputs'][path] = files[path]
        dirty = True
    if dirty:
        with tempfile.TemporaryDirectory(dir=stage_root(root)) as tmp:
            path = Path(tmp)/'composition.json'
            path.write_bytes(encode(plan))
            obj = fs.ingest(db,root,path,COMPOSITION)
            files[COMPOSITION] = obj
