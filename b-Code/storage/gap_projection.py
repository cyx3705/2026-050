"""DATA-094: replace the modern projection while retaining the earlier atlas."""
from contextlib import closing, ExitStack
from bisect import bisect_right
import json
from pathlib import Path
import shutil
import struct

import numpy as np

from storage.field_sources import logical_files, logical_keys, cache as products
from storage.field_store import DATA, FieldPath, chunks, filehash, physical_layer, reader
from storage.operator_library import operators
from storage.political_regions import encode


def date(day):
    return str(np.datetime64('1970-01-01') + np.timedelta64(int(day), 'D'))


def project(work, owners, *, filter_history=None, line_operator=None):
    """Build release projections from the certified graph and pinned active Data."""
    work = Path(work)
    products.require_workspace(work)
    graph, out = work / 'topology', work / 'release'
    out.mkdir(parents=True, exist_ok=True)
    root = FieldPath(DATA)
    assets = {}
    with closing(reader(root)) as db:
        db.execute('begin')
        files = logical_files(db)

        def read(name):
            return json.loads(b''.join(chunks(db, root, files[name], layer=physical_layer(db, name))))

        def dest(name):
            path = out / name
            path.parent.mkdir(parents=True, exist_ok=True)
            assets[name] = path
            return path

        def save(name, obj):
            dest(name).write_bytes(encode(obj))

        def compact_old(name, spans, *, target=None):
            """Copy only referenced bytes, merging overlapping and repeated spans."""
            ranges = []
            for start, size in sorted(set(spans)):
                if not size:
                    continue
                end = start + size
                if ranges and start <= ranges[-1][1]:
                    ranges[-1][1] = max(ranges[-1][1], end)
                else:
                    ranges.append([start, end])
            offsets, total = [], 0
            for start, end in ranges:
                offsets.append(total)
                total += end - start
            path = dest(name) if target is None else target
            with path.open('wb') as f:
                cursor, i = 0, 0
                for block in chunks(db, root, files[name], layer=physical_layer(db, name)):
                    stop = cursor + len(block)
                    while i < len(ranges) and ranges[i][0] < stop:
                        start, end = ranges[i]
                        lo, hi = max(start, cursor), min(end, stop)
                        if lo < hi:
                            f.write(block[lo-cursor:hi-cursor])
                        if end > stop:
                            break
                        i += 1
                    cursor = stop
                    if i == len(ranges):
                        break
            if path.stat().st_size != total:
                raise ValueError('Invalid source ranges: ' + name)

            def translate(start, size):
                if not size:
                    return 0
                i = bisect_right(ranges, [start, float('inf')]) - 1
                if i < 0 or start + size > ranges[i][1]:
                    raise ValueError('Unmapped source range: ' + name)
                return offsets[i] + start - ranges[i][0]
            return path, translate

        cache = '内点政权场/'
        from storage.point_names import polity_projection
        plan = polity_projection(read(cache + 'composition.json'))
        dates = np.fromfile(graph / 'dates.bin', '<i4')
        if len(dates) < 2 or (np.diff(dates) <= 0).any():
            raise ValueError('Invalid modern calendar')
        cutoff = int(dates[0])
        old_periods = []
        for p in plan['periods']:
            if p['start'] >= cutoff:
                break
            old_periods.append(dict(start=p['start'], end=min(p['end'], cutoff), records={}))
        historical = {date(p['start']):p['records'] for p in old_periods}
        original = read('政权归属场/points.json')['polities']
        for row in plan['history']['records']:
            if row['fromDate'] in historical:
                owner = original[row['polityIndex']]['id']
                historical[row['fromDate']][owner] = {k:row[k] for k in ('bounds','byteOffset','byteLength')}
        if not old_periods or old_periods[-1]['end'] != cutoff:
            raise ValueError('Historical calendar does not meet modern calendar')

        # The line operator also creates shapes and units on the same graph.
        from storage import boundary_arcs as ba
        incidence=ba.Incidence()
        unit_directory = []
        indexes = [[]]
        specs = [('region-field', 'region-segments.bin')]
        with ExitStack() as stack:
            streams = []
            for k, (name, binary) in enumerate(specs):
                old = read(cache + name + '.json')
                for row in old['chunks']:
                    if row['fromDate'] >= date(cutoff):
                        continue
                    if row['untilDate'] > date(cutoff):
                        row = dict(row, untilDate=date(cutoff),
                                   toYear=int(date(cutoff - 1)[:4]))
                    indexes[k].append(row)
                # Each segment consists of four float64 coordinates.
                path, translate = compact_old(cache + binary,
                    ((r['offset'], r['count'] * 32) for r in indexes[k]))
                indexes[k] = [dict(r, offset=translate(r['offset'], r['count'] * 32))
                              for r in indexes[k]]
                streams.append(stack.enter_context(path.open('ab')))
            codes = read('政权归属场/points.json')['codes']
            iso = {owner: code for code, owner in reversed(list(codes.items()))}
            lines = (line_operator(graph,unit_directory=unit_directory,incidence=incidence) if line_operator is not None else
                     operators().vector('jurisdictionLines', graph, unit_directory=unit_directory,incidence=incidence))
            for level, owner, a, b, lod, bounds, xy in lines:
                if not level:continue
                k = 0
                start, end = int(dates[a]), int(dates[b])
                if start < cutoff:
                    raise ValueError('Modern line outside calendar')
                f = streams[k]
                indexes[k].append(dict(iso=iso.get(owners[owner], 'UNK'), level=level,
                    early=False, fromYear=int(date(start)[:4]), toYear=int(date(end-1)[:4]),
                    fromDate=date(start), untilDate=date(end), lod=lod,
                    bounds=bounds, count=len(xy), offset=f.tell()))
                f.write(xy.tobytes())

        for k, (name, binary) in enumerate(specs):
            save(cache + name + '.json', dict(schemaVersion=2, crs='EPSG:3857',
                segments=binary, segmentSha256=filehash(assets[cache + binary]),
                chunks=indexes[k]))

        shapes, translate = compact_old(cache + 'shapes.bin',
            ((r['byteOffset'], r['byteLength']) for p in old_periods for r in p['records'].values()),
            target=work/'prior-shapes.bin' if filter_history else None)
        old_periods = [dict(p, records={owner: dict(r, byteOffset=translate(r['byteOffset'], r['byteLength']))
            for owner, r in p['records'].items()}) for p in old_periods]
        if filter_history:
            source, shapes = shapes, dest(cache+'shapes.bin')
            filter_history(work,old_periods,source,shapes)
        offset = shapes.stat().st_size
        with shapes.open('ab') as dst, (graph / 'shapes.bin').open('rb') as src:
            shutil.copyfileobj(src, dst, 8 << 20)
        records = {int(day): {} for day in dates[:-1]}
        with (graph / 'shapes.bin').open('rb') as src:
            for day, owner, pos, size in np.loadtxt(graph / 'shapes.txt', dtype='i8', ndmin=2):
                src.seek(int(pos))
                bounds = struct.unpack('<4d', src.read(32)) if size else (0, 0, 0, 0)
                records[int(day)][owners[owner]] = dict(bounds=bounds,
                    byteOffset=offset + int(pos), byteLength=int(size))
        periods = old_periods + [dict(start=int(a), end=int(b), records=records[int(a)])
                                 for a, b in zip(dates, dates[1:])]

        # Units are a modern snapshot; their index has no date dimension.
        unit = dest(cache + 'units.bin')
        shutil.copyfile(graph / 'units.bin', unit)
        points = json.loads((out / '政权归属场/points.json').read_bytes())
        iso = {owner: code for code, owner in reversed(list(points['codes'].items()))}
        with dest(cache + 'units.idx').open('w', encoding='ascii') as f:
            for level, owner, pos, size in np.loadtxt(graph / 'units.txt', dtype='i8', ndmin=2):
                if owners[owner] in iso:
                    print(level, iso[owners[owner]], pos, size, file=f)

        history = plan['history']
        idx = {p['id']: i for i, p in enumerate(points['polities'])}
        entries = []
        for p in periods:
            start, end = date(p['start']), date(p['end'])
            for owner, record in p['records'].items():
                a, b, c, d = record['bounds']
                entries.append(dict(polityIndex=idx[owner], area=(c-a)*(d-b),
                    fromDate=start, untilDate=end, fromYear=int(start[:4]),
                    toYear=int(date(p['end']-1)[:4]), **record))
        history.update(records=entries, recordCount=len(entries), polityCount=len(idx),
            maxYear=int(date(int(dates[-1])-1)[:4]),
            binSha256=filehash(shapes),
            changeYears=sorted({int(date(p['start'])[:4]) for p in periods}))
        index = read('政权归属场/index.json')
        index.update(count=len(entries), regions=cache+'composition.json')
        save('政权归属场/index.json', index)
        inputs = logical_keys(plan['inputs'])
        for name in list(inputs):
            path = out / name
            if path.is_file():
                inputs[name] = filehash(path)
        for name, path in assets.items():
            if name.startswith(cache) and name != cache + 'composition.json':
                inputs[name] = filehash(path)
        from storage.political_assets import attach_history
        plan.update(inputs=inputs, periods=periods)
        attach_history(plan, history, points['polities'])
        from storage.point_units import compile_units, MEMBERS
        compile_units(out, graph, plan, unit_directory, plan.get('pointUnits', {}), files, incidence)
        assets[ba.KEY]=out/ba.KEY
        assets.update({k:out/k for k in MEMBERS if (out/k).is_file()})
        save(cache + 'composition.json', plan)
    return assets
