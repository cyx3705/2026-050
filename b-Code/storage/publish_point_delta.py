"""NOMOS-POINT-004. Publish one verified sparse ownership edit session.

Only immutable external point objects and additive SQLite entries are involved.
Existing readers keep their original package offsets throughout activation.
"""
from contextlib import closing
import json
import re
from pathlib import Path
import shutil
import sqlite3
import sys
from uuid import uuid4

from storage import field_store as fs, pack_gc
from storage.field_sources import DATA, POINT_PREFIX, cache
from storage.point_names import COMPOSITION, encode

KEY = POINT_PREFIX + 'point-edits.json'


def head(db):
    return db.execute('SELECT rev FROM active WHERE id=1').fetchone()[0]


def object_bytes(db, root, obj):
    raw = b''.join(fs.chunks(db, root, obj, layer=cache.POINT_LAYER))
    if fs.hash_bytes(raw) != obj:
        raise ValueError('Invalid point object digest')
    return raw


def province_batch(plan, prior, request):
    """Publish one verified, same-owner regrouping over multiple calendar slices."""
    if (not re.fullmatch(r'[a-f0-9-]{36}', request['revision'])
            or any(p['revision'] == request['revision'] for p in prior['periods'])):
        raise ValueError('分组基线已改变')
    blocks = request['blocks']
    periods = request['periods']
    bounds = {p['start']: p['end'] for p in plan['periods']}
    if not blocks or not periods or len({p['start'] for p in periods}) != len(periods):
        raise ValueError('省份分组分期无效')
    used = set()
    for period in periods:
        start = period['start']
        if not period['edits'] or period['revision'] != request['revision']:
            raise ValueError('省份分组版本不一致')
        for edit in period['edits']:
            index = edit['block']
            if (type(index) != int or not 0 <= index < len(blocks) or edit['paint'] != []
                    or type(edit['start']) != int or type(edit['end']) != int
                    or not start <= edit['start'] < edit['end'] <= bounds[start]):
                raise ValueError('省份分组跨越分期')
            used.add(index)
    if len(used) != len(blocks):
        raise ValueError('存在未引用的分组')
    for block in blocks:
        group, = block['groups']
        parent = tuple(group['parent'])
        points = {tuple(p) for p in group['members']}
        old = {tuple(p) for p in block['remove']}
        if (parent not in old or not old <= points or not block['province']
                or len(points) != len(group['members']) or len(old) != len(block['remove'])
                or any(c['after'] != group['group'] or tuple(c['point']) not in points
                       for c in block['province'])
                or any(c['before'] != group['owner'] or c['after'] is not None
                       for c in block['polity'])
                or {tuple(c['point']) for c in block['polity']} != old - {parent}):
            raise ValueError('不得改变地块的政权归属')
    # Keep the complete published order. References in a batch are local
    # to that request, while the stored pool is append-only.
    pool = prior.setdefault('blocks', [])
    offset = len(pool)
    pool.extend(blocks)
    by_start = {p['start']: p for p in prior['periods']}
    for p in periods:
        entry = by_start.setdefault(p['start'], dict(start=p['start'], edits=[]))
        entry['edits'].extend(dict(edit, block=offset+edit['block']) for edit in p['edits'])
        entry['revision'] = p['revision']
    prior['periods'] = sorted(by_start.values(), key=lambda p:p['start'])


def prepare(db, root, request):
    parent = head(db)
    files = dict(db.execute('SELECT path,object FROM files WHERE rev=?', (parent,)))
    if (not files.get(COMPOSITION) or files[COMPOSITION] != request['base']
            or files.get(KEY) != request['previous']):
        raise ValueError('正式点场版本已改变，请重新打开编辑器')
    plan = json.loads(object_bytes(db, root, files[COMPOSITION]))
    if not plan.get('pointUnits') or any(files.get(k) != v for k, v in plan['inputs'].items()):
        raise ValueError('点场与边界版本已改变')
    prior = (json.loads(object_bytes(db, root, files[KEY])) if KEY in files else
             dict(version=1, base=request['base'], periods=[]))
    if prior['version'] != 1 or prior['base'] != request['base']:
        raise ValueError('过期的归属增量')
    if 'sessions' in request:
        append_sessions(plan, prior, request)
    elif 'blocks' in request:
        province_batch(plan, prior, request)
    else:
        append_session(plan, prior, request)
    raw = encode(prior)
    obj = files[KEY] = fs.hash_bytes(raw)
    revision = fs.hash_bytes(json.dumps([fs.GRID, sorted(files.items())], separators=(',', ':')).encode())
    return parent, revision, obj, raw


def align_group_periods(plan, prior):
    """Cut shared province references at the composition's new period boundaries."""
    bounds = {p['start']: p['end'] for p in plan['periods']}
    entries = {}
    for period in prior['periods']:
        for edit in period['edits']:
            start, end = edit['start'], edit['end']
            key = period['start']
            if not key <= start < end or key not in bounds:
                raise ValueError('旧分组分期无效')
            if end > bounds[key] and ('block' not in edit or edit['paint']):
                raise ValueError('选区偏移需要重新核对')
            while key < end:
                if key not in bounds or bounds[key] <= key:
                    raise ValueError('组合场分期有缺口')
                stop = min(bounds[key], end)
                if start < stop:
                    row = entries.setdefault(key, dict(start=key, revision=period['revision'], edits=[]))
                    row['edits'].append(dict(edit, start=max(start, key), end=stop))
                key = bounds[key]
    prior['periods'] = [entries[k] for k in sorted(entries)]


def append_sessions(plan, prior, request):
    """Apply dated point edits to one private manifest, then publish it atomically."""
    revision = request['revision']
    sessions = request['sessions']
    if (set(request) != {'base', 'previous', 'revision', 'sessions'} or not sessions
            or any(p['revision'] == revision for p in prior['periods'])):
        raise ValueError('无效或重复的跨期归属修改')
    align_group_periods(plan, prior)
    available = {p['start'] for p in plan['periods']}
    for session in sessions:
        start = session['start']
        if (type(start) is not int or start not in available or set(session) != {'start', 'edits'}
                or any('block' in edit for edit in session['edits'])):
            raise ValueError('重复或无效的归属分期')
        available.remove(start)
        append_session(plan, prior, dict(session, revision=revision))
    prior['periods'].sort(key=lambda p: p['start'])


def append_session(plan, prior, request):
    start = request['start']
    period = next(p for p in plan['periods'] if p['start'] == start)
    entries = prior['periods']
    entry = next((p for p in entries if p['start'] == start), None)
    if entry is None:
        entry = dict(start=start, edits=[])
        entries.append(entry)
    if (not request['edits'] or not re.fullmatch(r'[a-f0-9-]{36}', request['revision'])
            or entry.get('revision') == request['revision']):
        raise ValueError('没有可发布的修改')
    for edit in request['edits']:
        if (type(edit['start']) != int or type(edit['end']) != int
                or not start <= edit['start'] < edit['end'] <= period['end']
                or not edit['groups'] or not edit['remove']
                or not isinstance(edit['paint'], list)
                or any(type(row['offset']) != int or row['offset'] < 0 or row['offset'] % 72
                       or not row['owner'] for row in edit['paint'])
                or not (edit['province'] or edit['polity'])):
            raise ValueError('无效的点场增量')
    entry['edits'].extend(request['edits'])
    entry['revision'] = request['revision']


def append(db, parent, rev, obj, raw):
    if head(db) != parent:
        raise ValueError('目录库已切换')
    if db.execute('INSERT OR IGNORE INTO objects VALUES(?,?)', (obj, len(raw))).rowcount:
        db.executemany('INSERT INTO pieces VALUES(?,?,?)', (
            (obj, pos, fs.hash_bytes(raw[pos:pos+fs.CHUNK])) for pos in range(0, len(raw), fs.CHUNK)))
    db.execute('INSERT INTO revisions VALUES(?,?,1,?)', (rev, parent, json.dumps(fs.GRID)))
    db.execute('INSERT INTO files SELECT ?,path,object FROM files WHERE rev=? AND path<>? ORDER BY path',
               (rev, parent, KEY))
    db.execute('INSERT INTO files VALUES(?,?,?)', (rev, KEY, obj))
    db.execute('UPDATE active SET rev=? WHERE id=1', (rev,))


def publish(root, request, activate=False):
    root = Path(root).resolve(strict=True)
    fs.check_pack_only(root)
    source = pack_gc.state(root)
    stage = cache.workspace(root) / ('point-edits-' + uuid4().hex)
    with closing(fs.reader(root)) as live:
        if live.execute('PRAGMA journal_mode').fetchone()[0] != 'delete':
            raise ValueError('增量发布需要 DELETE 日志模式的目录库')
        live.execute('BEGIN')
        args = prepare(live, root, request)
        parent, rev, obj, raw = args
        cache.publish_point([raw], obj)
        # A byte-identical catalog copy and the same ordered inserts let
        # promotion verify the live checksum without replacing any open file.
        with cache.write_space(fs.catalog(root).stat().st_size + len(raw) + (32 << 20)):
            stage.mkdir(parents=True)
            shutil.copyfile(fs.catalog(root), fs.catalog(stage))
            with closing(sqlite3.connect(fs.catalog(stage))) as candidate:
                with candidate:
                    append(candidate, *args)
                if (candidate.execute('PRAGMA quick_check').fetchone() != ('ok',)
                        or fs.stored(candidate, KEY) != obj or object_bytes(candidate, stage, obj) != raw):
                    raise ValueError('增量候选校验失败')
                before = dict(live.execute('SELECT path,object FROM files WHERE rev=?', (parent,)))
                after = dict(candidate.execute('SELECT path,object FROM files WHERE rev=?', (rev,)))
                if after != {**before, KEY: obj}:
                    raise ValueError('候选混入无关对象')
    if pack_gc.state(root) != source:
        raise ValueError('编译期间目录库发生变化')
    cache.finish_job(root, stage, parent=parent, rev=rev, source=source, candidate=pack_gc.state(stage))
    if activate:
        report = cache.finished_job(root, stage)
        with closing(sqlite3.connect(fs.catalog(root).as_uri()+'?mode=rw', uri=True)) as live:
            with live:
                live.execute('BEGIN IMMEDIATE')
                if pack_gc.state(root) != report['source'] or pack_gc.state(stage) != report['candidate']:
                    raise ValueError('增量候选已过期')
                append(live, *args)
            try:
                live.execute('BEGIN IMMEDIATE')
                cache.promote_job(root, stage, report)
            except BaseException:
                # Only revert our own head. All pre-existing package bytes,
                # object references and revisions have remained intact.
                with live:
                    if live.execute('UPDATE active SET rev=? WHERE id=1 AND rev=?', (parent, rev)).rowcount:
                        live.execute('DELETE FROM files WHERE rev=?', (rev,))
                        live.execute('DELETE FROM revisions WHERE id=?', (rev,))
                raise
            finally:
                live.rollback()
    return dict(revision=rev, object=obj, activated=activate)


if __name__ == '__main__':
    if sys.argv[1:] not in ([], ['--activate']):
        raise SystemExit('Expected a verified point delta on stdin and optional --activate')
    print(json.dumps(publish(DATA, json.load(sys.stdin), bool(sys.argv[1:]))))
