"""NOMOS-MAP-LABEL-004. Incremental AIP1 lettering for dated provincial edits.

A local ink row is identified solely by the JavaScript serialization of the
expanded label, exactly as in provinceTimeline and province-index. The national
table references those local indices independently for both languages. Bind
only periods intersecting a record and only its explicit political point owner.
"""
from bisect import bisect_right
from collections import defaultdict
from contextlib import closing
import gzip
from hashlib import sha256
import json
import subprocess

from storage import admin_imprint as ai


_FIT = """
import {readFileSync} from 'node:fs';
const {geometry,labels,runs}=JSON.parse(readFileSync(0,'utf8'));
const {provinceShape,polityBox,footprintArea}=await import(geometry);
const rows=labels.map(([label,en,zh])=>{
  const shape=provinceShape(label);
  const entries=[en,zh].map(i=>{
    const [,width,height]=runs[i];
    const box=polityBox(shape,width/height);
    if(!box)throw Error('No placement for '+runs[i][0]);
    return [i,box];
  });
  return [JSON.stringify(label),footprintArea(shape),...entries];
});
process.stdout.write(JSON.stringify(rows));
"""


def _label(record):
    x, y, span, rings = record['label']
    en, zh = record['names']
    return x, y, span, en, zh, rings


def _append_rows(root, files, meta, labels):
    if not labels:
        return
    runs = meta['runs']
    indices = {key: i for i, (key, _, _) in enumerate(runs)}
    paths = []
    jobs = []
    with closing(ai.MapFonts(size=96)) as fonts:
        for label in labels:
            job = [label]
            for lang, text in zip(('en', 'zh'), label[3:5], strict=True):
                key = lang + text
                if key not in indices:
                    w, h, path = ai.outline(fonts, key)
                    indices[key] = len(runs)
                    runs.append([key, w, h])
                    paths.append(path)
                job.append(indices[key])
            jobs.append(job)
    geometry = ai.CORE.parent / '2026-051-NomosModules/b-code-共享组件/map/label-geometry.ts'
    request = dict(geometry=geometry.as_uri(), labels=jobs, runs=runs)
    result = subprocess.run(['node', '--input-type=module', '-e', _FIT],
                            input=ai.encode(request), stdout=subprocess.PIPE, check=True)
    rows = json.loads(result.stdout)
    for row, label in zip(rows, labels, strict=True):
        if tuple(json.loads(row[0])) != label:
            raise ValueError('Province label lost precision in JavaScript')
    meta['rows'].extend(rows)
    if not paths:
        return
    key = ai.PROVINCE + '/' + ai.INK
    source = (ai.DATA/key).read_bytes()
    if sha256(source).hexdigest() != files[key] or files[key] != meta['sha256']:
        raise ValueError('Province lettering is not based on the active paths')
    existing = json.loads(gzip.decompress(source))
    if len(existing) + len(paths) != len(runs):
        raise ValueError('Province path/run count mismatch')
    raw = gzip.compress(ai.encode(existing + paths), compresslevel=5, mtime=0)
    with ai.cache.write_space(len(raw)):
        (root/key).write_bytes(raw)
    files[key] = meta['sha256'] = sha256(raw).hexdigest()


def _parents(meta, records, owners, indices):
    # A single parent row may be shared across several periods. The active
    # provincial timeline already filters child rows by their own date.
    ids = {item['pointId']: item['id'] for item in owners}
    periods = meta['periods']
    dates = [day for day, _ in periods]
    rows = meta['rows']
    additions = defaultdict(set)
    for record in records:
        owner = ids[record['owner']]
        child = indices[_label(record)]
        first = max(0, bisect_right(dates, record['start']) - 1)
        for i in range(first, len(periods)):
            day, group = periods[i]
            if day >= record['until']:
                break
            for parent in group:
                if rows[parent][0] == owner:
                    additions[parent].add(child)
    for parent, group in additions.items():
        for children in meta['children'][parent]:
            children.extend(sorted(group.difference(children)))


def imprints(root, files, meta, records, owners):
    """Apply to each imprint independently, after the political row update."""
    national = 'periods' in meta
    if national:
        local = json.loads((ai.DATA/ai.PROVINCE/ai.META).read_bytes())
    else:
        local = meta
    indices = {tuple(json.loads(row[0])): i for i, row in enumerate(local['rows'])}
    additions = []
    for record in records:
        label = _label(record)
        if label not in indices:
            indices[label] = len(indices)
            additions.append(label)
    if national:
        _parents(meta, records, owners, indices)
    else:
        _append_rows(root, files, meta, additions)
