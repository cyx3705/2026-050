"""Prove exact conservation of the previous shell review outside the noded line intervals."""
import argparse
from contextlib import closing
from collections import Counter
from bisect import bisect_left
import numpy as np

from checks.verify_historical_shells import Preview, approvals
from checks.verify_colonies_fragments import Arcs
from north_america.shell_nodes import cuts, jobs, hs, read, DELTA
from north_america.colonies_corrections import (
    DATA, POL, POINTS, EDGES, bp, ed, pub, fs, logical_files, cache, of, boundary_arcs
)
from storage import boundary_links as bl, compile_display as cd


class Noded(Preview):
    def __init__(self,base,files,root):
        super().__init__(base,files)
        self.root=root

    def __truediv__(self,key):
        if key==boundary_arcs.KEY:
            return Arcs(self.root,self.files)
        return super().__truediv__(key)


def catalog(name):
    with closing(fs.reader(hs.job(name))) as db:
        files=logical_files(db)
        if db.execute('PRAGMA quick_check').fetchone()!=('ok',) or pub.head(db)!=pub.revision(files):
            raise ValueError('Bad candidate')
        inputs,_,path=cd.display_revision(db,cd.LINKS)
        cd.check_manifest(path,inputs)
        return files,path


def data(target,entry):
    origin,pos,n,_=entry
    directory=target if origin==bl.ZERO else cache.asset('display.tiles',cd.LINKS,origin.decode())
    with (directory/'links.bin').open('rb') as f:
        f.seek(pos)
        return f.read(n)


def project(draft,j,target,entry):
    xy,_,_,_=ed.bf.verify_page(draft.blob(j),draft.pages[j],roles=True)
    cells=[]
    for l,h,tags in bl.runs(target,entry):
        cells.extend([tuple(tags)]*(h-l))
    if len(cells)!=len(xy):raise ValueError('Missing rows')
    return dict(zip(map(bytes,xy),cells,strict=True))


def compare(draft,after,before,target,dates,national,items):
    sa,ca,ia,old,ta=bl.directory(before)
    sb,cb,ib,new,tb=bl.directory(target)
    if (sa,ca,ta)!=(sb,cb,tb) or not np.array_equal(ia,ib):
        raise ValueError('Changed adjacency')
    cuts={row['page'] for row in items}
    if len(old)!=len(draft.pages) or len(new)!=len(after.pages):raise ValueError('Page count')
    if len(new)!=len(old)+len({row['start']>=bp.pu.WORLD for row in items if row['parts']}):
        raise ValueError('Unexpected extra pages')
    print('Verified dates',len(dates)-1,flush=True)
    extras={}
    for j in range(len(old),len(new)):
        extras.update(project(after,j,target,new[j]))
    failures=[]
    keep=0
    for d in items:
        span=(1<<bisect_left(dates,d['end']))-(1<<bisect_left(dates,d['start']))
        if d['start'] not in dates or d['end'] not in dates:raise ValueError('Missing split date')
        for xy,show in zip(d['parts'],d['keep'],strict=True):
            slots=extras.pop(np.asarray(xy,'<f8').tobytes())
            seen=0
            for i in slots:seen|=national[i]
            if seen&span!=(span if show else 0):
                failures.append((d['page'],d['index'],xy,show,list(bl.intervals(seen&span,dates))[:4]))
            keep+=show
    if extras or failures:raise ValueError(('Unverified child line',len(extras),failures))
    print('Verified retained contacts',keep,flush=True)
    for j,entry in enumerate(old):
        if j not in cuts:
            if draft.pages[j]['sha256']!=after.pages[j]['sha256'] or data(before,entry)!=data(target,new[j]):
                raise ValueError(('Other page changed',j))
        else:
            prior=project(draft,j,before,entry)
            current=project(after,j,target,new[j])
            if any(prior.get(k)!=v for k,v in current.items()):
                raise ValueError(('Existing line changed',j))
            allowed={np.asarray(d['old'],'<f8').tobytes() for d in items if d['page']==j}
            if (prior.keys()-current.keys())-allowed:raise ValueError('Unexpected source loss')
    return keep


def verify(review,source,first,folder,candidate,revision):
    with closing(fs.reader(pub.LIVE)) as db:
        parent,base=pub.head(db),logical_files(db)
    initial,old=catalog(first)
    files,target=catalog(candidate)
    original=hs.job(source)
    root=hs.job(folder)
    proof=read(original/'requires-noding.json')
    report=read(root/'verified-source.json')
    if (proof['revision']!=pub.revision(initial) or report['original']!=proof['revision']
            or proof['review']!=report['review'] or parent!=report['parent'] or proof['parent']!=parent
            or files[EDGES]!=report['source'] or pub.revision(files)!=revision):
        raise ValueError('Candidate expired')
    folder=hs.job(review)
    items=cuts(folder,original)
    evidence=read(original/'line-proof.json')
    if ({(r['page'],r['index']):r for r in evidence}!=approvals(folder)
            or items!=report['cuts'] or len(items)!=proof['requireNoding']):
        raise ValueError('Changed decisions')
    draft=ed.active()
    after=ed.Draft.staged(root/'边界场',draft)
    if after.meta['sha256']!=files[EDGES]:raise ValueError('Wrong edges')
    bp.verify_source(draft,after,jobs(items))
    for key in (POINTS,'省份归属场/points.bin','边界场/exterior.bin',bp.SHAPES,bp.INDEX,
                bp.UNITS,bp.ROWS,bp.P+'units.bin',bp.P+'world-units.idx',bp.P+'world-units.bin',
                bp.ADMIN,bp.SEG):
        if initial[key]!=files[key]:raise ValueError(('Unrelated change',key))
    for key in (POL+'.json','省份归属场/points.json'):
        data=read(root/key)
        oldmeta=read(original/key)
        oldmeta['boundary']['edges']=files[EDGES]
        if data!=oldmeta or fs.filehash(root/key)!=files[key]:raise ValueError('Point binding')
    for key in (bp.LEVEL,bp.PLAN,DELTA):
        a=read(cache.point_object(initial[key]))
        b=read(cache.point_object(files[key]))
        if key==bp.LEVEL:
            a['edges']=files[EDGES]
        elif key==DELTA:
            a['base']=files[bp.PLAN]
        else:
            a['inputs']={k:files[k] for k in a['inputs']}
            a['boundaryUpdate'].update(source=files[EDGES],windows=report['edits'])
        if a!=b:raise ValueError(('Unexpected composition change',key))
    dates,national,_,_=bl.calendars(Noded(base,files,root),target,files,
                                    cuts=bl.source_dates(DATA,draft,base))
    count=compare(draft,after,old,target,dates,national,items)
    if hs.snapshot()['parent']!=parent:raise ValueError('Parent changed')
    result=dict(proof,revision=revision,first=proof['revision'],retained=count,
                intervals=len(dates)-1,segments=after.meta['count'])
    (root/'verified-shells.json').write_bytes(bp.encode(result))
    print('Verified',result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('review','source','first','folder','candidate','revision'):parser.add_argument(key)
    with cache.job_lease('boundary-local'):
        verify(**vars(parser.parse_args()))
