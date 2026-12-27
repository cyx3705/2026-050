"""DATA-ATLANTIC-004. Separate Florida claims from military reception.
https://www.nps.gov/casa/learn/historyculture/a-change-of-flags.htm
https://ufdcimages.uflib.ufl.edu/UF/00/02/51/22/00007/00007.pdf#page=2
https://encyclopediaofalabama.org/article/robert-farmar/
"""
import numpy as np
import shapely as sh
from north_america.colonies_control import bf, ed, bp, original, POL

PORTS = (
    ('augustine',-81.31,29.89,'1763-07-21',12),
    ('pensacola',-87.22,30.43,'1763-08-06',59),
    ('mobile',-88.06,30.70,'1763-10-20',41),
)
DATES=[p[3] for p in PORTS]
TREATY=bf.day('1763-02-10')
END=bf.day('1775-01-01')


def center(port):
    x,y=np.radians(port[1:3])
    return np.array([x,np.arcsinh(np.tan(y))])*6378137


def retime_points(meta,points):
    info=meta['levelMeta']
    spans=next(s['spans'] for s in info['sources'] if s['id']==477)
    edits=[]
    for key,_,_,date,expected in PORTS:
        n=0
        for code in ('british-'+key,'british-'+key+'-town'):
            i,=[i for i,v in enumerate(spans) if v['code']==code]
            span=spans[i]
            if bf.day(span['start'])!=TREATY or bf.day(span['until'])!=END:
                raise ValueError(('Changed port calendar',code))
            span.update(start=date,evidence='DATA-ATLANTIC-004/'+key)
            for g in info['groups']:
                if g['owner']!=477 or g['source']!=i:continue
                j=g['pointFirst']
                rows=points[j:j+g['pointCount']]
                if not np.all((rows['start']==TREATY)&(rows['end']==END)&(rows['level']*10==span['priority'])):
                    raise ValueError('Stale port control witnesses')
                rows['start']=bf.day(date)
                n+=len(rows)
                edits.append((j,len(rows)))
        if n!=expected:raise ValueError((key,n))
    return edits


def port_rings(grade):
    n,labels,coords=grade
    xy=coords.view('<f4').reshape(-1,2)
    starts=np.r_[0,n.cumsum(dtype=int)[:-1]]
    lo=np.minimum.reduceat(xy,starts,axis=0)
    hi=np.maximum.reduceat(xy,starts,axis=0)
    for port in PORTS:
        z=center(port)
        # There are no other control or settlement sources in these three
        # disjoint windows. Do not select any ring extending outside one.
        hit=(labels>=2)&(np.maximum(lo-z,z-hi)<40000).all(axis=1)
        if not hit.any() or np.any(np.maximum(z-lo[hit],hi[hit]-z)>=40000):
            raise ValueError(('Port control no longer isolated',port[0]))
        yield port,np.flatnonzero(hit),xy,starts


def retime_boundaries(draft):
    w,=[w for w in ed.mg.read(bp.LEVEL)['windows'] if w['owner']=='British Colonial Empire'
        and w['start']==TREATY]
    grade=original(w)[-1]
    jobs=[]
    for port,ids,xy,starts in port_rings(grade):
        lines=[sh.LinearRing(xy[starts[i]:starts[i]+grade[0][i]]) for i in ids]
        perimeter=sh.MultiLineString(lines)
        box=perimeter.buffer(5).bounds
        t=bf.day(port[3])
        parts=[]
        for i,rows in draft.select(TREATY,t,box,2):
            which=np.flatnonzero(ed.window(rows['xy'],box)&(rows['flags']==2)&
                                 (rows['start']==TREATY)&(rows['end']==END))
            if not len(which):continue
            # Both endpoints and the midpoint must belong to the published
            # contour. Keep unrelated, coincident coast and formal roles.
            path=rows['xy'][which].reshape(-1,2,2)
            samples=np.concatenate([path,path.mean(axis=1,keepdims=True)],axis=1)
            dist=sh.distance(sh.points(samples.astype('<f4')),perimeter)
            hit=which[(dist<1.2).all(axis=1)]
            if not len(hit):continue
            r=rows.copy()
            r['start'][hit]=t
            draft.changed[i]=r
            parts.append(rows['xy'][hit])
        cut=ed.coordinates(np.vstack(parts))
        if len(cut)<3:raise ValueError(('Missing port perimeter',port[0]))
        jobs.append((TREATY,t,cut,np.empty((0,4),'<f8'),2))
    draft.sealed=None
    return jobs


def labels_at(grade,day):
    labels=grade[1].copy()
    if TREATY<=day<bf.day(PORTS[-1][3]):
        for port,ids,_,_ in port_rings(grade):
            if day<bf.day(port[3]):labels[ids]=1
    return labels
