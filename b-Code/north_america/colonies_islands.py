"""DATA-ATLANTIC-004. Retain Caribbean garrison footprints until actual handover.

Havana (14 Aug 1762 – 6 Jul 1763), Francisco Carrera y Justiz
https://ufdcimages.uflib.ufl.edu/AA/00/05/93/68/00002/introduccionlahi02carr.pdf#page=171
St Lucia (25 Feb 1762 – 15 Jun 1763), BSHG 194, p. 22
https://www.erudit.org/en/journals/bshg/2023-n194-bshg08012/1099598ar.pdf#page=3
Guadeloupe (4 Jul) and Martinique (11 Jul), Notices sur les colonies françaises
https://cnum.cnam.fr/pgi/redir.php?ident=8XA213.1&onglet=c
Marie-Galante (7 Jul), commandant de Joubert's separate account
https://www.marie-galante-terredhistoire.com/histoire-sucriegravere.html
"""
from functools import lru_cache
import numpy as np
import shapely as sh
from storage import boundary_edit as ed, boundary_projection as bp
from storage.field_sources import DATA

day = ed.bf.day
JAN62, JAN63, PARIS = map(day, ('1762-01-01', '1763-01-01', '1763-02-10'))
HAVANA_IN, HAVANA_OUT = map(day, ('1762-08-14', '1763-07-06'))
LUCIA_IN, LUCIA_OUT = map(day, ('1762-02-25', '1763-06-15'))
GUA_OUT, MARIE_OUT, MART_OUT = map(day, ('1763-07-04', '1763-07-07', '1763-07-11'))

# Existing field witness keys, in metres. Never select other islands by proximity.
HAVANA = (-9167732.415192131, 2636225.904834196)
CUBA = (-8427111.776146032, 2340895.1720147864)
LUCIA = (-6785269.562303263, 1582890.7863765052)
BASSE = (-6850934.620913812, 1831572.064489852)
GRANDE = (-6820681.251329064, 1833567.4671873879)
MARIE = (-6825688.410460824, 1790747.5321672475)
MART = (-6797207.151763297, 1656818.6913792123)

# (start, end, inherited owner, corrected owner, source ring's witness)
TRANSFERS = (
    (JAN62, LUCIA_IN, 477, 416, LUCIA),
    (JAN62, HAVANA_IN, 477, 424, HAVANA),
    (JAN63, HAVANA_OUT, 424, 477, HAVANA),
    (PARIS, LUCIA_OUT, 535, 477, LUCIA),
    (PARIS, GUA_OUT, 535, 523, BASSE),
    (PARIS, GUA_OUT, 535, 523, GRANDE),
    (PARIS, MARIE_OUT, 535, 523, MARIE),
    (PARIS, MART_OUT, 535, 525, MART),
)
DATES = sorted({ed.stamp(t) for a,b,*_ in TRANSFERS for t in (a,b)})


def _moves(units):
    # The Spanish witness is continuous. Only its selection polygon changes.
    for a,b,old,new,xy in TRANSFERS:
        for owner,index in ((old,0),(new,1)):
            if owner==424 and not units:
                continue
            yield CUBA if owner==424 else xy, owner, index, a, b
            if units and owner==424:
                yield CUBA, owner, 1-index, a, b


def retime_points(base):
    """Move only the endpoints of the exact dated base witnesses."""
    out=base.copy()
    for xy,owner,index,a,b in _moves(False):
        field=('start','end')[index]
        ids=np.flatnonzero((base['id']==owner)&(base[field]==a))
        i,=ids[np.all(base['xy'][ids]==xy,axis=1)]
        out[field][i]=b
        if out['start'][i]>=out['end'][i]:
            raise ValueError(('Empty island witness',owner,xy))
    return out


def retime_units(rows):
    """Retain offsets of both parent selections and their constituent cells."""
    out=list(rows)
    targets={(xy,owner,index,a,kind):b for xy,owner,index,a,b in _moves(True)
             for kind in (1,2)}
    for i,row in enumerate(out):
        for index in (0,1):
            key=(row[4:6],row[3],index,row[index],row[2])
            if key in targets:
                out[i]=out[i][:index]+(targets.pop(key),)+out[i][index+1:]
        if out[i][:2]!=row[:2] and out[i][0]>=out[i][1]:
            raise ValueError(('Empty island selection',row))
    if targets:
        raise ValueError(('Missing island selections',targets))
    return out


def retime_names(polities):
    out=list(polities)
    for point_id,until in ((523,MARIE_OUT),(525,MART_OUT)):
        i,=(i for i,p in enumerate(out) if p['pointId']==point_id)
        names=list(out[i]['names'])
        j,=(j for j,n in enumerate(names) if n['end']==PARIS)
        names[j]=dict(names[j],end=until)
        out[i]=dict(out[i],names=names)
    return out


@lru_cache(1)
def _rings():
    """Fetch the occupied and unoccupied historical contours unchanged."""
    owners=ed.mg.read('政权归属场/points.json')['polities']
    records=ed.mg.read(bp.PLAN)['history']['records']
    rings={}
    with (DATA/bp.SHAPES).open('rb') as f:
        for owner,stamp,keys in (
            (477,'1762-08-14',(HAVANA,LUCIA)),
            (523,'1763-01-01',(BASSE,GRANDE,MARIE)),
            (525,'1763-01-01',(MART,)),
            (424,'1762-08-14',(CUBA,)),
            (424,'1763-01-01',(CUBA,)),
        ):
            r,=(r for r in records if r['fromDate']<=stamp<r['untilDate']
                and owners[r['polityIndex']]['pointId']==owner)
            f.seek(r['byteOffset'])
            parts=bp.gl.polygons(f.read(r['byteLength']))
            for xy in keys:
                p,=(p for p in parts if sh.contains_xy(p,*xy))
                key=(CUBA,stamp) if xy==CUBA else xy
                rings[key]=p
    return rings


def replacements(day,point_id):
    """Pairs of exact old/new rings. An empty side means removal or insertion."""
    result=[]
    for a,b,old,new,xy in TRANSFERS:
        if not (a<=day<b and point_id in (old,new)):
            continue
        rings=_rings()
        if point_id==424:
            # The full and notched coasts have different source precision.
            # A Boolean subtraction would leave a fringe along the waterfront.
            full=rings[CUBA,'1763-01-01']
            notched=rings[CUBA,'1762-08-14']
            result.append((full,notched) if old==424 else (notched,full))
        else:
            p=rings[xy]
            result.append((p,sh.Polygon()) if point_id==old else (sh.Polygon(),p))
    return result


def retime_boundaries(draft):
    """Retime the existing two-sided Havana chain without inserting coastline."""
    rings=_rings()
    port=rings[HAVANA]
    mainland=rings[CUBA,'1762-08-14']
    box=port.bounds
    pending={}
    parts=[]
    for i,r in draft.select(JAN62,HAVANA_OUT,box):
        ids=np.flatnonzero(ed.window(r['xy'],box)&ed.dated(r,JAN62,HAVANA_OUT,3))
        if not len(ids):
            continue
        # Source edges are doubles, their existing political rings are float32.
        lines=ed.lines(r['xy'][ids].astype('<f4'))
        if not (np.all(sh.covers(port.exterior,lines)&sh.covers(mainland.exterior,lines))
                and np.all((r['start'][ids]==JAN62)&(r['end'][ids]==JAN63)&(r['flags'][ids]==1))):
            raise ValueError('Havana source chain or calendar changed')
        parts.append(r['xy'][ids])
        pending[i]=np.delete(r,ids)
    chain=ed.coordinates(np.vstack(parts))
    merged=sh.line_merge(sh.multilinestrings(ed.lines(chain)))
    if len(chain)!=5 or merged.geom_type!='LineString' or merged.is_closed or not merged.is_simple:
        raise ValueError('Invalid Havana garrison perimeter')
    # An inherited page's date directory may end before the new withdrawal.
    # Use the draft's historical insertion page for the relocated records.
    page=len(draft.pages)
    relocated=np.empty(len(chain),ed.bf.ROLE_RAW)
    relocated['xy'],relocated['start'],relocated['end'],relocated['flags']=chain,HAVANA_IN,HAVANA_OUT,1
    pending[page]=np.concatenate([draft.changed[page],relocated]) if page in draft.changed else relocated
    draft.changed.update(pending)
    draft.sealed=None
    empty=np.empty((0,4),dtype='<f8')
    return [(JAN62,HAVANA_IN,chain,empty,1),(JAN63,HAVANA_OUT,empty,chain,1)]
