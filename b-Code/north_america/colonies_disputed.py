"""DATA-ATLANTIC-005. Keep attested settlements outside the thirteen provinces.

Existing British level rings supply the Mohawk Valley, Augusta, Long Cane
and Newberry settlement bounds. These are estimates of a settlement belt,
not surveyed fort footprints. An outpost does not transfer the entire valley.

* German Flatts and the Oneida Carry
  https://village.herkimer.ny.us/index.php/community/history
  https://www.nps.gov/articles/000/a-timeline-history-of-the-oneida-carry.htm
  https://www.nps.gov/articles/000/1768-boundary-line-treaty-of-fort-stanwix.htm
* Stockades along the Enoree, Broad and Bush from 1759. The Newberry river
  course alone bounds this settlement. No 1785 administration is backdated.
  The 1760/1763 Catawba tract lies further east, on the Catawba itself.
  https://nationalregister.sc.gov/SurveyReports/NewberryCounty2003-2.pdf
  https://www.dncr.nc.gov/blog/2024/01/16/catawba-indian-reservation-l-69
* Augusta and the Long Cane settlements were established before 1763.
  https://www.georgiaencyclopedia.org/articles/counties-cities-neighborhoods/augusta/
  https://nationalregister.sc.gov/mccormick/S10817733008/index.htm
* The 1773-06-01 purchase north of the Ogeechee became Wilkes under
  article IV in 1777. Use the earliest AHCB exterior to approximate this
  purchase within the prior Muscogee area. Heard's survey testimony stops
  at the North Fork of the Broad. The northern reach is a treaty claim,
  not a surveyed occupation line. This proxy never extends to the second
  tract south of the Ogeechee. Preserve existing settlement grades.
  https://tile.loc.gov/storage-services/service/rbc/rbpe/rbpe01/rbpe014/01401200/01401200.pdf
  https://dlg.usg.edu/record/dlg_zlna_tcc240
  https://avalon.law.yale.edu/18th_century/ga02.asp
  https://www.georgiaencyclopedia.org/articles/counties-cities-neighborhoods/elbert-county/
  https://www.georgiaencyclopedia.org/articles/history-archaeology/stephen-heard-1740-1815/
  https://publications.newberry.org/ahcb/pages/United_States.html
"""
from functools import lru_cache
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import shapefile
import shapely as sh

from north_america import colonies_control as cc, colonies_homelands as hm
from north_america.atlantic_frontier import fw
from storage import boundary_field as bf, boundary_projection as bp, boundary_edit as ed

FIRST,LAST,START,END,GB=hm.FIRST,hm.LAST,hm.START,hm.END,hm.GB
PURCHASE=bf.day('1773-06-01')
DATES=sorted({*hm.DATES,ed.stamp(PURCHASE)})
NATIONS={k:hm.NATIONS[k] for k in (425,432,417)}


def catawba_tract(county):
    # The 1763 text confirms an earlier agreement and a survey already
    # begun. Retain AHCB's northern sides traced by the 1772 NC/SC survey.
    # The opposite two corners are an estimate based on the 15-mile side.
    # https://geodeticsurvey.nc.gov/docs/NC_State_Boundary_SHS_Final.pdf#page=14
    # https://ugapress.manifoldapp.org/read/2e1e7af9-b28b-4473-ba36-4b2e315a5ac0/section/20e7913c-d07b-4f61-bfa1-71193c4f65fe
    from pyproj import Geod
    v=sh.get_coordinates(county.boundary)
    i,=np.flatnonzero(np.all(np.abs(v-[-80.782045,34.935790])<1e-5,axis=1))
    east,_,_,north,bank=v[i:i+5]
    geod=Geod(ellps='WGS84')
    bearing,_,_=geod.inv(*north,*bank)
    west,south=[geod.fwd(*p,bearing,15*1609.344)[:2] for p in (north,east)]
    tract=sh.Polygon([*v[i:i+5],west,south])
    # The recorded east side is about 14.7 miles. Preserve its endpoints.
    if not tract.is_valid or abs(abs(geod.geometry_area_perimeter(tract)[0])/4046.8564224-144000)>144000*.025:
        raise ValueError('Catawba survey anchors changed')
    return tract


def atlas():
    from north_america import colonial_america as ca
    with ZipFile(ca.nf.CACHE/ca.AHCB) as z:
        key=next(n[:-4] for n in z.namelist() if n.endswith('.shp'))
        src=shapefile.Reader(encoding='latin1',**{k:BytesIO(z.read(key+'.'+k)) for k in ('dbf','shx','shp')})
        data={}
        for r in src.iterRecords():
            if (r.ID,r.START_N) in (('gas_wilkes',17770207),('scs_newberry',17850312),('ncs_mecklenburg',17630201)):
                region=sh.geometry.shape(src.shape(r.oid).__geo_interface__)
                if r.ID=='ncs_mecklenburg':region=catawba_tract(region)
                data[r.ID]=sh.transform(region,fw,interleaved=False)
        return data['gas_wilkes'],data['scs_newberry'],data['ncs_mecklenburg']


def occupied(grade,g):
    n,labels,packed=grade
    coords=packed.view('<f4').reshape(-1,2)
    starts=np.r_[0,n.cumsum(dtype=int)[:-1]]
    low=np.minimum.reduceat(coords,starts,axis=0)
    high=np.maximum.reduceat(coords,starts,axis=0)
    x,y,r,s=g.bounds
    idx=np.flatnonzero((labels>=2)&(low[:,0]<=r)&(high[:,0]>=x)&(low[:,1]<=s)&(high[:,1]>=y))
    mask=sh.Polygon()
    for j in idx:
        ring=sh.Polygon(coords[starts[j]:starts[j]+n[j]])
        for face in cc.parity_parts(ring,g):
            piece=cc.polygonal(face.intersection(g))
            if piece.area:mask=mask.symmetric_difference(piece)
    return sh.get_parts(mask)


def witness(parts,lon,lat):
    p,=[g for g in parts if sh.contains_xy(g,*fw(lon,lat))]
    return p


def frontiers(data,newberry):
    windows=ed.mg.read(bp.LEVEL)['windows']
    w,=[r for r in windows if r['owner']=='British Colonial Empire' and r['start']<=START<r['end']]
    grade=cc.original(w)[2]
    active={i:occupied(grade,data.ground[t]) for i,t in data.epochs[0][2].items()}
    german=witness(active[425],-75.002882,43.119911)
    augusta=witness(active[432],-81.982818,33.494550)
    cane=witness(active[432],-82.531700,33.957094)
    broad=witness(active[417],-81.483684,34.417161)
    # Keep only the river-bounded Dutch Fork side of the inland grade.
    # The later SC charter already contains the eastern Long Cane bank.
    # Across the Savannah the purchase enters in June 1773.
    from shapely.ops import split
    river=sh.get_coordinates(newberry.exterior)[:4]
    river[-1]=sh.get_coordinates(sh.shortest_line(sh.Point(river[-1]),broad.boundary))[-1]
    belt=witness(sh.get_parts(split(broad,sh.LineString(river))),-81.483684,34.417161)
    if sh.contains_xy(belt,*fw(-80.89,34.91)):raise ValueError('Catawba tract swallowed by blanket settlement')
    late=data.ground[data.epochs[-1][2][432]]
    east=witness(sh.get_parts(cane.difference(late)),-82.531700,33.957094)
    return {425:german,432:sh.union(augusta,east),417:belt}


def trim_retraces(p):
    """Drop sub-micron backtracks at a cut on the incoming edge."""
    def trim(ring):
        v=sh.get_coordinates(ring)[:-1]
        while len(v)>3:
            before,after=np.roll(v,1,axis=0),np.roll(v,-1,axis=0)
            edges=sh.linestrings(np.stack((before,v),axis=1))
            uturn=(sh.distance(sh.points(after),edges)<1e-7)
            uturn|=sh.distance(sh.points(before),np.roll(edges,-1))<1e-7
            if not uturn.any():break
            v=np.delete(v,np.flatnonzero(uturn)[0],axis=0)
        return v
    fixed=sh.Polygon(trim(p.exterior),[trim(r) for r in p.interiors])
    if not fixed.is_valid or fixed.symmetric_difference(p).area>1:
        raise ValueError('Non-trivial settlement mask retrace')
    return fixed


def adjust(data):
    wilkes,newberry,tract=atlas()
    held=frontiers(data,newberry)
    groups={}
    periods=[]
    for a,b,v in data.epochs:
        for x,y in bp.spans({a,b,PURCHASE} if a<PURCHASE<b else {a,b}):
            active={}
            for i,t in v.items():
                g=data.ground[t]
                if i==417:
                    g=g.intersection(tract)
                    if not g.area:continue
                if i!=432 or x<bf.day('1769-07-29'):
                    g=g.difference(held[i])
                if i==432 and x>=PURCHASE:
                    g=g.difference(wilkes)
                parts=sh.get_parts(g)
                g=sh.union_all([trim_retraces(p) for p in parts if p.area>p.length])
                if not g.is_valid or not g.area:raise ValueError(('Invalid restoration',i,ed.stamp(x)))
                token=i,hm.freeze(g)
                groups[token]=g
                active[i]=token
            if periods and periods[-1][2]==active:
                periods[-1]=(periods[-1][0],y,active)
            else:periods.append((x,y,active))
    data.ground,data.epochs=groups,periods
    return data


@lru_cache(1)
def restoration():
    return adjust(hm.Restoration(nations=NATIONS))


def patches(day):
    if not START<=day<END:return []
    return hm.patches_for(restoration(),day)


def transfers():
    return hm.transfers_for(restoration())


def retime_points(base):
    return hm.points_for(restoration(),base)


def grade_junctions(draft,groups):
    """Split control segments first where only a subchain becomes a border."""
    nodes=hm.nodes
    source=nodes.records(groups)
    bounds=nodes.bp_window(source['xy'])
    current=draft.query(START,END,bounds,2)
    current=current[current['flags']==2]
    edges=ed.lines(current['xy'])
    verts=sh.points(source['xy'].reshape(-1,2))
    points,segments=sh.STRtree(edges).query(verts,predicate='dwithin',distance=1e-7)
    pins={}
    for j,k in zip(points,segments):
        q,r=source[j//2],current[k]
        a,b=max(int(q['start']),int(r['start'])),min(int(q['end']),int(r['end']))
        if a>=b or sh.distance(verts[j^1],edges[k])>1e-7:continue
        tip=tuple(q['xy'].reshape(2,2)[j%2])
        if tip in map(tuple,r['xy'].reshape(2,2)):continue
        pins.setdefault((r.tobytes(),a,b),set()).add(tip)
    jobs=[]
    for (key,a,b),tips in pins.items():
        row=np.frombuffer(key,bf.ROLE_RAW)[0]
        prior=row['xy'].reshape(1,4)
        split=nodes.parts(row['xy'],tips)
        match=[]
        for page,rows in draft.select(a,b,nodes.bp_window(prior),2):
            idx=np.flatnonzero(ed.dated(rows,a,b,2)&(rows['xy']==row['xy']).all(axis=1))
            if len(idx):match.append((page,rows,idx))
        (page,rows,idx),=match
        extra=np.empty(len(split),bf.ROLE_RAW)
        extra['xy'],extra['flags'],extra['start'],extra['end']=split,2,a,b
        draft.changed[page]=np.concatenate([ed.remove_roles(rows,np.isin(np.arange(len(rows)),idx),a,b,2),extra])
        jobs.append((a,b,prior,split,2))
    return jobs


def retime_boundaries(draft):
    groups=hm.candidates(restoration(),draft)
    jobs=grade_junctions(draft,groups)
    borders,_=hm.nodes.insert(draft,groups,coastal=False)
    hm.audit_connections(draft,borders)
    return jobs+borders


def retime_units(rows,append):
    return hm.units_for(restoration(),rows,append)
