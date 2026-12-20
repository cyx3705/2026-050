"""DATA-070. Selected historical spheres of influence, 1590–1774.

The ethnic reference is only a cartographic starting point. Occupation windows,
relocations, river valleys and colonial exclusions are separate inputs. A blank
is unknown or shared space. Neither a transfer of title nor a census of peoples.
"""
from collections import defaultdict
import json

import numpy as np
import shapely as sh
from shapely.geometry import shape
from history.historical_hre import iter_shape_parts
from north_america.historical_na_union import PROJECT, window
from north_america.colonial_relief import post, obsolete
from north_america.new_france import area, day, land_mask, watershed, continental_land
from north_america.historical_na_homelands import SOURCE_URL

FIRST, LAST = '1590-01-01', '1775-01-01'
LEAGUE = 'Haudenosaunee'
SOURCES = dict(
    reference=SOURCE_URL,
    wendat='https://www.loc.gov/item/00558584/',
    ontario='https://mncfn.ca/treaty-lands-territory/',
    north='https://www.historymuseum.ca/virtual-museum-of-new-france/population/pays-den-haut-and-louisiana/',
    ohio='https://www.nps.gov/teachers/classrooms/french-and-indian-war-unit-1-who-were-the-people-involved.htm',
    stanwix='https://www.nps.gov/articles/000/1768-boundary-line-treaty-of-fort-stanwix.htm',
    mitchell='https://www.loc.gov/resource/g3300.np000009/',
    natchez='https://www.nps.gov/articles/natchez.htm',
    plains='https://www.nps.gov/fous/learn/historyculture/tribes.htm',
    quapaw='https://www.okhistory.org/publications/enc/entry?entry=QU003',
    illinois='https://www.historyillinois.org/historical-markers/pimiteoui',
)


def reference_voids(source):
    """Locate the three connected omissions in the archival reference itself."""
    bounds=sh.box(-95,39,-74,51)
    faces=[shape(row['geometry']) for row in source.values()]
    coverage=sh.union_all([p.intersection(bounds) for p in faces if p.intersects(bounds)],
                          grid_size=.00001)
    holes=[p for p in sh.get_parts(bounds.difference(coverage))
           if not p.intersects(bounds.boundary)]
    result=[]
    for xy in [(-87,43),(-81,42),(-77.8,43.7)]:
        gap,=[p for p in holes if p.contains(sh.Point(*xy))]
        result.append(sh.transform(gap,PROJECT,interleaved=False))
    return result


def bridge_void(gap,neighbors):
    """Partition the archival omission, including unassigned sides.

    A missing opposite jurisdiction must still take part in the distance
    comparison. Neither islands nor the display water layer define the axis.
    """
    if not neighbors:
        return {}
    rim=gap.exterior.simplify(700).segmentize(2500)
    xy=sh.get_coordinates(rim)
    _,first=np.unique(xy,axis=0,return_index=True)
    points=xy[np.sort(first)]
    # Where contemporary estimates overlap, use the same precedence as
    # regionalize(). Nearest-only ties otherwise alternate at every sample.
    index=sh.STRtree(list(neighbors.values()))
    rows,cols=index.query(sh.points(points),predicate='dwithin',distance=3000)
    nearest=np.full(len(points),len(neighbors),dtype=int)
    np.minimum.at(nearest,rows,cols)
    owners=np.array([*neighbors,-1])[nearest]
    # Use the modal shoreline run over a short cyclic window. An isolated
    # vertex must not project a narrow tooth all the way to the median.
    labels=np.unique(owners)
    votes=np.stack([sum(np.roll(owners==i,j).astype(int) for j in range(-4,5))
                    for i in labels])
    owners=labels[np.argmax(votes,axis=0)]
    tiles=sh.get_parts(sh.voronoi_polygons(sh.multipoints(points),extend_to=gap.envelope,ordered=True))
    # Exactly symmetric sites can leave a zero-area spoke in a cell.
    # Keep the site index while dropping the non-polygonal component.
    for j in np.flatnonzero(sh.get_type_id(tiles)!=3):
        tiles[j]=area(tiles[j])
    ids=np.unique(owners)
    if sh.coverage_is_valid(tiles):
        parts=[sh.coverage_union_all(tiles[owners==i]) for i in ids]
    else:
        parts=[sh.union_all(tiles[owners==i],grid_size=.01) for i in ids]
    shapes=sh.coverage_simplify(parts,1200,simplify_boundary=False)
    return {int(i):p for i,p in zip(ids,shapes) if i>=0}


def enclosed_slivers(focus,covered,grid=None):
    for p in sh.get_parts(sh.difference(focus,covered,grid_size=grid)):
        if p.is_empty or p.area>2e8 or p.intersects(focus.boundary):
            continue
        if p.area<=1e6 or p.buffer(-2000).is_empty:
            yield p


SEAM_BOUNDS=(-94,37,-74,50.5)


def seam_ocean():
    # Some enclosed voids along this study window are small tidal bays.
    # Restore only the sea in the seam-repair window, using atlas precision.
    from history.historical_global_counties import native_float, valid_polygons
    focus=window(*SEAM_BOUNDS)
    water=focus.difference(land_mask(SEAM_BOUNDS))
    # Barrier beaches split tidal inlets from the outer ring. Keep the
    # coastal components within one projected kilometre of an open bay,
    # leaving all inland seam closures outside this strip intact.
    parts=sh.get_parts(water)
    exterior=sh.union_all(parts[sh.intersects(parts,focus.boundary)])
    sea=sh.union_all(parts[sh.dwithin(parts,exterior,1000)])
    sea=valid_polygons(sh.transform(sea,native_float,interleaved=False))
    sh.prepare(sea)
    return sea


def restore_bays(g,sea):
    from history.historical_global_counties import native_float, valid_polygons
    if not sea.intersects(g):
        return g
    native=valid_polygons(sh.transform(g,native_float,interleaved=False))
    if not sea.relate_pattern(native,'T********'):
        return g
    return valid_polygons(sh.transform(native.difference(sea),native_float,interleaved=False))


def close_seams(units,source):
    # Keep ordinary open space and large unknown territories intact. Only the
    # known voids and small enclosed slivers in the regional fabric may close.
    focus=window(*SEAM_BOUNDS)
    inside={i:area(sh.clip_by_rect(p,*focus.bounds)) for i,(_,_,_,_,p,_) in enumerate(units)
            if p.intersects(focus)}
    voids=reference_voids(source)
    dates=sorted({d for i in inside for d in units[i][2:4]})
    runs=defaultdict(list)
    cache={}
    for start,end in zip(dates,dates[1:]):
        active={i:p for i,p in inside.items() if units[i][2]<=start<units[i][3]}
        extra=defaultdict(list)
        for k,gap in enumerate(voids):
            near={i:p for i,p in active.items() if p.dwithin(gap,10000)}
            key=k,tuple(near)
            if key not in cache:
                # A generalized source can already extend into the void.
                # Existing territory takes precedence over any interpolation.
                missing=area(sh.difference(gap,sh.union_all(list(near.values()),grid_size=.01),grid_size=.01))
                partition=bridge_void(gap,near)
                cache[key]={i:area(sh.intersection(missing,p,grid_size=.01))
                            for i,p in partition.items()} if not missing.is_empty else {}
            for i,p in cache[key].items():
                if not p.is_empty:
                    extra[i].append(p)
        pieces={i:area(sh.union_all([p,*extra[i]],grid_size=.01)) for i,p in active.items()}
        covered=sh.union_all(list(pieces.values()),grid_size=.01)
        for g in enclosed_slivers(focus,covered,grid=.01):
            adjacent=[i for i,p in pieces.items() if p.dwithin(g,.02)]
            if adjacent:
                owner=max(adjacent,key=lambda i:pieces[i].boundary.intersection(g.boundary).length)
                extra[owner].append(g)
        for i in active:
            p=units[i][4]
            g=area(sh.union_all([p,*extra[i]],grid_size=.01)) if extra[i] else p
            if runs[i] and runs[i][-1][1]==start and runs[i][-1][2].equals(g):
                runs[i][-1][1]=end
            else:
                runs[i].append([start,end,g])
    return [(name,zh,start,end,g,ref) for i,(name,zh,a,b,p,ref) in enumerate(units)
            for start,end,g in runs.get(i,[(a,b,p)])]


def coastal_footprint(p,coast,name):
    # Only close small pockets bounded by this source and the actual coast.
    # Disconnected islands, inland holes and open frontiers are not evidence.
    frame=sh.box(*p.bounds).buffer(20000).envelope
    land=area(sh.clip_by_rect(coast,*frame.bounds))
    body=area(sh.intersection(p,land,grid_size=.01))
    if land.covers(p):
        return body
    rim=land.boundary
    sh.prepare(rim)
    extra=[]
    # Intersections insert new vertices on the source edges. Measure contact
    # on the same centimetre grid used for the eventual common boundary.
    for piece in sh.get_parts(land.difference(p)):
        if piece.area>120e6 or frame.boundary.intersects(piece) or not rim.intersects(piece):
            continue
        if sh.intersection(piece.boundary,p.boundary,grid_size=.01).length<=0:
            continue
        if piece.buffer(-2000).is_empty:
            extra.append(piece)
    if name=='Innu':
        # The Seven Islands reference terminates at the mainland. Include
        # the detached archipelago as complete components of the same coast.
        bay=window(-66.45,50.07,-66.22,50.20)
        extra.extend(piece for piece in sh.get_parts(land) if bay.covers(piece))
    return area(sh.union_all([body,*extra],grid_size=.01)) if extra else body


def periods(active,relief):
    # Read the archived DATA-028 vector reference. Do not activate its
    # multi-century envelope or ingest the surrender/treaty overlays here.
    raw=json.loads((active/'政权属性场/north-america-history.json').read_bytes())
    source={r['name']:r for r in raw['features'] if r['kind']=='homeland'}
    def group(*names):
        assert all(source[n]['source']==SOURCE_URL for n in names)
        return area(sh.union_all([shape(source[n]['geometry']) for n in names],grid_size=.00001))
    def zone(*xy):
        return sh.Polygon(xy)
    def union(*parts):
        return area(sh.union_all(parts,grid_size=.00001))
    def projected(g):
        return sh.transform(g,PROJECT,interleaved=False)
    coast=land_mask((-122,23,-50,66))
    basin=watershed
    units=[]
    def add(name,zh,g,first=1590,end=LAST,ref='mitchell'):
        # The ordering below resolves only overlapping cartographic estimates.
        # Always yield to higher-resolution village/river evidence.
        assert ref in SOURCES
        source=area(g)
        if name=='Miami' or (ref=='ohio' and name in ('Shawnee','Lenape','Mingo')):
            p=projected(source)
        else:
            p=relief.refine(projected(source.simplify(.004)))
        if name=='Miami':
            # The Driver outline and the Wabash drainage areas enclose
            # artificial pockets along their join. Close only these shells,
            # before the dated atlas/fort exclusions.
            p=area(sh.union_all([sh.Polygon(q.exterior) for q in sh.get_parts(p)]))
        # The host matches whole edges using the final atlas float32
        # positions. Never round one side of a border to integer metres.
        p=coastal_footprint(p,coast,name)
        assert not p.is_empty,name
        units.append((name,zh,day(first),day(end),p,ref))

    # NY: a confederacy footprint built from its constituent nations. Do not
    # perpetuate the coarse atlas trapezoid across the lakes or the Ohio valley.
    five=group('Seneca','Cayuga','Onondaga','Oneida','Mohawk')
    # Reach across the narrow gap along the Niagara approach. The former
    # straight chord repeatedly fell short of the archival southern rim.
    # The overlap ends well south of the medial partition and prevents
    # slivers of the opposite jurisdiction surviving along the near shore.
    west=zone((-79.105,43.338),(-78.9,42.92),(-79.42,42.43),(-79.19,42.04),
              (-78.84,41.84),(-78.26,41.94),(-77.72,42.23),(-77.65,43.48),
              (-78.28,43.465),(-78.74,43.426))
    neutral=group('Neutral')
    add(LEAGUE,'豪德诺索尼联盟',five,end=1656,ref='ontario')
    add(LEAGUE,'豪德诺索尼联盟',union(five,west),1656,'1768-11-05','stanwix')
    # Approximate the eastern extent at the Oneida Carry, retaining the
    # Mohawk valley towns. No surrender is inferred for the Ohio peoples.
    cut=zone((-75.65,42.12),(-75.56,42.82),(-75.44,43.19),(-74.57,43.14),
             (-74.04,43.36),(-73.85,41.98))
    add(LEAGUE,'豪德诺索尼联盟',union(five,west).difference(cut),'1768-11-05',ref='stanwix')

    # Georgian Bay, Detroit and Lake Ontario. The broad Huron reference
    # includes the later Laurentian dispersal. Keep it out of early Huronia.
    huronia=group('Huron').intersection(zone((-81,44.1),(-79.71,43.55),(-78.86,44.32),
                     (-78.93,45.34),(-80.7,45.56)))
    add('Wendat','温达特',huronia,end=1649,ref='wendat')
    add('Tionontati','提奥农塔蒂',group('Tobacco'),end=1650,ref='wendat')
    add('Attawandaron','中立联盟',neutral,end=1651,ref='ontario')
    add('Erie','伊利',group('Erie'),end=1656,ref='ontario')
    add('Mississaugas','密西沙加',union(neutral,huronia,group('Huron').intersection(
        zone((-80.0,44.8),(-80.23,43.92),(-80.03,43.24),(-79.48,43.30),
             (-79.11,43.58),(-77.53,43.64),(-76.0,44.15),
             (-76.4,44.68),(-77.28,44.83),(-78.56,45.17)))),1700,ref='ontario')
    add('Wyandot','怀安多特',zone((-83.69,42.34),(-83.19,42.59),(-82.76,42.31),
        (-82.49,41.37),(-82.76,40.94),(-83.34,40.85),(-83.59,41.28),(-83.32,41.95)),1740,ref='ohio')

    # The upper Ohio was contested. Represent the populated tributaries,
    # leaving the shared hunting grounds between them unassigned.
    add('Lenape','莱纳佩',group('Delaware','Munsee'),end=1737,ref='ohio')
    add('Lenape','莱纳佩',basin(742694),1740,ref='ohio')
    add('Mingo','明戈',basin(742696),1740,ref='ohio')
    add('Shawnee','肖尼',group('Shawnee'),end=1690,ref='ohio')
    add('Shawnee','肖尼',basin(742676,742678),1730,ref='ohio')
    add('Miami','迈阿密',area(group('Miami').union(basin(742669,742668,742664))),1700,ref='north')
    add('Susquehannock','萨斯奎汉诺克',group('Susquehanna'),end=1675)
    add('Powhatan','波瓦坦联盟',group('Powhatan'),1607,1646)
    add('Tuscarora','塔斯卡罗拉',group('Tuscarora'),end=1713)
    add('Pequot','佩科特',group('Pequot'),end=1637)
    add('Wampanoag','万帕诺亚格',group('Wampanoag'),end=1676)
    add('Natchez','纳奇兹',group('Natchez'),end=1731,ref='natchez')
    add('Timucua','蒂穆夸',group('Timucua'),end=1704)
    add('Illinois Confederation','伊利诺伊联盟',group('Illinois'),ref='illinois')
    add('Quapaw','夸保',group('Quapaw'),ref='quapaw')
    add('Muscogee','穆斯科吉',group('Creek','Hichiti','Alabama','Koasati'),1650)
    add('Innu','因努',group('Chicoutimi','Tadousac','Escoumains','Bersimis','Godbout',
        'St Marguerite','Seven Islands','Moisie','Mingan','Nataskwan','Musquarro','Lake St John'),ref='north')
    add('Cree','克里',group('Cree','Winisk','Atawapiskat','Albany','Moose','Eastmain',
        'Rupert House','Waswanipi','Mistassini','Ft George','Nemiskari','Neoskweskari'),ref='north')
    # Regional continuity at this scale only. Use narrower intervals for
    # relocations. Do not back-project nineteenth-century Plains migrations.
    for en,zh,key,start in [
        ('Odawa','奥达瓦','Ottawa',1590),('Algonquin','阿尔冈昆','Algonquin',1590),
        ('Atikamekw','阿提卡梅克','Tete de Boule Cree',1590),
        ('Abitibi','阿比蒂比','Abitibi',1590),('Wolastoqiyik','沃拉斯托基','Malecite',1590),
        ('Mi’kmaq','米克马克','Micmac',1590),('Beothuk','贝奥图克','Beothuk',1590),
        ('Penobscot','佩诺布斯科特','Penobscot',1590),('Abenaki','阿贝纳基','Wawenock',1590),
        ('Menominee','梅诺米尼','Menomini',1590),('Ho-Chunk','霍-琼克','Winnebago',1590),
        ('Potawatomi','波塔瓦托米','Potawatomi',1590),('Meskwaki','梅斯克瓦基','Fox',1650),
        ('Sauk','索克','Sauk',1650),('Kickapoo','基卡普','Kickapoo',1650),
        ('Dakota','达科他','Santee Dakota',1590),
        ('Cherokee','切罗基','Cherokee',1590),('Chickasaw','奇克索','Chickasaw',1590),
        ('Choctaw','乔克托','Choctaw',1590),('Catawba','卡托巴','Catawba',1650),
        ('Caddo','卡多','Caddo',1590),('Hasinai','哈西奈','Hasinai',1590),
        ('Tunica','图尼卡','Tunica',1590),('Chitimacha','奇蒂马查','Chitimacha',1590),
        ('Osage','奥塞奇','Osage',1650),('Missouria','密苏里','Missouri',1650),
        ('Ioway','艾奥瓦','Iowa',1650),('Otoe','奥托','Oto',1700),('Kansa','堪萨','Kansa',1700),
        ('Pawnee','波尼','Pawnee',1650),('Mandan','曼丹','Mandan',1650),
        ('Hidatsa','希达察','Hidatsa',1650),('Arikara','阿里卡拉','Arikara',1700),
        ('Assiniboine','阿西尼博因','Assiniboin',1700),('Dene Suline','奇佩维安','Chipewyan',1590),
    ]:
        geom=group(key)
        ref='plains' if geom.centroid.x < -94 else 'north' if geom.centroid.y>43 else 'mitchell'
        add(en,zh,geom,start,ref=ref)
    ojibwa=group('Ojibwa')
    add('Ojibwe','奥吉布瓦',ojibwa.intersection(zone((-91,48),(-87,46),(-81,45),
        (-79,52),(-88,53),(-90,51))),end=1700,ref='north')
    add('Ojibwe','奥吉布瓦',ojibwa,1700,ref='north')
    print('HydroBASINS divides:',len(relief.chords),'distinct chords, max shift',round(relief.max_shift),'m',flush=True)
    units=close_seams(units,source)
    relief.set_contacts(units,coast)
    return units


def align_edges(polygons):
    """Insert missing junctions before converting the two sides to float32.

    Clipping can add a vertex on just one side of a long straight boundary.
    At atlas precision that vertex can drift off the chord, leaving a sliver.
    Include all dates so adjacent periods keep the same shared subdivisions.
    """
    vertices=np.unique(sh.get_coordinates(polygons),axis=0)
    index=sh.STRtree(sh.points(vertices))
    for g in polygons:
        xy,ring=sh.get_coordinates(sh.get_rings(sh.get_parts(g)),return_index=True)
        edges=np.stack([xy[:-1],xy[1:]],axis=1)
        edges=edges[ring[:-1]==ring[1:]]
        rows,ids=index.query(sh.linestrings(edges),predicate='dwithin',distance=.02)
        offset=np.abs(edges[rows]-vertices[ids,None,:])
        keep=(offset.max(axis=2)>.02).all(axis=1)
        if keep.any():
            extra=sh.multipoints(vertices[np.unique(ids[keep])])
            g=area(sh.snap(g,extra,.02))
        yield g


def regionalize(names,rows,stream,units,terrain,emit,local):
    ids={p['id']:i for i,p in enumerate(names)}
    for name,zh,*_ in units:
        if name not in ids:
            ids[name]=len(names)
            names.append(dict(id=name,name=name,zhName=zh))
    # Subtract contemporaneous atlas possessions first. A spatial index
    # limits each country's changes to the affected geographic components.
    extent=window(-122,23,-50,66)
    obstacles=list(local)
    for r in rows:
        if r['toYear']<1590 or r['fromYear']>=1775 or r['polityIndex']==ids[LEAGUE]:
            continue
        if not extent.intersects(sh.box(*r['bounds'])):
            continue
        start=r.get('fromDate',day(r['fromYear']))
        end=r.get('untilDate',day(r['toYear']+1))
        # DATA-067 adjusts Port-Royal and Quebec before 1610. The later
        # military handovers change the owner, not their combined footprint.
        if names[r['polityIndex']]['id']=='New France' and r['fromYear']==1609:
            start=day(1610)
        for p in iter_shape_parts(stream,r,extent.bounds):
            if p.area<2e5 or obsolete(names[r['polityIndex']]['id'],p):
                continue
            if r['fromYear']>=1590 and r['toYear']<1775:
                p=terrain.contact(p) if r['toYear']<1763 else post(p)
            g=area(sh.clip_by_rect(p,*extent.bounds))
            if not g.is_empty:
                obstacles.append((start,end,g))
    offset=len(obstacles)
    obstacles.extend((a,b,p) for _,_,a,b,p,_ in units)
    tree=sh.STRtree([g for _,_,g in obstacles])
    totals=defaultdict(int)
    regions=[]
    for i,(name,zh,first,end,land,ref) in enumerate(units):
        # An atlas footprint can recur for dozens of dates. Clip each distinct
        # obstacle once before combining dates, especially on intricate coasts.
        masks=[]
        # Cutting twice can create extra junctions along inland shared
        # edges. Keep their original one-pass topology and precision.
        coastal=not terrain.coast.contains_properly(land.envelope) and not terrain.coast.contains_properly(land.buffer(2))
        pieces={}
        limits=sh.box(*land.bounds).buffer(5).bounds
        for j in sorted(tree.query(land,predicate='intersects')):
            a,b,p=obstacles[j]
            if j>=offset+i or a>=end or b<=first:
                continue
            if coastal:
                key=p.wkb
                if key not in pieces:
                    local=area(sh.clip_by_rect(p,*limits))
                    pieces[key]=area(sh.intersection(land,local,grid_size=.01))
                g=pieces[key]
            else:
                g=area(sh.clip_by_rect(p,*limits))
            if not g.is_empty:
                masks.append((max(first,a),min(end,b),g))
        dates=sorted({first,end}.union(t for a,b,_ in masks for t in [a,b]))
        if coastal:
            permanent=[g for a,b,g in masks if a==first and b==end]
            masks=[(a,b,g) for a,b,g in masks if a!=first or b!=end]
            if permanent:
                land=area(sh.difference(land,sh.union_all(permanent,grid_size=.01),grid_size=.01))
        runs=[]
        previous=None
        for a,b in zip(dates,dates[1:]):
            current={id(p):p for start,stop,p in masks if start<=a<stop}
            if current.keys()==previous:
                if runs and runs[-1][1]==a:
                    runs[-1][1]=b
                continue
            previous=current.keys()
            visible=land
            if current:
                covered=sh.union_all(list(current.values()),grid_size=.01)
                visible=area(sh.difference(land,covered,grid_size=.01))
            # Retain small real fragments. Omit only sub-symbol clipping dust.
            parts=[g for g in sh.get_parts(visible) if g.area>1e4]
            if not parts:
                continue
            g=sh.multipolygons(parts)
            if runs and runs[-1][1]==a and runs[-1][2].equals(g):
                runs[-1][1]=b
            else:
                runs.append([a,b,g])
        for a,b,g in runs:
            regions.append((ids[name],a,b,g))
            totals[name]+=1
        if len(dates)>8:
            print(name,len(dates)-1,'atlas intervals,',len(runs),'shapes',flush=True)
    sea=seam_ocean()
    aligned=align_edges([r[3] for r in regions])
    for (owner,a,b,_),g in zip(regions,aligned,strict=True):
        emit(owner,a,b,restore_bays(g,sea))
    print('Indigenous spheres:',len(totals),'groups,',sum(totals.values()),'dated shapes',flush=True)
    return dict(id='DATA-070',sources=SOURCES,coastSha256=continental_land()[1],periods=[(n,a,b,k) for n,_,a,b,_,k in units],
                records=dict(totals),precision='Approximate regional influence. No claim of exclusive title.')


def validate(atlas,stream,meta):
    keys=set(meta['records'])
    active=[(atlas['polities'][r['polityIndex']]['id'],r) for r in atlas['records']
            if atlas['polities'][r['polityIndex']]['id'] in keys and 1590<=r['fromYear']<1775]
    assert len(active)==sum(meta['records'].values())
    assert all(r['fromDate']<r['untilDate']<=LAST for _,r in active)
    def at(when,x,y):
        pt=sh.Point(PROJECT(x,y))
        return [name for name,r in active if r['fromDate']<=day(when)<r['untilDate']
                and sh.box(*r['bounds']).covers(pt)
                and any(g.covers(pt) for g in iter_shape_parts(stream,r,pt.bounds))]
    # DATA-075. Compare the serialized polygons (not a display mask) with
    # the entire bay. Float32 EPSG:3857 storage rounds each axis by <=0.25 m here.
    if 'coastSha256' in meta:
        coast,sha=continental_land()
        assert sha==meta['coastSha256']
        # Audit the actual packed vertices including all dated changes.
        sh.prepare(coast)
        for name,r in active:
            xy=sh.get_coordinates(list(iter_shape_parts(stream,r)))
            test=xy[~sh.intersects_xy(coast,xy[:,0],xy[:,1])]
            assert sh.dwithin(coast,sh.points(test),1).all(),(name,r['fromDate'],'offshore')
        bay=window(-66.45,50.07,-66.15,50.30)
        expected=area(sh.clip_by_rect(coast,*bay.bounds))
        islands=[g for g in sh.get_parts(expected) if not g.intersects(bay.boundary)]
        assert len(islands)==6
        for year in (1590,1755,1774):
            parts=[p for n,r in active if n=='Innu' and r['fromDate']<=day(year)<r['untilDate']
                   for p in iter_shape_parts(stream,r,bay.bounds)]
            actual=area(sh.clip_by_rect(sh.union_all(parts),*bay.bounds))
            assert all(actual.covers(island.representative_point()) for island in islands)
            assert expected.buffer(1).covers(actual) and actual.buffer(1).covers(expected),year
            print('Sept-Iles',year,'six islands, projected coast mismatch m2',
                  round(expected.symmetric_difference(actual).area,2),flush=True)
    for x,y,year,want in [
        (-76.1,43,1750,LEAGUE),(-77.8,42.7,1750,LEAGUE),(-79.8,44.5,1630,'Wendat'),
        (-79.8,44.5,1655,None),(-79.8,44.5,1750,'Mississaugas'),
        (-83,39.3,1750,'Shawnee'),(-81.9,40.3,1750,'Lenape'),(-86.3,40.5,1750,'Miami'),
        (-86.712,39.856,1750,'Miami'),(-86.422,40.022,1750,'Miami'),
        (-86.16,43,1750,'Potawatomi'),
        (-89.7,40.4,1750,'Illinois Confederation'),(-83.5,35.5,1750,'Cherokee'),
        (-71.21,46.81,1650,None),
        (-76.1,43,1775,None)]:
        got=at(year,x,y)
        assert got==([want] if want else []),(x,y,year,got,want)
    for yr in (1590,1630,1655,1671,1700,1750,1755,1763,1774):
        for x,y in [(-87,47.5),(-87,43),(-86.48,43),(-82,44.5),(-81,42),(-77.8,43.7)]:
            got=at(yr,x,y)
            # Empty on the native atlas is legitimate where only a named
            # colonial claim exists. No blank side can annex the opposite one.
            assert len(got)<=1,(yr,x,y,got)
            if x in (-87,-86.48):
                assert got,(yr,x,y)
    for yr in (1675,1695):
        assert at(yr,-78,43.50)==[LEAGUE] and not at(yr,-78,43.86)
        assert not at(yr,-81,42.48)
    assert at(1755,-81,42.46)==['Mississaugas'] and not at(1755,-81,42.02)
    # A single continuous southern area, with exactly one crossing of the
    # Niagara approach. A handful of probes would miss the former fingers.
    section=sh.LineString([PROJECT(-79.55,43.45),PROJECT(-78.16,43.45)])
    for year in (1675,1724,1755,1764):
        def spans(owner):
            return sh.union_all([p.intersection(section) for n,r in active
                if n==owner and r['fromDate']<=day(year)<r['untilDate']
                for p in iter_shape_parts(stream,r,section.bounds) if p.intersects(section)])
        south=spans(LEAGUE)
        assert south.geom_type=='LineString' and south.length>100000,(year,south)
        if year>=1700:
            north=spans('Mississaugas')
            assert north.geom_type=='LineString' and section.difference(south.union(north)).length<1
    west=at(1750,-87.5,43)
    assert len(west)==1 and west!=at(1750,-86.48,43)
    # Measure the final atlas, including the fort exclusions. Do not treat
    # a genuinely open hunting ground or a large unknown area as a seam.
    interior=window(-93.5,38.5,-77.5,49.4)
    visible=[]
    for r in atlas['records']:
        if r['fromYear']<=1755<=r['toYear'] and interior.intersects(sh.box(*r['bounds'])):
            visible.extend(area(p) for p in iter_shape_parts(stream,r,interior.bounds)
                           if p.intersects(interior))
    residual=sum(p.area for p in enclosed_slivers(interior,sh.union_all(visible)))
    assert residual<10000,('1755 residual area',residual)
    print('1755 residual area in projected m²:',round(residual,2),flush=True)
    # Measure complete coincident segments in the stored float32 atlas.
    # A distance/buffer test would accept the former discontinuous strokes.
    borders=defaultdict(list)
    focus=window(-90,38,-71,47)
    for r in atlas['records']:
        who=atlas['polities'][r['polityIndex']]['id']
        if who not in {LEAGUE,'New France','British Colonial Empire','Miami','Shawnee','Lenape'}:
            continue
        if not r['fromYear']<=1750<=r['toYear']:
            continue
        borders[who].extend(p.boundary for p in iter_shape_parts(stream,r,focus.bounds)
                            if p.intersects(focus))
    for left,right,minimum in [(LEAGUE,'New France',450),(LEAGUE,'British Colonial Empire',50),
                               ('Miami','Shawnee',250),('Shawnee','Lenape',170)]:
        shared=sum(a.intersection(b).length for a in borders[left] for b in borders[right])/1000
        assert shared>minimum,(left,right,shared)
        print('1750',left,right,round(shared,1),'projected km of exact border',flush=True)
    print('Verified Indigenous time windows, contact zones and inland coverage',flush=True)
