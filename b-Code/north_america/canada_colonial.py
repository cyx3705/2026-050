"""DATA-067. Canadian history before Confederation, for the existing global fields."""
import argparse
from base64 import b64encode
from datetime import date, datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import shapely as sh
from history.historical_global_counties import clip_record, native_float, polygons, valid_polygons
from history.historical_hre import write_atlas
from north_america.historical_north_america import area, INDEX, KEY as NA
from north_america.historical_na_union import PROJECT, window
from north_america.build_canada import ROOT, ORIGIN, snapshot, label, edges, project
from regions.region_index_io import pack_parts
from storage.field_sources import FieldPath, BUILD
from storage.region_storage import materialize, open_atlas
from storage import field_store

KEY = 'canada1590'
SERIES = 'canada-history'
FIRST, LAST = '1590-01-01', '1867-07-01'
NEW = 'New France'
MILITARY = 'British military occupation in Canada'
CANDIDATE = INDEX.with_name('history-regions-canada-candidate.json')
EVENTS = '事件场/historical-events.json'
CITIES = '城市场/history-cities.json'
CITY_BIN = '城市场/history-cities.bin'
ACTIVE = FieldPath(ROOT)


def digest(raw):
    return sha256(raw).hexdigest()


def encode(data):
    return json.dumps(data, ensure_ascii=False, separators=(',', ':')).encode()


def compile_regions(atlas, stream, out):
    names = [dict(p) for p in atlas['polities']]
    index = next(i for i,p in enumerate(names) if p['id']==NEW)
    names[index].setdefault('zhName','新法兰西')
    occupation = len(names)
    assert not any(p['id']==MILITARY for p in names)
    names.append(dict(id=MILITARY,name=MILITARY,zhName='英军占领区'))
    split = atlas['source'][NA]['firstRecord']
    rows = atlas['records'][:split]
    original = {r['fromYear']:r for r in rows if r['polityIndex']==index}
    keep = [r for r in rows if not (r['polityIndex']==index and r['fromYear'] in (1609,1757))]
    from north_america.colonial_relief import Divides, refine_posts, fort_components
    from north_america.indigenous import LEAGUE, periods, regionalize
    terrain = Divides()
    units = periods(ACTIVE,terrain)
    relief = refine_posts(keep,names,stream,out,terrain)
    cache = {}

    def emit(owner, start, end, g):
        if g.is_empty:
            return
        g = valid_polygons(sh.transform(g,native_float,interleaved=False))
        pieces = polygons(g)
        blob,bounds = pack_parts(pieces)
        if not pieces or not blob or not g.is_valid:
            raise ValueError((owner,start,'invalid polygon'))
        key = digest(blob)
        if key not in cache:
            cache[key] = dict(byteOffset=out.tell(),byteLength=len(blob),bounds=bounds,area=area(pieces))
            out.write(blob)
        keep.append(dict(cache[key],polityIndex=owner,fromDate=start,untilDate=end,
                         fromYear=int(start[:4]),toYear=int(end[:4])-int(end.endswith('-01-01'))))

    # Use connected components of the original atlas, not circles around posts.
    # Before a supporting polygon is available, a location remains a point.
    first = clip_record(stream,original[1609])
    def components(g,box):
        return sh.multipolygons([p for p in sh.get_parts(g) if box.covers(p.representative_point())])
    qc = components(first,window(-72,46,-70,47.6))
    port = components(first,window(-66.1,44.3,-65,45))
    assert qc.contains(sh.Point(PROJECT(-71.21,46.81))) and port.area>0
    emit(index,'1605-01-01','1607-10-01',port)
    emit(index,'1608-07-03','1610-01-01',qc)
    emit(index,'1610-01-01','1612-01-01',first)

    # 1757 world geometry also contains Louisiana and French overseas islands.
    # Retain their dates. Apply the same post footprint on both sides of the handover.
    world = fort_components(stream,original[1757],terrain)
    atlantic = components(world,window(-64.6,45.5,-59.7,47.2))
    # The Saint Lawrence mainland crosses the western edge of this window.
    atlantic = sh.multipolygons([p for p in sh.get_parts(atlantic) if p.bounds[0]>=PROJECT(-64.6,45)[0]])
    occupied_qc = world.intersection(qc)
    assert occupied_qc.area>0 and atlantic.area>0
    # In 1762 the global series takes over. Match its retained northern islands.
    retained = fort_components(stream,original[1762],terrain)
    lost = components(world,window(-97,42,-56,53)).difference(retained)
    assert lost.contains(sh.Point(PROJECT(-73.56,45.52)))
    for start,end,taken in [
        ('1757-01-01','1758-07-26',sh.Polygon()),
        ('1758-07-26','1759-09-18',atlantic),
        ('1759-09-18','1760-09-08',atlantic.union(occupied_qc)),
        ('1760-09-08','1762-01-01',lost),
    ]:
        emit(index,start,end,world.difference(taken))
        emit(occupation,start,end,taken)
    # Preserve the pre-1590 and post-1774 parts of the existing timeline.
    old=next(i for i,p in enumerate(names) if p['id']==LEAGUE)
    affected=[r for r in keep if r['polityIndex']==old and r['toYear']>=1590 and r['fromYear']<1775]
    for r in affected:
        keep.remove(r)
        if r['fromYear']<1590:
            keep.append(dict(r,toYear=1589))
        assert r['toYear']<1775
    local=[('1605-01-01','1607-10-01',port),('1608-07-03','1610-01-01',qc)]
    from north_america.colonial_posts import stations, VILLAGES
    # Cut the very same dated geometry out of neighbouring polities. Group
    # overlapping village approaches before writing any shared feature.
    settlements=stations()
    for name,a,b,p,x,y in settlements:
        if name in VILLAGES or name=='Fort de Chartres':
            continue
        local.append((a,b,p))
        emit(index,a,b,p)
    villages=[r for r in settlements if r[0] in VILLAGES or r[0]=='Fort de Chartres']
    dates=sorted({d for _,a,b,*_ in villages for d in (a,b)})
    for start,end in zip(dates,dates[1:]):
        group=sh.union_all([p for _,a,b,p,_,_ in villages if a<=start<b])
        group=valid_polygons(sh.transform(group,native_float,interleaved=False))
        emit(index,start,end,group)
        local.append((start,end,group))
    from north_america.colonial_posts import illinois_handover
    indices={p['id']:i for i,p in enumerate(names)}
    for owner,start,end,g in illinois_handover():
        group=valid_polygons(sh.transform(g,native_float,interleaved=False))
        emit(indices[owner],start,end,group)
        local.append((start,end,group))
    relief['stationIntervals']=len(settlements)
    native=regionalize(names,rows,stream,units,terrain,emit,local)
    atlas['source'][NA]['firstRecord'] = len(keep)
    return names,keep+atlas['records'][split:],dict(addedShapes=len(cache),indigenous=native,relief=relief)


def candidate():
    raw = INDEX.read_bytes()
    previous_index = digest(raw)
    atlas = json.loads(raw)
    if KEY in atlas['source']:
        previous = atlas['source'][KEY]
        if atlas['source'][NA]['outputSha256']!=atlas['binSha256']:
            raise ValueError('Rebase the Canadian revision on the changed atlas first')
        raw = INDEX.with_name(previous['baseIndex']).read_bytes()
        assert digest(raw)==previous['baseIndexSha256']
        atlas = json.loads(raw)
    baseline = INDEX.with_name(f'history-regions-before-canada-{digest(raw)[:20]}.json')
    if not baseline.exists():
        baseline.write_bytes(raw)
    assert baseline.read_bytes()==raw
    source = INDEX.with_name(atlas['binFile'])
    assert atlas['source'][NA]['outputSha256']==atlas['binSha256']
    write_atlas(CANDIDATE,atlas,source,lambda stream,out:compile_regions(atlas,stream,out),KEY,
                lambda stats:dict(stats,previousIndexSha256=previous_index,baseIndex=baseline.name,baseIndexSha256=digest(raw),
                    start=FIRST,until=LAST,geometry='Inherited regional footprints, not surveyed possession',
                    evidence='DATA-067'), 'north-america')
    # Match the output fingerprint of the enclosing atlas without changing
    # any records in its 1775–1900 tail.
    return json.loads(CANDIDATE.read_bytes())


def validate_atlas(atlas):
    from history.historical_hre import iter_shape_parts
    meta = atlas['source'][KEY]
    original = json.loads(INDEX.with_name(meta['baseIndex']).read_bytes())
    def tail(a):
        return [{k:v for k,v in r.items() if k!='byteOffset'}
                for r in a['records'][a['source'][NA]['firstRecord']:]]
    assert tail(atlas)==tail(original)
    with open_atlas(INDEX.with_name(atlas['binFile'])) as stream:
        from north_america.indigenous import validate as validate_indigenous
        validate_indigenous(atlas,stream,meta['indigenous'])
        def at(when,lon,lat):
            p = sh.Point(PROJECT(lon,lat))
            return [atlas['polities'][r['polityIndex']]['id'] for r in atlas['records']
                    if atlas['polities'][r['polityIndex']]['id'] in (NEW,MILITARY)
                    and r['fromYear']<=int(when[:4])<=r['toYear']
                    and r.get('fromDate','')<=when<r.get('untilDate','9999-12-31')
                    and any(g.covers(p) for g in iter_shape_parts(stream,r,p.bounds))]
        for d,owner in [('1590-01-01',[]),('1608-07-02',[]),('1608-07-03',[NEW]),
                        ('1629-01-01',[]),('1632-01-01',[NEW]),('1759-09-17',[NEW]),
                        ('1759-09-18',[MILITARY]),('1760-09-08',[MILITARY])]:
            assert at(d,-71.21,46.81)==owner,(d,at(d,-71.21,46.81))
        assert at('1760-09-07',-73.56,45.52)==[NEW]
        assert at('1760-09-08',-73.56,45.52)==[MILITARY]
        assert at('1758-07-25',-60.6,46.0)==[NEW]
        assert at('1758-07-26',-60.6,46.0)==[MILITARY]
        assert at('1760-09-08',-90.07,29.95)==at('1757-01-01',-90.07,29.95)
        if 'relief' in meta:
            from north_america.colonial_relief import validate_relief
            validate_relief(atlas,stream,meta)
            assert at('1750-01-01',-85.15,41.08)==[NEW]
    print('Verified colonial transitions and unchanged North America tail',flush=True)

# Sourced places are presence-only, never synthetic population samples.
# Precision of year-only dates is retained separately from the frame key.
PARKS = 'https://parks.canada.ca/'
HERITAGE = 'https://www.canada.ca/en/canadian-heritage/services/'
SOURCES = {
    'halifax': PARKS+'lhn-nhs/ns/beaubassin/culture/village',
    'langley': PARKS+'lhn-nhs/bc/langley/culture/histoire-history',
    'conference': 'https://www.canada.ca/en/parks-canada/news/2016/02/charlottetown-and-quebec-conferences-of-1864.html',
    'exchange': PARKS+'amnc-nmca/qc/saguenay/info/plan/gestion-management',
    'sable': 'https://www.biographi.ca/en/bio.php?id=la_roche_de_mesgouez_troilus_de_1E.html',
    'post': PARKS+'lhn-nhs/qc/fortchambly/culture/histoire-history/site/samuel-de-champlain',
    'royal': PARKS+'lhn-nhs/ns/portroyal/culture/histoire-history',
    'quebec': 'https://www.quebec.ca/gouvernement/reconnaissance-prix/culture-langue-francaise/prix-3-juillet-1608/a-propos',
    'forts': 'https://parcs.canada.ca/lhn-nhs/qc/saintlouisforts/culture/histoire-history/natcul1',
    'towns': 'https://www.canada.ca/fr/nouvelles/archive/2006/07/gouvernement-canada-officialise-transfert-ville-trois-rivieres-parc-portuaire-municipalite.html',
    'chambly': PARKS+'lhn-nhs/qc/fortchambly/culture/architecture/batiments-buildings/quatre-forts-four-forts',
    'bay': HERITAGE+'anniversaries-significance/2020.html',
    'annapolis': PARKS+'lhn-nhs/ns/bloodycreek/culture',
    'utrecht': PARKS+'lhn-nhs/ns/louisbourg/decouvrir-discover/histoire-history',
    'siege': PARKS+'lhn-nhs/qc/ristigouche/culture/histoire-history/contexte',
    'conquest': PARKS+'lhn-nhs/qc/fortchambly/culture/histoire-history/site/conquete-conquest',
    'nova': HERITAGE+'provincial-territorial-symbols-canada/nova-scotia.html',
    'canada': HERITAGE+'origin-name-canada.html',
    'union': HERITAGE+'historical-boundaries-canada.html',
    'law': HERITAGE+'provincial-territorial-symbols-canada/quebec.html',
}

# Location is the place affected, which may differ from where a treaty was signed.
STORY = [
 ('trade','1590','period',-69.716,48.143,'圣劳伦斯河口的贸易季','以1590年作为观察起点。萨格奈河口原有原住民族的交通与交换网络，欧洲商人也来到这里交易毛皮。季节性往来不划为法国领土。','exchange'),
 ('sable','1598','period',-60.0,43.93,'沙布尔岛的定居尝试','拉罗什将一批法国人送到大西洋上的沙洲。补给后来中断，幸存者于1603年撤走。','sable'),
 ('tadoussac','1600','period',-69.716,48.143,'塔杜萨克建立贸易站','法国商人肖万在萨格奈河注入圣劳伦斯河的地方设站。这里首先是因努人（Innu）等原住民与商人接触的地点。','post'),
 ('croix','1604','period',-67.133,45.128,'圣克鲁瓦岛越冬','德蒙率领的探险队在河中小岛过冬。严寒和疾病造成严重损失，次年幸存者迁往芬迪湾另一岸。','royal'),
 ('port','1605','period',-65.610,44.711,'阿卡迪亚的皇家港','法国人在皇家港修建住所。1607年大部分殖民者离开，他们把住所交给米克马克首领梅姆贝尔图照管。','royal'),
 ('quebec','1608-07-03','period',-71.204,46.813,'尚普兰建立魁北克据点','尚普兰在圣劳伦斯河收窄处修建住所，控制河道交通的据点逐渐成为法属加拿大的中心。','quebec'),
 ('return','1610','period',-65.61,44.711,'法国人返回皇家港','普特兰古带人返回皇家港，恢复定居。三年后这处住所遭到袭击和焚毁。','royal'),
 ('kirkes','1629','conflict',-71.207,46.813,'英格兰人占领魁北克','英格兰的柯克兄弟取得魁北克，法国在圣劳伦斯河谷的殖民活动暂时中断。','forts'),
 ('restore','1632','transfer',-71.207,46.813,'法国收回魁北克','英格兰对魁北克的占领结束。法国恢复在圣劳伦斯河上的据点。','forts'),
 ('trois','1634-07-04','period',-72.54,46.343,'三河镇建立','圣莫里斯河与圣劳伦斯河交汇处出现法国据点，联系河谷和内陆贸易路线。','towns'),
 ('montreal','1642','period',-73.555,45.504,'蒙特利尔岛上的玛丽城','法国定居者在岛上建立玛丽城。它与三河镇、魁北克一道构成圣劳伦斯河谷的聚落网络。','law'),
 ('crown','1663','law',-71.207,46.813,'新法兰西改为王室直辖','法国王室接管殖民地的行政事务。公司特许经营和王室直接管辖是两个不同阶段。','forts'),
 ('chambly','1665','period',-73.276,45.448,'黎塞留河畔修建尚布利堡','法国在急流旁修筑木堡，把圣劳伦斯河谷的防御向南延伸。','chambly'),
 ('hbc','1670','claim',-78.76,51.48,'哈得孙湾公司取得特许状','英王授予公司经营毛皮贸易的特许状。图中不以特许状直接替换内陆原住民族的土地。','bay'),
 ('peace','1701','diplomacy',-73.555,45.504,'蒙特利尔大和平','法国与多个原住民族的代表议和。贸易与通行关系改变，协议本身不转换为领土割让。','chambly'),
 ('annapolis','1710-10','conflict',-65.519,44.742,'英军攻占皇家港','英军及新英格兰军队夺取阿卡迪亚的要塞。这里此后称安纳波利斯皇家城。','annapolis'),
 ('utrecht','1713','diplomacy',-59.986,45.892,'乌得勒支和约后的海湾','法国向英国让出阿卡迪亚和纽芬兰的权利，仍保有皇家岛和圣让岛。阿卡迪亚的大陆边界尚有争议。','utrecht'),
 ('halifax','1749','period',-63.59,44.65,'英国人在切布克托湾建立哈利法克斯','在米克马克人称作基普图克的海湾，英国建立新的殖民据点哈利法克斯。','halifax'),
 ('louisbourg','1758-07-26','conflict',-59.986,45.892,'路易堡投降','围攻七周后，路易堡向英军投降。法国失去了守卫圣劳伦斯湾入口的重要要塞。','siege'),
 ('fall','1759-09-18','conflict',-71.207,46.813,'魁北克城向英军投降','亚伯拉罕平原战役后，英军接收魁北克城。河谷上游的蒙特利尔此时仍由法国掌握。','conquest'),
 ('capitulation','1760-09-08','transfer',-73.555,45.504,'蒙特利尔投降','蒙特利尔投降后，法属加拿大进入英军管治时期。正式和约三年后才签订。','conquest'),
 ('paris','1763','diplomacy',-71.207,46.813,'巴黎和约确认加拿大易手','法国通过和约将加拿大让与英国。地图把军事接收与外交确认分开记载。','law'),
 ('quebec-act','1774','law',-71.207,46.813,'英国通过魁北克法案','法案承认天主教信仰和法国民法的地位，英属魁北克的治理方式随之改变。','law'),
 ('brunswick','1784','law',-66.64,45.96,'新不伦瑞克与布雷顿角分设','保皇派移民抵达后，新斯科舍分出新不伦瑞克和布雷顿角两个殖民地。','nova'),
 ('canadas','1791','law',-74.45,45.52,'上加拿大与下加拿大分治','英国以宪法法案分设两个殖民地。上加拿大在河流上游，下加拿大包括蒙特利尔和魁北克。','canada'),
 ('breton','1820','law',-60.2,46.14,'布雷顿角重新并入新斯科舍','布雷顿角结束单独的殖民地行政建制，重新由新斯科舍管辖。','nova'),
 ('langley','1827','period',-122.57,49.17,'哈得孙湾公司设立兰利堡','公司在弗雷泽河畔设立贸易站。这里是太平洋沿岸贸易网络的一个节点。','langley'),
 ('union','1841-02-10','law',-76.48,44.23,'加拿大省成立','联合法案生效，上、下加拿大合并为加拿大省，共用一个立法机构。','union'),
 ('conference','1864-09','diplomacy',-63.13,46.24,'夏洛特敦会议','来自海洋殖民地和加拿大省的代表讨论联合方案。随后举行的魁北克会议进一步商定了联邦框架。','conference'),
 ('confederation',LAST,'union',-75.7,45.42,'加拿大联邦成立','加拿大省分为安大略和魁北克，两省与新斯科舍、新不伦瑞克共同组成加拿大自治领。','canada'),
]


def calendar(value):
    return value+'-01-01' if len(value)==4 else value+'-01' if len(value)==7 else value


def chronology():
    result=[]
    for key,when,kind,x,y,title,description,src in STORY:
        row=dict(id='ca-'+key,series=SERIES,date=calendar(when),kind=kind,title=title,
                 description=description,coordinates=[x,y],source=SOURCES[src],
                 precision={4:'year',7:'month',10:'day'}[len(when)])
        date.fromisoformat(row['date'])
        result.append(row)
    assert result==sorted(result,key=lambda r:r['date'])
    return result

# Use the NMHC presence-only representation until the original population
# series begins. In particular, the Revolution atlas already has Trois-Rivières
# in 1775–83. Place names refer to the recorded era, not present municipalities.
SITES = [
 ('Tadoussac','塔杜萨克（季节贸易）',-69.716,48.143,FIRST,'1600','exchange'),
 ('Île de Sable','沙布尔岛据点',-60.00,43.93,'1598','1604','sable'),
 ('Tadoussac','塔杜萨克',-69.716,48.143,'1600',LAST,'post'),
 ('Île Sainte-Croix','圣克鲁瓦岛',-67.133,45.128,'1604','1605','royal'),
 ('Port-Royal','皇家港',-65.610,44.711,'1605','1607-10','royal'),
 ('Port-Royal','皇家港',-65.610,44.711,'1610','1614','royal'),
 ('Québec','魁北克',-71.204,46.813,'1608-07-03','1720','quebec'),
 ('Trois-Rivières','三河镇',-72.54,46.343,'1634-07-04','1775','towns'),
 ('Trois-Rivières','三河镇',-72.54,46.343,'1784','1901','towns'),
 ('Ville-Marie','玛丽城（蒙特利尔）',-73.555,45.504,'1642','1750','law'),
 ('Fort Chambly','尚布利堡',-73.276,45.448,'1665','1760-09-08','chambly'),
 ('Annapolis Royal','安纳波利斯皇家城',-65.519,44.742,'1710-10',LAST,'annapolis'),
 ('Louisbourg','路易堡',-59.986,45.892,'1713','1758-07-26','utrecht'),
 ('Halifax','哈利法克斯',-63.59,44.65,'1749','1850','halifax'),
 ('Fort Langley','兰利堡',-122.57,49.17,'1827',LAST,'langley'),
 ('Charlottetown','夏洛特敦',-63.13,46.24,'1864-09','1881','conference'),
]


def city_package(manifest, raw, *, sites=SITES, sources=SOURCES, key_name=KEY):
    """Insert before the window-only section. Index-based seat references move with it."""
    m = json.loads(encode(manifest))
    assert digest(raw)==m['binSha256']
    old = m['source'].get(key_name)
    if old:
        assert old['siteHash']==digest(encode(sites)), 'Rebuild the city source before changing the site list'
        return m, raw
    count = struct.unpack_from('<I',raw,8)[0]
    assert count==m['cityCount'] and raw[:4]==b'NMHC'
    boundary = m['windowOnlyFrom']
    pos = 16
    for i in range(boundary):
        _,_,_,_,n,z,eras,caps,samples=struct.unpack_from('<ffhhBBBBH',raw,pos)
        pos+=18+n+z
        for _ in range(eras):
            pos+=6+raw[pos+4]+raw[pos+5]
        pos+=caps*5+samples*6
    for key in ['capitalPeriods','presencePeriods']:
        for row in m.get(key,[]):
            if row['city']>=boundary:
                row['city']+=len(sites)
    periods=m.setdefault('presencePeriods',[])
    chunks=[]
    for j,(name,zh,x,y,first,until,src) in enumerate(sites):
        start,end=calendar(first),calendar(until)
        assert start<end and src in sources
        en,cn=name.encode(),zh.encode()
        chunks.extend([struct.pack('<ffhhBBBBH',x,y,int(start[:4]),int(end[:4])-int(end.endswith('-01-01')),
                                  len(en),len(cn),0,0,0),en,cn])
        periods.append(dict(city=boundary+j,start=start,until=end,source=sources[src]))
    m['cityCount']+=len(sites)
    m['windowOnlyFrom']+=len(sites)
    out=raw[:8]+struct.pack('<I',m['cityCount'])+raw[12:pos]+b''.join(chunks)+raw[pos:]
    m['source'][key_name]=dict(siteHash=digest(encode(sites)),records=len(sites),baseHash=m['binSha256'])
    m.update(binSha256=digest(out),builtUTC=datetime.now(timezone.utc).isoformat())
    return m,out


def administration():
    # NRCan's first snapshot anchors the 1867 handoff. This is a retrospective
    # approximation of the settled eastern colonies, not a reconstruction of the
    # entire Quebec Act claim south of the Great Lakes or the disputed Maine line.
    land=snapshot(1867)
    on,qc,nb,ns=(land[k] for k in ('Ontario','Quebec','New Brunswick','Nova Scotia'))
    parts=sh.get_parts(ns)
    cape=sh.multipolygons([p for p in parts if p.centroid.x>-61.6 and p.centroid.y>45.55])
    assert cape.contains(sh.Point(-60.6,46.0))
    mainland=ns.difference(cape)
    combined=on.union(qc)
    maritime=ns.union(nb)
    records=[]
    def unit(code,en,zh,g,start,end,shared=()):
        lines=[g.boundary.intersection(adjacent.boundary) for adjacent in shared]
        records.append(dict(code=code,label=label(g,en,zh),edges=edges([l for l in lines if l.length]),
                            start=start,until=end))
    unit('PQ','Province of Quebec','魁北克省',combined,'1775-01-01','1791-01-01')
    unit('UC','Upper Canada','上加拿大',on,'1791-01-01','1841-02-10',[qc])
    unit('LC','Lower Canada','下加拿大',qc,'1791-01-01','1841-02-10')
    unit('PC','Province of Canada','加拿大省',combined,'1841-02-10',LAST)
    unit('NS','Nova Scotia','新斯科舍',maritime,'1775-01-01','1784-01-01',[qc])
    unit('NB','New Brunswick','新不伦瑞克',nb,'1784-01-01',LAST,[qc,ns])
    unit('NS','Nova Scotia','新斯科舍',mainland,'1784-01-01','1820-01-01')
    unit('CB','Cape Breton','布雷顿角',cape,'1784-01-01','1820-01-01')
    unit('NS','Nova Scotia','新斯科舍',ns,'1820-01-01',LAST)
    assert next(r['edges'] for r in records if r['code']=='UC')
    origins=dict(origin=ORIGIN,first='1775-01-01',until=LAST,
                 precision='Approximate eastern administrative areas based on NRCan 1867. Year-only transitions use January 1.')
    atlas=dict(**origins,countryCode='CAN',referenceNames=[],records=records)
    # The colour semantics change at Confederation. Never backdate the numbered
    # treaty palette to French rule or to company charters.
    buf=bytearray()
    spans=[]
    for code,g in [('ON',on),('QC',qc),('NB',nb),('NS',ns)]:
        projected=sh.transform(g,project,interleaved=False)
        triangles=sh.constrained_delaunay_triangles(sh.set_precision(projected,1))
        xy=sh.get_coordinates(triangles).reshape(-1,4,2)[:,:3]
        spans.append(dict(first=len(buf)//8,count=len(xy)*3,ink='colony',code=code,priority=1,
                          start='1775-01-01',until=LAST))
        buf.extend(xy.astype('<f4').tobytes())
    colors=dict(**origins,owner='British North America',baseInk='interior',
                palette=dict(interior=dict(rgb=[229,199,178],alpha=.93),colony=dict(rgb=[192,77,98],alpha=.98)),
                legend=dict(interior='其余英属北美底图范围',colony='东部殖民地（概略）'),
                vertices=b64encode(buf).decode(),spans=spans,sha256=digest(buf))
    return {'省份归属场/province-history-BNA.json':encode(atlas),'控制等级场/polity-subdivision-BNA.json':encode(colors)}

WORLD = '政权场/history-regions.json'


def package():
    field=json.loads((ACTIVE/EVENTS).read_bytes())
    events=chronology()
    others=[e for e in field['events'] if e.get('series')!=SERIES]
    existing=[e for e in field['events'] if e.get('series')==SERIES]
    if existing and existing!=events:
        raise ValueError('Review the changed Canadian events before replacing them')
    field['events']=others+events
    assert len(set(e['id'] for e in field['events']))==len(field['events'])
    cities,data=city_package(json.loads((ACTIVE/CITIES).read_bytes()),(ACTIVE/CITY_BIN).read_bytes())
    if 'colonialAmerica' in cities['source']:
        from north_america.colonial_america import post_names
        cities,data=post_names(cities,data)
    assert cities['binFile']==Path(CITY_BIN).name
    gates={(p['start'],p['until'],p['source']) for p in cities['presencePeriods']
           if p['city']<cities['windowOnlyFrom']}
    assert all((calendar(a),calendar(b),SOURCES[src]) in gates for _,_,_,_,a,b,src in SITES)
    return {EVENTS:encode(field),CITIES:encode(cities),CITY_BIN:data,**administration()}


def activate(atlas, files):
    meta=atlas['source'][KEY]
    base=INDEX.with_name(meta['baseIndex']).read_bytes()
    assert digest(base)==meta['baseIndexSha256']
    encode_index=CANDIDATE.read_bytes() if Path(CANDIDATE).is_file() else INDEX.read_bytes()
    # Allow an upgrade only from the exact edition used to prepare it.
    live=(ACTIVE/WORLD).read_bytes()
    staged=INDEX.read_bytes()
    if staged not in (live,encode_index):
        # A previous sync may have been interrupted after moving its validated
        # candidate to INDEX. Verify both links and its binary before resuming.
        assert digest(staged)==meta['previousIndexSha256']
        intermediate=json.loads(staged)
        parent=intermediate['source'][KEY]
        assert digest(live)==parent['previousIndexSha256']
        assert parent['baseIndexSha256']==meta['baseIndexSha256']
        validate_atlas(intermediate)
        from hashlib import file_digest
        with INDEX.with_name(intermediate['binFile']).open('rb') as f:
            assert file_digest(f,'sha256').hexdigest()==intermediate['binSha256']
    else:
        assert live in (base,encode_index) or digest(live)==meta['previousIndexSha256']
    assert json.loads(encode_index)==atlas
    original=json.loads(base)
    allowed=set(files)|{WORLD,'政权场/'+meta['baseIndex'],'政权场/'+atlas['binFile'],
                        '政权场/'+original['binFile'],'政权场/'+CANDIDATE.name}
    if staged not in (live,encode_index):
        allowed.add('政权场/'+intermediate['binFile'])
    for name in field_store.inventory(Path(BUILD)):
        if name in allowed:
            continue
        if name.startswith('政权场/history-regions-') and (ACTIVE/name).exists():
            from hashlib import file_digest
            with (Path(BUILD)/name).open('rb') as stage, (ACTIVE/name).open('rb') as live:
                if file_digest(stage,'sha256').digest()==file_digest(live,'sha256').digest():
                    continue
        raise ValueError('Unrelated staged change: '+name)
    for name,data in files.items():
        target=Path(BUILD)/name
        if target.exists() and target.read_bytes()!=data:
            if not (ACTIVE/name).exists() or target.read_bytes()!=(ACTIVE/name).read_bytes():
                raise ValueError('Outstanding changes to '+name)
    with TemporaryDirectory(dir=BUILD) as tmp:
        for name,data in files.items():
            target=Path(BUILD)/name
            target.parent.mkdir(parents=True,exist_ok=True)
            staged=Path(tmp)/target.name
            staged.write_bytes(data)
            staged.replace(target)
    if Path(CANDIDATE).is_file():
        Path(CANDIDATE).replace(BUILD/WORLD)
    print('Activating Canadian fields',flush=True)
    field_store.sync(ROOT)


def main():
    p=argparse.ArgumentParser()
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--activate',action='store_true')
    args=p.parse_args()
    files=package()
    if args.check:
        atlas=json.loads((ACTIVE/WORLD).read_bytes())
        validate_atlas(atlas)
        for name,data in files.items():
            actual=(ACTIVE/name).read_bytes()
            assert (json.loads(actual)==json.loads(data) if name.endswith('.json') else actual==data),name
        print('Active Canada:',len(chronology()),'events,',len(SITES),'site intervals,',FIRST,'to',LAST)
        return
    if args.activate:
        atlas=json.loads((CANDIDATE if Path(CANDIDATE).is_file() else INDEX).read_bytes())
        if KEY not in atlas['source']:
            raise ValueError('Prepare the Canadian atlas first')
    else:
        atlas=candidate()
    materialize(Path(INDEX.parent),atlas)
    validate_atlas(atlas)
    if args.activate:
        # All installed colonial underlays share the same shoreline and
        # catchment topology. Activate them with the matching atlas revision.
        from north_america import new_france
        if (ACTIVE/new_france.NAME).exists() and 'relief' in atlas['source'][KEY]:
            if (ACTIVE/'控制等级场/polity-subdivision-NA-LAND.json').exists():
                from north_america import colonial_america
                pack=colonial_america.build(atlas)
                colonial_america.validate(pack)
                files.update({name:encode(field) for name,field in pack.items()})
            else:
                nfr=new_france.build(atlas)
                new_france.validate(nfr)
                files[new_france.NAME]=encode(nfr)
        activate(atlas,files)
    else:
        from checks.test_north_america import validate
        validate(CANDIDATE)


if __name__=='__main__':
    main()
