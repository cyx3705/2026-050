"""DATA-ATLANTIC-006. Parcel, administration and control evidence, read only."""
from collections import Counter,defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from contextlib import ExitStack
from functools import lru_cache
import shapely as sh
import numpy as np
from zipfile import ZipFile
import argparse,csv,json
import shapefile
from pyproj import Transformer
from north_america import atlantic_events as ae, atlantic_transfers as at, colonial_america as ca
from north_america.canada_periods import SOURCE_NOTES
from north_america.colonies_corrections import bp,ed,DATA,stamp,POL
from north_america import atlantic_coasts as coasts, atlantic_review as review
from north_america import atlantic_revision as revision

# Keep contested and Indigenous units visible in the audit. Never treat a
# selection in those units as evidence of British possession.
BRITISH = {419,477,533,550,538,540,485,578,132,481,480,482,483,478,537,549,491,
           247,249,254,523,525,260,261,262,263,264,266,536,493,524,109,52,67,
           522,29,103,167,53,51,502,292,294,297,299,303,308,309,316,328,341,342,345,349,353,356}
LL = Transformer.from_crs(3857,4326,always_xy=True).transform
AHCB = 'https://publications.newberry.org/ahcb/downloads/gis/'+ca.AHCB
TREATY = {('1783-09-03',540):'paris-treaty-us-britain',
          ('1783-09-03',537):'versailles-treaty-floridas',
          ('1776-07-04',550):'declaration-of-independence'}
OLD = {'1788-02-06':'state-ma','1788-06-21':'state-nh','1858-05-11':'state-mn',
       '1784-10-22':'westward-treaty-fort-stanwix','1824-06-29':'westward-oregon-london',
       '1866-04-07':'westward-land-r482','1788-07-26':'state-ny','1791-03-04':'westward-vermont',
       '1804-03-10':'westward-upper-louisiana','1854-09-30':'westward-treaty-la-pointe-1854'}
HANDOVERS = {
    ('1760-09-08',578):'north-montreal-1760',
    ('1779-09-21',549):'baton-rouge-spanish-capture',
    ('1780-03-14',549):'mobile-spanish-capture',
    ('1781-05-09',549):'pensacola-capitulation',
}
HUDSON = ('north-hbc-charter-1670','north-utrecht-hudson-1713','york-factory-transfer-1714')
NOTES = {
    'trenton':('1776-12-01','特伦顿在地图上与新布伦瑞克同日出现',
        '普林斯顿大学所列拉尔部进驻特伦顿的日期为十二月十四日。此日是部队驻扎记录，无法单独确定最早占领日。',
        'https://static-prod.lib.princeton.edu/sc/aids/forbes/forbes.html'),
    'tortola':('1691-01-01','维尔京群岛部分地块在一六九一年和一七〇〇年往返变色',
        '托尔托拉的一六七二年接管另有史料，群岛各岛在英、法、荷等势力间的经历不同。尚未证实整组地块的两次同时交接。',
        'https://bvi.gov.vg/sites/default/files/final_draft_-_virgin_islands_culture_heritage_policy_strategy_-_14_feb_2023_1.pdf#page=86'),
    'westchester':('1663-10-18','威斯特彻斯特一带有权属争议',
        '地方史记载康涅狄格提出管辖主张以及当地议会的行动，现有证据无法确认十月十八日整个地块发生正式交接。',
        'https://hpsbg.weebly.com/uploads/2/3/6/6/2366012/1848_history_of_county_-_bolton.pdf#page=182'),
    'eleuthera':('1648-01-01','伊柳塞拉定居年份存在异文',
        '格拉斯哥大学论文采用一六四八年，巴哈马官方沿革采用一六四九年。均不支持全群岛同日纳入统治。',
        'https://theses.gla.ac.uk/653/1/2001murrayphd.pdf#page=26'),
}
FRAME = {'1775-01-01','1776-07-04','1783-09-03','1784-01-01','1900-01-01','1901-01-01','2000-01-01'}


def archive():
    raw = (ca.nf.CACHE/ca.AHCB).read_bytes()
    if raw[-19428:]==raw[-38856:-19428]:raw=raw[:-19428]
    if sha256(raw).hexdigest()!=ca.AHCB_SHA:raise ValueError('Unverified county chronology')
    with ZipFile(BytesIO(raw)) as z:
        path = next(n[:-4] for n in z.namelist() if n.endswith('.shp'))
        with shapefile.Reader(encoding='latin1',**{k:BytesIO(z.read(path+'.'+k))
                                                for k in ('dbf','shx','shp')}) as src:
            for r in src.iterRecords():
                if not 15850101<=r.START_N<17750101 or not r.STATE_TERR.endswith(' Colony'):continue
                code = 'ahcb-'+r.CROSS_REF
                yield dict(id=code,date=r.START_DATE.isoformat(),title=r.FULL_NAME,
                    detail=' · '.join([r.STATE_TERR,r.CHANGE,r.CITATION]),kind='地方档案',
                    bounds=list(src.shape(r.oid).bbox),sources=[AHCB],mapDates=[])


def sources():
    refs = ae.evidence()
    primary = set(refs)
    for key,r in refs.items():
        r['status'] = ('已复用' if key in ae.REUSE else '地图事件') if ae.publishable(r) else (
            '年表待核' if len(r['date'])==10 else '保留原精度')
    aliases = {v:k for k,v in ae.REUSE.items()}
    for r in ed.mg.read(ae.KEY)['events']:
        if r['id'] in refs or r['id'] in aliases:continue
        if not ('1775'<=r['date']<'1785' or r['id'] in OLD.values()):continue
        x,y = r['coordinates']
        refs[r['id']] = dict(id=r['id'],date=r['date'],title=r['title'],detail=r.get('description',''),
             sources=[r['source']],mapDates=[],bounds=[x-.65,y-.53,x+.65,y+.53],
             kind='已有事件',status='已复用')
    for r in archive():
        r['status']='地方引文'
        if r['id'] in refs:raise ValueError(('Duplicate county entry',r['id']))
        refs[r['id']]=r
    # These are documentary references to the geographic baseline, never
    # events or proof of when a specific property changed hands.
    for year in (1867,1870,1871,1873,1874,1876,1880,1881,1882,1886,1889,1895,1897,1898,
                 1901,1905,1912,1920,1927,1949,1999):
        key='te-'+str(year)
        refs[key]=dict(id=key,date=str(year),title='加拿大领土演变图第'+str(year)+'年版',
            detail='加拿大自然资源部领土演变图。年份标识图版，具体地块的法律生效日需要另行证明。',
            kind='制图来源',status='图版',sources=[SOURCE_NOTES['geometry']['catalog']],mapDates=[])
    calendar=defaultdict(list)
    for key,r in refs.items():
        for t in {r['date'],*r['mapDates']}:
            if len(t)==10:calendar[t].append(key)
    for k,(d,title,detail,url) in NOTES.items():
        key='audit-'+k
        refs[key]=dict(id=key,date=d[:4],title=title,detail=detail,sources=[url],
                       kind='复核说明',status='待核',mapDates=[d])
    return refs,calendar,primary


def rows(prior=None):
    for index,body in ((bp.ROWS,bp.UNITS),(bp.P+'world-units.idx',bp.P+'world-units.bin')):
        source=prior if prior is not None and index==bp.ROWS else bp.pu.ROW.iter_unpack((DATA/index).read_bytes())
        for r in source:
            if r[2]&3!=2:continue
            ref = bp.P+'units.bin' if r[2]&8 else body
            yield (ref.split('/')[-1],*r[-2:]),r


def scope(i,x,y):
    if i not in BRITISH or not -170<x<-27 or not -62<y<85:return False
    if i in {29,419,477,533} and (x<-130 and y<40 or x>-36 and y<0):return False
    return True


def evidence(t,i,x,y,box,refs,calendar,neighbor):
    if t=='2000-01-02':return '时间轴终点',[]
    if i==524 and t in at.ISLANDS[0][2]:
        keys=[k for k in calendar[t] if k.startswith('north-saint-pierre-') and refs[k]['date']==t]
        if len(keys)==1:return '已核交接',keys
    if {i,neighbor}=={419,477} and t=='1709-01-01':return '政权编号更替',['great-britain-1707']
    if i==neighbor:return '同面同主续期',[]
    if i==538 and t=='1776-12-01' and -74.92<x<-74.65 and 40.05<y<40.35:
        return '占领日期待核',['audit-trenton','raritan-1776']
    if i==419 and t=='1663-10-18' and -73.94<x<-73.69 and 40.73<y<41.1:
        return '管辖日期待核',['audit-westchester']
    if i==419 and t in ('1691-01-01','1700-01-01') and -65<x<-62.6 and 17.5<y<18.9:
        return '逐岛交接待核',['audit-tortola','tortola-conquest-1672']
    if i==419 and -79.4<=x<=-72.65 and 20.8<=y<=27.35:
        if t=='1648-01-01':return '聚落与群岛范围待核',['eleuthera-settlement-1649','audit-eleuthera']
        if t=='1659-01-01':return '归属中断待核',['eleuthera-settlement-1649','bahamas-proprietors-1670']
        if t=='1673-01-01':return '授地与重现日期不同',['bahamas-proprietors-1670']
    if (t,i) in TREATY:return '条约或宣告背景',[TREATY[t,i]]
    if t=='1854-06-30' and i==485:return '美方底图换版',[]
    if t=='1824-06-29' and i in (485,502):return '争界及条约背景',[OLD[t]]
    if t in OLD and i in (485,522,540):return '邻区日期线索',[OLD[t]]
    if t=='1818-10-20' and i in (522,502):return '争界及条约背景',['north-london-oregon-1818']
    if (t,i) in HANDOVERS:return '战区同期线索',[HANDOVERS[t,i]]
    if t=='1762-01-01' and i==578:
        return '军管分期结束待核',['north-montreal-1760','north-paris-canada-1763']
    if t=='1858-08-02' and i==485 and x<-114:
        return '殖民地辖界待核',['north-british-columbia-act-1858','north-fort-langley-1858']
    if t=='1870-07-15' and i in (483,482):return '行政交接背景',['north-ruperts-land-1870']
    if t=='1867-07-01' and i in (483,482):return '联邦成立时单列',['north-confederation-1867']
    if t=='1867-07-01' and i in (485,67):return '行政交接背景',['north-confederation-1867']
    if t in ('1844-09-20','1845-03-04','1846-06-15') and i in (485,522,502) and x<-107:
        return '争界及条约背景',[{'1844-09-20':'north-calhoun-1844','1845-03-04':'north-polk-oregon-1845',
                              '1846-06-15':'north-oregon-treaty-1846'}[t]]
    inside,near = [],[]
    for k in calendar[t]:
        r = refs[k]
        if k.startswith('north-saint-pierre-') and i!=524:continue
        w,s,e,n = r['bounds']
        if w<=x<=e and s<=y<=n:inside.append(k)
        elif w<=box[2] and e>=box[0] and s<=box[3] and n>=box[1]:near.append(k)
    if inside:
        if all(k.startswith('ahcb-') for k in inside):return '地方档案候选',inside
        if any(refs[k]['date']==t and not k.startswith('ahcb-') for k in inside):
            return '同日同区线索',inside
        return '分期关联待核',inside
    if t in FRAME:return '分期衔接待核',[]
    if near:return '仅外框相交',near
    if i in (419,477,533) and t<'1775':
        if -96<=x<=-75 and 51<=y<=63 and t>='1670':
            return '湾岸实际驻防待核',[k for k in HUDSON if refs[k]['date']<=t]
        if -79.45<x<-72.65 and 20.8<=y<=27.35 and t>='1670':
            keys=['bahamas-proprietors-1670']
            if t>='1718':keys.append('bahamas-rogers-1718')
            return '群岛分期待核',keys
        if -77<=x<=-71 and 38<=y<=43 and t in {
                '1664-09-08','1673-08-09','1674-11-10','1664-10-12','1673-08-13','1673-08-18'}:
            return '英荷逐镇交接待核',calendar[t]
    return '待查',[]


def parcels(refs,calendar,names,prior=None,only=None):
    with ExitStack() as handles:
        streams={name:handles.enter_context((DATA/(bp.P+name)).open('rb'))
                 for name in ('units.bin','early-units.bin','world-units.bin')}
        yield from trace(refs,calendar,names,streams,prior,only)


def trace(refs,calendar,names,streams,prior=None,only=None):
    neighbors = {}
    selection = []
    local = []
    for key,r in rows(prior):
        if r[8]>-3000000 or r[10]<-19000000:continue
        local.append((key,r))
        i=r[3]
        x,y=LL(*r[4:6])
        neighbors[key,r[0],0] = neighbors[key,r[1],1] = i
        if scope(i,x,y):selection.append((key,r,x,y))
    tree=sh.STRtree(sh.box(*np.array([r[8:12] for _,r in local]).T))
    @lru_cache(96)
    def polygon(key):
        file,pos,size=key
        f=streams[file]
        f.seek(pos)
        g=sh.MultiPolygon(bp.gl.polygons(f.read(size)))
        sh.prepare(g)
        return g
    def across(row,d):
        point=sh.Point(*row[4:6])
        matches=set()
        for j in tree.query(point):
            key,other=local[j]
            if other[0]<=d<other[1] and polygon(key).contains(point):matches.add(other[3])
        if len(matches)==1:return matches.pop()
    for key,r,x,y in selection:
        box=(*LL(*r[8:10]),*LL(*r[10:12]))
        addr='/'.join(map(str,key))
        island = next((k for k,v in coasts.ADDRESS.items() if key==('early-units.bin',*v)),None)
        for side in (0,1):
            d,i=r[side],r[3]
            t=stamp(d)
            if only is not None and (t,'止' if side else '起',addr) not in only:continue
            other=neighbors.get((key,d,1-side))
            state,events=evidence(t,i,x,y,box,refs,calendar,other)
            if island is not None and i in (523,525) and coasts.LO<d<coasts.HI:
                event, = [k for k in coasts.TRANSFERS[island] if refs[k]['date']==t]
                state,events='已核交接',[event]
            adjacent=names.get(other,'')
            if other is None and t!='2000-01-02':
                probe=across(r,d if side else d-1)
                if probe is not None:
                    adjacent='内点 · '+names[probe]
                    if probe==i and state!='已核交接':state='内点同主换面'
            if i==67 and 'te-'+t[:4] in refs:
                events=[*events,'te-'+t[:4]]
                if state=='待查':state='仅核到图版'
            if state=='待查' and t=='1920-01-01' and i in (51,53,103):state='分期衔接待核'
            yield [t,'起' if not side else '止',addr,names[i],round(x,5),round(y,5),
                   adjacent,state,events]


COLONIES={'ct':'Connecticut','ma':'Massachusetts','va':'Virginia','nc':'North Carolina',
          'sc':'South Carolina','nj':'New Jersey','ga':'Georgia','ny':'New York','pa':'Pennsylvania',
          'md':'Maryland','nh':'New Hampshire','de':'Delaware','ri':'Rhode Island'}
RELATED={'enj':['nj'],'wnj':['nj'],'plymouth':['ma'],'newhaven':['ct'],'kings':['ri','ct'],
         'carolina':['sc','nc'],'me':['ma','ny']}
POSTS={'jamestown':'jamestown-site-1607','boston':'boston-settlement-1630',
       'plymouth':'plymouth-landing-1620','maryland':'maryland-landing-1634',
       'providence':'providence-foundation-1636','connecticut':'connecticut-government-1636',
       'charleston':'charles-town-1670','philadelphia':'philadelphia-plan-1682','savannah':'savannah-1733',
       'british-mobile':'mobile-1763','british-augustine':'augustine-1763','british-pensacola':'pensacola-1763',
       'inland-pitt1772':'duquesne-1758','inland-detroit':'detroit-1760',
       'inland-niagara':'niagara-1759','inland-chartres':'chartres-1765',
       'georgia-charter':'georgia-trustees-1732','hudson':'new-amsterdam-1664'}


def supplementary(refs,calendar,names,meta):
    thirteen={e['id'] for e in json.loads(Path(ae.__file__).with_name('atlantic_thirteen.json').read_bytes())}
    for r in ed.mg.read('省份归属场/province-history.json')['administrations']:
        if r['start']>='1775-04-19':continue
        lon,lat=LL(*r['label'][:2])
        for s in ('start','until'):
            d=r[s]
            if d>'1775-04-19':continue
            keys=[]
            for k in calendar[d]:
                e=refs[k]
                if k.startswith('ahcb-'):
                    if any(e['detail'].startswith(COLONIES[c]+' Colony') for c in RELATED.get(r['code'],[r['code']])):
                        keys.append(k)
                elif k in thirteen and (d==e['date'] or d in e['mapDates']):
                    w,south,east,north=e['bounds']
                    if w-1.5<=lon<=east+1.5 and south-1.5<=lat<=north+1.5:keys.append(k)
            yield [d,'起' if s=='start' else '止','省/'+r['code']+'/'+r['start'],r['code'],
                   round(lon,5),round(lat,5),'','省界同期线索' if keys else '省界待核',keys]
    for owner in meta['levelMeta']['sources']:
        i=owner['id']
        if i not in BRITISH:continue
        for j,r in enumerate(owner['spans']):
            for s in ('start','until'):
                d=r[s]
                code=r['code']
                post=POSTS.get(code.removesuffix('-town'))
                if i in (67,485):
                    if code.startswith('T') and code[1:].isdigit():
                        keys=[k for k in calendar[d] if k.startswith('numbered-'+code[1:]+'-')]
                    else:keys=[k for k in calendar[d] if k.startswith('north-')]
                elif post:
                    keys=[post] if s=='start' and d[:4]==refs[post]['date'][:4] else []
                elif code=='chartered-provinces':
                    keys=[k for k in calendar[d] if k in thirteen]
                elif code.startswith('counties-'):
                    keys=[k for k in calendar[d] if k.startswith('ahcb-')]
                    if code.endswith('stanwix1768') and d=='1768-11-05':keys.append('stanwix-1768')
                else:keys=[]
                yield [d,'起' if s=='start' else '止','级/'+str(i)+'/'+str(j),names[i]+' '+r['code'],
                       '','',r.get('evidence',''),'分级同期线索' if keys else '分级待核',keys]


def island_view(refs):
    # Read the active selection rows, including their actual interval endpoints.
    # The SVG is a vector illustration of the four reviewed islands only.
    from north_america.colonies_corrections import day
    geometry=coasts.exterior()
    addresses={v:k for k,v in coasts.ADDRESS.items()}
    actual=[]
    for r in bp.pu.ROW.iter_unpack((DATA/bp.ROWS).read_bytes()):
        if r[2]==2 and coasts.active(r[3],*r[:2]):
            actual.append((addresses[r[-2:]],*r[:2],r[3]))
    if sorted(actual)!=sorted(coasts.periods(refs)):raise ValueError('Unexpected island periods')
    events={refs[k]['date']:k for items in coasts.TRANSFERS.values() for k in items}
    states=[]
    for t in [stamp(coasts.LO),*sorted(events)]:
        current={k:i for k,a,b,i in actual if a<=day(t)<b}
        states.append(dict(date=t,event=events.get(t),british=[k for k,i in current.items() if i in (523,525)]))
    return dict(states=states,paths={k:'M'+' '.join(f'{(x+6881000)/500+97:.3f},{(1865000-y)/500+14:.3f}'
                for x,y in g.exterior.coords)+'Z' for k,g in geometry.items()})


def link_replacements(records,refs,names,prior):
    """Keep the original evidence when the date, address or interior point moves."""
    job=revision.Revision(refs,prior)
    buf=bp.Product(bp.UNITS,{})
    buf.end=revision.baseline()[1][bp.UNITS][1]
    job.selections(buf.append)
    origins={job.target(n):n for n in revision.ACTIONS}
    lookup={}
    for old,replacements in job.updated.items():
        n=origins.get(old)
        if old[-2:]==job.target(58)[-2:]:n=58
        if old[4:6]==job.target(6)[4:6]:n=6
        if n:
            for q in replacements:lookup[q]=n
    for q in job.new:
        n,=[n for n in (1,8,338) if job.target(n)[-2:]==q[-2:]]
        lookup[q]=n
    current={tuple(r[:4]):r for r in records}
    def attach(row,n,state):
        links=[f'review-{n:03}',f'follow-{n}']
        row[8]=list(dict.fromkeys([k for k in links if k in refs]+row[8]))
        row[7]=state
    for q in bp.pu.ROW.iter_unpack((DATA/bp.ROWS).read_bytes()):
        if q not in lookup:continue
        n=lookup[q]
        addr='early-units.bin/%d/%d'%q[-2:]
        for date,side in zip(q[:2],('起','止')):
            row=current.get((stamp(date),side,addr,names[q[3]]))
            if row is not None:
                state='分期修订'
                if n in revision.CROSS:state='轮廓修复'
                if n==5:state='轮廓修复，史实待核'
                attach(row,n,state)
    # Existing successor faces now follow an unallocated interval. The
    # parent evidence explains the gap only, not the successor's date.
    borders={('1642-01-01','early-units.bin/81754236/37616'):79,
             ('1670-01-01','early-units.bin/73677880/104'):67,
             ('1670-01-01','early-units.bin/75070652/176'):124}
    refs['greenwich-jurisdictions']=dict(id='greenwich-jurisdictions',title='格林尼治与斯坦福的不同隶属',
        date='1642',kind='补查',status='后续范围待核',mapDates=['1642-01-01'],
        detail='格林尼治的签约者在该年转向新尼德兰，斯坦福仍接受纽黑文管辖。现存后继面横跨两处，不能据此将整面改给任何一方。',
        sources=['https://www.greenwichct.gov/DocumentCenter/View/59438/4-618-Lake-Avenue_Redacted#page=100'])
    for row in records:
        n=borders.get((row[0],row[2]))
        if n and row[1]=='起' and row[7]=='待查':
            attach(row,n,'前期撤色，后续范围待核')
            row[8].insert(0,'greenwich-jurisdictions' if n==79 else 'jadwin-deed-1672')


def report(output):
    parent=ed.mg.parent()
    refs,calendar,primary=sources()
    meta=ed.mg.read(POL+'.json')
    names={r['pointId']:r.get('zhName') or r['id'] for r in meta['polities']}
    records=list(parcels(refs,calendar,names))
    original=review.load(refs)
    prior=revision.prior_rows()
    observed=list(parcels(refs,calendar,names,prior,set(original)))
    reviewed=review.attach(observed,refs)
    following={r['n']:r for r in revision.follow(refs)}
    keys={tuple(r[:3]):r for r in observed}
    for entry in reviewed:
        n=entry[0]
        row=keys[tuple(entry[1:4])]
        result=following.get(n)
        fix=revision.ACTIONS.get(n,'')
        entry.extend([result['status'],result['when'],result['finding'],' | '.join(result['sources'])]
                     if result else ['']*4)
        entry.append(fix)
        if result:
            mark='follow-'+str(n)
            refs[mark]=dict(id=mark,title='补查 · '+entry[8],date=result['when'] or '未定',
                kind='补查',status=result['status'],sources=result['sources'],mapDates=[row[0]],
                detail=result['finding'])
            row[8].insert(1,mark)
            row[7]=result['status']
        if fix:
            refs[row[8][0]]['detail']+='　本次处理为'+fix
            row[7]='已处理'
    observed.sort(key=lambda r:original[tuple(r[:3])]['n'])
    for row in records:
        matches=keys.get(tuple(row[:3]))
        if matches and matches[3]==row[3]:row[7:]=matches[7:]
    link_replacements(records,refs,names,prior)
    extra=list(supplementary(refs,calendar,names,meta))
    islands=island_view(refs) if output else None
    if ed.mg.parent()!=parent:raise ValueError('Map changed during audit')
    counts=Counter(r[7]for r in records)
    print(parent,len(primary),len(refs),len(records),len(extra),dict(counts))
    if not output:return
    output.mkdir(parents=True,exist_ok=True)
    combined=sorted(records+extra)
    def write(name,header,rows):
        with (output/name).open('w',encoding='utf-8-sig',newline='') as stream:
            out=csv.writer(stream)
            out.writerow(header)
            out.writerows(rows)
    write('changes.csv',['地图日期','区间端','几何地址或记录','本期记录','经度','纬度','相邻记录或分级依据','核查结果',
                         '证据编号','相关记载','来源'],
          ([*row[:-1],' | '.join(row[-1]),' | '.join(refs[k]['date']+' '+refs[k]['title']for k in row[-1]),
            ' | '.join(dict.fromkeys(u for k in row[-1] for u in refs[k]['sources']))] for row in combined))
    header=['原序号','原地图日期','区间端','原几何地址','原记录','经度','纬度','原相邻记录',
            '位置','原核查结果','史料时间','结论及范围限制','关联事件','逐条来源','原面拓扑',
            '复核判断','复核时间','补查依据','新增来源','修改说明']
    write('reviewed-448.csv',header,reviewed)
    write('evidence-225.csv',header,(r for r in reviewed if r[9]=='证据不足'))
    write('unresolved-165.csv',header,(r for r in reviewed if r[9]==r[15]=='证据不足'))
    write('repairs.csv',header,(r for r in reviewed if r[-1]))
    write('events.csv',['日期','事件','类型','说明及引文','状态','事件编号','原图对应日','来源'],
          ([r['date'],r['title'],r['kind'],r['detail'],r['status'],k,' | '.join(r['mapDates']),
            ' | '.join(r['sources'])] for k,r in sorted(refs.items(),key=lambda item:item[1]['date'])))
    pending=Counter((r[0],r[3],r[7]) for r in combined if '待' in r[7] or r[7] in
                    {'仅核到图版','仅外框相交','授地与重现日期不同','分期偏差','证据不足'})
    write('review.csv',['地图日期','归属或图层','待查类型','涉及起止记录数'],
          ([*key,n]for key,n in sorted(pending.items())))
    payload = json.dumps(dict(revision=parent,events=refs,rows=combined,observed=observed,changes=len(records),counts=counts,islands=islands),
                         ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    page = Path(__file__).with_name('atlantic_ledger.html').read_text('utf8')
    (output/'index.html').write_text(page.replace('__PAYLOAD__',payload),encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--report',type=Path)
    report(parser.parse_args().report)
