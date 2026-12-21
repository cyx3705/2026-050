"""DATA-094. Reviewed exceptions tied to the pinned boundary and witness sets."""
from pathlib import Path
import json

# Geographic entries carry no sovereign claim. Keep them separate from empires.
EXTRA = {
    580: ('Severnaya Zemlya', '北地群岛（未定属）'),
    581: ('Franz Josef Land', '法兰士约瑟夫地群岛（未定属）'),
    582: ('Emirate of Jabal Shammar', '舍迈尔山酋长国'),
    583: ('Emirate of Riyadh', '利雅得酋长国'),
    584: ('Kingdom of Hejaz', '汉志王国'),
    585: ('Aden Protectorate', '亚丁保护地'),
    586: ('Rub al Khali', '鲁卜哈利沙漠（部族地区）'),
    587: ('New Hebrides', '新赫布里底群岛（英法共管）'),
    588: ('Marion Island', '马里恩岛（未定属）'),
    589: ('Ushakov Island', '乌沙科夫岛（未定属）'),
    590: ('Heard Island', '赫德岛（未定属）'),
    591: ('Vize Island', '维泽岛（未定属）'),
}
# Explicit links to existing topology units, not population raster codes.
# Only valid when the receiving unit already has the reviewed owner on this date.
PROVINCES = {
    5:396705, 9:328447, 16:323622, 22:797521, 23:806790, 35:323622,
    38:73808, 41:804100, 52:185505, 55:384241, 61:63316, 64:176764,
    71:462934, 73:836440, 77:462255, 83:396705, 84:444996,
    90:374874, 91:384241, 95:132000, 100:860493, 101:397175,
}
ANTARCTIC = {1,28,39,40,45,57,68,78,89}
ARC = {8,11,13,56}
AOF = {3,4,12,17,26}

SECOND_PROVINCES = {
    102:868399, 106:384241, 113:315411, 118:860988, 119:837889,
    122:909719, 127:854071, 129:315411, 132:911841, 137:461494,
    140:806790, 142:797521, 144:901559, 167:901559, 169:909719,
    171:860988, 172:805796, 174:868180, 178:787290, 187:872836, 196:805796,
}


def large_rules():
    result = {}
    for start,stop in ((1,30),(30,59),(59,88)):
        path = Path(__file__).with_name(f'gap_large_{start:02d}.json')
        batch = {int(k):v for k,v in json.loads(path.read_bytes()).items()}
        if set(batch)!=set(range(start,stop)):
            raise ValueError('Incomplete area-based review: '+path.name)
        for name,schedule,note,url,*extra in batch.values():
            if not name or not note or not url.startswith('https://') or not schedule:
                raise ValueError('Missing evidence in '+path.name)
            years = [year for year,_ in schedule]
            if years!=sorted(set(years)):
                raise ValueError('Unordered schedule: '+name)
        result.update(batch)
    return result


def second_rules():
    result = {}
    for start, stop in ((101,135), (135,168), (168,201)):
        path = Path(__file__).with_name(f'gap_{start}.json')
        batch = {int(k):v for k,v in json.loads(path.read_bytes()).items()}
        if set(batch) != set(range(start,stop)):
            raise ValueError(f'Incomplete review in {path.name}')
        result.update(batch)
    return result


def rules():
    result = {}
    for name in ('east','west','south'):
        obj = json.loads(Path(__file__).with_name('gap_'+name+'.json').read_bytes())
        for k, row in obj.items():
            if int(k) in result:
                raise ValueError('Duplicate review '+k)
            result[int(k)] = row
    for k in (27,42,79,80,97):
        result[k] = ['新赫布里底群岛', [[1900,587]], '英法联合海军委员会，1906 年建立共管体制',
                     'https://www.auckland.ac.nz/en/news/2016/09/07/architectural-traces-western-pacific-archives.html']
    for k in ANTARCTIC:
        result[k] = ['南极大陆及岛屿', [[1900,293]], '沿用南极洲地理单元，不划归声索国',
                     'https://www.ats.aq/e/antarctictreaty.html']
    for k in ARC:
        result[k] = ['北地群岛', [[1900,580],[1916,23],[1918,36]],
                     '以俄国通告年份标记图集归属，之前单列未定属',
                     'https://history.state.gov/historicaldocuments/frus1923v01/d166']
    for k in (44,51):
        result[k] = ['法兰士约瑟夫地群岛', [[1900,581]], '1926 年前不倒推苏联主权',
                     'https://www.austriaca.at/0xc1aa5572%200x003b6140.pdf']
    for k in AOF:
        result[k] = ['法属西非', [[1904,285]], '1904 年改组期间沿用联邦层级，不表示沙漠腹地实控',
                     'https://mjp.univ-perp.fr/constit/aof.htm']
    result[2] = ['阿拉伯半岛与邻区', [], '分区分期，荒漠及游牧边界为近似。详见 DATA-094',
                 'https://www.loc.gov/item/2021668724/']
    if set(result) != set(range(1,102)):
        raise ValueError('Incomplete review')
    return result


def arabia(year, province, modern, atom):
    # The modern identity selects the reviewed geographic subregion only.
    # These assignments are restricted to the empty periods of component 2.
    if modern in (219, 0):
        return 219  # Kuwait including the small offshore remnants
    if modern == 146:
        return 18 if year < 1915 else 146
    if modern == 107:
        return 18 if year < 1918 else 29
    if modern == 110:
        return 18 if year < 1919 else 584
    if modern == 227:
        if atom == 756212 or province in (755627,758565,754689,754898,754902,755086,755219):
            return 585
        if province == 754452:
            return 189
        if province == 755143 and atom != 755143:
            return 585
        if year >= 1919:
            return 136
        return 18
    if modern != 188 or year >= 1920:
        raise ValueError((year, province, modern, atom))
    if province in (744513,749204,750977):
        return 18 if year < 1917 else 584
    if province in (748187,748881,749719):
        return 582
    if province in (754014,753943):
        return 18 if atom == 753943 else 586
    if province == 756262 or atom in (756262,758421):
        return 586
    if province in (752077,752362,754686):
        transition = {752077:1906,752362:1902,754686:1913}[province]
        return 583 if year >= transition else (18 if province == 754686 else 582)
    raise ValueError((year,province,modern,atom))


def resolve(rule, atom, year):
    schedule = rule[4].get(str(atom),rule[1]) if len(rule)>4 else rule[1]
    return max((start,owner) for start,owner in schedule if start<=year)[1]
