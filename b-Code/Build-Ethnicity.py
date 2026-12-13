"""DATA-021. Regional settlement polygons and UN national/ethnic counts are separate observations."""
import hashlib
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pycountry
import requests
from lxml import html
from requests.adapters import HTTPAdapter
from shapely.geometry import shape, mapping
from shapely import set_precision
from urllib3.util.retry import Retry

from field_sources import ARCHIVE, DATA
from us_census import build_us
from demographic_display import ethnicity as build_display, group_color
from height_field_install import install

SOURCE = ARCHIVE / 'Ethnicity'
UN = 'https://data.un.org/Data.aspx?d=POP&f=tableCode%3A26%3BareaCode%3A0%3BsexCode%3A0'
HEG = 'https://icr.ethz.ch/data/heg/HEG.geojson'
GEO = 'https://icr.ethz.ch/data/epr/geoepr/GeoEPR-2023.geojson'


def source(name, url):
    path = SOURCE / name
    if not path.exists():
        with requests.Session() as client:
            client.mount('https://', HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
            result = client.get(url, timeout=90)
            result.raise_for_status()
            if name.endswith('.html') and b'DataContainer' not in result.content:
                raise ValueError('UNdata table missing: ' + url)
            path.with_suffix('.tmp').write_bytes(result.content)
            path.with_suffix('.tmp').replace(path)
    return path.read_bytes()


def un_page(code='', order='desc'):
    url = UN + ('%3BcountryCode%3A' + code if code else '') + '&s=refYear:desc,datum:' + order
    raw = source(f'UN26-{code or "index"}-{order}.html', url)
    return html.fromstring(raw.decode('utf8')), url


def records(page):
    return [[c.text_content().strip() for c in row] for row in page.xpath('//div[@class="DataContainer"]//tr[td]')]


def survey(code):
    doc, _ = un_page(code)
    rows = records(doc)
    if len(rows) == 50 and rows[0][1] == rows[-1][1]:
        rows += [row for row in records(un_page(code, 'asc')[0]) if row not in rows]
    return rows


def download():
    SOURCE.mkdir(parents=True, exist_ok=True)
    source('GeoEPR-2023.geojson', GEO)
    doc, _ = un_page()
    codes = [x.get('value').split('%3a')[-1] for x in doc.xpath('//input[starts-with(@value,"countryCode")]')]
    if len(set(codes)) < 100:
        raise ValueError('Incomplete UN table index')
    with ThreadPoolExecutor(3) as pool:
        return dict(zip(codes, pool.map(survey, codes)))


# UN table 26 can include multiple responses, subtotals and different concepts.
# Never infer the missing tail of a paged series or normalise overlapping counts.
def population(code, rows):
    area = pycountry.countries.get(numeric=code.zfill(3))
    if not area or not rows:
        return None
    year = rows[0][1]
    rows = [r for r in rows if r[1] == year]
    if any(r[2:4] != ['Total', 'Both Sexes'] or r[0] != rows[0][0] for r in rows):
        raise ValueError('unexpected UN dimensions')
    record = dict(area=rows[0][0], year=int(year), url=un_page(code)[1], series=rows[0][5])
    values = {}
    for r in rows:
        value = r[8].replace(',', '')
        if r[4] in values or not value.isdecimal() or r[5:8] != rows[0][5:8] or not r[6].startswith('Final figure'):
            return area.alpha_3, record
        values[r[4]] = int(value)
    total = values.pop('Total', 0)
    if total and len(values) >= 2 and sum(values.values()) == total:
        record.update(total=total, groups=sorted(
            [dict(name=k, people=v) for k, v in values.items() if v], key=lambda x: -x['people']))
    return area.alpha_3, record


# GeoEPR state names that differ from the ISO country directory.
ALIASES = {
    'Belarus (Byelorussia)': 'BLR', 'Bosnia-Herzegovina': 'BIH', 'Brunei': 'BRN',
    'Cambodia (Kampuchea)': 'KHM', 'Congo, Democratic Republic of (Zaire)': 'COD',
    "Cote D'Ivoire": 'CIV', 'Iran (Persia)': 'IRN', 'Italy/Sardinia': 'ITA', 'Kosovo': 'XKX',
    'Macedonia (FYROM/North Macedonia)': 'MKD', 'Myanmar (Burma)': 'MMR', 'Rumania': 'ROU',
    'Russia (Soviet Union)': 'RUS', 'Sri Lanka (Ceylon)': 'LKA', 'Surinam': 'SUR',
    'Tanzania (Tanganyika)': 'TZA', 'Turkey (Ottoman Empire)': 'TUR',
    'Vietnam, Democratic Republic of': 'VNM', 'Yemen (Arab Republic of Yemen)': 'YEM',
    'Zimbabwe (Rhodesia)': 'ZWE',
}


def settlements():
    raw = source('GeoEPR-2023.geojson', GEO)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != '4f1f3bf9614f62bbe04689a73b006fdb1db6f37d546523fef73c5671376e3d8e':
        raise ValueError('Recheck GeoEPR-2023 source revision')
    result = []
    for item in json.loads(raw)['features']:
        p = item['properties']
        if p['to'] != 2023 or p['type'] not in ('Regional & urban', 'Regionally based'):
            continue
        # Keep separate, possibly overlapping areas. Exclude statewide, dispersed
        # and purely urban classifications without a regional footprint.
        geom = shape(item['geometry'])
        if geom.is_empty:
            continue
        geom = set_precision(geom.buffer(0).simplify(.015), .0001)
        if geom.is_empty:
            raise ValueError(p['group'])
        polygons = [geom] if geom.geom_type == 'Polygon' else geom.geoms
        parts = [dict(bounds=g.bounds, rings=mapping(g)['coordinates']) for g in polygons]
        point = max(polygons, key=lambda g: g.area).representative_point()
        area = p['statename']
        iso = ALIASES.get(area) or pycountry.countries.lookup(area).alpha_3
        result.append(dict(id=p['gwgroupid'], iso=iso, area=area, name=p['group'],
                           lon=point.x, lat=point.y, parts=parts))
    if len(result) != 577 or len({r['id'] for r in result}) != len(result):
        raise ValueError('incomplete regional polygons')
    return result


# DATA-023. Context supplies display colours and labels only. Neither these masks
# nor their areas are valid inputs to national composition tables.
def context_layers(regions):
    from collections import Counter
    from shapely import STRtree, union_all, get_parts
    from shapely.geometry import Polygon, box
    from shapely.ops import polylabel

    raw = source('HEG.geojson', HEG)
    if hashlib.sha256(raw).hexdigest() != '05ea664849d1a4ce6e807e5ef796daba933b0693079d1b7ad58e573d70db156b':
        raise ValueError('Recheck HEG version and latest time slice')
    records = []
    higher = [Polygon(part['rings'][0], part['rings'][1:]) for r in regions for part in r['parts']]
    for kind, content in [('heg', raw), ('statewide', source('GeoEPR-2023.geojson', GEO))]:
        index = STRtree(higher)
        for item in json.loads(content)['features']:
            p = item['properties']
            if kind == 'heg':
                if p['To'] != 2020:
                    continue
                group = dict(id='heg-'+str(p['EthnicId']), name=p['EthnicName'].split(' [')[0], area='Europe')
            else:
                if p['to'] != 2023 or p['type'] != 'Statewide':
                    continue
                area = p['statename']
                iso = ALIASES.get(area) or pycountry.countries.lookup(area).alpha_3
                group = dict(id=p['gwgroupid'], name=p['group'], area=area, iso=iso)
            geom = set_precision(shape(item['geometry']).buffer(0).simplify(.015), .0001)
            polygons = list(get_parts(geom))
            if not polygons or any(g.geom_type != 'Polygon' for g in polygons):
                raise ValueError(group)
            parts = [dict(bounds=g.bounds, rings=mapping(g)['coordinates']) for g in polygons]
            # Keep original footprints for hit testing, but never anchor a broad
            # label inside a more specific settlement or on a tiny leftover sliver.
            primary = max(polygons, key=lambda g:g.area)
            covering = index.geometries.take(index.query(primary, predicate='intersects'))
            visible = primary.difference(union_all(covering, grid_size=.0001), grid_size=.0001)
            anchors = []
            for patch in sorted(get_parts(visible), key=lambda g:-g.area)[:3]:
                if patch.area < primary.area * .035 or patch.geom_type != 'Polygon':
                    continue
                w,s,e,n = patch.bounds
                centre = polylabel(patch, tolerance=max(e-w,n-s)*.015)
                anchors.append([centre.x, centre.y])
                for crop in [box(w,s,(w+e)/2,n), box((w+e)/2,s,e,n)]:
                    half = patch.intersection(crop)
                    if half.area > patch.area*.22:
                        pt = half.representative_point()
                        if patch.contains(pt):
                            anchors.append([pt.x,pt.y])
            records.append(dict(**group, kind=kind, parts=parts, anchors=anchors))
            higher.extend(polygons)
    counts = Counter(r['kind'] for r in records)
    if counts != {'heg':111, 'statewide':55}:
        raise ValueError(counts)
    # Nationwide coverage can include several groups. Never select one as majority.
    totals = Counter(r['iso'] for r in records if r['kind']=='statewide')
    for r in records:
        if r['kind']=='statewide' and totals[r['iso']]>1:
            r['anchors'] = []
    return records


def build():
    data = download()
    tables = dict(result for code, rows in data.items() if (result := population(code, rows)))
    if len(tables) != len(data) or sum('groups' in row for row in tables.values()) < 50:
        raise ValueError('Incomplete national tables')
    supplements = json.loads(Path(__file__).with_name('ethnicity-official.json').read_text(encoding='utf8'))
    for code, row in supplements.items():
        if not pycountry.countries.get(alpha_3=code) or not row['source'].startswith('https://') or not row['reason']:
            raise ValueError(code)
        if row['basis'] == 'government':
            if sum(g['people'] for g in row['groups']) != row['total']:
                raise ValueError(code)
        elif row['basis'] != 'undivided' or 'groups' in row:
            raise ValueError(code)
    field = dict(supplements=supplements, id='ethnicity', version=1, crs='EPSG:4326', year=2023,
                 source=GEO, license='GeoEPR 2023 · Vogt et al. · CC BY-NC-SA 4.0',
                 populationSource='UNSD · UNdata POP 26', tables=tables, regions=settlements())
    field['context'] = context_layers(field['regions'])
    field['contextSource'] = dict(heg=HEG, year=2020, license='HEG 1.0 · Müller-Crepon & Girardin · CC BY-NC-SA 4.0',
                                  statewide=GEO, priority=['regions','heg','statewide'])
    # Preserve legacy palette indices for all other countries.
    for key in ('regions','context'):
        for i,r in enumerate(field[key]):
            r['paletteIndex']=i if key=='regions' else sum(a['kind']==r['kind'] for a in field[key][:i])
            r['color'] = group_color(r)
        field[key]=[r for r in field[key] if r.get('iso')!='USA']
    root = DATA / '民族场'
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        field['usCensus']=build_us(stage)
        (stage / 'field.json').write_text(json.dumps(field, ensure_ascii=False, separators=(',', ':'), allow_nan=False), encoding='utf8')
        build_display(stage, stage / 'settlements.png')
        install(stage, root, ['us-tracts.png', 'us-tracts.bin.gz','settlements.png','field.json'])
    print(len(field['regions']), 'regional groups,', len(tables), 'UN areas,',
          sum('groups' in row for row in tables.values()), 'balanced series')


if __name__ == '__main__':
    build()
