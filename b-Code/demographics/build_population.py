"""DATA-018. Build the offline population field and co-registered ADM1 membership."""
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import shapefile
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from scipy.sparse import csr_matrix

from storage.operator_library import operators
from storage.point_names import PROVINCE, bind_admin
from storage.field_sources import ARCHIVE, DATA, BUILD
from storage.height_field_install import install

from terrain import build_global_fields as fields
W, H, TILE = fields.W, fields.H, fields.TILE
POP = ARCHIVE / 'GHSL' / 'R2023A' / 'GHS_POP_E2025_GLOBE_R2023A_4326_30ss_V1_0.zip'
ADMIN = ARCHIVE / 'NaturalEarth' / '5.1.1' / 'ne_10m_admin_1_states_provinces.zip'
POP_URL = 'https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_POP_GLOBE_R2023A/GHS_POP_E2025_GLOBE_R2023A_4326_30ss/V1-0/GHS_POP_E2025_GLOBE_R2023A_4326_30ss_V1_0.zip'
ADMIN_URL = 'https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_admin_1_states_provinces.zip'
FOLDER = '人口密度场'


def archive(path, url, digest, version, attribution):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            tmp = Path(folder) / path.name
            with urlopen(url, timeout=180) as response, tmp.open('wb') as out:
                shutil.copyfileobj(response, out, 1024 * 1024)
            if fields.digest(tmp) != digest:
                raise ValueError(f'Unexpected download: {path.name}')
            tmp.rename(path)
    if fields.digest(path) != digest:
        raise ValueError(f'Archive checksum mismatch: {path.name}')
    return dict(file=path.relative_to(DATA).as_posix(), bytes=path.stat().st_size, url=url,
                sha256=digest, version=version, attribution=attribution)


# Natural Earth subdivides these first-level units. Dissolve by parent, never by
# translated name. The British "region" attribute denotes a different tier.
PARENTS = {
    'GBR': {'ENG': '英格兰', 'SCT': '苏格兰', 'WLS': '威尔士', 'NIR': '北爱尔兰'},
    'BEL': {'Capital Region': '布鲁塞尔首都大区', 'Flemish': '弗拉芒大区', 'Walloon': '瓦隆大区'},
    'ITA': dict(zip(
        'Abruzzo|Apulia|Basilicata|Calabria|Campania|Emilia-Romagna|Friuli-Venezia Giulia|Lazio|Liguria|Lombardia|Marche|Molise|Piemonte|Sardegna|Sicily|Toscana|Trentino-Alto Adige|Umbria|Valle d\'Aosta|Veneto'.split('|'),
        '阿布鲁佐 普利亚 巴西利卡塔 卡拉布里亚 坎帕尼亚 艾米利亚-罗马涅 弗留利-威尼斯朱利亚 拉齐奥 利古里亚 伦巴第 马尔凯 莫利塞 皮埃蒙特 撒丁 西西里 托斯卡纳 特伦蒂诺-上阿迪杰 翁布里亚 瓦莱达奥斯塔 威尼托'.split(), strict=True)),
    'FRA': dict(zip(
        "Auvergne-Rhône-Alpes|Bourgogne-Franche-Comté|Bretagne|Centre-Val de Loire|Corse|Grand Est|Guadeloupe|Guyane française|Hauts-de-France|Martinique|Mayotte|Normandie|Nouvelle-Aquitaine|Occitanie|Pays de la Loire|Provence-Alpes-Côte-d'Azur|Réunion|Île-de-France".split('|'),
        '奥弗涅-罗讷-阿尔卑斯 勃艮第-弗朗什-孔泰 布列塔尼 中央-卢瓦尔河谷 科西嘉 大东 瓜德罗普 法属圭亚那 上法兰西 马提尼克 马约特 诺曼底 新阿基坦 奥克西塔尼 卢瓦尔河地区 普罗旺斯-阿尔卑斯-蓝色海岸 留尼汪 法兰西岛'.split(), strict=True)),
    'ESP': dict(zip(
        'Andalucía|Aragón|Asturias|Canary Is.|Cantabria|Castilla y León|Castilla-La Mancha|Cataluña|Ceuta|Extremadura|Foral de Navarra|Galicia|Islas Baleares|La Rioja|Madrid|Melilla|Murcia|País Vasco|Valenciana'.split('|'),
        '安达卢西亚 阿拉贡 阿斯图里亚斯 加那利群岛 坎塔布里亚 卡斯蒂利亚-莱昂 卡斯蒂利亚-拉曼恰 加泰罗尼亚 休达 埃斯特雷马杜拉 纳瓦拉 加利西亚 巴利阿里群岛 拉里奥哈 马德里 梅利利亚 穆尔西亚 巴斯克 瓦伦西亚'.split(), strict=True)),
}


def division(record):
    iso = record['adm0_a3']
    # The map's Hainan province includes the separately catalogued island group.
    if iso == 'CHN' and record['gu_a3'] == 'PFA':
        return 'CHN-1775', '海南省'
    # Use the same country aliases as the baseline map. Do not rank the
    # districts of a single dependency as multiple national first-level units.
    if iso in TERRITORIES:
        return iso, TERRITORIES[iso][1]
    if iso in PARENTS:
        key = record['gu_a3' if iso == 'GBR' else 'region']
        return iso + ':' + key, PARENTS[iso][key]
    name = record['name_zh'] or record['name_en'] or record['name']
    return record['adm1_code'], name


TERRITORIES = {
    'NCL': ('FRA', '新喀里多尼亚'), 'PYF': ('FRA', '法属波利尼西亚'),
    'ATF': ('FRA', '法属南部领地'), 'SPM': ('FRA', '圣皮埃尔和密克隆'),
    'WLF': ('FRA', '瓦利斯和富图纳'), 'BLM': ('FRA', '圣巴泰勒米'),
    'MAF': ('FRA', '法属圣马丁'), 'HKG': ('CHN', '香港特别行政区'),
    'MAC': ('CHN', '澳门特别行政区'), 'TWN': ('CHN', '台湾省'),
}


def admin_grid():
    shapes = []
    ids, units = {}, [None]
    with shapefile.Reader(str(ADMIN)) as reader:
        for feature in reader.iterShapeRecords():
            record, shape = feature.record, feature.shape
            key, name = division(record)
            if not name or not key:
                continue
            if key not in ids:
                ids[key] = len(units)
                iso = record['adm0_a3']
                units.append(dict(id=key, name=name, iso=TERRITORIES[iso][0] if iso in TERRITORIES else iso))
            shapes.append((shape.__geo_interface__, ids[key]))
    if not 3000 < len(units) < 65536:
        raise ValueError('Incomplete administrative index')
    grid = rasterize(shapes, out_shape=(H, W), transform=from_bounds(-180, -90, 180, 90, W, H),
                     fill=0, dtype=np.uint16, all_touched=False)
    return grid, units


def coastal_units(admin, j, population):
    # The two coasts are generalized differently. For an inhabited, unassigned
    # cell accept only unanimous nonzero neighbours in the nearest ring.
    # Read the original raster throughout, so an inferred cell never propagates.
    codes = admin[j:j+TILE].copy()
    ys, xs = np.nonzero((codes == 0) & (population > 0))
    chosen = np.zeros_like(xs, dtype=admin.dtype)
    ambiguous = np.zeros_like(xs, dtype=bool)
    for distance in (1, 2, 4, 5):
        pending = np.flatnonzero(chosen == 0)
        if not len(pending):
            break
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                if dx*dx + dy*dy != distance:
                    continue
                other = admin[np.clip(j+ys[pending]+dy, 0, H-1), (xs[pending]+dx) % W]
                prior = chosen[pending]
                ambiguous[pending] |= (other != 0) & (prior != 0) & (other != prior)
                chosen[pending] = np.maximum(prior, other)
    codes[ys, xs] = np.where(ambiguous, 0, chosen)
    return codes


def overlap(source_size, size, offset=0, spacing=None):
    """Fraction of each source cell assigned to a target cell along one axis."""
    spacing = spacing or size/source_size
    bounds = offset + np.arange(source_size+1) * spacing
    left, right = bounds[:-1], bounds[1:]
    first = np.floor(left).astype(int)
    count = np.ceil(right).astype(int) - first
    src = np.repeat(np.arange(source_size), count)
    dst = np.arange(len(src)) + np.repeat(first - np.cumsum(count) + count, count)
    ratio = (np.minimum(right[src], dst + 1) - np.maximum(left[src], dst)) / spacing
    ok = (dst >= 0) & (dst < size) & (ratio > 0)
    return csr_matrix((ratio[ok].astype('f4'), (dst[ok], src[ok])), shape=(size, source_size))


def population_bands(image, admin, totals):
    dx, dy = image.res
    x, y = image.bounds.left, image.bounds.top
    if not np.allclose([dx, dy], [1/120, 1/120]) or image.crs.to_epsg() != 4326:
        raise ValueError(f'Unexpected GHS-POP geometry: {image.bounds}, {image.res}, {image.crs}')
    previous = 0
    across = overlap(image.width, W, (x+180)*W/360, dx*W/360)
    down = overlap(image.height, H, (90-y)*H/180, dy*H/180)
    # GHS-POP records people per cell. Distribute counts by overlap and never
    # apply latitude weights again to population. Missing cells stay missing.
    for j in range(0, H, TILE):
        weights = down[j:j+TILE]
        band = np.full((TILE, W), np.nan, dtype='<f4')
        if weights.nnz:
            a, b = weights.indices.min(), weights.indices.max()+1
            block = image.read(1, window=((int(a), int(b)), (0, image.width)), out_dtype='float32')
            unique = block[previous-int(a):]
            totals['source'] += np.sum(unique[unique>=0], dtype='f8')
            previous = int(b)
            valid = np.isfinite(block) & (block >= 0)
            def project(values):
                return (across @ (weights[:, a:b] @ values).T).T
            band = project(np.where(valid, block, np.float32(0)))
            band[project(valid.astype('f4')) == 0] = np.nan
        totals['output'] += np.nansum(band, dtype='f8')
        density = operators().import_population(band[None], [90-j*360/W], 360/W)[0]
        yield np.stack((density, coastal_units(admin, j, band)), axis=-1)


def build():
    sources = [
        archive(POP, POP_URL, 'cec59a706722493bc670bb53503ce4a2f9b9850aab76dbf9f21fb94746d01195', 'GHS-POP R2023A E2025',
                'Schiavina, Freire, Carioli & MacManus (2023), European Commission JRC, GHS-POP R2023A, '
                'https://doi.org/10.2905/2FF68A52-5B5B-4A22-8F40-C41DA8332CFE, 2025 projection adapted to Nomos grid'),
        archive(ADMIN, ADMIN_URL, 'efc59726337323058f9446210adc96673179cd344e053666ee3d28cb58ba2b05',
                '5.1.1', 'Natural Earth Admin 1, public domain'),
    ]
    grid, units = admin_grid()
    print(f'{len(units)-1} administrative units', flush=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as work:
        stage = Path(work)
        totals = dict(source=0., output=0.)
        with zipfile.ZipFile(POP) as z:
            tif = next(n for n in z.namelist() if n.lower().endswith('.tif'))
            with z.open(tif) as src, (stage/'pop.tif').open('wb') as dst:
                shutil.copyfileobj(src, dst, 1024*1024)
        with rasterio.open(stage/'pop.tif') as image:
            fields.write_field(stage, 'populationDensity', population_bands(image, grid, totals),
                ['populationDensity', 'admin1'], ['people/km^2', 'index'], sources, '30 arc seconds',
                [-180, -90, 180, 90], 'Sum-preserving grid overlap normalized per spherical km²; ADM1 by geographic cell centre, unanimous adjacent land for inhabited coastal gaps')
        if not 7e9 < totals['output'] < 9e9 or not np.isclose(totals['source'], totals['output'], rtol=1e-6):
            raise ValueError(f'Unexpected global population: {totals}')
        folder = stage/FOLDER
        (stage/'populationDensity').rename(folder)
        meta = json.loads((folder/'field.json').read_text(encoding='utf8'))
        with (folder/'tiles.bin').open('rb') as packed:
            for row in range(H//TILE):
                for col in range(W//TILE):
                    raw = packed.read(TILE*TILE*8)
                    if hashlib.sha256(raw).hexdigest() != meta['sha256'][f'{row}-{col}.bin']:
                        raise ValueError(f'Population checksum failed at {row}-{col}')
                    if np.frombuffer(raw, dtype='<f4')[1::2].max() >= len(units):
                        raise ValueError('Unknown administrative unit')
            if packed.read(1):
                raise ValueError('Unexpected trailing population data')
        meta.update(year=2025, width=W, height=H, tile=TILE, total=totals['output'], sourceTotal=totals['source'])
        points = json.loads((BUILD/PROVINCE).read_bytes())
        bind_admin(points, meta, units)
        (stage/PROVINCE).parent.mkdir()
        fields.write_json(stage/PROVINCE, points)
        fields.write_json(folder/'field.json', meta)
        (BUILD/FOLDER).mkdir(exist_ok=True)
        install(stage, BUILD, [Path(PROVINCE), Path(FOLDER)/'tiles.bin', Path(FOLDER)/'field.json'])
        print(f'Population totals: {totals}', flush=True)


if __name__ == '__main__':
    build()
