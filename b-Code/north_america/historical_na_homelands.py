"""Independent, source-derived reference polygons for Indigenous North America.

This layer reproduces Driver et al.'s 1953 ethnolinguistic map as vectorized in
2025. It is a multi-century reference, not a dated sovereignty or occupancy map.
"""

from project_paths import PROJECT_ROOT
from hashlib import sha256
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

import shapefile
import shapely
from pyproj import CRS, Transformer
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, shape
from shapely.ops import transform


SOURCE_URL = "https://doi.org/10.5281/zenodo.17289576"
ARTICLE_URL = "https://doi.org/10.5334/joad.185"
RECORD_ID = "17289576"
DATA_NAME = "Driver et al 1953 Ethnolinguistic territories of America"
SOURCE_PERIOD = "1500-01-01"
SOURCE_UNTIL = "2001-01-01"  # broad reference envelope only; not polygon-specific dates
CHUNK_BYTES = 2_000_000
RETRIES = 5
CACHE = PROJECT_ROOT / "b-Data/源数据/NA-Homelands"

# SHA-256 locks for the five source shapefile components from Zenodo record 17289576.
FILES = {
    ".shp": (24_115_396, "1339480bd5cdb2b92bd5729578e5704e929b95d634a144f701b7571effe49356"),
    ".shx": (4_772, "6eca93e3f92d9dfe7bfc271d6bfc3b0c792bc4f627c5144f3be98846dc69c431"),
    ".dbf": (199_274, "9da7f53ef3be120ad360e8859430f7cfedf6c347942d0035f8ee6a94aab073f5"),
    ".prj": (466, "196efbc101bdf96bb8f05e963169714226001a34667d8ad3ac3473d1761e3d1e"),
    ".cpg": (5, "3ad3031f5503a4404af825262ee8232cc04d4ea6683d42c5dd0a2f2a27ac9824"),
}

NAME_ZH = {
    "Cherokee": "切罗基", "Creek": "穆斯科吉", "Navaho": "纳瓦霍",
    "Plains Cree": "平原克里", "Plains Ojibwa": "平原奥吉布瓦", "Teton": "提顿（拉科塔）",
    "Assiniboin": "阿西尼博因", "Santee Dakota": "桑蒂达科他", "Yankton": "扬克顿",
    "Yanktonai": "扬克托奈", "Mandan": "曼丹", "Hidatsa": "希达察", "Arikara": "阿里卡拉",
    "Shawnee": "肖尼", "Kickapoo": "基卡普", "Miami": "迈阿密", "Gros Ventre": "格罗文特",
    "Potawatomi": "波塔瓦托米", "Ottawa": "奥达瓦", "Delaware": "莱纳佩",
    "Illinois": "伊利诺伊", "Missouri": "密苏里", "Iowa": "艾奥瓦", "Oto": "奥托",
    "Sauk": "索克", "Fox": "梅斯克瓦基（福克斯）", "Winnebago": "霍成克",
    "Quapaw": "夸保", "Menomini": "梅诺米尼", "Erie": "伊利", "Cayuga": "卡尤加",
    "Onondaga": "奥农达加", "Tuscarora": "塔斯卡罗拉", "Susquehanna": "萨斯奎汉纳",
    "Powhatan": "波瓦坦", "Pequot": "佩科特", "Wampanoag": "万帕诺亚格",
    "Timucua": "蒂穆夸", "Beothuk": "贝奥图克", "Penobscot": "佩诺布斯科特",
    "Bannock": "班诺克", "Modoc": "莫多克", "Washo": "瓦肖", "Yakima": "雅基马",
    "Chiricahua": "奇里卡瓦", "Mescalero": "梅斯卡莱罗", "Lipan": "利潘", "Kiowa Apache": "基奥瓦阿帕奇",
    "Chipewyan": "奇佩维安", "Koyukon": "科尤孔", "Tanana": "塔纳纳",
    "Tutchone": "图琼", "Southern Tutchone": "南图琼", "Tanaina": "德奈纳",
    "Sarsi": "萨西", "Yellowknife": "黄刀", "Carrier": "达凯尔", "Kutenai": "库特奈",
    "Kutchin": "格威钦", "Dogrib": "特里乔", "Slave": "斯拉维", "Hare": "黑尔",
    "Mackenzie Eskimo": "麦肯齐因纽特", "Caribou Eskimo": "驯鹿因纽特",
    "Copper Eskimo": "铜因纽特", "Tahltan": "塔尔坦", "Sekani": "塞卡尼",
    "Taino of Cuba": "古巴泰诺", "Taino of Haiti and Santo Domingo": "伊斯帕尼奥拉泰诺",
    "Maya of Yucatan": "尤卡坦玛雅", "Lacandon": "拉坎敦", "Quiche": "基切",
    "Coahuiltec": "科阿韦尔特克", "Tarasco": "普雷佩查", "Zapote": "萨波特克",
    "Abenaki": "阿贝纳基", "Algonquin": "阿尔冈昆", "Apache": "阿帕奇",
    "Arapaho": "阿拉帕霍", "Blackfoot": "黑脚", "Caddo": "卡多",
    "Catawba": "卡托巴", "Cheyenne": "夏延", "Chickasaw": "奇克索",
    "Chinook": "奇努克", "Choctaw": "乔克托", "Comanche": "科曼奇",
    "Cree": "克里", "Crow": "克罗", "Haidan": "海达",
    "Haida": "海达", "Hopi": "霍皮", "Huron": "休伦（温达特）",
    "Iroquois": "易洛魁", "Inuit": "因纽特", "Kiowa": "基奥瓦",
    "Lakota": "拉科塔", "Maya": "玛雅", "Micmac": "米克马克",
    "Mohawk": "莫霍克", "Muskogee": "马斯科吉（克里克）", "Navajo": "纳瓦霍",
    "Nez Perce": "内兹珀斯", "Ojibwa": "奥吉布瓦", "Omaha": "奥马哈",
    "Oneida": "奥奈达", "Osage": "奥塞奇", "Pawnee": "波尼",
    "Pueblo": "普韦布洛", "Seminole": "塞米诺尔", "Seneca": "塞内卡",
    "Shoshone": "肖肖尼", "Sioux": "苏族", "Tlingit": "特林吉特",
    "Tsimshian": "特西姆西安", "Ute": "犹特", "Wichita": "威奇托",
    "Yuma": "尤马", "Zuni": "祖尼", "Aztec": "阿兹特克",
    "Mexica": "墨西加", "Mixtec": "米斯特克", "Zapotec": "萨波特克",
    "Tarascan": "普雷佩查（塔拉斯卡）", "Yaqui": "雅基", "Mayo": "马约",
    "Miskito": "米斯基托", "Pima": "皮马", "Tarahumara": "塔拉乌马拉",
    "Wintun": "温通", "Miwok": "米沃克", "Pomo": "波莫",
    "Yokuts": "约库特", "Chumash": "丘马什", "Karankawa": "卡兰卡瓦",
    "Tonkawa": "通卡瓦", "Coahuiltecan": "科阿韦尔特克",
}

FAMILY_ZH = {
    "Algonquian": "阿尔冈昆语族", "Athapaskan": "阿萨巴斯卡语族",
    "Eskimo-Aleut": "因纽特-阿留申语族", "Iroquoian": "易洛魁语族",
    "Siouan": "苏语族", "Uto-Aztecan": "犹他-阿兹特克语族",
    "Yuman": "尤曼语族", "Salish": "萨利希语族", "Mayan": "玛雅语族",
    "Muskhogean": "穆斯科吉语族", "Otomanguean": "奥托-曼格语系",
    "Caddoan": "卡多语族", "Tlingit": "特林吉特语", "Wakashan": "瓦卡什语族",
    "Chibchan": "奇布查语系", "Arawak": "阿拉瓦克语系", "Mixe-Zoquean": "米谢-索克语系",
    "Mizocuavean": "米谢-索克语系（原图分类）", "Unknown": "未知或未分类",
}


def _hash_file(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _download_component(extension, size, expected_sha):
    CACHE.mkdir(parents=True, exist_ok=True)
    filename = DATA_NAME + extension
    target = CACHE / filename
    if target.is_file() and target.stat().st_size == size and _hash_file(target) == expected_sha:
        return target

    partial = CACHE / (filename + ".part")
    if target.exists():
        target.unlink()
    if partial.exists() and partial.stat().st_size > size:
        partial.unlink()

    url = (f"https://zenodo.org/api/records/{RECORD_ID}/files/"
           f"{quote(filename, safe='')}/content")
    while (partial.stat().st_size if partial.exists() else 0) < size:
        start = partial.stat().st_size if partial.exists() else 0
        end = min(size - 1, start + CHUNK_BYTES - 1)
        for attempt in range(RETRIES):
            try:
                request = Request(url, headers={"Range": f"bytes={start}-{end}"})
                with urlopen(request, timeout=120) as response:
                    expected_length = end - start + 1
                    if response.status != 206 or int(response.headers.get("Content-Length", "-1")) != expected_length:
                        raise ValueError(f"Unexpected partial response for {filename}")
                    block = response.read()
                if len(block) != expected_length:
                    raise ValueError(f"Truncated download for {filename}")
                with partial.open("ab") as stream:
                    stream.write(block)
                break
            except (HTTPError, URLError, TimeoutError, OSError, ValueError):
                if attempt + 1 == RETRIES:
                    raise
                sleep(2 * (attempt + 1))

    if partial.stat().st_size != size or _hash_file(partial) != expected_sha:
        raise ValueError(f"Source checksum mismatch for {filename}; remove the bad cache file and retry")
    partial.replace(target)
    return target


def _source_files():
    return {extension: _download_component(extension, *lock) for extension, lock in FILES.items()}


def _polygonal(geometry):
    if geometry.is_empty:
        return GeometryCollection()
    if geometry.geom_type in {"Polygon", "MultiPolygon"}:
        return geometry
    pending = list(geometry.geoms) if hasattr(geometry, "geoms") else []
    polygons = []
    while pending:
        part = pending.pop()
        if part.is_empty:
            continue
        if part.geom_type == "Polygon":
            polygons.append(part)
        elif part.geom_type == "MultiPolygon":
            polygons.extend(part.geoms)
        elif hasattr(part, "geoms"):
            pending.extend(part.geoms)
    return shapely.union_all(polygons) if polygons else GeometryCollection()


def _read_records():
    files = _source_files()
    reader = shapefile.Reader(
        shp=str(files[".shp"]), shx=str(files[".shx"]), dbf=str(files[".dbf"]),
        encoding="utf-8",
    )
    source_crs = CRS.from_wkt(files[".prj"].read_text(encoding="utf-8"))
    project = Transformer.from_crs(source_crs, "EPSG:4326", always_xy=True).transform
    grouped = {}
    for entry in reader.iterShapeRecords():
        attributes = entry.record.as_dict()
        group = str(attributes.get("Name", "")).strip()
        family = str(attributes.get("Language f", "")).strip()
        if not group:
            raise ValueError("The Driver map contains a feature without a group name")
        geometry = _polygonal(shapely.make_valid(shape(entry.shape.__geo_interface__)))
        geometry = _polygonal(transform(project, geometry))
        if not geometry.is_valid:
            geometry = _polygonal(shapely.make_valid(geometry))
        if geometry.is_empty or not geometry.is_valid or geometry.area <= 0:
            raise ValueError(f"Invalid or empty Driver map polygon: {group}")
        west, south, east, north = geometry.bounds
        if west < -180 or east > 180 or south < -90 or north > 90:
            raise ValueError(f"Out-of-range coordinates after reprojection: {group} {geometry.bounds}")
        key = (group, family)
        grouped[key] = geometry if key not in grouped else _polygonal(
            shapely.union_all([grouped[key], geometry])
        )
    reader.close()
    if len(grouped) != 583:
        raise ValueError(f"Unexpected unique Driver map group count: {len(grouped)}")
    return [(group, family, geometry) for (group, family), geometry in grouped.items()]


def build(emit):
    """Emit Driver et al.'s generalized, multi-century reference polygons."""
    for group, family, geometry in _read_records():
        group_zh = ("原图未具名 " + group if group.startswith("NA ") else NAME_ZH.get(group, f"原图名：{group}"))
        family_zh = FAMILY_ZH.get(family, family or "语系未标")
        zh = f"{group_zh}〔{family_zh}〕"
        emit(group, zh, geometry, SOURCE_PERIOD, SOURCE_UNTIL, "homeland", SOURCE_URL)


if __name__ == "__main__":
    raise SystemExit("Call build(emit) from the historical North America compiler.")
