"""DATA-028: government historic-treaty polygons for Canada, 1764–1900.

The CIRNAC/ISC layer is authoritative national public GIS, but its boundaries
are representational approximations. Several source features aggregate treaties.
"""
from datetime import date
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import shapely as sh
from shapely.geometry import Polygon, shape
from pyproj import Transformer

SOURCE_URL = (
    "https://geo.sac-isc.gc.ca/geomatics/rest/services/"
    "Donnees_Ouvertes-Open_Data/Historic_Treaty_E/MapServer/0/query"
    "?where=1%3D1&outFields=*&outSR=4326&returnGeometry=true&f=geojson"
)
SOURCE_PAGE = "https://open.canada.ca/data/en/dataset/f281b150-0645-48e4-9c30-01f55f93f78e"
SOURCE_DIRECTORY = Path(__file__).resolve().parent.parent / "b-Data" / "源数据" / "NA-Canada-Treaties"
SOURCE_FILE = SOURCE_DIRECTORY / "historic-treaties-current.geojson"
LOCK_FILE = SOURCE_DIRECTORY / "source-lock.json"
UNTIL = "1901-01-01"

# ENAME is a source field from the federal layer. Dates are signing dates where
# the instrument is a single treaty; multi-date agreements use their first date.
# The Upper Canada source is a composite (1764–1862), not a single 1764 cession.
SPECS = {
    "Peace and Friendship Treaties (1725-1779)": (
        "Peace and Friendship Treaties — Mi’kmaq, Maliseet and Passamaquoddy",
        "和平友好条约（1725–1779 汇总，无土地割让）", "1725-12-15",
        "https://rcaanc-cirnac.gc.ca/eng/1360937048903/1544619681681",
    ),
    "Southern Ontario Treaties (1764-1862)": (
        "Upper Canada Land Surrenders (many First Nations; composite, year-only approximate start 1764)",
        "上加拿大土地割让（多原住民族汇总；1764 年起，日期近似）", "1764-01-01",
        "https://www.rcaanc-cirnac.gc.ca/eng/1360941656761/1544619778887",
    ),
    "Robinson-Huron Treaty (1850)": (
        "Robinson-Huron Treaty — Ojibwe/Anishinaabe",
        "罗宾逊—休伦条约（奥吉布瓦/阿尼希纳贝）", "1850-09-09",
        "https://www.rcaanc-cirnac.gc.ca/eng/1100100028974/1564412549270",
    ),
    "Robinson-Superior Treaty (1850)": (
        "Robinson-Superior Treaty — Ojibwe/Anishinaabe",
        "罗宾逊—苏必利尔条约（奥吉布瓦/阿尼希纳贝）", "1850-09-07",
        "https://www.rcaanc-cirnac.gc.ca/eng/1100100028974/1564412549270",
    ),
    "Douglas Treaties (1850-1854)": (
        "Douglas Treaties — Songhees, Klallam, Sooke, Saanich, Kwakwaka’wakw and Snuneymuxw",
        "道格拉斯条约（Songhees、Klallam、Sooke、Saanich、Kwakwaka’wakw、Snuneymuxw）",
        "1850-04-29", "https://www.rcaanc-cirnac.gc.ca/eng/1100100029052/1581515763202",
    ),
    "Treaty 1 (1871)": (
        "Treaty 1 — Chippewa/Ojibwe and Swampy Cree",
        "一号条约（Chippewa/Ojibwe 与 Swampy Cree）", "1871-08-03",
        "https://www.rcaanc-cirnac.gc.ca/eng/1100100028664/1581294165927",
    ),
    "Treaty 2 (1871)": (
        "Treaty 2 — Chippewa/Ojibwe", "二号条约（Chippewa/Ojibwe）", "1871-08-21",
        "https://www.rcaanc-cirnac.gc.ca/eng/1100100028664/1581294165927",
    ),
    "Treaty 3 (1873)": (
        "Treaty 3 / Northwest Angle — Saulteaux/Ojibwe",
        "三号／西北角条约（Saulteaux/Ojibwe）", "1873-10-03",
        "https://www.rcaanc-cirnac.gc.ca/eng/1100100028675/1581294028469",
    ),
    "Treaty 4 (1874)": (
        "Treaty 4 / Qu’Appelle — Cree, Saulteaux and other First Nations",
        "四号／Qu’Appelle 条约（Cree、Saulteaux 等原住民族）", "1874-09-15",
        "https://www.rcaanc-cirnac.gc.ca/eng/1100100028689/1581293019940",
    ),
    "Treaty 5 (1875)": (
        "Treaty 5 — Saulteaux and Swampy Cree",
        "五号条约（Saulteaux 与 Swampy Cree）", "1875-09-20",
        "https://www.rcaanc-cirnac.gc.ca/eng/1100100028699/1581292696320",
    ),
    "Treaty 6 (1876)": (
        "Treaty 6 — Plains and Wood Cree and other First Nations",
        "六号条约（Plains Cree、Wood Cree 等原住民族）", "1876-08-23",
        "https://www.rcaanc-cirnac.gc.ca/eng/1100100028710/1581292569426",
    ),
    "Treaty 7 (1877)": (
        "Treaty 7 — Blackfoot (Siksika, Kainai, Piikani), Tsuut’ina and Stoney Nakoda",
        "七号条约（Siksika、Kainai、Piikani、Tsuut’ina、Stoney Nakoda）", "1877-09-22",
        "https://www.rcaanc-cirnac.gc.ca/eng/1100100028793/1581292336658",
    ),
    "Treaty 8 (1899)": (
        "Treaty 8 — Cree, Beaver/Dane-zaa, Chipewyan/Dene and other First Nations",
        "八号条约（Cree、Beaver/Dane-zaa、Chipewyan/Dene 等原住民族）", "1899-06-21",
        "https://www.rcaanc-cirnac.gc.ca/eng/1100100028813/1581293624572",
    ),
}


def fetch_source(force=False):
    """Download and SHA-256-lock the federal WGS84 source GeoJSON."""
    if SOURCE_FILE.exists() and LOCK_FILE.exists() and not force:
        return verify_source()
    SOURCE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    request = Request(SOURCE_URL, headers={"User-Agent": "NomosData DATA-028 research/1.0"})
    with urlopen(request, timeout=90) as response:
        raw = response.read()
    payload = json.loads(raw)
    if payload.get("type") != "FeatureCollection" or not payload.get("features"):
        raise ValueError("CIRNAC Historic Treaties query did not return GeoJSON features")
    digest = hashlib.sha256(raw).hexdigest()
    SOURCE_FILE.write_bytes(raw)
    lock = {"source": SOURCE_URL, "catalog": SOURCE_PAGE, "sha256": digest,
            "bytes": len(raw), "featureCount": len(payload["features"]),
            "crs": "EPSG:4326", "retrieved": date.today().isoformat()}
    LOCK_FILE.write_text(json.dumps(lock, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return lock


def verify_source():
    lock = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
    raw = SOURCE_FILE.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != lock.get("sha256"):
        raise ValueError(f"Historic treaty source SHA-256 mismatch: {actual}")
    if lock.get("source") != SOURCE_URL or lock.get("crs") != "EPSG:4326":
        raise ValueError("Historic treaty source lock metadata mismatch")
    return lock


MANITOBA = ("https://geo.sac-isc.gc.ca/Collection_de_cartes-Map_room/PDF/"
            "map_room_historic_treaties_Manitoba_1614109947473_eng.pdf")


def original_five(outline):
    # Hand trace of the dashed 1875 / 1908 division, Pre-1975 Treaties in
    # Manitoba, Feb. 2014. Source SHA256 ea50bd9a9cbc4b370964ab85bcd0a467
    # f4e3c5d772059cfb37d71919734c59f8. Page units from upper left, 72 dpi.
    line = [
        (98,616),(129,602),(151,593),(183,586),(209,581),(230,580),(258,562),
        (287,534),(304,519),(319,495),(327,490),(342,483),(360,469),(378,457),
        (396,450),(415,449),(429,452),(437,462),(438,473),(432,483),(411,497),
        (391,510),(389,520),(390,525),(408,526),(416,532),(416,542),(407,552),
        (398,557),(391,567),(387,580),(390,589),(398,602),(398,612),(385,637),
        (381,652),(381,670),(390,684),(408,695),(431,704),(461,714),(492,720),
    ]
    # PDF Viewport / Measure dictionary: NAD83 Canada Lambert, two opposite
    # GPTS corners and projected coordinates of the map frame (not page).
    xf = Transformer.from_crs("EPSG:4326", "ESRI:102002", always_xy=True)
    x0, y0 = xf.transform(-104.21404, 60.64951)
    x1, y1 = xf.transform(-90.2816, 48.24343)
    edge = [xf.transform(x0+(x1-x0)*(x-44.64124)/702.73952,
                         y0+(y1-y0)*(y-50.1587)/1116.21175, direction="INVERSE")
            for x, y in line]
    south = Polygon([(-104, edge[0][1]), *edge, (-89, edge[-1][1]), (-89,48), (-104,48)])
    return outline.intersection(south)


def build(emit):
    """Emit selected treaty geographies; overlap reflects source conventions."""
    verify_source()
    payload = json.loads(SOURCE_FILE.read_text(encoding="utf-8"))
    found = {}
    for feature in payload["features"]:
        source_name = feature.get("properties", {}).get("ENAME")
        if source_name not in SPECS:
            continue
        if source_name in found:
            raise ValueError(f"Duplicate government treaty feature: {source_name}")
        geom = shape(feature["geometry"])
        if not geom.is_valid:
            geom = sh.make_valid(geom, method="structure", keep_collapsed=False)
        if geom.is_empty or geom.geom_type not in {"Polygon", "MultiPolygon"}:
            raise ValueError(f"Invalid or non-polygon treaty geometry: {source_name}")
        name, zh, start, source = SPECS[source_name]
        if not ("1725-01-01" <= start < UNTIL):
            raise ValueError(f"Treaty date out of range: {source_name}: {start}")
        if source_name == "Treaty 5 (1875)":
            geom = original_five(geom)
            zh += "（1875 年南段，北限按图估计）"
        found[source_name] = True
        emit(name, zh, geom, start, UNTIL, "treaty", source)
    missing = sorted(set(SPECS) - set(found))
    if missing:
        raise KeyError(f"CIRNAC source missing treaty records: {missing}")
