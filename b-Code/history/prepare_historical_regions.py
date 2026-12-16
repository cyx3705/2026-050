"""Prepare 0-2000 AD historical region dataset (history-regions.json + history-regions.bin)
layering Seshat Cliopatria v0.2.2 (0-1885 AD, CC BY 4.0) and CShapes 2.0 (1886-2000 AD,
high-precision borders aligned to China's official standard map since 1950), washed cleanly
to Nomos's authoritative land mask in b-Data/水系场/water-coast.bin so coastlines and inland
seas (e.g. Caspian) match the map 1:1.

Output format:
- b-Data/区域场/history-regions.bin:
  Header (16 bytes): magic="NMHR" (0x52484D4E), uint32 version=1, uint32 recordCount, uint32 reserved=0
  Per unique shape block (4-byte aligned, deduplicated by source geometry):
    float64 bounds[4] (x0, y0, x1, y1)
    uint32 compCount
    compCount * { float32 bounds[4], uint32 first, uint32 count }
    uint32 ringCount, uint32 totalPts
    uint32 ringCounts[ringCount]
    float32 pts[totalPts * 2]  (closed rings WITHOUT duplicate closing vertex)
- b-Data/区域场/history-regions.json:
  Metadata, SHA-256 provenance, changeYears, polities (with optional curated zhName), and records.
"""
from __future__ import annotations

from project_paths import PROJECT_ROOT
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import lzma
import math
import os
from pathlib import Path
from storage.field_sources import BuildPath
from storage.region_storage import open_atlas
import struct
import subprocess
import time
import zipfile

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import shapely
from shapely import STRtree, box, clip_by_rect, make_valid
from shapely.geometry import MultiPoint, MultiPolygon, Point, Polygon

from regions.region_index_io import pack_parts
from history import historical_hre
from history import historical_vienna
from history import historical_germany
from history import historical_europe
from north_america import historical_early_us
from north_america import historical_louisiana
from north_america import historical_west_florida
from north_america import historical_east_florida
from history import historical_balkans
from history import historical_gaps
from history import historical_gap_repair

RADIUS = 6378137.0
MAX_LAT = 85.0511287798066
CELL_DEG = 10.0
MIN_YEAR = 0
MAX_YEAR = 2000
POST1800_START_YEAR = 1800
CSHAPES_START_YEAR = 1886

WASH_GRID_N = 512
COAST_SIMPLIFY_M = 300.0
FINAL_SIMPLIFY_M = 350.0
COAST_SIMPLIFY_CSHAPES_M = 200.0
FINAL_SIMPLIFY_CSHAPES_M = 200.0
R_COAST_GROUND_M = 28_000.0
R_SNAP_GROUND_M = 26_000.0
R_ISLET_GROUND_M = 160_000.0
ISLET_MAX_AREA_GROUND_M2 = 8500e6
COAST_CELL_PAD_GROUND_M = R_ISLET_GROUND_M + 4_000.0

ROOT = PROJECT_ROOT
SRC_DIR = BuildPath(ROOT) / "b-Data" / "源数据" / "Cliopatria" / "v0.2.2"
ZIP_PATH = SRC_DIR / "cliopatria.geojson.zip"
CSHAPES_DIR = BuildPath(ROOT) / "b-Data" / "源数据" / "CShapes" / "v2.0"
CSHAPES_TOPO_XZ = CSHAPES_DIR / "cshapes_2_gw.topojson.xz"
CSHAPES_DESC = CSHAPES_DIR / "DESCRIPTION"
HISTOGIS_DIR = BuildPath(ROOT) / "b-Data" / "源数据" / "HistoGIS" / "v2019"
OSM_MODERN_BIN = BuildPath(ROOT) / "b-Data" / "源数据" / "OSM-Europe-Modern" / "combat-countries-osm.bin"
CHINA_OFFICIAL_JSON = BuildPath(ROOT) / "b-Data" / "源数据" / "China-Boundaries" / "100000.json"
COAST_BIN = BuildPath(ROOT) / "b-Data" / "水系场" / "water-coast.bin"
REGION_DIR = BuildPath(ROOT) / "b-Data" / "区域场"
OUT_BIN = REGION_DIR / "history-regions.bin"
OUT_JSON = REGION_DIR / "history-regions.json"

ZIP_URL_RAW = "https://raw.githubusercontent.com/Seshat-Global-History-Databank/cliopatria/v0.2.2/cliopatria.geojson.zip"
LICENSE_API = "https://api.github.com/repos/Seshat-Global-History-Databank/cliopatria/contents/LICENSE.md?ref=v0.2.2"
README_API = "https://api.github.com/repos/Seshat-Global-History-Databank/cliopatria/contents/README.md?ref=v0.2.2"
CSHAPES_TOPO_API = "https://api.github.com/repos/cran/cshapes/contents/inst/extdata/cshapes_2_gw.topojson.xz"
CSHAPES_DESC_API = "https://api.github.com/repos/cran/cshapes/contents/DESCRIPTION"

# Curated Chinese display names for major historical polities across 0-2000 AD.
# Used ONLY in diplomacy / combat UI panels, never rendered as map text labels.
ZH_POLITY_NAMES: dict[str, str] = {
    "Roman Empire": "罗马帝国",
    "Roman Empire (Principate)": "罗马帝国（元首制）",
    "Roman Empire (Dominate)": "罗马帝国（多米那特）",
    "Western Roman Empire": "西罗马帝国",
    "Eastern Roman Empire": "东罗马帝国",
    "Byzantine Empire": "拜占庭帝国",
    "Han Dynasty": "汉朝",
    "Western Han": "西汉",
    "Xin Dynasty": "新朝",
    "Eastern Han": "东汉",
    "Cao Wei": "曹魏",
    "Shu Han": "蜀汉",
    "Eastern Wu": "东吴",
    "Jin Dynasty": "晋朝",
    "Western Jin": "西晋",
    "Eastern Jin": "东晋",
    "Liu Song": "刘宋",
    "Northern Wei": "北魏",
    "Northern Zhou": "北周",
    "Northern Qi": "北齐",
    "Sui Dynasty": "隋朝",
    "Tang Dynasty": "唐朝",
    "Northern Song": "北宋",
    "Southern Song": "南宋",
    "Song Dynasty": "宋朝",
    "Liao Dynasty": "辽朝",
    "Jin Dynasty (1115–1234)": "金朝",
    "Western Xia": "西夏",
    "Yuan Dynasty": "元朝",
    "Ming Dynasty": "明朝",
    "Qing Dynasty": "清朝",
    "Republic of China": "中华民国",
    "People's Republic of China": "中华人民共和国",
    "Parthian Empire": "安息帝国（帕提亚）",
    "Sasanian Empire": "萨珊波斯帝国",
    "Sassanid Empire": "萨珊波斯帝国",
    "Kushan Empire": "贵霜帝国",
    "Gupta Empire": "笈多帝国",
    "Rashidun Caliphate": "正统哈里发帝国",
    "Umayyad Caliphate": "倭马亚哈里发帝国",
    "Abbasid Caliphate": "阿拔斯哈里发帝国",
    "Fatimid Caliphate": "法蒂玛王朝",
    "Ayyubid Sultanate": "阿尤布王朝",
    "Mamluk Sultanate": "马木留克苏丹国",
    "Seljuk Empire": "塞尔柱帝国",
    "Khwarazmian Empire": "花剌子模帝国",
    "Mongol Empire": "蒙古帝国",
    "Golden Horde": "金帐汗国",
    "Ilkhanate": "伊利汗国",
    "Chagatai Khanate": "察合台汗国",
    "Timurid Empire": "帖木儿帝国",
    "Safavid Empire": "萨非帝国",
    "Ottoman Empire": "奥斯曼帝国",
    "Turkey": "土耳其",
    "Frankish Empire": "法兰克王国",
    "Carolingian Empire": "加洛林帝国",
    "Holy Roman Empire": "神圣罗马帝国",
    "Kingdom of France": "法兰西王国",
    "French First Republic": "法兰西第一共和国",
    "First French Empire": "法兰西第一帝国",
    "Bourbon Kingdom of France": "波旁复辟法国",
    "French Second Republic": "法兰西第二共和国",
    "Second French Empire": "法兰西第二帝国",
    "French Empire": "法兰西帝国",
    "French Third Republic": "法兰西第三共和国",
    "Vichy France": "维希法国",
    "French Fourth Republic": "法兰西第四共和国",
    "France": "法国",
    "Kingdom of England": "英格兰王国",
    "Kingdom of Great Britain": "大不列颠王国",
    "British Empire": "大英帝国",
    "United Kingdom": "英国",
    "Ireland": "爱尔兰",
    "Spanish Empire": "西班牙帝国",
    "Kingdom of Spain": "西班牙王国",
    "Spain": "西班牙",
    "Portuguese Empire": "葡萄牙帝国",
    "Kingdom of Portugal": "葡萄牙王国",
    "Portugal": "葡萄牙",
    "Andorra": "安道尔",
    "Principality of Andorra": "安道尔公国",
    "San Marino": "圣马力诺",
    "Liechtenstein": "列支敦士登",
    "Principality of Liechtenstein": "列支敦士登公国",
    "Vatican": "梵蒂冈",
    "Malta": "马耳他",
    "Cyprus": "塞浦路斯",
    "Habsburg Monarchy": "哈布斯堡君主国",
    "Austrian Empire": "奥地利帝国",
    "Austria-Hungary": "奥匈帝国",
    "Austria": "奥地利",
    "Kingdom of Prussia": "普鲁士王国",
    "Kingdom of Bavaria": "巴伐利亚王国",
    "Kingdom of Württemberg": "符腾堡王国",
    "Grand Duchy of Baden": "巴登大公国",
    "Kingdom of Hanover": "汉诺威王国",
    "Kingdom of Saxony": "萨克森王国",
    "Grand Duchy of Hesse": "黑森大公国",
    "Electorate of Hesse": "黑森选侯国",
    "Grand Duchy of Mecklenburg-Schwerin": "梅克伦堡-什未林大公国",
    "Grand Duchy of Oldenburg": "奥尔登堡大公国",
    "Duchy of Brunswick": "不伦瑞克公国",
    "Duchy of Nassau": "拿骚公国",
    "North German Confederation": "北德意志邦联",
    "German Empire": "德意志帝国",
    "Weimar Republic": "魏玛共和国",
    "Nazi Germany": "纳粹德国",
    "West Germany": "西德",
    "East Germany": "东德",
    "Germany": "德国",
    "Free City of Danzig": "但泽自由市",
    "Kingdom of Sardinia": "撒丁王国",
    "Kingdom of the Two Sicilies": "两西西里王国",
    "Grand Duchy of Tuscany": "托斯卡纳大公国",
    "Duchy of Modena": "摩德纳公国",
    "Duchy of Parma": "帕尔马公国",
    "Kingdom of Italy": "意大利王国",
    "Italy": "意大利",
    "Switzerland": "瑞士",
    "Belgium": "比利时",
    "Luxembourg": "卢森堡",
    "United Kingdom of the Netherlands": "荷兰联合王国",
    "Netherlands": "荷兰",
    "Dutch Republic": "荷兰共和国",
    "United Kingdoms of Sweden and Norway": "瑞典—挪威联合王国",
    "Denmark": "丹麦",
    "Norway": "挪威",
    "Sweden": "瑞典",
    "Finland": "芬兰",
    "Iceland": "冰岛",
    "Polish-Lithuanian Commonwealth": "波兰—立陶宛联邦",
    "Kingdom of Poland": "波兰王国",
    "Poland": "波兰",
    "Czechoslovakia": "捷克斯洛伐克",
    "Czech Republic": "捷克",
    "Czechia": "捷克",
    "Slovakia": "斯洛伐克",
    "Grand Duchy of Moscow": "莫斯科大公国",
    "Tsardom of Russia": "俄罗斯沙皇国",
    "Russian Empire": "俄罗斯帝国",
    "Soviet Russia": "苏维埃俄国",
    "Soviet Union": "苏联",
    "Russia": "俄罗斯",
    "Ukraine": "乌克兰",
    "Belarus": "白俄罗斯",
    "Estonia": "爱沙尼亚",
    "Latvia": "拉脱维亚",
    "Lithuania": "立陶宛",
    "Kazakhstan": "哈萨克斯坦",
    "Uzbekistan": "乌兹别克斯坦",
    "Kyrgyz Republic": "吉尔吉斯斯坦",
    "Tajikistan": "塔吉克斯坦",
    "Turkmenistan": "土库曼斯坦",
    "Georgia": "格鲁吉亚",
    "Armenia": "亚美尼亚",
    "Azerbaijan": "阿塞拜疆",
    "Mongolia": "蒙古",
    "Swedish Empire": "瑞典帝国",
    "Denmark-Norway": "丹麦—挪威",
    "Kalmar Union": "卡尔马联盟",
    "Kievan Rus'": "基辅罗斯",
    "Delhi Sultanate": "德里苏丹国",
    "Mughal Empire": "莫卧儿帝国",
    "Maratha Empire": "马拉地帝国",
    "Vijayanagara Empire": "毗奢耶那伽罗帝国",
    "Chola Dynasty": "朱罗王朝（注辇）",
    "British Raj": "英属印度",
    "India": "印度",
    "Pakistan": "巴基斯坦",
    "Bangladesh": "孟加拉国",
    "Nepal": "尼泊尔",
    "Bhutan": "不丹",
    "Sri Lanka": "斯里兰卡",
    "Afghanistan": "阿富汗",
    "Goryeo": "高丽",
    "Joseon": "朝鲜王朝",
    "Korean Empire": "大韩帝国",
    "Korea": "朝鲜",
    "North Korea": "朝鲜",
    "South Korea": "韩国",
    "Tibetan Empire": "吐蕃帝国",
    "Uyghur Khaganate": "回鹘汗国",
    "Göktürk Khaganate": "突厥汗国",
    "First Turkic Khaganate": "突厥汗国",
    "Rouran Khaganate": "柔然汗国",
    "Xiongnu": "匈奴",
    "Hunnic Empire": "匈人帝国",
    "Kingdom of Aksum": "阿克苏姆王国",
    "Kingdom of Kush": "库施王国",
    "Mali Empire": "马里帝国",
    "Songhai Empire": "桑海帝国",
    "Inca Empire": "印加帝国",
    "Aztec Empire": "阿兹特克帝国",
    "Tokugawa Shogunate": "德川幕府",
    "Empire of Japan": "大日本帝国",
    "Japan": "日本",
    "United States of America": "美国",
    "United States": "美国",
    "Canada": "加拿大",
    "Mexico": "墨西哥",
    "Cuba": "古巴",
    "Colombia": "哥伦比亚",
    "Venezuela": "委内瑞拉",
    "Peru": "秘鲁",
    "Chile": "智利",
    "Argentina": "阿根廷",
    "Brazil": "巴西",
    "Empire of Brazil": "巴西帝国",
    "Australia": "澳大利亚",
    "New Zealand": "新西兰",
    "Iran": "伊朗",
    "Qajar Iran": "卡扎尔波斯",
    "Iraq": "伊拉克",
    "Syria": "叙利亚",
    "Israel": "以色列",
    "Jordan": "约旦",
    "Lebanon": "黎巴嫩",
    "Saudi Arabia": "沙特阿拉伯",
    "Yemen": "也门",
    "Oman": "阿曼",
    "United Arab Emirates": "阿联酋",
    "Egypt": "埃及",
    "Morocco": "摩洛哥",
    "Algeria": "阿尔及利亚",
    "Tunisia": "突尼斯",
    "Libya": "利比亚",
    "Sudan": "苏丹",
    "Ethiopia": "埃塞俄比亚",
    "Nigeria": "尼日利亚",
    "Kenya": "肯尼亚",
    "Tanzania": "坦桑尼亚",
    "Democratic Republic of the Congo": "刚果（金）",
    "Angola": "安哥拉",
    "South Africa": "南非",
    "French West Africa": "法属西非",
    "Papal States": "教皇国",
    "Republic of Venice": "威尼斯共和国",
    "Kingdom of Hungary": "匈牙利王国",
    "Hungary": "匈牙利",
    "Romania": "罗马尼亚",
    "Bulgaria": "保加利亚",
    "Greece": "希腊",
    "Serbia": "塞尔维亚",
    "Yugoslavia": "南斯拉夫",
    "Croatia": "克罗地亚",
    "Moldova": "摩尔多瓦",
    "Slovenia": "斯洛文尼亚",
    "Bosnia and Herzegovina": "波斯尼亚和黑塞哥维那",
    "North Macedonia": "北马其顿",
    "Montenegro": "黑山",
    "Albania": "阿尔巴尼亚",
    "Serbia and Montenegro": "塞尔维亚和黑山",
    "Bulgaria": "保加利亚",
    "Bulgarian Empire": "保加利亚帝国",
    "First Bulgarian Empire": "保加利亚第一帝国",
    "Second Bulgarian Empire": "保加利亚第二帝国",
    "Serbian Empire": "塞尔维亚帝国",
    "Srivijaya": "三佛齐",
    "Majapahit": "满者伯夷",
    "Indonesia": "印度尼西亚",
    "Philippines": "菲律宾",
    "Malaysia": "马来西亚",
    "Thailand": "泰国",
    "Myanmar": "缅甸",
    "Cambodia": "柬埔寨",
    "Laos": "老挝",
    "Khmer Empire": "高棉帝国",
    "Pagan Kingdom": "蒲甘王国",
    "Dai Viet": "大越",
    "French Indochina (Vietnam)": "法属印度支那（越南）",
    "North Vietnam": "北越",
    "South Vietnam": "南越",
    "Vietnam": "越南",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def ensure_sources() -> None:
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in (("LICENSE.md", LICENSE_API), ("README.md", README_API)):
        dest = SRC_DIR / name
        if not dest.is_file() or dest.stat().st_size == 0:
            subprocess.run(
                [
                    "curl.exe", "--noproxy", "*", "-fSL", "--max-time", "30",
                    "-H", "Accept: application/vnd.github.raw+json",
                    "-o", str(dest), url,
                ],
                check=True,
            )
    valid_zip = ZIP_PATH.is_file() and zipfile.is_zipfile(ZIP_PATH)
    if valid_zip:
        try:
            with zipfile.ZipFile(ZIP_PATH) as zf:
                if zf.testzip() is not None:
                    valid_zip = False
        except Exception:
            valid_zip = False
    if not valid_zip:
        subprocess.run(
            [
                "curl.exe", "--noproxy", "*", "-fSL", "--retry", "3",
                "--connect-timeout", "20", "--max-time", "600",
                "-o", str(ZIP_PATH), ZIP_URL_RAW,
            ],
            check=True,
        )
    sums = [f"{sha256_file(SRC_DIR / n)}  {n}" for n in ("LICENSE.md", "README.md", "cliopatria.geojson.zip")]
    (SRC_DIR / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")


def ensure_cshapes_sources() -> None:
    CSHAPES_DIR.mkdir(parents=True, exist_ok=True)
    if not CSHAPES_DESC.is_file() or CSHAPES_DESC.stat().st_size == 0:
        subprocess.run(
            [
                "curl.exe", "--noproxy", "*", "-fSL", "--max-time", "30",
                "-H", "Accept: application/vnd.github.raw+json",
                "-o", str(CSHAPES_DESC), CSHAPES_DESC_API,
            ],
            check=True,
        )
    valid_xz = CSHAPES_TOPO_XZ.is_file() and CSHAPES_TOPO_XZ.stat().st_size > 0
    if valid_xz:
        try:
            with lzma.open(CSHAPES_TOPO_XZ, "rt", encoding="utf-8") as fh:
                head = fh.read(64)
            if '"Topology"' not in head:
                valid_xz = False
        except Exception:
            valid_xz = False
    if not valid_xz:
        subprocess.run(
            [
                "curl.exe", "--noproxy", "*", "-fSL", "--retry", "3",
                "-H", "Accept: application/vnd.github.raw+json",
                "--connect-timeout", "20", "--max-time", "180",
                "-o", str(CSHAPES_TOPO_XZ), CSHAPES_TOPO_API,
            ],
            check=True,
        )
    sums = [f"{sha256_file(CSHAPES_DIR / n)}  {n}" for n in ("DESCRIPTION", CSHAPES_TOPO_XZ.name)]
    (CSHAPES_DIR / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")


def _cell_rect_merc(gx: int, gy: int) -> tuple[float, float, float, float]:
    lon0 = -180.0 + gx * CELL_DEG
    lon1 = min(180.0, lon0 + CELL_DEG)
    lat0 = max(-MAX_LAT, -90.0 + gy * CELL_DEG)
    lat1 = min(MAX_LAT, -90.0 + (gy + 1) * CELL_DEG)
    x0 = RADIUS * math.radians(lon0)
    x1 = RADIUS * math.radians(lon1)
    y0 = RADIUS * math.log(math.tan(math.pi / 4.0 + math.radians(lat0) / 2.0))
    y1 = RADIUS * math.log(math.tan(math.pi / 4.0 + math.radians(lat1) / 2.0))
    return x0, y0, x1, y1


def _cell_scale(gy: int) -> float:
    lat_c = max(-MAX_LAT, min(MAX_LAT, -90.0 + (gy + 0.5) * CELL_DEG))
    return 1.0 / max(0.25, math.cos(math.radians(lat_c)))


def _merc_to_cell_range(x0: float, y0: float, x1: float, y1: float) -> tuple[int, int, int, int]:
    lon0 = max(-180.0, min(180.0, math.degrees(x0 / RADIUS)))
    lon1 = max(-180.0, min(180.0, math.degrees(x1 / RADIUS)))
    lat0 = math.degrees(2.0 * math.atan(math.exp(y0 / RADIUS)) - math.pi / 2.0)
    lat1 = math.degrees(2.0 * math.atan(math.exp(y1 / RADIUS)) - math.pi / 2.0)
    gx0 = max(0, min(35, int(math.floor((lon0 + 180.0) / CELL_DEG))))
    gx1 = max(0, min(35, int(math.floor((lon1 + 180.0) / CELL_DEG))))
    gy0 = max(0, min(17, int(math.floor((lat0 + 90.0) / CELL_DEG))))
    gy1 = max(0, min(17, int(math.floor((lat1 + 90.0) / CELL_DEG))))
    return gx0, gy0, gx1, gy1


@dataclass
class CellCoastData:
    key: tuple[int, int]
    rx0: float
    ry0: float
    rx1: float
    ry1: float
    scale: float
    r_coast: float
    r_snap: float
    r_islet: float
    islet_max_area: float
    snap_bounds: tuple[float, float, float, float]
    dx: float
    dy: float
    cell_land: shapely.Geometry
    land_mask: np.ndarray | None
    inner_mask: np.ndarray | None
    land_cc: np.ndarray | None
    cc_areas: np.ndarray | None
    has_coast: bool


def _safe_valid(geom: shapely.Geometry) -> shapely.Geometry:
    if geom.is_empty or geom.is_valid:
        return geom
    return make_valid(geom)


def _clip_rect_safe(geom: shapely.Geometry, x0: float, y0: float, x1: float, y1: float) -> shapely.Geometry:
    try:
        out = clip_by_rect(geom, x0, y0, x1, y1)
    except Exception:
        out = _safe_valid(geom).intersection(box(x0, y0, x1, y1))
    return _safe_valid(out)


def _extract_poly_list(geom: shapely.Geometry) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    if hasattr(geom, "geoms"):
        parts: list[Polygon] = []
        for child in geom.geoms:
            parts.extend(_extract_poly_list(child))
        return parts
    return []


def _rasterize_geom(
    geom: shapely.Geometry,
    sx0: float,
    sy0: float,
    sx1: float,
    sy1: float,
    n: int,
) -> np.ndarray:
    img = Image.new("L", (n, n), 0)
    draw = ImageDraw.Draw(img)
    kx = n / (sx1 - sx0)
    ky = n / (sy1 - sy0)
    for poly in _extract_poly_list(geom):
        c = np.asarray(poly.exterior.coords)
        px = np.clip((c[:, 0] - sx0) * kx, -100.0, n + 100.0)
        py = np.clip((sy1 - c[:, 1]) * ky, -100.0, n + 100.0)
        if len(px) >= 3:
            draw.polygon(list(zip(px.tolist(), py.tolist())), fill=1)
        for hole in poly.interiors:
            hc = np.asarray(hole.coords)
            hx = np.clip((hc[:, 0] - sx0) * kx, -100.0, n + 100.0)
            hy = np.clip((sy1 - hc[:, 1]) * ky, -100.0, n + 100.0)
            if len(hx) >= 3:
                draw.polygon(list(zip(hx.tolist(), hy.tolist())), fill=0)
    return np.asarray(img, dtype=bool)


def _mask_to_poly(
    mask: np.ndarray,
    sx0: float,
    sy0: float,
    sx1: float,
    sy1: float,
    n: int,
) -> shapely.Geometry:
    dx = (sx1 - sx0) / n
    dy = (sy1 - sy0) / n
    rows = np.flatnonzero(mask.any(axis=1))
    if len(rows) == 0:
        return Polygon()
    boxes = []
    padded = np.empty(n + 2, dtype=np.int8)
    padded[0] = 0
    padded[-1] = 0
    for r in rows:
        padded[1:-1] = mask[int(r)]
        diff = np.diff(padded)
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)
        y1 = sy1 - float(r) * dy
        y0 = y1 - dy
        for c0, c1 in zip(starts, ends):
            boxes.append(box(sx0 + float(c0) * dx, y0, sx0 + float(c1) * dx, y1))
    poly = _safe_valid(shapely.union_all(boxes))
    return _safe_valid(shapely.simplify(poly, tolerance=max(dx, dy) * 0.85, preserve_topology=True))


def _build_coast_cell(
    key: tuple[int, int],
    candidate_polys: list[Polygon],
) -> tuple[tuple[int, int], CellCoastData | None]:
    gx, gy = key
    rx0, ry0, rx1, ry1 = _cell_rect_merc(gx, gy)
    if ry1 <= ry0 or rx1 <= rx0:
        return key, None
    scale = _cell_scale(gy)
    r_coast = R_COAST_GROUND_M * scale
    r_snap = R_SNAP_GROUND_M * scale
    r_islet = R_ISLET_GROUND_M * scale
    islet_max_area = ISLET_MAX_AREA_GROUND_M2 * (scale * scale)
    pad_snap = COAST_CELL_PAD_GROUND_M * scale

    parts: list[shapely.Geometry] = []
    snap_bounds = (rx0 - pad_snap, ry0 - pad_snap, rx1 + pad_snap, ry1 + pad_snap)
    qx0, qy0, qx1, qy1 = snap_bounds
    for cand in candidate_polys:
        clipped = _clip_rect_safe(cand, qx0, qy0, qx1, qy1)
        if not clipped.is_empty:
            parts.append(clipped)
    if not parts:
        return key, None
    snap_land = parts[0] if len(parts) == 1 else _safe_valid(shapely.union_all(parts))
    if snap_land.is_empty:
        return key, None

    cell_land = _clip_rect_safe(snap_land, rx0, ry0, rx1, ry1)
    if cell_land.is_empty:
        return key, None

    dx = (qx1 - qx0) / WASH_GRID_N
    dy = (qy1 - qy0) / WASH_GRID_N
    land_mask: np.ndarray | None = _rasterize_geom(snap_land, qx0, qy0, qx1, qy1, WASH_GRID_N)
    has_coast = bool(land_mask.any() and not land_mask.all())
    if has_coast:
        dist_sea = ndimage.distance_transform_edt(land_mask, sampling=(dy, dx))
        inner_mask = dist_sea > r_coast
        land_cc, _ = ndimage.label(land_mask)
        cc_areas = np.bincount(land_cc.ravel()) * (dx * dy)
    else:
        land_mask = None
        inner_mask = None
        land_cc = None
        cc_areas = None

    return key, CellCoastData(
        key=key,
        rx0=rx0,
        ry0=ry0,
        rx1=rx1,
        ry1=ry1,
        scale=scale,
        r_coast=r_coast,
        r_snap=r_snap,
        r_islet=r_islet,
        islet_max_area=islet_max_area,
        snap_bounds=snap_bounds,
        dx=dx,
        dy=dy,
        cell_land=cell_land,
        land_mask=land_mask,
        inner_mask=inner_mask,
        land_cc=land_cc,
        cc_areas=cc_areas,
        has_coast=has_coast,
    )


def load_tiled_coast_land(
    workers: int = 8,
    coast_simplify_m: float = COAST_SIMPLIFY_M,
    clip_bounds: tuple[float, float, float, float] | None = None,
) -> dict[tuple[int, int], CellCoastData]:
    t0 = time.perf_counter()
    raw = COAST_BIN.read_bytes()
    if len(raw) < 4:
        raise ValueError(f"Invalid water-coast.bin: {COAST_BIN}")
    ring_count = struct.unpack_from("<I", raw, 0)[0]
    offset = 4
    rings: list[tuple[float, np.ndarray]] = []
    for _ in range(ring_count):
        vcount = struct.unpack_from("<I", raw, offset)[0]
        offset += 4
        coords = np.frombuffer(raw, dtype="<f8", count=vcount * 2, offset=offset).reshape(vcount, 2)
        offset += vcount * 16
        if vcount < 3:
            continue
        x, y = (coords - coords[0]).T
        area2 = float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
        area = abs(area2) * 0.5
        if area == 0:
            continue
        rings.append((area, coords))

    rings.sort(key=lambda item: -item[0])
    ring_polys: list[Polygon] = []
    ring_areas: list[float] = []
    for area, coords in rings:
        pts = np.vstack([coords, coords[0]])
        p = shapely.simplify(Polygon(pts), tolerance=coast_simplify_m, preserve_topology=True)
        if not p.is_valid:
            p = make_valid(p)
        if p.geom_type == "MultiPolygon":
            p = max(p.geoms, key=lambda g: g.area)
        if p.geom_type == "Polygon" and not p.is_empty:
            ring_polys.append(p)
            ring_areas.append(area)

    tree = STRtree(ring_polys)
    parents: list[int] = [-1] * len(ring_polys)
    depths: list[int] = [0] * len(ring_polys)
    for i, poly in enumerate(ring_polys):
        pt = poly.representative_point()
        best_parent = -1
        best_area = math.inf
        depth = 0
        for cand_idx in tree.query(pt, predicate="intersects"):
            ci = int(cand_idx)
            if ci == i or ring_areas[ci] <= ring_areas[i] * 1.01:
                continue
            if ring_polys[ci].covers(pt):
                depth += 1
                if ring_areas[ci] < best_area:
                    best_area = ring_areas[ci]
                    best_parent = ci
        parents[i] = best_parent
        depths[i] = depth

    holes_by_parent: dict[int, list] = {}
    for i, d in enumerate(depths):
        if (d % 2) == 1 and parents[i] >= 0:
            holes_by_parent.setdefault(parents[i], []).append(ring_polys[i].exterior)

    land_polys: list[Polygon] = []
    for i, d in enumerate(depths):
        if (d % 2) == 0:
            holes = holes_by_parent.get(i)
            p = Polygon(ring_polys[i].exterior, holes=holes) if holes else ring_polys[i]
            if not p.is_valid:
                p = make_valid(p)
            if p.geom_type == "Polygon" and not p.is_empty:
                land_polys.append(p)
            elif p.geom_type in ("MultiPolygon", "GeometryCollection"):
                for g in getattr(p, "geoms", []):
                    if g.geom_type == "Polygon" and not g.is_empty:
                        land_polys.append(g)

    land_tree = STRtree(land_polys)
    touched_cells: set[tuple[int, int]] = set()
    for poly in land_polys:
        bx0, by0, bx1, by1 = poly.bounds
        gx0, gy0, gx1, gy1 = _merc_to_cell_range(bx0, by0, bx1, by1)
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                rx0, ry0, rx1, ry1 = _cell_rect_merc(gx, gy)
                if ry1 > ry0 and rx1 > rx0:
                    touched_cells.add((gx, gy))

    cell_jobs: list[tuple[tuple[int, int], list[Polygon]]] = []
    for key in sorted(touched_cells):
        gx, gy = key
        rx0, ry0, rx1, ry1 = _cell_rect_merc(gx, gy)
        if clip_bounds is not None:
            bx0, by0, bx1, by1 = clip_bounds
            if rx1 < bx0 or ry1 < by0 or rx0 > bx1 or ry0 > by1:
                continue
        if ry1 <= ry0 or rx1 <= rx0:
            continue
        scale = _cell_scale(gy)
        pad_total = COAST_CELL_PAD_GROUND_M * scale
        qbox = box(rx0 - pad_total, ry0 - pad_total, rx1 + pad_total, ry1 + pad_total)
        cands = [land_polys[int(idx)] for idx in land_tree.query(qbox, predicate="intersects")]
        if cands:
            cell_jobs.append((key, cands))

    coast_cells: dict[tuple[int, int], CellCoastData] = {}
    built_done = 0
    total_cells = len(cell_jobs)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for key, cell_data in pool.map(lambda job: _build_coast_cell(job[0], job[1]), cell_jobs, chunksize=4):
            if cell_data is not None:
                coast_cells[key] = cell_data
            built_done += 1
            if built_done % 100 == 0 or built_done == total_cells:
                print(
                    f"  Built {built_done}/{total_cells} coast cells ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    for cell in coast_cells.values():
        shapely.prepare(cell.cell_land)
        _ = cell.cell_land.covers(Point(cell.rx0, cell.ry0))

    coastal_cnt = sum(1 for c in coast_cells.values() if c.has_coast)
    print(
        f"Loaded {len(land_polys)} land polygons -> {len(coast_cells)} 10-deg spatial cells "
        f"({coastal_cnt} coastal) in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    return coast_cells


def project_lonlat_rings_to_merc(coords: np.ndarray) -> np.ndarray:
    lon = np.clip(coords[:, 0], -180.0, 180.0)
    lat = np.clip(coords[:, 1], -MAX_LAT, MAX_LAT)
    x = RADIUS * np.radians(lon)
    y = RADIUS * np.log(np.tan(math.pi / 4.0 + np.radians(lat) / 2.0))
    return np.column_stack((x, y))


def _unroll_antimeridian_ring(pts: list[list[float]]) -> list[list[list[float]]]:
    if len(pts) < 3:
        return []
    arr = np.asarray(pts, dtype=np.float64)[:, :2]
    diffs = np.diff(arr[:, 0])
    if not np.any(np.abs(diffs) > 180.0):
        return [arr.tolist()]
    unrolled = arr.copy()
    for i in range(1, len(unrolled)):
        dx = unrolled[i, 0] - unrolled[i - 1, 0]
        if dx > 180.0:
            unrolled[i:, 0] -= 360.0
        elif dx < -180.0:
            unrolled[i:, 0] += 360.0
    if not np.allclose(unrolled[0], unrolled[-1]):
        unrolled[-1] = unrolled[0]
    poly = make_valid(Polygon(unrolled))
    out: list[list[list[float]]] = []
    minx = float(np.min(unrolled[:, 0]))
    maxx = float(np.max(unrolled[:, 0]))
    k_start = math.floor((minx + 180.0) / 360.0) - 1
    k_end = math.ceil((maxx - 180.0) / 360.0) + 1
    for k in range(k_start, k_end + 1):
        shift = k * 360.0
        clipped = poly.intersection(box(-180.0 + shift, -MAX_LAT, 180.0 + shift, MAX_LAT))
        if clipped.is_empty:
            continue
        for g in (clipped.geoms if hasattr(clipped, "geoms") else [clipped]):
            if g.geom_type == "Polygon" and not g.is_empty and len(g.exterior.coords) >= 4:
                c = np.asarray(g.exterior.coords, dtype=np.float64)[:, :2]
                c[:, 0] = np.clip(c[:, 0] - shift, -180.0, 180.0)
                out.append(c.tolist())
    return out


def geometry_to_merc(geom_dict: dict) -> Polygon | MultiPolygon | None:
    gtype = geom_dict.get("type")
    coords = geom_dict.get("coordinates")
    if not coords:
        return None
    polys_raw = [coords] if gtype == "Polygon" else coords if gtype == "MultiPolygon" else []
    merc_polys: list[Polygon] = []
    for p_rings in polys_raw:
        if not p_rings:
            continue
        outer_variants = _unroll_antimeridian_ring(p_rings[0])
        if not outer_variants:
            continue
        if len(outer_variants) == 1 and len(p_rings) > 1:
            holes = []
            for h_pts in p_rings[1:]:
                for hv in _unroll_antimeridian_ring(h_pts):
                    m = project_lonlat_rings_to_merc(np.asarray(hv, dtype=np.float64))
                    if len(m) >= 4:
                        holes.append(m)
            outer_m = project_lonlat_rings_to_merc(np.asarray(outer_variants[0], dtype=np.float64))
            if len(outer_m) >= 4:
                merc_polys.append(Polygon(outer_m, holes=holes))
        else:
            for ov in outer_variants:
                outer_m = project_lonlat_rings_to_merc(np.asarray(ov, dtype=np.float64))
                if len(outer_m) >= 4:
                    merc_polys.append(Polygon(outer_m))
    if not merc_polys:
        return None
    valid_polys = [p if p.is_valid else make_valid(p) for p in merc_polys]
    merged = MultiPolygon(extract_polygon_parts(shapely.GeometryCollection(valid_polys))) if len(valid_polys) > 1 else valid_polys[0]
    if not merged.is_valid:
        merged = make_valid(merged)
    return merged


def extract_polygon_parts(geom) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    if hasattr(geom, "geoms"):
        parts: list[Polygon] = []
        for child in geom.geoms:
            parts.extend(extract_polygon_parts(child))
        return parts
    return []


def clip_to_tiled_land(merc: shapely.Geometry, coast_cells: dict[tuple[int, int], CellCoastData]) -> shapely.Geometry | None:
    bx0, by0, bx1, by1 = merc.bounds
    gx0, gy0, gx1, gy1 = _merc_to_cell_range(bx0, by0, bx1, by1)
    if gx0 == gx1 and gy0 == gy1:
        cell = coast_cells.get((gx0, gy0))
        if cell is None:
            return None
        try:
            if cell.cell_land.covers(merc):
                return merc
            return _safe_valid(merc.intersection(cell.cell_land))
        except Exception:
            return _safe_valid(_safe_valid(merc).intersection(cell.cell_land))

    pieces: list[shapely.Geometry] = []
    for gx in range(gx0, gx1 + 1):
        for gy in range(gy0, gy1 + 1):
            cell = coast_cells.get((gx, gy))
            if cell is None:
                continue
            rx0, ry0, rx1, ry1 = cell.rx0, cell.ry0, cell.rx1, cell.ry1
            sub = _clip_rect_safe(merc, rx0, ry0, rx1, ry1)
            if sub.is_empty:
                continue
            try:
                if cell.cell_land.covers(sub):
                    pieces.append(sub)
                    continue
                inter = _safe_valid(sub.intersection(cell.cell_land))
            except Exception:
                inter = _safe_valid(_safe_valid(sub).intersection(cell.cell_land))
            if not inter.is_empty:
                pieces.append(inter)
    if not pieces:
        return None
    if len(pieces) == 1:
        return pieces[0]
    try:
        return _safe_valid(shapely.union_all(pieces))
    except Exception:
        return shapely.GeometryCollection(pieces)


def bare_name(name: str) -> str:
    s = name.strip()
    if len(s) > 2 and s.startswith("(") and s.endswith(")"):
        return s[1:-1].strip()
    return s


def project_unique_to_merc(item: tuple[int, dict]) -> tuple[int, shapely.Geometry | None]:
    gid, geom_dict = item
    merc = geometry_to_merc(geom_dict)
    if merc is None or merc.is_empty:
        return gid, None
    return gid, _safe_valid(merc)


def _clip_piece_to_cell_land(cell: CellCoastData, geom: shapely.Geometry) -> shapely.Geometry | None:
    if geom.is_empty:
        return None
    eb = geom.bounds
    cx0 = max(cell.rx0, eb[0])
    cy0 = max(cell.ry0, eb[1])
    cx1 = min(cell.rx1, eb[2])
    cy1 = min(cell.ry1, eb[3])
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    sub_land = _clip_rect_safe(cell.cell_land, cx0, cy0, cx1, cy1)
    if sub_land.is_empty:
        return None
    try:
        if sub_land.covers(geom):
            return geom
        clipped = _safe_valid(geom.intersection(sub_land))
    except Exception:
        clipped = _safe_valid(_safe_valid(geom).intersection(sub_land))
    return None if clipped.is_empty else clipped


def _wash_coastal_ownership(
    owner: np.ndarray, land_mask: np.ndarray, inner_mask: np.ndarray,
    land_cc: np.ndarray, cc_areas: np.ndarray, cell: CellCoastData,
) -> np.ndarray:
    unocc = land_mask & (owner == 0)
    if not unocc.any():
        return owner

    sampling = (cell.dy, cell.dx)
    dist_pol, idx = ndimage.distance_transform_edt(owner == 0, sampling=sampling, return_indices=True)
    nearest_own = owner[tuple(idx)]
    same_cc = land_cc == land_cc[tuple(idx)]
    near_owner = dist_pol <= cell.r_snap
    u_core = unocc & (inner_mask | ~near_owner)
    cutoff = cell.r_snap + 1_500.0 * cell.scale
    far_core = ndimage.distance_transform_edt(~u_core, sampling=sampling) > cutoff if u_core.any() else True
    # Close the coastal strip on the same land component, including peninsula
    # tips. Small, partly claimed islands can use the wider island distance.
    near_island_owner = (cc_areas[land_cc] <= cell.islet_max_area) & (dist_pol <= cell.r_islet)
    sliver = unocc & same_cc & ((near_owner & (far_core | ~inner_mask)) | near_island_owner)
    washed = owner.copy()
    washed[sliver] = nearest_own[sliver]

    claimed = np.bincount(land_cc[washed > 0], minlength=len(cc_areas)) > 0
    small_islands = (cc_areas <= cell.islet_max_area) & ~claimed
    small_islands[0] = False
    if small_islands.any():
        dw, widx = ndimage.distance_transform_edt(washed == 0, sampling=sampling, return_indices=True)
        components = np.flatnonzero(small_islands)
        # Use a single closest point for each island, based on the same set of
        # claims for every component so iteration order cannot change ownership.
        seeds = ndimage.minimum_position(dw, labels=land_cc, index=components)
        island_owners = np.zeros(len(cc_areas), dtype=owner.dtype)
        for component, seed in zip(components, seeds):
            if dw[seed] <= cell.r_islet:
                row, col = seed
                island_owners[component] = washed[widx[0, row, col], widx[1, row, col]]
        gained = island_owners[land_cc]
        take_island = (gained > 0)
        washed[take_island] = gained[take_island]

    return washed


def process_cell_hybrid(
    cell: CellCoastData,
    cand_gids: list[int],
    cell_records: list[tuple[int, str, int, int, int]],
    merc_geoms: list[shapely.Geometry | None],
) -> tuple[tuple[int, int], list[shapely.Geometry], list[tuple[int, int]], int]:
    if not cell.has_coast or cell.land_mask is None or cell.inner_mask is None or cell.land_cc is None or cell.cc_areas is None:
        exact_by_gid: dict[int, int] = {}
        piece_pool: list[shapely.Geometry] = []
        for gid in cand_gids:
            g = merc_geoms[gid]
            if g is None:
                continue
            sub = _clip_rect_safe(g, cell.rx0, cell.ry0, cell.rx1, cell.ry1)
            clipped = _clip_piece_to_cell_land(cell, sub)
            if clipped is not None:
                exact_by_gid[gid] = len(piece_pool)
                piece_pool.append(clipped)
        refs = [(r_idx, exact_by_gid[gid]) for r_idx, _n, _fy, _ty, gid in cell_records if gid in exact_by_gid]
        return cell.key, piece_pool, refs, 0

    sx0, sy0, sx1, sy1 = cell.snap_bounds
    n_grid = WASH_GRID_N
    dx, dy = cell.dx, cell.dy
    land_mask = cell.land_mask
    inner_mask = cell.inner_mask
    land_cc = cell.land_cc
    cc_areas = cell.cc_areas

    lid_masks: list[np.ndarray] = []
    lid_areas: list[float] = []
    lid_exact_raw: list[shapely.Geometry] = []
    lid_key_to_id: dict[bytes, int] = {}
    gid_to_lid: dict[int, int] = {}

    for gid in cand_gids:
        g = merc_geoms[gid]
        if g is None:
            continue
        snap_raw = _clip_rect_safe(g, sx0, sy0, sx1, sy1)
        if snap_raw.is_empty:
            continue
        exact_raw = _clip_rect_safe(snap_raw, cell.rx0, cell.ry0, cell.rx1, cell.ry1)
        raw_mask = _rasterize_geom(snap_raw, sx0, sy0, sx1, sy1, n_grid) & land_mask
        if not raw_mask.any():
            if exact_raw.is_empty or not exact_raw.intersects(cell.cell_land):
                continue
            rp = exact_raw.representative_point()
            px = max(0, min(n_grid - 1, int((rp.x - sx0) / dx)))
            py = max(0, min(n_grid - 1, int((sy1 - rp.y) / dy)))
            painted = False
            for r in range(max(0, py - 1), min(n_grid, py + 2)):
                for c in range(max(0, px - 1), min(n_grid, px + 2)):
                    if land_mask[r, c]:
                        raw_mask[r, c] = True
                        painted = True
                        break
                if painted:
                    break
            if not painted:
                continue

        mask_hash = hashlib.blake2b(np.packbits(raw_mask).tobytes(), digest_size=8).digest()
        exact_hash = hashlib.blake2b(shapely.to_wkb(exact_raw), digest_size=8).digest()
        combo_key = mask_hash + exact_hash
        lid = lid_key_to_id.get(combo_key)
        if lid is None:
            lid = len(lid_masks)
            lid_key_to_id[combo_key] = lid
            lid_masks.append(raw_mask)
            lid_areas.append(float(np.count_nonzero(raw_mask)))
            lid_exact_raw.append(exact_raw)
        gid_to_lid[gid] = lid

    if not lid_masks:
        return cell.key, [], [], 0

    non_wrapper_entries: list[tuple[int, int, int, str]] = []
    for _r_idx, name, from_year, to_year, gid in cell_records:
        if name.startswith("("):
            continue
        lid = gid_to_lid.get(gid)
        if lid is None:
            continue
        non_wrapper_entries.append((from_year, to_year, lid, bare_name(name)))

    best_by_bn_at_y: dict[int, dict[str, int]] = {}
    canonical_gkey_at_y: dict[int, tuple[int, ...]] = {}
    unique_gkeys: set[tuple[int, ...]] = set()
    rec_assignments: list[tuple[int, int, tuple[int, ...]]] = []

    for r_idx, name, from_year, to_year, gid in cell_records:
        lid = gid_to_lid.get(gid)
        if lid is None:
            continue
        y_anchor = (from_year + to_year) // 2
        by_bn = best_by_bn_at_y.get(y_anchor)
        if by_bn is None:
            by_bn = {}
            for qf, qt, ql, qbn in non_wrapper_entries:
                if qf <= y_anchor <= qt:
                    prev = by_bn.get(qbn)
                    if prev is None or lid_areas[ql] > lid_areas[prev]:
                        by_bn[qbn] = ql
            best_by_bn_at_y[y_anchor] = by_bn
            canonical_gkey_at_y[y_anchor] = tuple(sorted(set(by_bn.values())))

        bn_r = bare_name(name)
        canon_lids = canonical_gkey_at_y[y_anchor]
        if by_bn.get(bn_r) == lid:
            gkey = canon_lids
        else:
            co = set(canon_lids)
            if bn_r in by_bn:
                co.discard(by_bn[bn_r])
            co.add(lid)
            gkey = tuple(sorted(co))
        unique_gkeys.add(gkey)
        rec_assignments.append((r_idx, lid, gkey))

    if not rec_assignments:
        return cell.key, [], [], 0

    gkey_lid_hexp: dict[tuple[tuple[int, ...], int], bytes] = {}
    unique_exp_masks: dict[tuple[int, bytes], np.ndarray] = {}

    for gkey in unique_gkeys:
        sorted_lids = sorted(gkey, key=lambda l_id: (-lid_areas[l_id], l_id))
        owner = np.zeros((n_grid, n_grid), dtype=np.int32)
        for slot_idx, l_id in enumerate(sorted_lids):
            owner[lid_masks[l_id]] = slot_idx + 1

        washed = _wash_coastal_ownership(owner, land_mask, inner_mask, land_cc, cc_areas, cell)

        gained = (washed > 0) & (owner == 0)
        if not gained.any():
            continue

        _, sidx = ndimage.distance_transform_edt(washed == 0, sampling=(dy, dx), return_indices=True)
        nearest_washed = washed[sidx[0], sidx[1]]

        for slot_idx, l_id in enumerate(sorted_lids):
            slot = slot_idx + 1
            dm = gained & (washed == slot)
            if not dm.any():
                continue
            allowed = ((~land_mask) & (nearest_washed == slot)) | (owner == slot) | dm
            exp_mask = ndimage.binary_dilation(dm, iterations=2) & allowed
            h_exp = hashlib.blake2b(np.packbits(exp_mask).tobytes(), digest_size=8).digest()
            gkey_lid_hexp[(gkey, l_id)] = h_exp
            if (l_id, h_exp) not in unique_exp_masks:
                unique_exp_masks[(l_id, h_exp)] = exp_mask

    piece_pool: list[shapely.Geometry] = []
    piece_cache: dict[tuple[int, bytes | None], int] = {}
    refs: list[tuple[int, int]] = []

    for r_idx, lid, gkey in rec_assignments:
        h_exp = gkey_lid_hexp.get((gkey, lid))
        cache_key = (lid, h_exp)
        pidx = piece_cache.get(cache_key)
        if pidx is None:
            base_raw = lid_exact_raw[lid]
            if h_exp is not None:
                exp_poly = _mask_to_poly(unique_exp_masks[(lid, h_exp)], sx0, sy0, sx1, sy1, n_grid)
                mp = _clip_rect_safe(exp_poly, cell.rx0, cell.ry0, cell.rx1, cell.ry1)
                expanded = _safe_valid(shapely.union_all([base_raw, mp])) if not mp.is_empty else base_raw
            else:
                expanded = base_raw
            clipped = _clip_piece_to_cell_land(cell, expanded)
            if clipped is None:
                piece_cache[cache_key] = -1
                continue
            pidx = len(piece_pool)
            piece_cache[cache_key] = pidx
            piece_pool.append(clipped)
        elif pidx < 0:
            continue
        refs.append((r_idx, pidx))

    return cell.key, piece_pool, refs, len(unique_gkeys)


def _assemble_and_pack_shape(
    skey: tuple,
    cell_pools: dict[tuple[int, int], list[shapely.Geometry]],
    merc_geoms: list[shapely.Geometry | None],
    final_simplify_m: float = FINAL_SIMPLIFY_M,
) -> tuple[tuple, bytes | None, list[float] | None]:
    kind = skey[0]
    if kind == "fallback":
        merged = merc_geoms[skey[1]]
        if merged is None:
            return skey, None, None
    else:
        cell_refs: tuple[tuple[tuple[int, int], int], ...] = skey[1]
        parts_list = [cell_pools[ck][pidx] for ck, pidx in cell_refs]
        merged = parts_list[0] if len(parts_list) == 1 else _safe_valid(shapely.union_all(parts_list))

    simplified = _safe_valid(shapely.simplify(merged, tolerance=final_simplify_m, preserve_topology=True))
    parts = extract_polygon_parts(simplified)
    if not parts:
        return skey, None, None
    if kind == "fallback":
        parts = [p for p in parts if p.area >= 2e6] or [max(parts, key=lambda p: p.area)]
    blob, gbounds = pack_parts(parts)
    if not blob:
        return skey, None, None
    return skey, blob, gbounds


def decode_topojson_geometry(topo_geom: dict, arcs: list) -> dict | None:
    gtype = topo_geom.get("type")
    raw_arcs = topo_geom.get("arcs")
    if not raw_arcs:
        return None

    def decode_ring(arc_idxs: list[int]) -> list[list[float]]:
        pts: list[list[float]] = []
        for idx in arc_idxs:
            seg = arcs[idx] if idx >= 0 else list(reversed(arcs[~idx]))
            if not seg:
                continue
            pts.extend(seg if not pts else seg[1:])
        if len(pts) >= 3 and pts[0] != pts[-1]:
            pts.append(pts[0])
        return pts

    if gtype == "Polygon":
        rings = [r for r in (decode_ring(a) for a in raw_arcs) if len(r) >= 4]
        return {"type": "Polygon", "coordinates": rings} if rings else None
    if gtype == "MultiPolygon":
        polys = []
        for poly_arcs in raw_arcs:
            rings = [r for r in (decode_ring(a) for a in poly_arcs) if len(r) >= 4]
            if rings:
                polys.append(rings)
        return {"type": "MultiPolygon", "coordinates": polys} if polys else None
    return None


_CSHAPES_STATIC_RENAME: dict[int, str] = {
    291: "Free City of Danzig",
    343: "North Macedonia",
    360: "Romania",
    370: "Belarus",
    437: "Côte d'Ivoire",
    439: "Burkina Faso",
    490: "Democratic Republic of the Congo",
    510: "Tanzania",
    552: "Zimbabwe",
    580: "Madagascar",
    680: "South Yemen",
    775: "Myanmar",
    780: "Sri Lanka",
    811: "Cambodia",
    815: "French Indochina (Vietnam)",
    823: "Sabah",
    851: "West New Guinea",
    912: "German New Guinea",
    7708: "Azad Kashmir",
}


def cshapes_era_polity_name(gwcode: int, raw_name: str, year: int, status: str) -> str:
    if gwcode == 710:
        if year <= 1911:
            return "Qing Dynasty"
        if year <= 1949:
            return "Republic of China"
        return "People's Republic of China"
    if gwcode == 255:
        if year <= 1918:
            return "German Empire"
        if year <= 1932:
            return "Weimar Republic"
        if year <= 1945:
            return "Nazi Germany"
        return "Germany"
    if gwcode == 260:
        return "West Germany" if year <= 1990 else "Germany"
    if gwcode == 265:
        return "East Germany"
    if gwcode == 365:
        if year <= 1917:
            return "Russian Empire"
        if year <= 1921:
            return "Soviet Russia"
        if year <= 1991:
            return "Soviet Union"
        return "Russia"
    if gwcode == 325:
        return "Kingdom of Italy" if year <= 1945 else "Italy"
    if gwcode == 220:
        if year <= 1940:
            return "French Third Republic"
        if year <= 1944:
            return "Vichy France"
        if year <= 1958:
            return "French Fourth Republic"
        return "France"
    if gwcode == 640:
        return "Ottoman Empire" if year <= 1922 else "Turkey"
    if gwcode == 740:
        return "Empire of Japan" if year <= 1945 else "Japan"
    if gwcode == 630:
        return "Qajar Iran" if year <= 1925 else "Iran"
    if gwcode == 750:
        return "British Raj" if status != "independent" else "India"
    if gwcode == 730:
        return "Korean Empire" if (status == "independent" and year <= 1910) else "Korea"
    if gwcode == 731:
        return "North Korea"
    if gwcode == 732:
        return "South Korea"
    if gwcode == 816:
        return "North Vietnam" if year <= 1975 else "Vietnam"
    if gwcode == 817:
        return "South Vietnam"
    if gwcode == 521:
        return "Somaliland" if year >= 1960 else "British Somaliland"
    if gwcode == 572:
        return "Eswatini" if year >= 2018 else "Swaziland"
    if gwcode == 678:
        return "North Yemen" if year <= 1989 else "Yemen"
    return _CSHAPES_STATIC_RENAME.get(gwcode, raw_name)


def _approx_geodesic_km2(geom: shapely.Geometry) -> float:
    total = 0.0
    for poly in extract_polygon_parts(geom):
        cy = poly.centroid.y
        lat_c = 2.0 * math.atan(math.exp(cy / RADIUS)) - math.pi / 2.0
        c = max(0.02, math.cos(lat_c))
        total += float(poly.area) * (c * c) / 1e6
    return total


def load_china_official_merc() -> shapely.Geometry:
    if not CHINA_OFFICIAL_JSON.is_file():
        raise FileNotFoundError(f"Missing China official map JSON: {CHINA_OFFICIAL_JSON}")
    fc = json.loads(CHINA_OFFICIAL_JSON.read_text(encoding="utf-8"))
    parts: list[shapely.Geometry] = []
    for feat in fc.get("features") or []:
        gdict = feat.get("geometry")
        if not gdict:
            continue
        merc = geometry_to_merc(gdict)
        if merc is not None and not merc.is_empty:
            parts.append(_safe_valid(merc))
    if not parts:
        raise ValueError(f"No valid geometries in {CHINA_OFFICIAL_JSON}")
    unified = parts[0] if len(parts) == 1 else _safe_valid(shapely.union_all(parts))
    return unified


def extract_polar_land_from_coast(
    coast_cells: dict[tuple[int, int], CellCoastData],
    lon0: float,
    lat0: float,
    lon1: float,
    lat1: float,
    exclude_geoms: list[shapely.Geometry],
) -> shapely.Geometry | None:
    x0 = RADIUS * math.radians(lon0)
    x1 = RADIUS * math.radians(lon1)
    y0 = RADIUS * math.log(math.tan(math.pi / 4.0 + math.radians(max(-MAX_LAT, lat0)) / 2.0))
    y1 = RADIUS * math.log(math.tan(math.pi / 4.0 + math.radians(min(MAX_LAT, lat1)) / 2.0))
    gx0, gy0, gx1, gy1 = _merc_to_cell_range(x0, y0, x1, y1)
    pieces: list[shapely.Geometry] = []
    for gx in range(gx0, gx1 + 1):
        for gy in range(gy0, gy1 + 1):
            cell = coast_cells.get((gx, gy))
            if cell is None:
                continue
            clipped = _clip_rect_safe(cell.cell_land, x0, y0, x1, y1)
            if not clipped.is_empty:
                pieces.append(clipped)
    if not pieces:
        return None
    land = pieces[0] if len(pieces) == 1 else _safe_valid(shapely.union_all(pieces))
    if exclude_geoms:
        excl = _safe_valid(shapely.union_all([_safe_valid(g).buffer(35_000.0) for g in exclude_geoms]))
        land = _safe_valid(land.difference(excl))
    kept = [p for p in extract_polygon_parts(land) if p.area >= 5e7]
    if not kept:
        return None
    return kept[0] if len(kept) == 1 else _safe_valid(shapely.union_all(kept))


def wash_and_pack_records(
    filtered_records: list[tuple[str, int, int, float, int]],
    merc_geoms: list[shapely.Geometry | None],
    merc_bounds: list[tuple[float, float, float, float] | None],
    merc_areas: list[float],
    coast_cells: dict[tuple[int, int], CellCoastData],
    workers: int,
    final_simplify_m: float,
    label: str = "",
) -> list[tuple[str, int, int, float, list[float], bytes]]:
    t3 = time.perf_counter()
    gid_to_records: dict[int, list[tuple[int, str, int, int, int]]] = {}
    for r_idx, (name, from_year, to_year, _ak, gid) in enumerate(filtered_records):
        if merc_geoms[gid] is not None:
            gid_to_records.setdefault(gid, []).append((r_idx, name, from_year, to_year, gid))

    cells = list(coast_cells.values())
    cell_tree = STRtree([
        box(*(cell.snap_bounds if cell.has_coast else (cell.rx0, cell.ry0, cell.rx1, cell.ry1)))
        for cell in cells
    ])
    cell_cands: dict[tuple[int, int], list[int]] = {}
    for gid, geom in enumerate(merc_geoms):
        if geom is None or geom.is_empty or merc_bounds[gid] is None:
            continue
        for cell_index in cell_tree.query(box(*merc_bounds[gid])):
            cell_cands.setdefault(cells[cell_index].key, []).append(gid)

    cell_jobs: list[tuple[CellCoastData, list[int], list[tuple[int, str, int, int, int]]]] = []
    for ck, cands in cell_cands.items():
        recs_in_cell: list[tuple[int, str, int, int, int]] = []
        for gid in cands:
            recs_in_cell.extend(gid_to_records.get(gid, ()))
        if recs_in_cell:
            cell_jobs.append((coast_cells[ck], cands, recs_in_cell))

    # Largest cells first for LPT load balancing across worker threads
    cell_jobs.sort(key=lambda item: -len(item[2]))
    total_cells = len(cell_jobs)
    tag = f" [{label}]" if label else ""
    print(f"Processing {total_cells} occupied cells{tag} with Hybrid Raster-EDT ({time.perf_counter() - t3:.1f}s setup)...", flush=True)

    t4 = time.perf_counter()
    cell_pools: dict[tuple[int, int], list[shapely.Geometry]] = {}
    rec_cells_pieces: list[list[tuple[tuple[int, int], int]]] = [[] for _ in range(len(filtered_records))]
    done_cells = 0
    total_snaps_washed = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(process_cell_hybrid, job[0], job[1], job[2], merc_geoms)
            for job in cell_jobs
        ]
        for fut in as_completed(futures):
            ck, pool_pieces, refs, n_snaps = fut.result()
            if pool_pieces and refs:
                cell_pools[ck] = pool_pieces
                for r_idx, pidx in refs:
                    rec_cells_pieces[r_idx].append((ck, pidx))
            done_cells += 1
            total_snaps_washed += n_snaps
            if done_cells % 50 == 0 or done_cells == total_cells:
                print(
                    f"  Processed {done_cells}/{total_cells} cells{tag} ({total_snaps_washed} snapshots washed, "
                    f"{time.perf_counter() - t4:.1f}s)",
                    flush=True,
                )

    t5 = time.perf_counter()
    shape_keys_unique: dict[tuple, int] = {}
    record_shape_keys: list[tuple | None] = [None] * len(filtered_records)
    for r_idx, (_name, _fy, _ty, _ak, gid) in enumerate(filtered_records):
        pieces = rec_cells_pieces[r_idx]
        if pieces:
            pieces.sort()
            skey: tuple = ("washed", tuple(pieces))
        elif merc_geoms[gid] is not None and 1e5 < merc_areas[gid] < 8e9:
            skey = ("fallback", gid)
        else:
            continue
        record_shape_keys[r_idx] = skey
        if skey not in shape_keys_unique:
            shape_keys_unique[skey] = len(shape_keys_unique)

    print(
        f"Packing {len(shape_keys_unique)} unique washed shapes{tag} (from {len(filtered_records)} records)...",
        flush=True,
    )
    packed_shapes: dict[tuple, tuple[bytes, list[float]]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for skey, blob, gbounds in pool.map(
            lambda sk: _assemble_and_pack_shape(sk, cell_pools, merc_geoms, final_simplify_m),
            shape_keys_unique.keys(),
            chunksize=4,
        ):
            if blob is not None and gbounds is not None:
                packed_shapes[skey] = (blob, gbounds)
    print(f"  Packed {len(packed_shapes)} shapes{tag} in {time.perf_counter() - t5:.1f}s", flush=True)

    packed_records: list[tuple[str, int, int, float, list[float], bytes]] = []
    for r_idx, (name, from_year, to_year, area_km2, _gid) in enumerate(filtered_records):
        skey = record_shape_keys[r_idx]
        if skey is None:
            continue
        packed = packed_shapes.get(skey)
        if packed is None:
            continue
        blob, gbounds = packed
        packed_records.append((name, from_year, to_year, area_km2, [round(v, 2) for v in gbounds], blob))
    return packed_records


def load_osm_modern_countries(only: set[str] | None = None) -> dict[str, shapely.Geometry]:
    if not OSM_MODERN_BIN.is_file():
        raise FileNotFoundError(f"Missing OSM modern countries binary: {OSM_MODERN_BIN}")
    t0 = time.perf_counter()
    raw = OSM_MODERN_BIN.read_bytes()
    if len(raw) < 56 or raw[:4] != b"NMCC":
        raise ValueError(f"Invalid NMCC binary: {OSM_MODERN_BIN}")
    _magic, _ver, country_cnt, _border_cnt, code_cnt, alias_cnt = struct.unpack_from("<6I", raw, 0)
    off = 56
    for _ in range(code_cnt + alias_cnt):
        kl = struct.unpack_from("<H", raw, off)[0]
        off += 2 + kl
        vl = struct.unpack_from("<H", raw, off)[0]
        off += 2 + vl

    needed = {
        "Albania", "Andorra", "Armenia", "Austria", "Azerbaijan", "Belarus", "Belgium",
        "Bosnia and Herzegovina", "Bulgaria", "Croatia", "Cyprus", "Czechia", "Denmark",
        "Estonia", "Faroe Islands", "Finland", "France", "Georgia", "Germany", "Greece",
        "Greenland", "Guernsey", "Hungary", "Iceland", "Ireland", "Isle of Man", "Italy",
        "Jersey", "Kazakhstan", "Kyrgyzstan", "Latvia", "Liechtenstein", "Lithuania",
        "Luxembourg", "Malta", "Moldova", "Montenegro", "Netherlands", "North Macedonia",
        "Norway", "Poland", "Portugal", "Republic of Serbia", "Romania", "Russia",
        "San Marino", "Slovakia", "Slovenia", "Spain", "Sweden", "Switzerland",
        "Tajikistan", "Turkmenistan", "Ukraine", "United Kingdom", "Uzbekistan", "Vatican",
    }
    if only is not None:
        needed = only
    out: dict[str, shapely.Geometry] = {}
    for _ in range(country_cnt):
        idl = struct.unpack_from("<H", raw, off)[0]
        off += 2
        cid = raw[off : off + idl].decode("utf-8")
        off += idl
        nml = struct.unpack_from("<H", raw, off)[0]
        off += 2 + nml
        off = (off + 3) & ~3
        off += 32  # bounds float64[4]
        nc = struct.unpack_from("<I", raw, off)[0]
        off += 4 + nc * 4
        comp_cnt = struct.unpack_from("<I", raw, off)[0]
        off += 4
        if cid not in needed:
            off += comp_cnt * 24
            ring_cnt, total_pts = struct.unpack_from("<2I", raw, off)
            off += 8 + ring_cnt * 4 + total_pts * 8
            continue
        comps = []
        for _ in range(comp_cnt):
            bx0, by0, bx1, by1, first, cnt = struct.unpack_from("<4f2I", raw, off)
            off += 24
            comps.append(((bx1 - bx0) * (by1 - by0), first, cnt))
        comps.sort(key=lambda c: c[0], reverse=True)
        ring_cnt, total_pts = struct.unpack_from("<2I", raw, off)
        off += 8
        rcounts = np.frombuffer(raw, dtype="<u4", count=ring_cnt, offset=off)
        off += ring_cnt * 4
        pts = np.frombuffer(raw, dtype="<f4", count=total_pts * 2, offset=off).reshape(total_pts, 2)
        off += total_pts * 8
        rings: list[np.ndarray] = []
        cur = 0
        for rc in rcounts:
            rings.append(pts[cur : cur + int(rc)])
            cur += int(rc)
        polys: list[Polygon] = []
        largest_p: Polygon | None = None
        largest_a = -1.0
        for bbox_area, first, cnt in comps:
            if cnt <= 0:
                continue
            if largest_a >= 2e6 and bbox_area < 2e6:
                continue
            ext = rings[first]
            if len(ext) < 3:
                continue
            ext_c = np.vstack([ext, ext[0]])
            holes = [np.vstack([rings[first + k], rings[first + k][0]]) for k in range(1, cnt) if len(rings[first + k]) >= 3]
            p = Polygon(ext_c, holes=holes)
            if not p.is_valid:
                p = make_valid(p)
            for part in extract_polygon_parts(p):
                pa = float(part.area)
                if pa > largest_a:
                    largest_a = pa
                    largest_p = part
                if pa >= 2e6:
                    polys.append(part)
        if not polys and largest_p is not None:
            polys = [largest_p]
        if polys:
            g_raw = polys[0] if len(polys) == 1 else _safe_valid(shapely.union_all(polys))
            out[cid] = _safe_valid(shapely.simplify(g_raw, tolerance=180.0, preserve_topology=True))
    print(f"Loaded & simplified {len(out)} European/former-USSR OSM country polygons in {time.perf_counter() - t0:.2f}s", flush=True)
    return out


def load_histogis_layers() -> dict[str, shapely.Geometry]:
    sdir = HISTOGIS_DIR / "single_files"
    if not sdir.is_dir():
        raise FileNotFoundError(f"Missing HistoGIS single_files directory: {sdir}")
    t0 = time.perf_counter()
    files = sorted(sdir.glob("*.geojson"))
    out: dict[str, shapely.Geometry] = {}
    for fp in files:
        data = json.loads(fp.read_text(encoding="utf-8"))
        gdict = data.get("geometry") or (data.get("features", [{}])[0].get("geometry") if data.get("features") else None)
        if not gdict:
            continue
        merc = geometry_to_merc(gdict)
        if merc is not None and not merc.is_empty:
            out[fp.name] = _safe_valid(shapely.simplify(merc, tolerance=120.0, preserve_topology=True))
    print(f"Loaded & projected {len(out)} HistoGIS (CC BY 4.0) polity polygons in {time.perf_counter() - t0:.2f}s", flush=True)
    return out


def _merc_box(lon0: float, lat0: float, lon1: float, lat1: float) -> tuple[float, float, float, float]:
    x0 = RADIUS * math.radians(lon0)
    x1 = RADIUS * math.radians(lon1)
    y0 = RADIUS * math.log(math.tan(math.pi / 4.0 + math.radians(max(-MAX_LAT, lat0)) / 2.0))
    y1 = RADIUS * math.log(math.tan(math.pi / 4.0 + math.radians(min(MAX_LAT, lat1)) / 2.0))
    return x0, y0, x1, y1


_EU_METRO_RECT = _merc_box(-26.0, 34.0, 40.0, 82.0)
_IBERIA_METRO_RECT = _merc_box(-33.0, 27.0, 5.5, 44.5)
_NORWAY_PRE1925_RECT = _merc_box(3.0, 57.0, 34.0, 72.5)
_EU_OVERSEAS_CLIP_RECT = _merc_box(-26.0, 34.0, 42.0, 82.0)

_CONTINENTAL_HEAL_NAMES: set[str] = {
    "Russian Empire", "Soviet Russia", "Soviet Union", "Russia", "Belarus", "Ukraine", "Moldova",
    "Finland", "Estonia", "Latvia", "Lithuania",
    "Ottoman Empire", "Turkey", "Poland", "Kingdom of Poland", "Free City of Danzig",
    "Hungary", "Kingdom of Hungary", "Czechoslovakia", "Czech Republic", "Slovakia",
    "Romania", "Kingdom of Romania", "Principality of Romania",
    "Principality of Serbia", "Serbia", "Kingdom of Serbia", "Yugoslavia",
    "Croatia", "Slovenia", "Bosnia", "Herzegovina", "Bosnia and Herzegovina",
    "Montenegro", "Principality of Montenegro", "Principality of Bulgaria", "Bulgaria",
    "Greece", "Kingdom of Greece", "Albania",
    "Weimar Republic", "Nazi Germany", "West Germany", "East Germany", "Germany",
    "Austria", "Austrian Empire", "Austria-Hungary", "Kingdom of Italy", "Italy",
    "Papal States", "Bessarabia", "Free City of Krakow",
    "Duchy of Anhalt", "Duchy of Mecklenburg", "Duchy of Holstein",
    "Free City of Bremen", "Free City of Frankfurt", "Free City of Hamburg", "Free City of Lübeck",
    "Principality of Hohenzollern-Sigmaringen", "Principality of Lippe",
    "Principality of Reuss-Gera", "Principality of Waldeck and Pyrmont",
    "Grand Duchy of Saxe-Weimar-Eisenach", "Saxe-Altenburg", "Saxe-Coburg and Gotha",
    "Schwarzburg-Rudolstadt", "Principality of Wallachia", "Principality of Moldavia",
    "United Principalities of Moldavia and Wallachia", "Hungarian Nationalists",
}

_CLIOPATRIA_REPLACED_ALIASES: dict[str, str] = {
    "Principality of Andorra": "Andorra",
    "Principality of Liechtenstein": "Liechtenstein",
    "Kingdom of Spain": "Spain",
    "First Spanish Republic": "Spain",
    "Kingdom of Portugal": "Portugal",
    "Swiss Confederation": "Switzerland",
    "Kingdom of Belgium": "Belgium",
    "Sovereign Principality of the United Netherlands": "United Kingdom of the Netherlands",
    "Kingdom of Romania": "Romania",
    "Kingdom of Serbia": "Serbia",
    "Kingdom of Greece": "Greece",
    "Duchy of Modena and Reggio": "Duchy of Modena",
    "Duchy of Parma and Piacenza": "Duchy of Parma",
    "Grand Duchy of Hesse": "Grand Duchy of Hesse",
    "Duchy of Nassau": "Duchy of Nassau",
    "Duchy of Oldenburg": "Grand Duchy of Oldenburg",
    "Duchy of Brunswick": "Duchy of Brunswick",
    "Duchy of Bavaria": "Kingdom of Bavaria",
}

_OVERSEAS_MERGE_POLITIES: set[str] = {
    "United Kingdom", "Bourbon Kingdom of France", "French Second Republic",
    "Second French Empire", "French Third Republic", "Spain", "Portugal",
    "Netherlands", "United Kingdom of the Netherlands", "Denmark", "Denmark-Norway",
}


class EuropePost1800Layers:
    def __init__(
        self,
        osm: dict[str, shapely.Geometry],
        histogis: dict[str, shapely.Geometry],
        greenland_merc: shapely.Geometry | None,
        svalbard_merc: shapely.Geometry | None,
        china_official_merc: shapely.Geometry,
    ) -> None:
        self.osm = osm
        self.histogis = histogis
        self.greenland_merc = greenland_merc
        self.svalbard_merc = svalbard_merc
        self.china_official_merc = china_official_merc
        self.epoch_cache: dict[tuple, tuple[tuple, dict[str, shapely.Geometry], list[shapely.Geometry], STRtree | None, list[shapely.Geometry], tuple[float, float, float, float]]] = {}
        self.de_split_cache: dict[tuple[str, str], tuple[shapely.Geometry, shapely.Geometry]] = {}

        def _u(keys: list[str]) -> shapely.Geometry:
            parts = []
            for k in keys:
                if k in osm:
                    parts.extend(extract_polygon_parts(osm[k]))
            return parts[0] if len(parts) == 1 else _safe_valid(shapely.union_all(parts))

        self.uk_metro = _clip_rect_safe(_u(["United Kingdom", "Guernsey", "Jersey", "Isle of Man"]), *_EU_METRO_RECT)
        self.ireland = osm["Ireland"]
        self.uk_with_ireland = _safe_valid(shapely.union_all([self.uk_metro, self.ireland]))
        self.spain = _clip_rect_safe(osm["Spain"], *_IBERIA_METRO_RECT)
        self.portugal = _clip_rect_safe(osm["Portugal"], *_IBERIA_METRO_RECT)
        self.france_metro = _clip_rect_safe(osm["France"], *_EU_METRO_RECT)
        self.nl_metro = _clip_rect_safe(osm["Netherlands"], *_EU_METRO_RECT)
        self.uk_nl = _safe_valid(shapely.union_all([self.nl_metro, osm["Belgium"], osm["Luxembourg"]]))
        self.norway_pre1925 = _clip_rect_safe(osm["Norway"], *_NORWAY_PRE1925_RECT)
        self.swe_nor_pre1925 = _safe_valid(shapely.union_all([osm["Sweden"], self.norway_pre1925]))
        nor_sval = [osm["Norway"]] + ([svalbard_merc] if svalbard_merc is not None else [])
        self.norway_post1925 = _clip_rect_safe(nor_sval[0] if len(nor_sval) == 1 else _safe_valid(shapely.union_all(nor_sval)), *_EU_METRO_RECT)

        dk_eu_parts = [_clip_rect_safe(osm["Denmark"], *_EU_METRO_RECT)]
        if "Faroe Islands" in osm:
            dk_eu_parts.append(osm["Faroe Islands"])
        self.denmark_modern_eu = dk_eu_parts[0] if len(dk_eu_parts) == 1 else _safe_valid(shapely.union_all(dk_eu_parts))
        self.greenland_final = osm.get("Greenland") or greenland_merc

        self.ussr_pre1950 = _u([
            "Russia", "Ukraine", "Belarus", "Estonia", "Latvia", "Lithuania", "Moldova",
            "Georgia", "Armenia", "Azerbaijan", "Kazakhstan", "Uzbekistan",
            "Turkmenistan", "Kyrgyzstan", "Tajikistan",
        ])
        self.ussr_post1950 = _safe_valid(self.ussr_pre1950.difference(china_official_merc))
        self.russia_post1991 = _safe_valid(osm["Russia"].difference(china_official_merc))
        self.czechoslovakia = _u(["Czechia", "Slovakia"])
        self.yugoslavia_full = _u(["Slovenia", "Croatia", "Bosnia and Herzegovina", "Republic of Serbia", "Montenegro", "North Macedonia"])
        self.yugoslavia_rump = _u(["Republic of Serbia", "Montenegro"])
        self.italy_osm = osm["Italy"]
        self.germany_osm = osm["Germany"]

    def _hg(self, fn: str) -> shapely.Geometry:
        return self.histogis[fn]

    def get_west_east_germany(
        self,
        wg_key: str,
        wg_raw: shapely.Geometry,
        eg_key: str,
        eg_raw: shapely.Geometry,
    ) -> tuple[shapely.Geometry, shapely.Geometry]:
        ck = (wg_key, eg_key)
        hit = self.de_split_cache.get(ck)
        if hit is not None:
            return hit
        osm_de = self.germany_osm
        wg_in = _safe_valid(wg_raw.intersection(osm_de))
        eg_in = _safe_valid(eg_raw.intersection(osm_de))
        wg_final = _safe_valid(wg_in.union(_safe_valid(osm_de.difference(eg_in).intersection(wg_raw.buffer(25_000.0)))))
        eg_final = _safe_valid(osm_de.difference(wg_final))
        self.de_split_cache[ck] = (wg_final, eg_final)
        return wg_final, eg_final

    def get_epoch_overlay(
        self,
        year: int,
        de_split: tuple[str, shapely.Geometry, str, shapely.Geometry] | None = None,
    ) -> tuple[tuple, dict[str, shapely.Geometry], list[shapely.Geometry], STRtree | None, list[shapely.Geometry], tuple[float, float, float, float]]:
        # Build ordered priority list [(name, geom)] so earlier entries cut overlapping margins from later entries.
        # Priority: Microstates > Historical HistoGIS states > OSM Western/Northern Europe > USSR/Eastern Europe
        items: list[tuple[str, shapely.Geometry]] = []
        sig_parts: list[str] = []

        # Microstates (present across 1800-2000; Vatican from 1929)
        for m in ("Andorra", "San Marino", "Liechtenstein", "Malta"):
            if m in self.osm:
                items.append((m, self.osm[m]))
        sig_parts.append("ms4")
        if year >= 1929 and "Vatican" in self.osm:
            items.append(("Vatican", self.osm["Vatican"]))
            sig_parts.append("vat")

        if 1800 <= year <= 1814:
            if year >= 1801:
                items.append(("United Kingdom", self.uk_with_ireland))
                sig_parts.append("uk_pre1815")

        elif 1815 <= year <= 1885:
            # France (HistoGIS)
            if year <= 1847:
                f_name, f_fn = "Bourbon Kingdom of France", "france__1815-06-09_1848-02-24.geojson"
            elif year <= 1851:
                f_name, f_fn = "French Second Republic", "france__1815-06-09_1848-02-24.geojson"
            elif year <= 1859:
                f_name, f_fn = "Second French Empire", "france__1815-06-09_1848-02-24.geojson"
            elif year <= 1870:
                f_name, f_fn = "Second French Empire", "france__1860-06-15_1870-09-03.geojson"
            else:
                f_name, f_fn = "French Third Republic", "france__1871-02-27_1919-12-31.geojson"
            items.append((f_name, self._hg(f_fn)))
            sig_parts.append(f_name + f_fn[:18])

            # Germany (HistoGIS)
            if year <= 1866:
                pr_fn = "preuen__1815-06-09_1834-05-31.geojson" if year <= 1849 else "preuen__1850-04-08_1866-08-23.geojson"
                items.extend([
                    ("Kingdom of Prussia", self._hg(pr_fn)),
                    ("Kingdom of Bavaria", self._hg("bayern__1815-06-09_1870-12-31.geojson")),
                    ("Kingdom of Württemberg", self._hg("wurttemberg__1815-06-09_1870-12-31.geojson")),
                    ("Grand Duchy of Baden", self._hg("baden__1815-06-09_1870-12-31.geojson")),
                    ("Kingdom of Hanover", self._hg("hannover__1827-05-01_1866-09-30.geojson")),
                    ("Kingdom of Saxony", self._hg("sachsen__1815-06-09_1867-06-30.geojson")),
                    ("Grand Duchy of Hesse", self._hg("hessen-darmstadt__1815-06-09_1866-03-24.geojson")),
                    ("Electorate of Hesse", self._hg("hessen-kassel__1815-06-09_1866-09-30.geojson")),
                    ("Grand Duchy of Mecklenburg-Schwerin", self._hg("mecklenburg-schwerin__1815-06-09_1867-06-30.geojson")),
                    ("Grand Duchy of Oldenburg", self._hg("oldenburg__1815-06-09_1867-06-30.geojson")),
                    ("Duchy of Brunswick", self._hg("braunschweig__1815-06-09_1867-06-30.geojson")),
                    ("Duchy of Nassau", self._hg("nassau__1815-06-09_1866-09-30.geojson")),
                ])
                sig_parts.append(pr_fn[:18])
            elif year <= 1870:
                items.extend([
                    ("North German Confederation", self._hg("norddeutscher-bund__1867-07-01_1870-12-31.geojson")),
                    ("Kingdom of Bavaria", self._hg("bayern__1815-06-09_1870-12-31.geojson")),
                    ("Kingdom of Württemberg", self._hg("wurttemberg__1815-06-09_1870-12-31.geojson")),
                    ("Grand Duchy of Baden", self._hg("baden__1815-06-09_1870-12-31.geojson")),
                    ("Grand Duchy of Hesse", self._hg("hessen-darmstadt__1815-06-09_1866-03-24.geojson")),
                ])
                sig_parts.append("ndb67")
            else:
                items.append(("German Empire", self._hg("deutsches-reich__1871-02-27_1919-12-31.geojson")))
                sig_parts.append("de71")

            # Austria / Austria-Hungary (HistoGIS)
            if year <= 1846:
                au_fn = "osterreich__1815-06-09_1846-11-16.geojson"
                items.append(("Austrian Empire", self._hg(au_fn)))
            elif year <= 1859:
                au_fn = "osterreich__1846-11-17_1859-10-11.geojson"
                items.append(("Austrian Empire", self._hg(au_fn)))
            elif year <= 1866:
                au_fn = "osterreich__1859-10-12_1866-10-03.geojson"
                items.append(("Austrian Empire", self._hg(au_fn)))
            else:
                au_fn = "osterreich-ungarn__1867-12-22_1909-02-26.geojson"
                items.append(("Austria-Hungary", self._hg(au_fn)))
            sig_parts.append(au_fn[:20])

            # Italy (HistoGIS)
            if year <= 1859:
                items.extend([
                    ("Kingdom of Sardinia", self._hg("sardegna__1815-06-09_1859-11-10.geojson")),
                    ("Kingdom of the Two Sicilies", self._hg("regno-delle-due-sicilie__1816-12-08_1861-03-17.geojson")),
                    ("Papal States", self._hg("status-pontificius__1815-06-09_1859-12-07.geojson")),
                    ("Grand Duchy of Tuscany", self._hg("toscana__1815-06-09_1847-12-16.geojson")),
                    ("Duchy of Modena", self._hg("modena__1829-11-15_1859-12-07.geojson")),
                    ("Duchy of Parma", self._hg("parma__1815-06-09_1859-12-07.geojson")),
                ])
                sig_parts.append("it_pre60")
            elif year == 1860:
                items.append(("Kingdom of the Two Sicilies", self._hg("regno-delle-due-sicilie__1816-12-08_1861-03-17.geojson")))
                sig_parts.append("it_1860")
            elif year <= 1866:
                items.append(("Kingdom of Italy", self._hg("italia__1861-03-18_1866-10-03.geojson")))
                sig_parts.append("it_61")
            elif year <= 1870:
                items.append(("Kingdom of Italy", self._hg("italia__1866-10-04_1870-10-09.geojson")))
                sig_parts.append("it_67")
            else:
                items.append(("Kingdom of Italy", self._hg("italia__1870-10-10_1919-12-31.geojson")))
                sig_parts.append("it_71")

            # Denmark (HistoGIS European core; Greenland attached post-resolution)
            dk_fn = "danmark__1815-06-09_1864-11-16.geojson" if year <= 1864 else "danmark__1866-10-01_1918-11-30.geojson"
            items.append(("Denmark", self._hg(dk_fn)))
            sig_parts.append(dk_fn[:16])

            # Balkans (HistoGIS 1878-1885)
            if year >= 1878:
                items.append(("Romania", self._hg("romania__1881-03-27_1913-08-10.geojson")))
                items.append(("Serbia", self._hg("srbija__1882-03-07_1913-08-10.geojson")))
                sig_parts.append("ro_sr_78")
            if year >= 1881:
                items.append(("Greece", self._hg("vasilio-tis-ellados__1881-07-03_1913-05-30.geojson")))
                sig_parts.append("gr_81")

            # OSM stable Western/Northern Europe
            items.extend([
                ("United Kingdom", self.uk_with_ireland),
                ("Spain", self.spain),
                ("Portugal", self.portugal),
                ("Switzerland", self.osm["Switzerland"]),
                ("United Kingdoms of Sweden and Norway", self.swe_nor_pre1925),
            ])
            if year <= 1830:
                items.append(("United Kingdom of the Netherlands", self.uk_nl))
                sig_parts.append("uknl")
            else:
                items.extend([
                    ("Netherlands", self.nl_metro),
                    ("Belgium", self.osm["Belgium"]),
                    ("Luxembourg", self.osm["Luxembourg"]),
                ])
                sig_parts.append("benelux")

        elif 1886 <= year <= 1919:
            items.extend([
                ("French Third Republic", self._hg("france__1871-02-27_1919-12-31.geojson")),
                ("German Empire", self._hg("deutsches-reich__1871-02-27_1919-12-31.geojson")),
                ("Kingdom of Italy", self._hg("italia__1870-10-10_1919-12-31.geojson")),
                ("Denmark", self._hg("danmark__1866-10-01_1918-11-30.geojson")),
            ])
            if year <= 1908:
                items.append(("Austria-Hungary", self._hg("osterreich-ungarn__1867-12-22_1909-02-26.geojson")))
                sig_parts.append("ah67")
            elif year <= 1918:
                items.append(("Austria-Hungary", self._hg("osterreich-ungarn__1909-02-27_1918-10-31.geojson")))
                sig_parts.append("ah09")
            else:
                sig_parts.append("ah_gone")

            if year <= 1912:
                items.extend([
                    ("Romania", self._hg("romania__1881-03-27_1913-08-10.geojson")),
                    ("Serbia", self._hg("srbija__1882-03-07_1913-08-10.geojson")),
                    ("Greece", self._hg("vasilio-tis-ellados__1881-07-03_1913-05-30.geojson")),
                ])
                if year >= 1908:
                    items.append(("Bulgaria", self._hg("balgarija__1908-10-05_1913-08-10.geojson")))
                    sig_parts.append("bg08")
                sig_parts.append("balk_pre13")
            else:
                items.extend([
                    ("Romania", self._hg("romania__1913-08-11_1919-12-31.geojson")),
                    ("Serbia", self._hg("srbija__1913-08-11_1919-12-31.geojson")),
                    ("Greece", self._hg("vasilio-tis-ellados__1913-08-11_1919-12-31.geojson")),
                    ("Bulgaria", self._hg("balgarija__1913-09-30_1919-12-31.geojson")),
                    ("Montenegro", self._hg("crna-gora__1913-08-11_1919-12-31.geojson")),
                    ("Albania", self._hg("shqiperi__1913-05-31_1919-12-31.geojson")),
                ])
                sig_parts.append("balk_13")

            items.extend([
                ("United Kingdom", self.uk_with_ireland),
                ("Spain", self.spain),
                ("Portugal", self.portugal),
                ("Switzerland", self.osm["Switzerland"]),
                ("Netherlands", self.nl_metro),
                ("Belgium", self.osm["Belgium"]),
                ("Luxembourg", self.osm["Luxembourg"]),
            ])
            if year <= 1904:
                items.append(("United Kingdoms of Sweden and Norway", self.swe_nor_pre1925))
                sig_parts.append("swenor")
            else:
                items.extend([("Sweden", self.osm["Sweden"]), ("Norway", self.norway_pre1925)])
                sig_parts.append("swe_nor")

        elif 1920 <= year <= 1944:
            if year <= 1921:
                items.append(("United Kingdom", self.uk_with_ireland))
                sig_parts.append("uk_20")
            else:
                items.extend([("United Kingdom", self.uk_metro), ("Ireland", self.ireland)])
                sig_parts.append("uk_ie")
            fr_name = "French Third Republic" if year <= 1940 else "Vichy France"
            items.extend([
                (fr_name, self.france_metro),
                ("Spain", self.spain),
                ("Portugal", self.portugal),
                ("Belgium", self.osm["Belgium"]),
                ("Netherlands", self.nl_metro),
                ("Luxembourg", self.osm["Luxembourg"]),
                ("Switzerland", self.osm["Switzerland"]),
                ("Denmark", self.denmark_modern_eu),
                ("Sweden", self.osm["Sweden"]),
                ("Norway", self.norway_pre1925 if year < 1925 else self.norway_post1925),
                ("Iceland", self.osm["Iceland"]),
                ("Albania", self.osm["Albania"]),
                ("Cyprus", self.osm["Cyprus"]),
            ])
            sig_parts.append(fr_name + ("_sv" if year >= 1925 else "_nosv"))

        else:  # 1945 <= year <= 2000
            fr_name = "French Fourth Republic" if year <= 1958 else "France"
            items.extend([
                ("United Kingdom", self.uk_metro),
                ("Ireland", self.ireland),
                (fr_name, self.france_metro),
                ("Spain", self.spain),
                ("Portugal", self.portugal),
                ("Belgium", self.osm["Belgium"]),
                ("Netherlands", self.nl_metro),
                ("Luxembourg", self.osm["Luxembourg"]),
                ("Switzerland", self.osm["Switzerland"]),
                ("Denmark", self.denmark_modern_eu),
                ("Norway", self.norway_post1925),
                ("Sweden", self.osm["Sweden"]),
                ("Iceland", self.osm["Iceland"]),
                ("Finland", self.osm["Finland"]),
                ("Austria", self.osm["Austria"]),
                ("Poland", self.osm["Poland"]),
                ("Hungary", self.osm["Hungary"]),
                ("Romania", self.osm["Romania"]),
                ("Bulgaria", self.osm["Bulgaria"]),
                ("Greece", self.osm["Greece"]),
                ("Albania", self.osm["Albania"]),
                ("Cyprus", self.osm["Cyprus"]),
            ])
            sig_parts.append("post45_" + fr_name)

            if year >= 1954:
                items.append(("Italy", self.italy_osm))
                sig_parts.append("it54")

            if year <= 1990 and de_split is not None:
                wg_k, wg_g, eg_k, eg_g = de_split
                wg_fin, eg_fin = self.get_west_east_germany(wg_k, wg_g, eg_k, eg_g)
                items.extend([("West Germany", wg_fin), ("East Germany", eg_fin)])
                sig_parts.append(f"de_{wg_k}_{eg_k}")
            else:
                items.append(("Germany", self.germany_osm))
                sig_parts.append("de_uni")

            if year <= 1992:
                items.append(("Czechoslovakia", self.czechoslovakia))
                sig_parts.append("cs")
            else:
                items.extend([("Czech Republic", self.osm["Czechia"]), ("Slovakia", self.osm["Slovakia"])])
                sig_parts.append("cz_sk")

            if year <= 1991:
                if year >= 1954:
                    items.append(("Yugoslavia", self.yugoslavia_full))
                    sig_parts.append("yu54")
            else:
                items.extend([
                    ("Slovenia", self.osm["Slovenia"]),
                    ("Croatia", self.osm["Croatia"]),
                    ("Bosnia and Herzegovina", self.osm["Bosnia and Herzegovina"]),
                    ("North Macedonia", self.osm["North Macedonia"]),
                    ("Yugoslavia", self.yugoslavia_rump),
                ])
                sig_parts.append("yu92")

            if year <= 1991:
                items.append(("Soviet Union", self.ussr_pre1950 if year < 1950 else self.ussr_post1950))
                sig_parts.append("su45" if year < 1950 else "su50")
            else:
                items.extend([
                    ("Russia", self.russia_post1991),
                    ("Ukraine", self.osm["Ukraine"]),
                    ("Belarus", self.osm["Belarus"]),
                    ("Estonia", self.osm["Estonia"]),
                    ("Latvia", self.osm["Latvia"]),
                    ("Lithuania", self.osm["Lithuania"]),
                    ("Moldova", self.osm["Moldova"]),
                    ("Georgia", self.osm["Georgia"]),
                    ("Armenia", self.osm["Armenia"]),
                    ("Azerbaijan", self.osm["Azerbaijan"]),
                    ("Kazakhstan", self.osm["Kazakhstan"]),
                    ("Uzbekistan", self.osm["Uzbekistan"]),
                    ("Turkmenistan", self.osm["Turkmenistan"]),
                    ("Kyrgyz Republic", self.osm["Kyrgyzstan"]),
                    ("Tajikistan", self.osm["Tajikistan"]),
                ])
                sig_parts.append("cis92")

        sig = tuple(sig_parts)
        cached = self.epoch_cache.get(sig)
        if cached is not None:
            return cached

        # Enforce mutual disjointness using bbox pre-filter + per-neighbor subtraction;
        # pairs derived strictly from mutually disjoint OSM countries skip subtraction cleanly.
        osm_only_names = {
            "Andorra", "San Marino", "Liechtenstein", "Malta", "Vatican", "Cyprus",
            "United Kingdom", "Ireland", "Spain", "Portugal", "Switzerland",
            "United Kingdoms of Sweden and Norway", "United Kingdom of the Netherlands",
            "Netherlands", "Belgium", "Luxembourg", "Sweden", "Norway", "Iceland",
            "Finland", "Poland", "Hungary", "Austria", "Germany",
            "Czechoslovakia", "Czech Republic", "Slovakia",
            "Slovenia", "Croatia", "Bosnia and Herzegovina", "North Macedonia",
            "Ukraine", "Belarus", "Estonia", "Latvia", "Lithuania", "Moldova",
            "Georgia", "Armenia", "Azerbaijan", "Kazakhstan", "Uzbekistan",
            "Turkmenistan", "Kyrgyz Republic", "Tajikistan", "Soviet Union", "Russia",
        }
        if year >= 1920:
            osm_only_names.update({"France", "French Third Republic", "Vichy France", "French Fourth Republic", "Denmark", "Albania"})
        if year >= 1945:
            osm_only_names.update({"Romania", "Bulgaria", "Greece"})
        if year >= 1954:
            osm_only_names.update({"Italy", "Yugoslavia"})

        resolved: dict[str, shapely.Geometry] = {}
        resolved_list: list[tuple[tuple[float, float, float, float], shapely.Geometry, bool]] = []
        for pname, raw_g in items:
            # Remove Greenland from Denmark during overlay resolution (attached afterwards)
            is_osm = pname in osm_only_names
            if pname == "Denmark" and year <= 1919:
                dk_fn_cur = "danmark__1815-06-09_1864-11-16.geojson" if year <= 1864 else "danmark__1866-10-01_1918-11-30.geojson"
                g = self._hg(dk_fn_cur)
                is_osm = False
            elif pname == "Denmark":
                g = self.denmark_modern_eu
                is_osm = True
            else:
                g = raw_g

            gx0, gy0, gx1, gy1 = g.bounds
            changed = False
            for (px0, py0, px1, py1), prev_g, prev_is_osm in resolved_list:
                if is_osm and prev_is_osm:
                    continue
                if px1 < gx0 or px0 > gx1 or py1 < gy0 or py0 > gy1:
                    continue
                if g.intersects(prev_g):
                    g = _safe_valid(g.difference(prev_g))
                    changed = True
                    if g.is_empty:
                        break
            if changed and not g.is_empty:
                kept = [p for p in extract_polygon_parts(g) if p.area >= 1e5]
                g = (kept[0] if len(kept) == 1 else _safe_valid(shapely.union_all(kept))) if kept else Polygon()
            if g.is_empty:
                continue
            resolved[pname] = g
            resolved_list.append((g.bounds, g, is_osm))

        ov_polys = [g for _, g, _ in resolved_list]
        ov_tree = STRtree(ov_polys) if ov_polys else None
        ov_simp_buf18 = [
            _safe_valid(shapely.simplify(p, 2500.0, preserve_topology=False).buffer(18_000.0))
            for p in ov_polys
        ]
        if resolved_list:
            ov_bounds = (
                min(b[0] for b, _, _ in resolved_list),
                min(b[1] for b, _, _ in resolved_list),
                max(b[2] for b, _, _ in resolved_list),
                max(b[3] for b, _, _ in resolved_list),
            )
        else:
            ov_bounds = (1.0, 1.0, 0.0, 0.0)
        res_tuple = (sig, resolved, ov_polys, ov_tree, ov_simp_buf18, ov_bounds)
        self.epoch_cache[sig] = res_tuple
        return res_tuple


def apply_europe_overlay_and_collapse(
    year_range: range,
    yearly_base_fn,
    eu_layers: EuropePost1800Layers,
    is_cliopatria: bool,
    tag: str,
) -> tuple[list[tuple[str, int, int, float, int]], list[shapely.Geometry | None], list[tuple[float, float, float, float] | None], list[float]]:
    t_ov = time.perf_counter()
    combo_geoms: list[shapely.Geometry | None] = []
    combo_bounds: list[tuple[float, float, float, float] | None] = []
    combo_areas_merc: list[float] = []
    combo_areas_geo: list[float] = []
    combo_key_to_gid: dict[tuple, int] = {}

    yearly_entries: dict[int, list[tuple[str, int, float]]] = {}
    for year in year_range:
        if (year - year_range.start) % 25 == 0:
            print(f"  [{tag}] year {year} ({time.perf_counter() - t_ov:.1f}s)", flush=True)
        base_items, de_split = yearly_base_fn(year)
        ov_sig, ov_map, ov_polys, ov_tree, ov_simp_buf18, (ebx0, eby0, ebx1, eby1) = eu_layers.get_epoch_overlay(
            year, de_split=de_split
        )

        # Map Cliopatria/CShapes names to overlay replacements when applicable
        resolved_names_in_ov = set(ov_map.keys())
        overseas_extras: dict[str, list[tuple[str, shapely.Geometry]]] = {}
        final_year_items: list[tuple[str, tuple, float, shapely.Geometry]] = []

        for pname, bkey, base_g, orig_area in base_items:
            if base_g is None or base_g.is_empty:
                continue
            if is_cliopatria and pname.startswith("(") and pname.endswith(")"):
                continue
            target_ov_name = pname
            if is_cliopatria and not pname.startswith("(") and pname in _CLIOPATRIA_REPLACED_ALIASES:
                cand_alias = _CLIOPATRIA_REPLACED_ALIASES[pname]
                if cand_alias in resolved_names_in_ov:
                    target_ov_name = cand_alias

            if target_ov_name in resolved_names_in_ov and not pname.startswith("("):
                if is_cliopatria and target_ov_name in _OVERSEAS_MERGE_POLITIES and target_ov_name != "Denmark" and ov_polys:
                    gb = base_g.bounds
                    if gb[2] >= ebx0 and gb[0] <= ebx1 and gb[3] >= eby0 and gb[1] <= eby1:
                        out_eu = _safe_valid(base_g.difference(_safe_valid(box(*_EU_OVERSEAS_CLIP_RECT))))
                        kept_out = [p for p in extract_polygon_parts(out_eu) if p.area >= 5e8]
                        if kept_out:
                            overseas_extras.setdefault(target_ov_name, []).append(
                                (bkey, kept_out[0] if len(kept_out) == 1 else _safe_valid(shapely.union_all(kept_out)))
                            )
                continue

            # Non-replaced base polity (outside Europe, neighboring continental state, or wrapper)
            gb = base_g.bounds
            if ov_tree is None or gb[2] < ebx0 - 20_000.0 or gb[0] > ebx1 + 20_000.0 or gb[3] < eby0 - 20_000.0 or gb[1] > eby1 + 20_000.0:
                ckey: tuple = ("raw", bkey)
                final_year_items.append((pname, ckey, orig_area, base_g))
                continue

            hit_idxs = sorted(
                int(i)
                for i in ov_tree.query(box(gb[0] - 20_000.0, gb[1] - 20_000.0, gb[2] + 20_000.0, gb[3] + 20_000.0))
            )
            if not hit_idxs:
                ckey = ("raw", bkey)
                final_year_items.append((pname, ckey, orig_area, base_g))
                continue

            heal = (not pname.startswith("(")) and (bare_name(pname) in _CONTINENTAL_HEAL_NAMES)
            ckey = ("clipped", bkey, ov_sig, heal)
            gid = combo_key_to_gid.get(ckey)
            if gid is None:
                g = base_g
                if heal:
                    base_buf = _safe_valid(shapely.simplify(g, 2500.0, preserve_topology=False).buffer(18_000.0))
                    nearby_buf = (
                        ov_simp_buf18[hit_idxs[0]]
                        if len(hit_idxs) == 1
                        else _safe_valid(shapely.union_all([ov_simp_buf18[i] for i in hit_idxs]))
                    )
                    seam = _safe_valid(base_buf.intersection(nearby_buf))
                    if not seam.is_empty:
                        g = _safe_valid(shapely.union_all([g, seam]))
                for i in hit_idxs:
                    ov_p = ov_polys[i]
                    if g.intersects(ov_p):
                        g = _safe_valid(g.difference(ov_p))
                        if g.is_empty:
                            break
                kept_p = [p for p in extract_polygon_parts(g) if p.area >= 2e6]
                if not kept_p:
                    combo_key_to_gid[ckey] = -1
                    continue
                g_out = kept_p[0] if len(kept_p) == 1 else _safe_valid(shapely.union_all(kept_p))
                gid = len(combo_geoms)
                combo_key_to_gid[ckey] = gid
                combo_geoms.append(g_out)
                combo_bounds.append(g_out.bounds)
                combo_areas_merc.append(float(g_out.area))
                combo_areas_geo.append(orig_area if orig_area > 0 else _approx_geodesic_km2(g_out))
            elif gid < 0:
                continue
            final_year_items.append((pname, ckey, orig_area, combo_geoms[gid]))  # type: ignore[arg-type]

        # Register base items
        y_list: list[tuple[str, int, float]] = []
        for pname, ckey, orig_area, g in final_year_items:
            gid = combo_key_to_gid.get(ckey)
            if gid is None:
                gid = len(combo_geoms)
                combo_key_to_gid[ckey] = gid
                combo_geoms.append(g)
                combo_bounds.append(g.bounds)
                combo_areas_merc.append(float(g.area))
                combo_areas_geo.append(orig_area if orig_area > 0 else _approx_geodesic_km2(g))
            if gid >= 0:
                y_list.append((pname, gid, combo_areas_geo[gid]))

        # Register overlay items (attaching Greenland to Denmark post-resolution & merging any overseas parts)
        for ov_name, ov_g in ov_map.items():
            attach_gl = (ov_name == "Denmark") and (year >= 1815) and (eu_layers.greenland_final is not None)
            extras = overseas_extras.get(ov_name, [])
            ex_keys = tuple(k for k, _ in extras)
            ckey = ("ov", ov_name, ov_sig, ex_keys, attach_gl)
            gid = combo_key_to_gid.get(ckey)
            if gid is None:
                parts_comb = extract_polygon_parts(ov_g)
                for _, eg in extras:
                    parts_comb.extend(extract_polygon_parts(eg))
                if attach_gl and eu_layers.greenland_final is not None:
                    parts_comb.extend(extract_polygon_parts(eu_layers.greenland_final))
                g = parts_comb[0] if len(parts_comb) == 1 else _safe_valid(shapely.union_all(parts_comb))
                gid = len(combo_geoms)
                combo_key_to_gid[ckey] = gid
                combo_geoms.append(g)
                combo_bounds.append(g.bounds)
                combo_areas_merc.append(float(g.area))
                combo_areas_geo.append(_approx_geodesic_km2(g))
            y_list.append((ov_name, gid, combo_areas_geo[gid]))

        yearly_entries[year] = y_list

    # Collapse consecutive identical (polity_name, gid) spans into [fromYear, toYear] records
    active_runs: dict[tuple[str, int], tuple[int, int, float]] = {}
    filtered_records: list[tuple[str, int, int, float, int]] = []
    for year in year_range:
        curr_map = {(pname, gid): area_km2 for pname, gid, area_km2 in yearly_entries[year]}
        finished = [k for k in active_runs if k not in curr_map]
        for k in finished:
            fy, ty, area_km2 = active_runs.pop(k)
            filtered_records.append((k[0], fy, ty, area_km2, k[1]))
        for k, area_km2 in curr_map.items():
            if k in active_runs:
                fy, _ty, prev_area = active_runs[k]
                active_runs[k] = (fy, year, prev_area)
            else:
                active_runs[k] = (year, year, area_km2)
    for k, (fy, ty, area_km2) in active_runs.items():
        filtered_records.append((k[0], fy, ty, area_km2, k[1]))

    filtered_records.sort(key=lambda r: (r[1], r[2], r[0]))
    print(
        f"Synthesized {len(filtered_records)} [{tag}] temporal spans across {len(combo_geoms)} unique shapes in {time.perf_counter() - t_ov:.2f}s",
        flush=True,
    )
    return filtered_records, combo_geoms, combo_bounds, combo_areas_merc


def build_cliopatria_range(
    coast_cells: dict[tuple[int, int], CellCoastData],
    workers: int,
    year_from: int,
    year_to: int,
    eu_layers: EuropePost1800Layers | None = None,
) -> list[tuple[str, int, int, float, list[float], bytes]]:
    t1 = time.perf_counter()
    with zipfile.ZipFile(ZIP_PATH) as zf:
        geojson_name = next(n for n in zf.namelist() if n.endswith(".geojson"))
        features = json.loads(zf.read(geojson_name))["features"]
    print(f"Loaded {len(features)} features from {ZIP_PATH.name} in {time.perf_counter() - t1:.2f}s", flush=True)

    unique_geoms: list[dict] = []
    geom_key_to_id: dict[str, int] = {}
    filtered_records: list[tuple[str, int, int, float, int]] = []

    for feat in features:
        props = feat.get("properties") or {}
        if props.get("Type") != "POLITY":
            continue
        raw_from = int(props["FromYear"])
        raw_to = int(props["ToYear"])
        if raw_to < -1 or raw_from > year_to:
            continue
        from_year = min(raw_from, 0) if raw_from <= 1 <= raw_to else raw_from
        from_year = max(year_from, from_year)
        to_year = min(year_to, raw_to)
        if from_year > to_year:
            continue
        name = str(props.get("Name") or "").strip()
        geom = feat.get("geometry")
        if not name or not geom:
            continue
        gkey = json.dumps(geom, separators=(",", ":"))
        gid = geom_key_to_id.get(gkey)
        if gid is None:
            gid = len(unique_geoms)
            geom_key_to_id[gkey] = gid
            unique_geoms.append(geom)
        filtered_records.append((name, from_year, to_year, float(props.get("Area") or 0.0), gid))

    print(
        f"Filtered {len(filtered_records)} Cliopatria ({year_from}-{year_to}) records referencing {len(unique_geoms)} unique geometries",
        flush=True,
    )

    t2 = time.perf_counter()
    merc_geoms: list[shapely.Geometry | None] = [None] * len(unique_geoms)
    merc_bounds: list[tuple[float, float, float, float] | None] = [None] * len(unique_geoms)
    merc_areas: list[float] = [0.0] * len(unique_geoms)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for gid, geom in pool.map(project_unique_to_merc, enumerate(unique_geoms), chunksize=16):
            merc_geoms[gid] = geom
            if geom is not None:
                merc_bounds[gid] = geom.bounds
                merc_areas[gid] = geom.area
    print(f"Projected {len(unique_geoms)} Cliopatria geometries to Mercator in {time.perf_counter() - t2:.1f}s", flush=True)

    if eu_layers is None:
        return wash_and_pack_records(
            filtered_records,
            merc_geoms,
            merc_bounds,
            merc_areas,
            coast_cells,
            workers,
            FINAL_SIMPLIFY_M,
            label=f"Cliopatria {year_from}-{year_to}",
        )

    def _clio_yearly(year: int):
        # Match HistoricalRegionStore deduplication for same polity name within a year
        by_cn: dict[str, tuple[str, bool, int, int, float, int]] = {}
        for pname, fy, ty, area_km2, gid in filtered_records:
            if not (fy <= year <= ty) or merc_geoms[gid] is None:
                continue
            cname = bare_name(pname)
            paren = pname.startswith("(") and pname.endswith(")")
            span = ty - fy
            prev = by_cn.get(cname)
            if prev is None:
                by_cn[cname] = (pname, paren, span, ty, area_km2, gid)
            elif prev[1] != paren:
                if not paren:
                    by_cn[cname] = (pname, paren, span, ty, area_km2, gid)
            elif span < prev[2] or (span == prev[2] and area_km2 > prev[4]):
                by_cn[cname] = (pname, paren, span, ty, area_km2, gid)
        items = [
            (pname, f"clio_{gid}", merc_geoms[gid], area_km2)
            for pname, _paren, _span, _ty, area_km2, gid in by_cn.values()
        ]
        return items, None

    ov_records, ov_geoms, ov_bounds, ov_areas_merc = apply_europe_overlay_and_collapse(
        range(year_from, year_to + 1),
        _clio_yearly,
        eu_layers,
        is_cliopatria=True,
        tag=f"Cliopatria+HistoGIS+OSM {year_from}-{year_to}",
    )
    return wash_and_pack_records(
        ov_records,
        ov_geoms,
        ov_bounds,
        ov_areas_merc,
        coast_cells,
        workers,
        FINAL_SIMPLIFY_CSHAPES_M,
        label=f"Europe-HighRes {year_from}-{year_to}",
    )


def build_cshapes_1886_2000(
    coast_cells: dict[tuple[int, int], CellCoastData],
    workers: int,
    eu_layers: EuropePost1800Layers,
    raw_props: list[dict],
    raw_merc: list[shapely.Geometry | None],
    china_official_merc: shapely.Geometry,
    greenland_merc: shapely.Geometry | None,
    svalbard_merc: shapely.Geometry | None,
) -> list[tuple[str, int, int, float, list[float], bytes]]:
    cbx0, cby0, cbx1, cby1 = china_official_merc.bounds
    base_combo_geoms: dict[tuple, tuple[shapely.Geometry, float]] = {}

    def _cshapes_yearly(year: int):
        d = f"{year}-07-01"
        grouped: dict[int, tuple[str, list[int]]] = {}
        for idx, p in enumerate(raw_props):
            if raw_merc[idx] is None:
                continue
            start_s = str(p.get("start") or "")
            end_s = str(p.get("end") or "")
            if not (start_s <= d <= end_s):
                continue
            gw = int(p["gwcode"])
            status = str(p.get("status") or "")
            owner = str(p.get("owner") or "")
            raw_name = str(p.get("country_name") or "").strip()

            target_gw = gw
            if gw == 711:
                target_gw = 710
            elif gw == 713:
                target_gw = 740 if owner == "740" else 710
            elif gw in (3, 4) and owner == "2":
                target_gw = 2

            if target_gw not in grouped:
                base_status = status if gw == target_gw else "independent"
                pname = cshapes_era_polity_name(target_gw, raw_name, year, base_status)
                grouped[target_gw] = (pname, [idx])
            else:
                prev_name, idx_list = grouped[target_gw]
                if gw == target_gw:
                    prev_name = cshapes_era_polity_name(gw, raw_name, year, status)
                idx_list.append(idx)
                grouped[target_gw] = (prev_name, idx_list)

        items = []
        wg_entry: tuple[str, shapely.Geometry] | None = None
        eg_entry: tuple[str, shapely.Geometry] | None = None
        for target_gw, (pname, idx_list) in grouped.items():
            add_gl = target_gw == 390 and greenland_merc is not None
            add_sv = target_gw == 385 and year >= 1925 and svalbard_merc is not None
            is_prc = target_gw == 710 and year >= 1950
            sub_china = (target_gw != 710) and (year >= 1950)
            if sub_china:
                may_hit = False
                for idx in idx_list:
                    gb = raw_merc[idx].bounds  # type: ignore[union-attr]
                    if gb[2] >= cbx0 and gb[0] <= cbx1 and gb[3] >= cby0 and gb[1] <= cby1:
                        may_hit = True
                        break
                if not may_hit:
                    sub_china = False

            ckey = (tuple(sorted(idx_list)), add_gl, add_sv, is_prc, sub_china)
            entry = base_combo_geoms.get(ckey)
            if entry is None:
                if is_prc:
                    geom: shapely.Geometry | None = china_official_merc
                else:
                    parts: list[shapely.Geometry] = [raw_merc[i] for i in idx_list if raw_merc[i] is not None]  # type: ignore[misc]
                    if add_gl and greenland_merc is not None:
                        parts.append(greenland_merc)
                    if add_sv and svalbard_merc is not None:
                        parts.append(svalbard_merc)
                    if not parts:
                        geom = None
                    else:
                        geom = parts[0] if len(parts) == 1 else _safe_valid(shapely.union_all(parts))
                        if sub_china and geom is not None and not geom.is_empty and geom.intersects(china_official_merc):
                            geom = _safe_valid(geom.difference(china_official_merc))
                            kept_p = [p for p in extract_polygon_parts(geom) if p.area >= 1e5]
                            geom = (kept_p[0] if len(kept_p) == 1 else _safe_valid(shapely.union_all(kept_p))) if kept_p else None
                if geom is None or geom.is_empty:
                    continue
                entry = (geom, _approx_geodesic_km2(geom))
                base_combo_geoms[ckey] = entry

            g_out, geo_km2 = entry
            bkey = f"cs_{hash(ckey)}"
            if target_gw == 260 and year <= 1990:
                wg_entry = (bkey, g_out)
            elif target_gw == 265 and year <= 1990:
                eg_entry = (bkey, g_out)
            items.append((pname, bkey, g_out, geo_km2))

        de_split = (wg_entry[0], wg_entry[1], eg_entry[0], eg_entry[1]) if (wg_entry and eg_entry) else None
        return items, de_split

    ov_records, ov_geoms, ov_bounds, ov_areas_merc = apply_europe_overlay_and_collapse(
        range(CSHAPES_START_YEAR, MAX_YEAR + 1),
        _cshapes_yearly,
        eu_layers,
        is_cliopatria=False,
        tag="CShapes+HistoGIS+OSM 1886-2000",
    )
    return wash_and_pack_records(
        ov_records,
        ov_geoms,
        ov_bounds,
        ov_areas_merc,
        coast_cells,
        workers,
        FINAL_SIMPLIFY_CSHAPES_M,
        label="CShapes+Europe 1886-2000",
    )


def load_existing_pre1800_packed() -> tuple[list[tuple[str, int, int, float, list[float], bytes]], dict[str, str], dict | None]:
    if not OUT_JSON.is_file():
        raise FileNotFoundError(
            f"--upgrade-post-1800 requires existing {OUT_JSON} and {OUT_BIN}; run without --upgrade-post-1800 first."
        )
    active = json.loads(OUT_JSON.read_bytes())
    early_us = active["source"].get(historical_early_us.SOURCE_KEY)
    base = OUT_JSON.with_name(early_us["baseIndex"]) if early_us else OUT_JSON
    _, old_manifest = historical_hre.atlas_base(base)
    with open_atlas(REGION_DIR / old_manifest["binFile"]) as stream:
        old_bin = stream.read()
    if len(old_bin) < 16 or old_bin[:4] != b"NMHR":
        raise ValueError(f"Invalid NMHR binary header in {OUT_BIN}")

    polities = old_manifest["polities"]
    old_zh_map = {str(p["id"]): str(p["zhName"]) for p in polities if p.get("zhName")}
    max_pre_year = POST1800_START_YEAR - 1
    packed_pre: list[tuple[str, int, int, float, list[float], bytes]] = []
    for rec in old_manifest["records"]:
        fy = int(rec["fromYear"])
        ty = int(rec["toYear"])
        if fy > max_pre_year:
            continue
        ty_clamped = min(ty, max_pre_year)
        if fy > ty_clamped:
            continue
        name = str(polities[int(rec["polityIndex"])]["id"])
        off = int(rec["byteOffset"])
        blen = int(rec["byteLength"])
        blob = old_bin[off : off + blen]
        if len(blob) != blen:
            raise ValueError(f"Truncated record blob at offset {off} len {blen} in {OUT_BIN}")
        packed_pre.append((name, fy, ty_clamped, float(rec["area"]), list(rec["bounds"]), blob))

    old_source = dict(old_manifest.get("source") or {})
    old_source.pop("post1886", None)
    old_source.pop("europePost1800", None)
    old_source.pop(historical_germany.SOURCE_KEY, None)
    old_source.pop(historical_europe.SOURCE_KEY, None)
    old_source.pop(historical_balkans.SOURCE_KEY, None)
    old_source.pop(historical_gap_repair.SOURCE_KEY, None)
    old_source["yearRange"] = [MIN_YEAR, CSHAPES_START_YEAR - 1]
    print(
        f"Loaded {len(packed_pre)} existing pre-{POST1800_START_YEAR} records from {OUT_BIN.name}",
        flush=True,
    )
    return packed_pre, old_zh_map, old_source


def refine_holy_roman_empire(archive: Path, workers: int) -> None:
    bounds = _merc_box(*historical_hre.BOUNDS)
    coast = load_tiled_coast_land(
        workers=workers, coast_simplify_m=historical_hre.SIMPLIFY_M, clip_bounds=bounds,
    )
    historical_hre.refine_atlas(
        OUT_JSON, archive, box(*bounds), project_lonlat_rings_to_merc,
        lambda geom: clip_to_tiled_land(geom, coast),
        pack_parts, extract_polygon_parts, _approx_geodesic_km2,
    )
    rhine_archive = SRC_DIR.parents[1] / historical_hre.RHINE_ARCHIVE
    if rhine_archive.is_file():
        refine_rhine_electorates(rhine_archive)
    refine_empire_cover(archive, workers, bounds, coast)


def refine_rhine_electorates(archive: Path) -> None:
    historical_hre.refine_rhine(
        OUT_JSON, archive, project_lonlat_rings_to_merc, pack_parts, extract_polygon_parts,
        _approx_geodesic_km2,
    )


def refine_empire_cover(archive, workers, bounds=None, coast=None):
    bounds = _merc_box(*historical_hre.BOUNDS) if bounds is None else bounds

    def clip(geom):
        nonlocal coast
        if coast is None:
            coast = load_tiled_coast_land(
                workers=workers, coast_simplify_m=historical_hre.SIMPLIFY_M, clip_bounds=bounds,
            )
        return clip_to_tiled_land(geom, coast)

    historical_hre.refine_empire_cover(
        OUT_JSON, archive, box(*bounds), project_lonlat_rings_to_merc,
        clip, pack_parts, extract_polygon_parts, _approx_geodesic_km2,
    )


def refine_vienna_frontiers(archive, workers):
    bounds = _merc_box(*historical_vienna.SCOPE)
    coast = load_tiled_coast_land(workers=workers, coast_simplify_m=80.0, clip_bounds=bounds)
    historical_vienna.refine(
        OUT_JSON, archive, HISTOGIS_DIR / "single_files", _merc_box, geometry_to_merc,
        lambda geom: clip_to_tiled_land(geom, coast),
        pack_parts, extract_polygon_parts, _approx_geodesic_km2,
    )


def refine_german_state_frontier(archive):
    if archive.is_file():
        historical_germany.refine(OUT_JSON, archive, pack_parts, extract_polygon_parts, _approx_geodesic_km2)


def refine_european_frontiers(german_archive, workers):
    refine_german_state_frontier(german_archive)
    if all((REGION_DIR / filename).is_file() for _, filename in historical_europe.REGION_INDEXES):
        historical_europe.refine(OUT_JSON, pack_parts, extract_polygon_parts, _approx_geodesic_km2, workers)


def refine_early_us(archive, workers):
    bounds = _merc_box(-96, 29, -66, 50)
    coast = load_tiled_coast_land(workers=workers, coast_simplify_m=80.0, clip_bounds=bounds)
    historical_early_us.refine(OUT_JSON, archive, lambda geom: clip_to_tiled_land(geom, coast),
                              pack_parts, extract_polygon_parts, _approx_geodesic_km2)


def refine_louisiana(states, counties, workers):
    coast = None

    def clip(geom):
        nonlocal coast
        if coast is None:
            bounds = _merc_box(-115, 27, -86, 51)
            coast = load_tiled_coast_land(workers=workers, coast_simplify_m=80.0, clip_bounds=bounds)
        return clip_to_tiled_land(geom, coast)

    historical_louisiana.refine(OUT_JSON, states, counties, clip,
                               pack_parts, extract_polygon_parts, _approx_geodesic_km2)


def refine_east_florida(counties, workers):
    def clip(geom):
        bounds = _merc_box(-88, 24, -79.5, 31.2)
        coast = load_tiled_coast_land(workers=workers, coast_simplify_m=80.0, clip_bounds=bounds)
        return clip_to_tiled_land(geom, coast)

    historical_east_florida.refine(OUT_JSON, counties, clip,
                                  pack_parts, extract_polygon_parts, _approx_geodesic_km2)


def refine_balkans(workers):
    bounds = _merc_box(*historical_balkans.BOUNDS)
    coast = load_tiled_coast_land(workers=workers, coast_simplify_m=80.0, clip_bounds=bounds)
    modern = load_osm_modern_countries({"Bosnia and Herzegovina", "Greece"})
    historical_balkans.refine(
        OUT_JSON, HISTOGIS_DIR / "single_files", modern, geometry_to_merc,
        clip_to_tiled_land(box(*bounds), coast), pack_parts, extract_polygon_parts, _approx_geodesic_km2,
    )


def repair_balkan_gaps(workers):
    scope = historical_gaps.lonlat_polygon(historical_gaps.BALKANS)

    def load_land():
        def coast(**options):
            return load_tiled_coast_land(workers=workers, **options)

        return historical_gaps.prepare_land(scope, coast, clip_to_tiled_land, COAST_BIN.parent, balkan=True)

    historical_gap_repair.repair(OUT_JSON, scope, load_land, pack_parts, extract_polygon_parts, _approx_geodesic_km2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile 0-2000 AD historical region package (Cliopatria 0-1885 + CShapes 2.0 1886-2000 + HistoGIS/OSM Europe 1800-2000).")
    parser.add_argument("--workers", type=int, default=min(16, max(4, os.cpu_count() or 8)))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--upgrade-balkans", action="store_true",
                      help="Reconcile 1815–1939 Balkan territories in the existing atlas.")
    mode.add_argument("--repair-balkan-gaps", action="store_true",
                      help="Fill unassigned Balkan land from 1816 through August 1939.")
    mode.add_argument(
        "--upgrade-post-1800",
        action="store_true",
        help="Reuse existing 0-1799 records from history-regions.{bin,json} and rebuild 1800-2000 with high-detail HistoGIS + OSM Europe.",
    )
    mode.add_argument(
        "--upgrade-hre", action="store_true",
        help="Replace legacy 1200-1806 German borders in an existing atlas with the pinned OpenHistoricalMap archives.",
    )
    mode.add_argument(
        "--upgrade-hre-rhine", action="store_true",
        help="Add the dated Rhine electorates to an existing strict Holy Roman Empire atlas.",
    )
    mode.add_argument(
        "--upgrade-hre-cover", action="store_true",
        help="Fill unmapped parts of the detailed Holy Roman Empire with dated imperial coverage.",
    )
    mode.add_argument(
        "--upgrade-vienna-frontiers", action="store_true",
        help="Reconcile the Baltic coast and the post-1815 frontiers around Congress Poland.",
    )
    mode.add_argument(
        "--upgrade-german-state-frontier", action="store_true",
        help="Repartition East and West Germany along the modern federal state boundary.",
    )
    mode.add_argument(
        "--upgrade-europe-admin-frontiers", action="store_true",
        help="Align matched European historical frontiers to native administrative boundaries (1921–1999).",
    )
    mode.add_argument("--upgrade-early-us", action="store_true",
                      help="Apply the dated Newberry atlas outline for the first post-Revolutionary phase.")
    mode.add_argument("--upgrade-louisiana", action="store_true",
                      help="Apply the dated Lower and Upper Louisiana handovers to an existing atlas.")
    mode.add_argument("--upgrade-west-florida", action="store_true",
                      help="Apply the dated Baton Rouge and Mobile handovers to the Louisiana atlas.")
    mode.add_argument("--upgrade-east-florida", action="store_true",
                      help="Continue the Mobile atlas through the July 1821 Florida handovers.")
    args = parser.parse_args()
    hre_archive = SRC_DIR.parents[1] / historical_hre.ARCHIVE
    vienna_archive = ROOT / historical_vienna.ARCHIVE
    german_archive = ROOT / historical_germany.ARCHIVE
    early_us_archive = ROOT / historical_early_us.ARCHIVE
    louisiana_archive = ROOT / historical_louisiana.COUNTIES_ARCHIVE
    florida_archive = ROOT / historical_east_florida.ARCHIVE
    if args.repair_balkan_gaps:
        if not OUT_JSON.is_file():
            parser.error("--repair-balkan-gaps requires the existing historical atlas")
        repair_balkan_gaps(args.workers)
        return
    if args.upgrade_balkans:
        if not OUT_JSON.is_file():
            parser.error("--upgrade-balkans requires the existing historical atlas")
        refine_balkans(args.workers)
        repair_balkan_gaps(args.workers)
        return
    if args.upgrade_east_florida:
        if not OUT_JSON.is_file() or not florida_archive.is_file():
            parser.error(f"--upgrade-east-florida requires {OUT_JSON} and {florida_archive}")
        refine_east_florida(florida_archive, args.workers)
        return
    if args.upgrade_west_florida:
        if not OUT_JSON.is_file() or not early_us_archive.is_file():
            parser.error(f"--upgrade-west-florida requires {OUT_JSON} and {early_us_archive}")
        historical_west_florida.refine(OUT_JSON, early_us_archive, pack_parts, extract_polygon_parts, _approx_geodesic_km2)
        return
    if args.upgrade_louisiana:
        if not all(path.is_file() for path in (OUT_JSON, early_us_archive, louisiana_archive)):
            parser.error(f"--upgrade-louisiana requires {OUT_JSON}, {early_us_archive}, and {louisiana_archive}")
        refine_louisiana(early_us_archive, louisiana_archive, args.workers)
        return
    if args.upgrade_early_us:
        if not OUT_JSON.is_file() or not early_us_archive.is_file():
            parser.error(f"--upgrade-early-us requires {OUT_JSON} and {early_us_archive}")
        refine_early_us(early_us_archive, args.workers)
        return
    if args.upgrade_europe_admin_frontiers:
        if not OUT_JSON.is_file() or not all((REGION_DIR / name).is_file() for _, name in historical_europe.REGION_INDEXES):
            parser.error("--upgrade-europe-admin-frontiers requires the historical atlas and modern region indexes")
        refine_european_frontiers(german_archive, args.workers)
        return
    if args.upgrade_german_state_frontier:
        planet = ROOT / historical_germany.PLANET
        if not OUT_JSON.is_file() or not (german_archive.is_file() or planet.is_file()):
            parser.error("--upgrade-german-state-frontier requires the existing atlas and the OSM frontier archive or Planet snapshot")
        if not german_archive.is_file():
            historical_germany.extract_frontier(planet, german_archive)
        refine_european_frontiers(german_archive, args.workers)
        return
    if args.upgrade_vienna_frontiers:
        if not OUT_JSON.is_file() or not vienna_archive.is_file():
            parser.error(f"--upgrade-vienna-frontiers requires {OUT_JSON} and {vienna_archive}")
        refine_vienna_frontiers(vienna_archive, args.workers)
        refine_european_frontiers(german_archive, args.workers)
        return
    if args.upgrade_hre_rhine:
        rhine_archive = SRC_DIR.parents[1] / historical_hre.RHINE_ARCHIVE
        if not OUT_JSON.is_file() or not rhine_archive.is_file():
            parser.error(f"--upgrade-hre-rhine requires {OUT_JSON} and {rhine_archive}")
        refine_rhine_electorates(rhine_archive)
        refine_empire_cover(hre_archive, args.workers)
        refine_european_frontiers(german_archive, args.workers)
        return
    if args.upgrade_hre_cover:
        if not OUT_JSON.is_file():
            parser.error(f"--upgrade-hre-cover requires {OUT_JSON}")
        refine_empire_cover(hre_archive, args.workers)
        refine_european_frontiers(german_archive, args.workers)
        return
    if args.upgrade_hre or hre_archive.is_file():
        archives = [hre_archive] + [
            hre_archive.with_name(name)
            for name, _ in (historical_hre.SUPPLEMENT, historical_hre.OUTLINES, historical_hre.CIRCLES)
        ]
        missing_archives = [str(path) for path in archives if not path.is_file()]
        if missing_archives:
            parser.error("Missing pinned OpenHistoricalMap archives: " + ", ".join(missing_archives))
    if args.upgrade_hre:
        if not OUT_JSON.is_file():
            parser.error(f"--upgrade-hre requires {OUT_JSON}")
        refine_holy_roman_empire(hre_archive, args.workers)
        refine_european_frontiers(german_archive, args.workers)
        return

    t_start = time.perf_counter()
    ensure_sources()
    ensure_cshapes_sources()

    with lzma.open(CSHAPES_TOPO_XZ, "rt", encoding="utf-8") as fh:
        topo = json.loads(fh.read())
    arcs = topo["arcs"]
    obj_key = next(iter(topo["objects"].keys()))
    topo_geoms = topo["objects"][obj_key]["geometries"]
    raw_props: list[dict] = []
    decoded_geoms: list[tuple[int, dict]] = []
    for idx, tg in enumerate(topo_geoms):
        raw_props.append(tg.get("properties") or {})
        gdict = decode_topojson_geometry(tg, arcs)
        if gdict is not None:
            decoded_geoms.append((idx, gdict))
    raw_merc: list[shapely.Geometry | None] = [None] * len(topo_geoms)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for idx, geom in pool.map(project_unique_to_merc, decoded_geoms, chunksize=16):
            raw_merc[idx] = geom

    china_official_merc = load_china_official_merc()
    can_isl_excl = [raw_merc[i] for i, p in enumerate(raw_props) if p.get("gwcode") in (20, 395) and raw_merc[i] is not None]
    rus_excl = [raw_merc[i] for i, p in enumerate(raw_props) if p.get("gwcode") == 365 and raw_merc[i] is not None]

    old_zh_map: dict[str, str] = {}
    pre_source: dict | None = None
    if args.upgrade_post_1800:
        pre1800_packed, old_zh_map, pre_source = load_existing_pre1800_packed()
        coast_cells = load_tiled_coast_land(workers=args.workers, coast_simplify_m=COAST_SIMPLIFY_CSHAPES_M)
    else:
        coast_cells_low = load_tiled_coast_land(workers=args.workers, coast_simplify_m=COAST_SIMPLIFY_M)
        pre1800_packed = build_cliopatria_range(coast_cells_low, args.workers, MIN_YEAR, POST1800_START_YEAR - 1)
        coast_cells = load_tiled_coast_land(workers=args.workers, coast_simplify_m=COAST_SIMPLIFY_CSHAPES_M)

    greenland_merc = extract_polar_land_from_coast(coast_cells, -74.5, 59.5, -10.0, 84.0, can_isl_excl)
    svalbard_merc = extract_polar_land_from_coast(coast_cells, 8.0, 74.0, 35.0, 81.5, rus_excl)

    osm_modern = load_osm_modern_countries()
    histogis = load_histogis_layers()
    eu_layers = EuropePost1800Layers(osm_modern, histogis, greenland_merc, svalbard_merc, china_official_merc)

    clio_1800_1885 = build_cliopatria_range(
        coast_cells, args.workers, POST1800_START_YEAR, CSHAPES_START_YEAR - 1, eu_layers=eu_layers
    )
    cs_1886_2000 = build_cshapes_1886_2000(
        coast_cells, args.workers, eu_layers, raw_props, raw_merc, china_official_merc, greenland_merc, svalbard_merc
    )

    all_packed = pre1800_packed + clio_1800_1885 + cs_1886_2000

    REGION_DIR.mkdir(parents=True, exist_ok=True)
    tmp_bin = OUT_BIN.with_suffix(".bin.tmp")
    tmp_json = OUT_JSON.with_suffix(".json.tmp")

    blob_dedup: dict[bytes, tuple[int, int]] = {}
    body_chunks: list[bytes] = []
    offset = 16

    polity_map: dict[str, int] = {}
    polities: list[dict] = []
    records_meta: list[dict] = []
    change_years: set[int] = {MIN_YEAR, MAX_YEAR}

    for name, from_year, to_year, area_km2, gbounds, blob in all_packed:
        digest = hashlib.sha256(blob).digest()
        loc = blob_dedup.get(digest)
        if loc is None:
            loc = (offset, len(blob))
            blob_dedup[digest] = loc
            body_chunks.append(blob)
            offset += len(blob)

        pidx = polity_map.get(name)
        if pidx is None:
            pidx = len(polities)
            polity_map[name] = pidx
            entry: dict[str, str] = {"id": name, "name": name}
            zh = ZH_POLITY_NAMES.get(name) or old_zh_map.get(name)
            if zh:
                entry["zhName"] = zh
            polities.append(entry)
        records_meta.append({
            "polityIndex": pidx,
            "fromYear": from_year,
            "toYear": to_year,
            "area": round(area_km2, 2),
            "bounds": gbounds,
            "byteOffset": loc[0],
            "byteLength": loc[1],
        })
        change_years.add(from_year)
        if to_year + 1 <= MAX_YEAR:
            change_years.add(to_year + 1)

    with tmp_bin.open("wb") as out_f:
        out_f.write(struct.pack("<4s3I", b"NMHR", 1, len(records_meta), 0))
        for chunk in body_chunks:
            out_f.write(chunk)

    bin_sha256 = sha256_file(tmp_bin)
    zip_sha256 = sha256_file(ZIP_PATH)
    cshapes_sha256 = sha256_file(CSHAPES_TOPO_XZ)
    china_map_sha256 = sha256_file(CHINA_OFFICIAL_JSON)
    osm_sha256 = sha256_file(OSM_MODERN_BIN)

    base_source = pre_source if pre_source else {
        "name": "Cliopatria (Seshat Global History Databank)",
        "version": "v0.2.2",
        "yearRange": [MIN_YEAR, CSHAPES_START_YEAR - 1],
        "license": "CC BY 4.0",
        "doi": "https://doi.org/10.1038/s41597-025-04516-9",
        "url": "https://github.com/Seshat-Global-History-Databank/cliopatria/releases/tag/v0.2.2",
        "archiveFile": "cliopatria.geojson.zip",
        "archiveSha256": zip_sha256,
        "coastMaskFile": COAST_BIN.name,
        "coastalWash": {
            "method": "hybrid-edt-512",
            "gridSize": WASH_GRID_N,
            "rCoastGroundM": R_COAST_GROUND_M,
            "rSnapGroundM": R_SNAP_GROUND_M,
            "rIsletGroundM": R_ISLET_GROUND_M,
            "isletMaxAreaGroundKm2": round(ISLET_MAX_AREA_GROUND_M2 / 1e6, 2),
            "coastSimplifyM": COAST_SIMPLIFY_M,
            "finalSimplifyM": FINAL_SIMPLIFY_M,
        },
    }
    base_source["yearRange"] = [MIN_YEAR, CSHAPES_START_YEAR - 1]
    coastal_extension = {
        "partialLand": "same-component-nearest-owner",
        "rSnapGroundM": R_SNAP_GROUND_M,
        "rIsletGroundM": R_ISLET_GROUND_M,
        "isletMaxAreaGroundKm2": ISLET_MAX_AREA_GROUND_M2 / 1e6,
        "yearRange": [POST1800_START_YEAR if args.upgrade_post_1800 else MIN_YEAR, MAX_YEAR],
    }
    base_source["coastalExtension"] = coastal_extension
    base_source["post1886"] = {
        "name": "CShapes 2.0",
        "version": "2.0",
        "yearRange": [CSHAPES_START_YEAR, MAX_YEAR],
        "license": "GPL (>= 2) (CRAN mirror) / CC BY-NC-SA 4.0 (ETH Zurich ICR)",
        "doi": "https://doi.org/10.1177/00220027211021656",
        "url": "https://icr.ethz.ch/data/cshapes/",
        "mirrorUrl": "https://github.com/cran/cshapes",
        "archiveFile": CSHAPES_TOPO_XZ.name,
        "archiveSha256": cshapes_sha256,
        "chinaOfficialBoundaryFile": str(CHINA_OFFICIAL_JSON.relative_to(ROOT)).replace("\\", "/"),
        "chinaOfficialBoundarySha256": china_map_sha256,
        "coastSimplifyM": COAST_SIMPLIFY_CSHAPES_M,
        "finalSimplifyM": FINAL_SIMPLIFY_CSHAPES_M,
        "polarFill": ["Greenland -> Denmark (1886-2000)", "Svalbard -> Norway (1925-2000)"],
    }
    base_source["europePost1800"] = {
        "name": "HistoGIS (ACDH-ÖAW) + OpenStreetMap Planet Europe",
        "yearRange": [POST1800_START_YEAR, MAX_YEAR],
        "histogisLicense": "CC BY 4.0",
        "histogisDoi": "https://doi.org/10.5281/zenodo.2615387",
        "histogisPolityFiles": len(histogis),
        "histogisYearRange": [1815, 1919],
        "osmArchiveFile": str(OSM_MODERN_BIN.relative_to(ROOT)).replace("\\", "/"),
        "osmArchiveSha256": osm_sha256,
        "osmLicense": "ODbL 1.0",
        "osmYearRange": [1801, 2000],
    }

    manifest = {
        "schemaVersion": 1,
        "builtUTC": datetime.now(timezone.utc).isoformat(),
        "crs": "EPSG:3857",
        "minYear": MIN_YEAR,
        "maxYear": MAX_YEAR,
        "binFile": OUT_BIN.name,
        "binSha256": bin_sha256,
        "polityCount": len(polities),
        "recordCount": len(records_meta),
        "uniqueShapeCount": len(blob_dedup),
        "changeYears": sorted(change_years),
        "source": base_source,
        "polities": polities,
        "records": records_meta,
    }
    tmp_json.write_text(json.dumps(manifest, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    try:
        tmp_bin.replace(OUT_BIN)
        tmp_json.replace(OUT_JSON)
    except PermissionError as exc:
        raise RuntimeError(
            f"Cannot replace locked output file ({exc}). Run 'npm run stop' on Windows first to release "
            f"Nomos TS Host file handles; finished .tmp files remain intact at {tmp_bin} and {tmp_json}."
        ) from exc

    print(
        f"Wrote {OUT_BIN.name} ({OUT_BIN.stat().st_size / (1024 * 1024):.2f} MiB) & "
        f"{OUT_JSON.name} ({OUT_JSON.stat().st_size / (1024 * 1024):.2f} MiB) in {time.perf_counter() - t_start:.2f}s",
        flush=True,
    )
    for y in (0, 117, 500, 1500, 1800, 1815, 1848, 1866, 1871, 1885, 1886, 1914, 1938, 1950, 1960, 1991, 2000):
        cnt = sum(1 for r in records_meta if r["fromYear"] <= y <= r["toYear"])
        print(f"  Year {y:4d}: {cnt} records", flush=True)
    if hre_archive.is_file():
        refine_holy_roman_empire(hre_archive, args.workers)
    if vienna_archive.is_file():
        refine_vienna_frontiers(vienna_archive, args.workers)
    refine_european_frontiers(german_archive, args.workers)
    if early_us_archive.is_file():
        refine_early_us(early_us_archive, args.workers)
        if louisiana_archive.is_file():
            refine_louisiana(early_us_archive, louisiana_archive, args.workers)
            historical_west_florida.refine(OUT_JSON, early_us_archive, pack_parts, extract_polygon_parts, _approx_geodesic_km2)
            if florida_archive.is_file():
                refine_east_florida(florida_archive, args.workers)
    refine_balkans(args.workers)
    repair_balkan_gaps(args.workers)


if __name__ == "__main__":
    main()
