"""Compile 0-2000 AD global historical city field (history-cities.bin + history-cities.json).

Sources:
- Stadestér v1.0 (ConfoederatioVF/Stadester, MIT License, DOI 10.5281/zenodo.17172244):
  stadester_cities.json, chandler_modelski_cities.json, chandlerV2.csv,
  modelskiAncientV2.csv, modelskiModernV2.csv
- CShapes 2.0 (b-Data/源数据/CShapes/v2.0/cshapes_2_gw.topojson.xz):
  historical state capitals 1886-2000 AD
- Curated historical capitals (0-1885 AD + key 1912-1990 capital relocations) and
  era-appropriate historical city names (e.g. Byzantium -> Constantinople -> Istanbul,
  Chang'an -> Xi'an, Edo -> Tokyo, Saint Petersburg -> Petrograd -> Leningrad).
- Sourced settlements from the American Revolution with no available population series.
- DATA-042 Stanford CESTA census series and matching Blevins/Helbock post office intervals.
  Only the trailing records starting at windowOnlyFrom are presence-only local labels.

Binary format NMHC v1 (城市场/history-cities.bin):
  Header (16 bytes): magic="NMHC", uint32 version=1, uint32 cityCount, uint32 reserved=0
  Per city record (sequential):
    float32 lonDeg, float32 latDeg
    int16 fromYear, int16 toYear   (clamped to [0..2000])
    uint8 baseNameLen, uint8 zhNameLen, uint8 eraCount, uint8 capCount
    uint16 sampleCount   (0 for a documented settlement without population data)
    char[baseNameLen] baseNameUtf8
    char[zhNameLen] zhNameUtf8
    eraCount * { int16 fromYear, int16 toYear, uint8 nameLen, uint8 zhLen,
                 char[nameLen] nameUtf8, char[zhLen] zhUtf8 }
    capCount * { int16 fromYear, int16 toYear, uint8 kind }  (kind: 1=capital, 2=provincial)
    sampleCount * { int16 year, uint32 pop }  (sorted ascending by year)
"""
from __future__ import annotations

from project_paths import CODE_ROOT
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
from itertools import groupby
import json
import lzma
import math
from pathlib import Path
from storage.field_sources import DATA, BUILD
import re
import struct
import time
from north_america import historical_us_cities as us

STADESTER_DIR = DATA / "源数据" / "Stadester" / "v1.0"
CSHAPES_TOPO_XZ = DATA / "源数据" / "CShapes" / "v2.0" / "cshapes_2_gw.topojson.xz"
CITY_DIR = BUILD / "城市场"
OUT_BIN = CITY_DIR / "history-cities.bin"
OUT_JSON = CITY_DIR / "history-cities.json"
REVOLUTION_CITIES = (CODE_ROOT / "historical-cities-american-revolution.json")

MIN_YEAR = 0
MAX_YEAR = 2000
MAX_LAT = 85.0511287798066

COUNTRY_TAG_RE = re.compile(r"\s*\((?:SPA|UK|SA|EGY|USA|IND|AUS|CAN|RUS|BRA|MEX|ARG|ITA|FRA|GER|CHN|JPN|TUR|IRN|PAK|IDN|NGA|ETH|ZAF)\)\s*$")
INVERTED_ARTICLE_RE = re.compile(r"^(.+?),\s*(Al-|As-|Ar-|Ad-|At-|Az-|An-|Ash-|El-|La\s*-?|Le\s*-?|Les\s*-?|L')\s*$")
TRAILING_DASH_RE = re.compile(r"\s*-\s*$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


# Canonical modern/clean display name overrides for messy upstream labels.
CANONICAL_NAMES: dict[str, str] = {
    "Iskandarîyah, Al-": "Alexandria",
    "Qâhirah, Al-": "Cairo",
    "Jazâ'ir, Al-": "Algiers",
    "Quds, Al-": "Jerusalem",
    "Madînah, Al-": "Medina",
    "Makkah": "Mecca",
    "Roma": "Rome",
    "Wien": "Vienna",
    "Tôkyô": "Tokyo",
    "Ôsaka": "Osaka",
    "Kyôto": "Kyoto",
    "Moskva": "Moscow",
    "Napoli": "Naples",
    "Athínai": "Athens",
    "Tûnis": "Tunis",
    "Baghdád": "Baghdad",
    "Dimashq": "Damascus",
    "Halab": "Aleppo",
    "Samarqand": "Samarkand",
    "Bukhârâ": "Bukhara",
    "Kraków": "Krakow",
    "Warszawa": "Warsaw",
    "Praha": "Prague",
    "Köln": "Cologne",
    "München": "Munich",
    "Firenze": "Florence",
    "Venezia": "Venice",
    "Milano": "Milan",
    "Genova": "Genoa",
    "Lisboa": "Lisbon",
    "Sevilla": "Seville",
    "Peshâwar": "Peshawar",
    "Multân": "Multan",
    "Dihli": "Delhi",
    "Tabrîz": "Tabriz",
    "Esfahân": "Isfahan",
    "Tehrân": "Tehran",
    "Shîrâz": "Shiraz",
    "Kâbul": "Kabul",
    "Qandahâr": "Kandahar",
    "Beograd": "Belgrade",
    "Bucuresti": "Bucharest",
    "Sofiya": "Sofia",
    "Kyiv": "Kyiv",
    "Kiev": "Kyiv",
    "Sankt-Peterburg": "Saint Petersburg",
    "St Petersburg": "Saint Petersburg",
    "Saint-Petersburg": "Saint Petersburg",
    "Nizhniy Novgorod": "Nizhny Novgorod",
    "Bruxelles": "Brussels",
    "Antwerpen": "Antwerp",
    "Den Haag": "The Hague",
    "København": "Copenhagen",
    "Göteborg": "Gothenburg",
    "Zürich": "Zurich",
    "Genève": "Geneva",
    "Torino": "Turin",
    "Bologna": "Bologna",
    "Palermo": "Palermo",
    "Siracusa": "Syracuse",
    "Antakya": "Antakya",
    "İzmir": "Izmir",
    "Izmir": "Izmir",
    "Istanbul": "Istanbul",
    "Xi'an": "Xi'an",
    "Xian": "Xi'an",
    "Sian": "Xi'an",
    "Kyõngju": "Gyeongju",
    "P'yõngyang": "Pyongyang",
    "Axum": "Aksum",
    "Beijing": "Beijing",
    "Nanjing": "Nanjing",
    "Guangzhou": "Guangzhou",
    "Hangzhou": "Hangzhou",
    "Chengdu": "Chengdu",
    "Chongqing": "Chongqing",
    "Shenyang": "Shenyang",
    "Shanghai": "Shanghai",
    "Tianjin": "Tianjin",
    "Wuhan": "Wuhan",
    "Taipei": "Taipei",
    "Pyongyang": "Pyongyang",
    "Seoul": "Seoul",
    "Hà Noi": "Hanoi",
    "Hanoi": "Hanoi",
    "Ho Chi Minh City": "Ho Chi Minh City",
    "Krung Thep": "Bangkok",
    "Bangkok": "Bangkok",
    "Calcutta": "Calcutta",
    "Kolkata": "Calcutta",
    "Mumbai": "Mumbai",
    "Bombay": "Mumbai",
    "Chennai": "Chennai",
    "Madras": "Chennai",
}


def clean_city_name(raw: str) -> str:
    s = re.sub(r"\s+\([A-Z]{2}-USA\)$", "", raw.strip())
    if s in CANONICAL_NAMES:
        return CANONICAL_NAMES[s]
    s = COUNTRY_TAG_RE.sub("", s).strip()
    if s in CANONICAL_NAMES:
        return CANONICAL_NAMES[s]
    m = INVERTED_ARTICLE_RE.match(s)
    if m:
        stem, art = m.group(1).strip(), m.group(2).strip()
        if art.endswith("-"):
            s = f"{art}{stem}"
        elif art.endswith("'"):
            s = f"{art}{stem}"
        else:
            s = f"{art} {stem}"
    s = TRAILING_DASH_RE.sub("", s).strip()
    return CANONICAL_NAMES.get(s, s)


# Curated Chinese names for major historical & world cities (used for telemetry & API, never on map unless requested).
CURATED_ZH_NAMES: dict[str, str] = {
    "Rome": "罗马",
    "Constantinople": "君士坦丁堡",
    "Byzantium": "拜占庭",
    "Istanbul": "伊斯坦布尔",
    "Alexandria": "亚历山大",
    "Antioch": "安条克",
    "Antakya": "安塔基亚",
    "Athens": "雅典",
    "Carthage": "迦太基",
    "Tunis": "突尼斯",
    "Cairo": "开罗",
    "Fustat": "福斯塔特",
    "Jerusalem": "耶路撒冷",
    "Damascus": "大马士革",
    "Baghdad": "巴格达",
    "Ctesiphon": "泰西封",
    "Babylon": "巴比伦",
    "Mecca": "麦加",
    "Medina": "麦地那",
    "Isfahan": "伊斯法罕",
    "Tehran": "德黑兰",
    "Tabriz": "大不里士",
    "Samarkand": "撒马尔罕",
    "Bukhara": "布哈拉",
    "Merv": "木鹿",
    "London": "伦敦",
    "Londinium": "伦蒂尼恩",
    "Paris": "巴黎",
    "Lutetia": "卢泰西亚",
    "Vienna": "维也纳",
    "Vindobona": "文多博纳",
    "Budapest": "布达佩斯",
    "Buda": "布达",
    "Aquincum": "阿奎库姆",
    "Prague": "布拉格",
    "Berlin": "柏林",
    "Bonn": "波恩",
    "Munich": "慕尼黑",
    "Aachen": "亚琛",
    "Cologne": "科隆",
    "Frankfurt": "法兰克福",
    "Hamburg": "汉堡",
    "Königsberg": "柯尼斯堡",
    "Kaliningrad": "加里宁格勒",
    "Danzig": "但泽",
    "Gdańsk": "格但斯克",
    "Breslau": "布雷斯劳",
    "Wrocław": "弗罗茨瓦夫",
    "Madrid": "马德里",
    "Toledo": "托莱多",
    "Córdoba": "科尔多瓦",
    "Cordoba": "科尔多瓦",
    "Seville": "塞维利亚",
    "Barcelona": "巴塞罗那",
    "Lisbon": "里斯本",
    "Milan": "米兰",
    "Venice": "威尼斯",
    "Florence": "佛罗伦萨",
    "Naples": "那不勒斯",
    "Genoa": "热那亚",
    "Turin": "都灵",
    "Ravenna": "拉文纳",
    "Aquileia": "阿奎莱亚",
    "Syracuse": "叙拉古",
    "Amsterdam": "阿姆斯特丹",
    "Brussels": "布鲁塞尔",
    "Antwerp": "安特卫普",
    "Stockholm": "斯德哥尔摩",
    "Copenhagen": "哥本哈根",
    "Oslo": "奥斯陆",
    "Christiania": "克里斯蒂安尼亚",
    "Warsaw": "华沙",
    "Krakow": "克拉科夫",
    "Pressburg": "普雷斯堡",
    "Bratislava": "布拉迪斯拉发",
    "Belgrade": "贝尔格莱德",
    "Sofia": "索非亚",
    "Bucharest": "布加勒斯特",
    "Moscow": "莫斯科",
    "Saint Petersburg": "圣彼得堡",
    "Petrograd": "彼得格勒",
    "Leningrad": "列宁格勒",
    "Novgorod": "诺夫哥罗德",
    "Kyiv": "基辅",
    "Tsaritsyn": "察里津",
    "Stalingrad": "斯大林格勒",
    "Volgograd": "伏尔加格勒",
    "Sarai": "萨莱",
    "Chang'an": "长安",
    "Xi'an": "西安",
    "Luoyang": "洛阳",
    "Beijing": "北京",
    "Jicheng": "蓟城",
    "Yanjing": "燕京",
    "Zhongdu": "中都",
    "Khanbaliq": "大都",
    "Beiping": "北平",
    "Nanjing": "南京",
    "Jianye": "建业",
    "Jiankang": "建康",
    "Kaifeng": "开封",
    "Hangzhou": "杭州",
    "Chengdu": "成都",
    "Guangzhou": "广州",
    "Shanghai": "上海",
    "Chongqing": "重庆",
    "Wuhan": "武汉",
    "Tianjin": "天津",
    "Shenyang": "沈阳",
    "Taipei": "台北",
    "Karakorum": "哈拉和林",
    "Kyoto": "京都",
    "Heian-kyō": "平安京",
    "Nara": "奈良",
    "Edo": "江户",
    "Tokyo": "东京",
    "Osaka": "大阪",
    "Seoul": "首尔",
    "Hanyang": "汉阳",
    "Kaesong": "开城",
    "Gyeongju": "庆州",
    "Pyongyang": "平壤",
    "Hanoi": "河内",
    "Thang Long": "升龙",
    "Saigon": "西贡",
    "Ho Chi Minh City": "胡志明市",
    "Angkor": "吴哥",
    "Ayutthaya": "大城",
    "Bangkok": "曼谷",
    "Delhi": "德里",
    "New Delhi": "新德里",
    "Agra": "阿格拉",
    "Calcutta": "加尔各答",
    "Bombay": "孟买",
    "Mumbai": "孟买",
    "Madras": "马德拉斯",
    "Chennai": "金奈",
    "Patna": "华氏城",
    "Vijayanagara": "毗奢耶那伽罗",
    "Lahore": "拉合尔",
    "Taxila": "呾叉始罗",
    "Peshawar": "白沙瓦",
    "Anuradhapura": "阿努拉德普勒",
    "Tenochtitlan": "特诺奇蒂特兰",
    "Mexico City": "墨西哥城",
    "Teotihuacan": "特奥蒂瓦坎",
    "Cusco": "库斯科",
    "Lima": "利马",
    "Rio de Janeiro": "里约热内卢",
    "Brasília": "巴西利亚",
    "Buenos Aires": "布宜诺斯艾利斯",
    "Washington": "华盛顿",
    "Washington, D.C.": "华盛顿",
    "New York": "纽约",
    "Philadelphia": "费城",
    "Chicago": "芝加哥",
    "Ottawa": "渥太华",
    "Timbuktu": "廷巴克图",
    "Aksum": "阿克苏姆",
    "Addis Ababa": "亚的斯亚贝巴",
    "Marrakesh": "马拉喀什",
    "Fez": "非斯",
    "Smyrna": "士麦那",
    "Izmir": "伊兹密尔",
    "Ankara": "安卡拉",
    "Ancyra": "安卡拉",
    "Angora": "安卡拉",
    "Canberra": "堪培拉",
    "Sydney": "悉尼",
}


# Curated historical city renames: (lon, lat, match_radius_deg, [(fromYear, toYear, eraName, eraZhName), ...])
ERA_NAME_RULES: list[tuple[float, float, float, list[tuple[int, int, str, str]]]] = [
    (28.98, 41.01, 0.25, [
        (0, 329, "Byzantium", "拜占庭"),
        (330, 1929, "Constantinople", "君士坦丁堡"),
        (1930, 2000, "Istanbul", "伊斯坦布尔"),
    ]),
    (36.16, 36.20, 0.35, [
        (0, 1938, "Antioch", "安条克"),
        (1939, 2000, "Antakya", "安塔基亚"),
    ]),
    (108.95, 34.27, 0.30, [
        (0, 907, "Chang'an", "长安"),
        (908, 2000, "Xi'an", "西安"),
    ]),
    (116.41, 39.90, 0.30, [
        (0, 937, "Jicheng", "蓟城"),
        (938, 1152, "Yanjing", "燕京"),
        (1153, 1270, "Zhongdu", "中都"),
        (1271, 1368, "Khanbaliq", "大都"),
        (1369, 1927, "Beijing", "北京"),
        (1928, 1948, "Beiping", "北平"),
        (1949, 2000, "Beijing", "北京"),
    ]),
    (118.80, 32.06, 0.30, [
        (0, 210, "Moling", "秣陵"),
        (211, 312, "Jianye", "建业"),
        (313, 589, "Jiankang", "建康"),
        (590, 1367, "Jinling", "金陵"),
        (1368, 2000, "Nanjing", "南京"),
    ]),
    (139.77, 35.68, 0.30, [
        (0, 1867, "Edo", "江户"),
        (1868, 2000, "Tokyo", "东京"),
    ]),
    (135.77, 35.01, 0.25, [
        (794, 1868, "Heian-kyō", "平安京"),
        (1869, 2000, "Kyoto", "京都"),
    ]),
    (30.34, 59.93, 0.30, [
        (1703, 1913, "Saint Petersburg", "圣彼得堡"),
        (1914, 1923, "Petrograd", "彼得格勒"),
        (1924, 1990, "Leningrad", "列宁格勒"),
        (1991, 2000, "Saint Petersburg", "圣彼得堡"),
    ]),
    (44.51, 48.71, 0.30, [
        (1589, 1924, "Tsaritsyn", "察里津"),
        (1925, 1960, "Stalingrad", "斯大林格勒"),
        (1961, 2000, "Volgograd", "伏尔加格勒"),
    ]),
    (-0.13, 51.51, 0.25, [
        (0, 410, "Londinium", "伦蒂尼恩"),
        (411, 2000, "London", "伦敦"),
    ]),
    (2.35, 48.86, 0.25, [
        (0, 359, "Lutetia", "卢泰西亚"),
        (360, 2000, "Paris", "巴黎"),
    ]),
    (16.37, 48.21, 0.25, [
        (0, 450, "Vindobona", "文多博纳"),
        (451, 2000, "Vienna", "维也纳"),
    ]),
    (19.04, 47.50, 0.25, [
        (0, 409, "Aquincum", "阿奎库姆"),
        (410, 1872, "Buda", "布达"),
        (1873, 2000, "Budapest", "布达佩斯"),
    ]),
    (-99.13, 19.43, 0.30, [
        (1325, 1521, "Tenochtitlan", "特诺奇蒂特兰"),
        (1522, 2000, "Mexico City", "墨西哥城"),
    ]),
    (20.51, 54.71, 0.25, [
        (1255, 1945, "Königsberg", "柯尼斯堡"),
        (1946, 2000, "Kaliningrad", "加里宁格勒"),
    ]),
    (17.11, 48.15, 0.25, [
        (1000, 1918, "Pressburg", "普雷斯堡"),
        (1919, 2000, "Bratislava", "布拉迪斯拉发"),
    ]),
    (10.75, 59.91, 0.25, [
        (1000, 1623, "Oslo", "奥斯陆"),
        (1624, 1924, "Christiania", "克里斯蒂安尼亚"),
        (1925, 2000, "Oslo", "奥斯陆"),
    ]),
    (27.14, 38.42, 0.25, [
        (0, 1929, "Smyrna", "士麦那"),
        (1930, 2000, "Izmir", "伊兹密尔"),
    ]),
    (18.65, 54.35, 0.25, [
        (1308, 1944, "Danzig", "但泽"),
        (1945, 2000, "Gdańsk", "格但斯克"),
    ]),
    (17.04, 51.11, 0.25, [
        (1000, 1944, "Breslau", "布雷斯劳"),
        (1945, 2000, "Wrocław", "弗罗茨瓦夫"),
    ]),
    (72.88, 19.08, 0.25, [
        (1661, 1995, "Bombay", "孟买"),
        (1996, 2000, "Mumbai", "孟买"),
    ]),
    (80.27, 13.08, 0.25, [
        (1639, 1996, "Madras", "马德拉斯"),
        (1997, 2000, "Chennai", "金奈"),
    ]),
    (106.63, 10.82, 0.25, [
        (1698, 1975, "Saigon", "西贡"),
        (1976, 2000, "Ho Chi Minh City", "胡志明市"),
    ]),
    (32.86, 39.93, 0.25, [
        (0, 1070, "Ancyra", "安卡拉"),
        (1071, 1929, "Angora", "安卡拉"),
        (1930, 2000, "Ankara", "安卡拉"),
    ]),
    (31.24, 30.04, 0.25, [
        (641, 968, "Fustat", "福斯塔特"),
        (969, 2000, "Cairo", "开罗"),
    ]),
    (10.18, 36.81, 0.30, [
        (0, 697, "Carthage", "迦太基"),
        (698, 2000, "Tunis", "突尼斯"),
    ]),
    (105.85, 21.03, 0.25, [
        (1010, 1830, "Thang Long", "升龙"),
        (1831, 2000, "Hanoi", "河内"),
    ]),
    (126.98, 37.57, 0.25, [
        (1394, 1945, "Hanyang", "汉阳"),
        (1946, 2000, "Seoul", "首尔"),
    ]),
    (77.21, 28.61, 0.25, [
        (0, 1930, "Delhi", "德里"),
        (1931, 2000, "New Delhi", "新德里"),
    ]),
]


# Curated historical capitals (0-1885 AD + critical 1886-2000 overrides not in CShapes):
# (lon, lat, [(fromYear, toYear, kind), ...])  kind: 1=capital, 2=provincial
CURATED_CAPITALS: list[tuple[float, float, list[tuple[int, int, int]]]] = [
    # Roman / Italian Peninsula / Byzantium
    (12.48, 41.90, [(0, 476, 1), (754, 1870, 1), (1871, 2000, 1)]),  # Rome
    (12.20, 44.42, [(402, 476, 1), (493, 540, 1)]),  # Ravenna
    (28.98, 41.01, [(330, 1204, 1), (1261, 1922, 1)]),  # Constantinople
    (12.32, 45.44, [(810, 1797, 1)]),  # Venice
    (11.25, 43.77, [(1250, 1569, 1), (1569, 1859, 1)]),  # Florence
    (9.19, 45.46, [(286, 402, 1), (1395, 1535, 1)]),  # Milan / Mediolanum
    (7.69, 45.07, [(1563, 1865, 1)]),  # Turin (Savoy / Sardinia)
    (14.27, 40.85, [(1282, 1860, 1)]),  # Naples
    # Western & Central Europe
    (2.35, 48.86, [(508, 751, 1), (987, 2000, 1)]),  # Paris
    (6.08, 50.78, [(794, 843, 1), (962, 1024, 1)]),  # Aachen
    (-0.13, 51.51, [(1066, 2000, 1)]),  # London
    (-1.31, 51.06, [(871, 1065, 1)]),  # Winchester
    (-3.19, 55.95, [(1437, 1707, 1)]),  # Edinburgh
    (-3.70, 40.42, [(1561, 2000, 1)]),  # Madrid
    (-4.02, 39.86, [(542, 711, 1), (1085, 1560, 1)]),  # Toledo
    (-4.78, 37.88, [(756, 1031, 1)]),  # Córdoba
    (-9.14, 38.72, [(1255, 2000, 1)]),  # Lisbon
    (16.37, 48.21, [(1278, 2000, 1)]),  # Vienna
    (14.44, 50.08, [(1085, 1620, 1), (1918, 2000, 1)]),  # Prague
    (19.04, 47.50, [(1247, 1541, 1), (1867, 2000, 1)]),  # Buda / Budapest
    (13.40, 52.52, [(1701, 1945, 1), (1949, 2000, 1)]),  # Berlin (Prussia, Reich, East Berlin, Reunified)
    (7.10, 50.73, [(1949, 1990, 1)]),  # Bonn (West Germany)
    (11.58, 48.14, [(1505, 1871, 1)]),  # Munich (Bavaria)
    (13.74, 51.05, [(1485, 1871, 1)]),  # Dresden (Saxony)
    (4.90, 52.37, [(1581, 2000, 1)]),  # Amsterdam / Dutch Republic
    (4.35, 50.85, [(1830, 2000, 1)]),  # Brussels
    (18.07, 59.33, [(1523, 2000, 1)]),  # Stockholm
    (12.57, 55.68, [(1443, 2000, 1)]),  # Copenhagen
    (10.75, 59.91, [(1299, 1397, 1), (1905, 2000, 1)]),  # Oslo
    (19.94, 50.06, [(1038, 1596, 1)]),  # Krakow
    (21.01, 52.23, [(1596, 1795, 1), (1918, 2000, 1)]),  # Warsaw
    # Eastern Europe & Steppe
    (37.62, 55.75, [(1325, 1712, 1), (1918, 2000, 1)]),  # Moscow
    (30.34, 59.93, [(1712, 1918, 1)]),  # Saint Petersburg / Petrograd
    (31.27, 58.52, [(882, 1478, 1)]),  # Novgorod
    (30.52, 50.45, [(882, 1240, 1), (1991, 2000, 1)]),  # Kyiv
    (45.22, 48.65, [(1240, 1480, 1)]),  # Sarai
    # Middle East & North Africa
    (44.58, 33.09, [(0, 651, 1)]),  # Ctesiphon (Parthian & Sasanian)
    (36.28, 33.51, [(661, 750, 1), (1946, 2000, 1)]),  # Damascus
    (44.36, 33.31, [(762, 1258, 1), (1921, 2000, 1)]),  # Baghdad
    (31.24, 30.04, [(641, 1517, 1), (1805, 2000, 1)]),  # Fustat / Cairo
    (29.92, 31.20, [(0, 641, 2)]),  # Alexandria (provincial/seat)
    (36.16, 36.20, [(0, 637, 2)]),  # Antioch (regional seat)
    (10.18, 36.81, [(0, 439, 2), (439, 534, 1), (1229, 1574, 1), (1956, 2000, 1)]),  # Carthage / Tunis
    (51.67, 32.65, [(1598, 1736, 1)]),  # Isfahan (Safavid)
    (46.29, 38.08, [(1256, 1335, 1), (1501, 1555, 1)]),  # Tabriz (Ilkhanate / Safavid)
    (51.39, 35.69, [(1796, 2000, 1)]),  # Tehran
    (66.96, 39.65, [(1370, 1500, 1)]),  # Samarkand (Timurid)
    (32.86, 39.93, [(1923, 2000, 1)]),  # Ankara
    # China & East Asia
    (108.95, 34.27, [(0, 25, 1), (581, 907, 1)]),  # Chang'an (Western Han, Sui, Tang)
    (112.45, 34.62, [(25, 280, 1), (300, 316, 1), (493, 534, 1), (907, 936, 1)]),  # Luoyang
    (118.80, 32.06, [(229, 280, 1), (317, 589, 1), (1368, 1420, 1), (1928, 1937, 1), (1946, 1949, 1)]),  # Jianye/Jiankang/Nanjing
    (114.31, 34.80, [(960, 1127, 1)]),  # Kaifeng (Northern Song)
    (120.16, 30.27, [(1129, 1276, 1)]),  # Hangzhou (Southern Song)
    (116.41, 39.90, [(1153, 1214, 1), (1271, 1368, 1), (1421, 1927, 1), (1949, 2000, 1)]),  # Zhongdu / Khanbaliq / Beijing
    (106.55, 29.56, [(1938, 1945, 1)]),  # Chongqing (wartime capital)
    (121.56, 25.04, [(1949, 2000, 2)]),  # Taipei (provincial mark per project convention)
    (121.47, 31.23, [(1949, 2000, 2)]),  # Shanghai (municipality/provincial mark)
    (113.26, 23.13, [(1949, 2000, 2)]),  # Guangzhou (provincial)
    (104.07, 30.67, [(221, 263, 1), (1949, 2000, 2)]),  # Chengdu (Shu Han + provincial)
    (114.30, 30.58, [(1949, 2000, 2)]),  # Wuhan (provincial)
    (117.20, 39.08, [(1949, 2000, 2)]),  # Tianjin (provincial)
    (123.43, 41.80, [(1625, 1644, 1), (1949, 2000, 2)]),  # Shenyang
    (102.84, 47.20, [(1220, 1368, 1)]),  # Karakorum (Mongol Empire)
    (135.80, 34.69, [(710, 784, 1)]),  # Nara (Heijo-kyo)
    (135.77, 35.01, [(794, 1868, 1)]),  # Kyoto (Heian-kyo)
    (139.77, 35.68, [(1603, 1867, 2), (1868, 2000, 1)]),  # Edo -> Tokyo
    (126.98, 37.57, [(1394, 1910, 1), (1948, 2000, 1)]),  # Hanyang / Seoul
    (126.56, 37.97, [(919, 1392, 1)]),  # Kaesong (Goryeo)
    (129.22, 35.85, [(0, 935, 1)]),  # Gyeongju (Silla)
    (125.76, 39.03, [(427, 668, 1), (1948, 2000, 1)]),  # Pyongyang
    (105.85, 21.03, [(1010, 1802, 1), (1945, 2000, 1)]),  # Thang Long / Hanoi
    (107.59, 16.46, [(1802, 1945, 1)]),  # Hue
    (103.86, 13.41, [(889, 1431, 1)]),  # Angkor
    (100.57, 14.35, [(1351, 1767, 1)]),  # Ayutthaya
    # South Asia
    (85.14, 25.59, [(0, 550, 1)]),  # Pataliputra / Patna
    (77.21, 28.61, [(1206, 1526, 1), (1648, 1857, 1), (1912, 2000, 1)]),  # Delhi / New Delhi
    (78.01, 27.18, [(1526, 1648, 1)]),  # Agra (Mughal)
    (88.36, 22.57, [(1772, 1911, 1)]),  # Calcutta (British India)
    (76.46, 15.34, [(1336, 1565, 1)]),  # Vijayanagara
    (71.53, 34.01, [(100, 250, 1)]),  # Peshawar (Kushan winter capital)
    (80.39, 8.31, [(0, 993, 1)]),  # Anuradhapura
    # Africa & Americas
    (38.72, 14.13, [(100, 940, 1)]),  # Aksum
    (38.75, 9.03, [(1889, 2000, 1)]),  # Addis Ababa
    (-99.13, 19.43, [(1325, 1521, 1), (1821, 2000, 1)]),  # Tenochtitlan / Mexico City
    (-71.97, -13.53, [(1200, 1533, 1)]),  # Cusco
    (-77.04, -12.05, [(1535, 2000, 1)]),  # Lima
    (-43.21, -22.91, [(1763, 1959, 1)]),  # Rio de Janeiro
    (-47.93, -15.78, [(1960, 2000, 1)]),  # Brasília
    (-77.04, 38.90, [(1801, 2000, 1)]),  # Washington, D.C. (1800 handled by capitalPeriods)
]


# Supplemental major ancient/historical cities or overrides where Stadester is missing/anachronistic
SUPPLEMENTAL_SERIES: list[dict] = [
    # Ctesiphon (Parthian / Sasanian capital, missing from pre-300 Stadester)
    {
        "name": "Ctesiphon",
        "zhName": "泰西封",
        "lat": 33.0938,
        "lon": 44.5801,
        "samples": [(0, 150000), (100, 180000), (200, 220000), (300, 260000), (400, 320000), (500, 400000), (600, 500000), (651, 90000)],
    },
    # Karakorum (Mongol capital)
    {
        "name": "Karakorum",
        "zhName": "哈拉和林",
        "lat": 47.1975,
        "lon": 102.8397,
        "samples": [(1220, 30000), (1250, 60000), (1300, 45000), (1368, 25000), (1400, 5000)],
    },
    # Sarai (Golden Horde capital)
    {
        "name": "Sarai",
        "zhName": "萨莱",
        "lat": 48.65,
        "lon": 45.22,
        "samples": [(1240, 30000), (1300, 75000), (1350, 100000), (1400, 60000), (1480, 15000)],
    },
    # Nara (Heijo-kyo)
    {
        "name": "Nara",
        "zhName": "奈良",
        "lat": 34.6851,
        "lon": 135.8048,
        "samples": [(710, 70000), (750, 100000), (784, 80000), (800, 30000), (1200, 25000), (1600, 35000), (1800, 40000), (1900, 31000), (2000, 366000)],
    },
    # Vijayanagara (replace/ensure if needed)
    # Gyeongju (Silla capital)
    {
        "name": "Gyeongju",
        "zhName": "庆州",
        "lat": 35.8562,
        "lon": 129.2247,
        "samples": [(0, 20000), (300, 40000), (600, 100000), (750, 175000), (935, 60000), (1200, 20000), (1800, 20000), (2000, 280000)],
    },
    # Aksum
    {
        "name": "Aksum",
        "zhName": "阿克苏姆",
        "lat": 14.1310,
        "lon": 38.7206,
        "samples": [(50, 15000), (200, 30000), (400, 45000), (600, 35000), (900, 15000)],
    },
    # Canberra (1913+)
    {
        "name": "Canberra",
        "zhName": "堪培拉",
        "lat": -35.2809,
        "lon": 149.1300,
        "samples": [(1913, 2000), (1927, 7000), (1950, 23000), (1980, 222000), (2000, 311000)],
    },
    # Brasília (1960+)
    {
        "name": "Brasília",
        "zhName": "巴西利亚",
        "lat": -15.7975,
        "lon": -47.8919,
        "samples": [(1957, 12000), (1960, 140000), (1970, 537000), (1990, 1601000), (2000, 2051000)],
    },
    # Islamabad (1960+)
    {
        "name": "Islamabad",
        "zhName": "伊斯兰堡",
        "lat": 33.6844,
        "lon": 73.0479,
        "samples": [(1960, 25000), (1967, 75000), (1981, 204000), (1998, 529000), (2000, 570000)],
    },
]


def parse_modelski_year(col: str) -> int | None:
    if col.startswith("BC_"):
        return -int(col[3:])
    if col.startswith("AD_"):
        return int(col[3:])
    return None


def load_modelski_supplements() -> dict[str, dict]:
    out: dict[str, dict] = {}
    path = STADESTER_DIR / "modelskiAncientV2.csv"
    if not path.is_file():
        return out
    with path.open(encoding="latin-1") as f:
        for row in csv.DictReader(f):
            name = clean_city_name(row["City"])
            try:
                lat = float(row["Latitude"])
                lon = float(row["Longitude"])
            except (KeyError, ValueError):
                continue
            pts: dict[int, int] = {}
            for k, v in row.items():
                y = parse_modelski_year(k)
                if y is None or not v:
                    continue
                try:
                    p = int(float(v))
                except ValueError:
                    continue
                if p > 0:
                    pts[y] = p
            if pts:
                norm_k = re.sub(r"[^a-z0-9]", "", name.lower())
                out[norm_k] = {"name": name, "lat": lat, "lon": lon, "samples": sorted(pts.items())}
    return out


def extract_cshapes_capitals() -> list[tuple[float, float, int, int, int]]:
    """Extract (lon, lat, fromYear, toYear, kind) from CShapes 2.0 (1886-2000)."""
    if not CSHAPES_TOPO_XZ.is_file():
        return []
    with lzma.open(CSHAPES_TOPO_XZ, "rt", encoding="utf-8") as fh:
        topo = json.loads(fh.read())
    obj = next(iter(topo["objects"].values()))
    grouped: dict[tuple[float, float, int], list[tuple[int, int]]] = defaultdict(list)
    for g in obj["geometries"]:
        p = g.get("properties") or {}
        clon = p.get("caplong")
        clat = p.get("caplat")
        if clon is None or clat is None:
            continue
        status = str(p.get("status") or "").lower()
        if status not in ("independent", "colony"):
            continue
        cname = str(p.get("country_name") or "")
        capname = str(p.get("capname") or "")
        # Project convention: China capital overrides in 1928-1949 handled in CURATED_CAPITALS, Taipei stays provincial.
        if cname == "Taiwan" or "Taipei" in capname:
            continue
        try:
            sy = max(1886, int(str(p.get("start") or "1886")[:4]))
            ey = min(MAX_YEAR, int(str(p.get("end") or "2000")[:4]))
        except ValueError:
            continue
        if ey < 1886 or sy > MAX_YEAR or sy > ey:
            continue
        kind = 1 if status == "independent" else 2
        key = (round(float(clon), 2), round(float(clat), 2), kind)
        grouped[key].append((sy, ey))

    merged: list[tuple[float, float, int, int, int]] = []
    for (lon, lat, kind), intervals in grouped.items():
        intervals.sort()
        cur_s, cur_e = intervals[0]
        for s, e in intervals[1:]:
            if s <= cur_e + 1:
                cur_e = max(cur_e, e)
            else:
                merged.append((lon, lat, cur_s, cur_e, kind))
                cur_s, cur_e = s, e
        merged.append((lon, lat, cur_s, cur_e, kind))
    return merged


def compact_samples(raw_pts: dict[int, int]) -> tuple[int, int, list[tuple[int, int]]] | None:
    """Keep sorted (year, pop) samples covering 0..2000, preserving one pre-0 anchor if city existed <= 0."""
    if not raw_pts:
        return None
    all_years = sorted(raw_pts.keys())
    # Drop completely empty or zero-only histories
    pos_years = [y for y in all_years if raw_pts[y] > 0]
    if not pos_years:
        return None
    first_y = pos_years[0]
    last_y = pos_years[-1]
    if last_y < MIN_YEAR or first_y > MAX_YEAR:
        return None

    from_y = max(MIN_YEAR, first_y)
    to_y = min(MAX_YEAR, last_y)

    # Keep all points in [MIN_YEAR, MAX_YEAR], plus nearest < MIN_YEAR and > MAX_YEAR anchors for exact interpolation
    kept: list[tuple[int, int]] = []
    pre_anchors = [y for y in all_years if y < MIN_YEAR]
    if pre_anchors:
        py = pre_anchors[-1]
        if raw_pts[py] > 0:
            kept.append((py, max(0, int(round(raw_pts[py])))))
    for y in all_years:
        if MIN_YEAR <= y <= MAX_YEAR:
            p = max(0, int(round(raw_pts[y])))
            if p > 0:
                kept.append((y, p))
    post_anchors = [y for y in all_years if y > MAX_YEAR]
    if post_anchors and to_y == MAX_YEAR:
        # Already reaches 2000 if MAX_YEAR in raw_pts, otherwise interpolate 2000
        if MAX_YEAR not in raw_pts and kept:
            y0, p0 = kept[-1]
            y1 = post_anchors[0]
            p1 = max(0, int(round(raw_pts[y1])))
            if y1 > y0 and p1 > 0:
                p2000 = int(round(p0 + (p1 - p0) * (MAX_YEAR - y0) / (y1 - y0)))
                kept.append((MAX_YEAR, max(1, p2000)))

    if not kept:
        return None

    # Deduplicate/compress collinear interior samples (>3 years with <1.5% deviation) to keep binary compact
    # while keeping every exact inflection point & census year.
    if len(kept) > 8:
        pruned: list[tuple[int, int]] = [kept[0]]
        for idx in range(1, len(kept) - 1):
            y0, p0 = pruned[-1]
            ym, pm = kept[idx]
            y1, p1 = kept[idx + 1]
            if ym < MIN_YEAR or ym >= MAX_YEAR or y1 == y0:
                pruned.append((ym, pm))
                continue
            interp = p0 + (p1 - p0) * (ym - y0) / (y1 - y0)
            rel_err = abs(pm - interp) / max(100.0, pm)
            if rel_err > 0.015 or (ym - y0) >= 50:
                pruned.append((ym, pm))
        pruned.append(kept[-1])
        kept = pruned

    return from_y, to_y, kept


def clean_city_samples(key: str, raw_pop: dict[str, float]) -> dict[int, int]:
    pts: dict[int, int] = {}
    for ys, pv in raw_pop.items():
        try:
            y = int(ys)
            p = int(round(float(pv)))
        except (ValueError, TypeError):
            continue
        if p > 0:
            pts[y] = p

    # Clean known upstream geocoding/carry-forward artifacts
    if key == "Shanghai-China":
        # Shanghai county was founded in 1291 AD (pre-1291 points in Reba/Modelski belong to Wu/Suzhou).
        pts = {y: p for y, p in pts.items() if y >= 1291}
        if 1554 in pts and 1291 not in pts:
            pts[1291] = 10000
    elif key == "Zhengzhou-China":
        # Pre-1900 flat 197,000 carry-forward artifact in Chandler/Stadester.
        pts = {y: (22000 if y <= 1800 and p == 197000 else p) for y, p in pts.items()}
    elif key == "Yuncheng-China":
        pts = {y: (18000 if y <= 1800 and p == 100000 else p) for y, p in pts.items()}
    elif key == "Siâlkot-Pakistan":
        pts = {y: (20000 if 600 <= y <= 1500 and p == 85000 else p) for y, p in pts.items()}
    return pts


def deg_dist(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    cos_lat = max(0.25, math.cos(math.radians((lat1 + lat2) * 0.5)))
    return math.hypot((lon1 - lon2) * cos_lat, lat1 - lat2)


def supplement_revolution_cities(records: list[dict], field: dict) -> int:
    count = 0
    for city in field["cities"]:
        name = city["name"]
        lon, lat = city["coordinates"]
        if not field["sources"][city["source"]].startswith("https://"):
            raise ValueError(f"Expected an HTTPS source for {name}")
        matches = [
            record for record in records
            if record["name"].split(" (", 1)[0].casefold() == name.casefold()
            and deg_dist(lon, lat, record["lon"], record["lat"]) < 0.12
        ]
        def already_present(year: int) -> bool:
            return any(record["fromYear"] <= year <= record["toYear"] for record in matches)

        for present, dates in groupby(range(field["fromYear"], field["toYear"] + 1), already_present):
            if present:
                continue
            years = list(dates)
            records.append({
                "name": name, "zhName": city["zhName"], "lon": lon, "lat": lat,
                "fromYear": years[0], "toYear": years[-1], "eras": [], "caps": [], "samples": [],
            })
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Print sample verification across historical years")
    args = parser.parse_args()

    t0 = time.perf_counter()
    st_path = STADESTER_DIR / "stadester_cities.json"
    if not st_path.is_file():
        raise FileNotFoundError(f"Missing Stadester source: {st_path}")

    st_data: dict[str, dict] = json.loads(st_path.read_text(encoding="utf-8"))
    modelski = load_modelski_supplements()
    cshapes_caps = extract_cshapes_capitals()

    records: list[dict] = []
    # Spatial bucket for matching supplements / capitals (0.5 deg cells)
    spatial_idx: dict[tuple[int, int], list[int]] = defaultdict(list)

    def register_record(rec: dict) -> int:
        idx = len(records)
        records.append(rec)
        gx = math.floor(rec["lon"] * 2.0)
        gy = math.floor(rec["lat"] * 2.0)
        spatial_idx[(gx, gy)].append(idx)
        return idx

    def find_near(lon: float, lat: float, max_deg: float = 0.25, name_hint: str = "") -> int | None:
        gx0, gy0 = math.floor(lon * 2.0), math.floor(lat * 2.0)
        best_idx: int | None = None
        best_score = 1e9
        nh = name_hint.lower()
        for gx in range(gx0 - 1, gx0 + 2):
            for gy in range(gy0 - 1, gy0 + 2):
                for idx in spatial_idx.get((gx, gy), ()):
                    r = records[idx]
                    d = deg_dist(lon, lat, r["lon"], r["lat"])
                    if d > max_deg:
                        continue
                    score = d
                    if nh and (nh == r["name"].lower() or nh in r["name"].lower()):
                        score *= 0.2
                    if score < best_score:
                        best_score = score
                        best_idx = idx
        return best_idx

    # 1. Load & clean Stadester cities
    for key, item in st_data.items():
        # Same 1800–1890 observations as Erie-Pennsylvania, but misplaced
        # inland. Keep the series located at the Lake Erie waterfront.
        if key == "Erie-United States" and "Erie-Pennsylvania" in st_data:
            continue
        # Skip agglomerative/suburban split layers to prevent duplicate points and zero-drops.
        if "(" in key:
            continue
        coords = item.get("coords")
        if not isinstance(coords, list) or len(coords) < 2:
            continue
        lat, lon = float(coords[0]), float(coords[1])
        if not (-180.0 <= lon <= 180.0 and -MAX_LAT <= lat <= MAX_LAT):
            continue
        pts = clean_city_samples(key, item.get("population") or {})
        if not pts:
            continue

        name = clean_city_name(str(item.get("name") or key.split("-")[0]))
        if not name:
            continue

        # Merge ancient Modelski anchor if Stadester lacks AD 0-199 for this city (e.g. Chang'an / Xi'an)
        mk = modelski.get(re.sub(r"[^a-z0-9]", "", name.lower()))
        if mk and deg_dist(lon, lat, mk["lon"], mk["lat"]) < 0.35:
            min_st_y = min(pts.keys())
            for my, mp in mk["samples"]:
                if my < min_st_y and my >= -300:
                    pts[my] = mp

        compacted = compact_samples(pts)
        if not compacted:
            continue
        from_y, to_y, samples = compacted

        # Deduplicate near-identical coordinates (< 0.05 deg, ~5 km)
        dup = find_near(lon, lat, max_deg=0.05, name_hint=name)
        if dup is not None and records[dup]["name"].lower() == name.lower():
            continue

        zh = CURATED_ZH_NAMES.get(name, "")
        register_record({
            "name": name,
            "zhName": zh,
            "lon": lon,
            "lat": lat,
            "fromYear": from_y,
            "toYear": to_y,
            "eras": [],
            "caps": [],
            "samples": samples,
        })

    # 2. Inject supplemental ancient/historical cities if missing or out-of-range
    for sup in SUPPLEMENTAL_SERIES:
        pts = {y: p for y, p in sup["samples"]}
        compacted = compact_samples(pts)
        if not compacted:
            continue
        from_y, to_y, samples = compacted
        hit = find_near(sup["lon"], sup["lat"], max_deg=0.22, name_hint=sup["name"])
        if hit is not None:
            r = records[hit]
            # Merge missing early/late years into existing city
            merged_pts = {y: p for y, p in r["samples"]}
            for y, p in samples:
                if y not in merged_pts:
                    merged_pts[y] = p
            mc = compact_samples(merged_pts)
            if mc:
                r["fromYear"], r["toYear"], r["samples"] = mc
            if sup.get("zhName") and not r["zhName"]:
                r["zhName"] = sup["zhName"]
        else:
            register_record({
                "name": sup["name"],
                "zhName": sup.get("zhName", ""),
                "lon": sup["lon"],
                "lat": sup["lat"],
                "fromYear": from_y,
                "toYear": to_y,
                "eras": [],
                "caps": [],
                "samples": samples,
            })

    # 3. Apply historical era renames
    for elon, elat, rad, rules in ERA_NAME_RULES:
        hit = find_near(elon, elat, max_deg=rad)
        if hit is not None:
            r = records[hit]
            r["eras"].extend(rules)
            # Ensure city covers era span if an important historical capital name was active
            for fy, ty, _en, _zh in rules:
                if fy <= r["toYear"] and ty >= r["fromYear"]:
                    continue

    # 4. Apply CShapes 2.0 historical capitals (1886-2000)
    for clon, clat, fy, ty, kind in cshapes_caps:
        hit = find_near(clon, clat, max_deg=0.35)
        if hit is not None:
            r = records[hit]
            # Clamp capital interval to years when city exists (or extend slightly if founded near boundary)
            af, at = max(MIN_YEAR, fy), min(MAX_YEAR, ty)
            if af <= at:
                r["caps"].append((af, at, kind))

    # 5. Apply curated historical capitals (0-1885 AD + critical 1886-2000 overrides)
    for clon, clat, intervals in CURATED_CAPITALS:
        hit = find_near(clon, clat, max_deg=0.35)
        if hit is not None:
            r = records[hit]
            for fy, ty, kind in intervals:
                af, at = max(MIN_YEAR, fy), min(MAX_YEAR, ty)
                if af <= at:
                    r["caps"].append((af, at, kind))
                    # Ensure major curated capitals are present during their capital tenure
                    if r["fromYear"] > af:
                        r["fromYear"] = af
                        if r["samples"][0][0] > af:
                            r["samples"].insert(0, (af, max(10000, r["samples"][0][1])))

    # Normalize/merge overlapping capital intervals per city (kind 1 overrides kind 2)
    for r in records:
        if not r["caps"]:
            continue
        # Simple interval compression at year granularity when caps exist (max ~200 cities have caps)
        yr_kind: dict[int, int] = {}
        for fy, ty, kind in r["caps"]:
            for y in range(max(r["fromYear"], fy), min(r["toYear"], ty) + 1):
                prev = yr_kind.get(y, 99)
                if kind < prev:
                    yr_kind[y] = kind
        # Special case: Taipei is always provincial (2), never national capital (1)
        if r["name"] == "Taipei":
            yr_kind = {y: 2 for y in yr_kind}
        if not yr_kind:
            r["caps"] = []
            continue
        ys = sorted(yr_kind.keys())
        merged_caps: list[tuple[int, int, int]] = []
        s_y = e_y = ys[0]
        k_cur = yr_kind[s_y]
        for y in ys[1:]:
            if y == e_y + 1 and yr_kind[y] == k_cur:
                e_y = y
            else:
                merged_caps.append((s_y, e_y, k_cur))
                s_y = e_y = y
                k_cur = yr_kind[y]
        merged_caps.append((s_y, e_y, k_cur))
        r["caps"] = merged_caps

    revolution = json.loads(REVOLUTION_CITIES.read_text(encoding="utf-8"))
    revolution_count = supplement_revolution_cities(records, revolution)
    directory = DATA / "源数据" / "US-Historical-Cities"
    counts, settlements = us.supplement(records, us.rows(directory, us.CENSUS), us.rows(directory, us.POST))
    records.extend(counts)
    records.sort(key=lambda r: (-max((p for _, p in r["samples"]), default=0), r["name"], r["lon"]))
    window_only_from = len(records)
    records.extend(settlements)
    capital_periods = us.capital_periods(records)

    # Pack NMHC v1 binary
    CITY_DIR.mkdir(parents=True, exist_ok=True)
    tmp_bin = OUT_BIN.with_suffix(".bin.tmp")
    tmp_json = OUT_JSON.with_suffix(".json.tmp")

    chunks: list[bytes] = [struct.pack("<4s3I", b"NMHC", 1, len(records), 0)]
    for r in records:
        name_b = r["name"].encode("utf-8")[:255]
        zh_b = r["zhName"].encode("utf-8")[:255]
        eras = r["eras"][:255]
        caps = r["caps"][:255]
        samples = r["samples"][:65535]
        chunks.append(struct.pack(
            "<ffhhBBBBH",
            float(r["lon"]),
            float(r["lat"]),
            int(r["fromYear"]),
            int(r["toYear"]),
            len(name_b),
            len(zh_b),
            len(eras),
            len(caps),
            len(samples),
        ))
        chunks.append(name_b)
        chunks.append(zh_b)
        for fy, ty, en, ezh in eras:
            enb = en.encode("utf-8")[:255]
            ezb = ezh.encode("utf-8")[:255]
            chunks.append(struct.pack("<hhBB", int(fy), int(ty), len(enb), len(ezb)))
            chunks.append(enb)
            chunks.append(ezb)
        for fy, ty, kind in caps:
            chunks.append(struct.pack("<hhB", int(fy), int(ty), int(kind)))
        for sy, sp in samples:
            chunks.append(struct.pack("<hI", int(sy), int(sp)))

    tmp_bin.write_bytes(b"".join(chunks))
    bin_sha = sha256_file(tmp_bin)

    manifest = {
        "schemaVersion": 1,
        "builtUTC": datetime.now(timezone.utc).isoformat(),
        "crs": "EPSG:4326+EPSG:3857",
        "minYear": MIN_YEAR,
        "maxYear": MAX_YEAR,
        "binFile": OUT_BIN.name,
        "binSha256": bin_sha,
        "cityCount": len(records),
        "majorCap": 650,
        "windowOnlyFrom": window_only_from,
        "capitalPeriods": capital_periods,
        "source": {
            "name": "Stadestér v1.0 + CShapes 2.0 Capitals",
            "version": "1.0",
            "license": "MIT (Stadestér) / GPL>=2 or CC BY-NC-SA 4.0 (CShapes 2.0)",
            "doi": "https://doi.org/10.5281/zenodo.17172244",
            "url": "https://github.com/ConfoederatioVF/Stadester",
            "stadesterSha256": sha256_file(st_path),
            "cshapesSha256": sha256_file(CSHAPES_TOPO_XZ) if CSHAPES_TOPO_XZ.is_file() else "",
            "americanRevolution": {
                "fromYear": revolution["fromYear"],
                "toYear": revolution["toYear"],
                "records": revolution_count,
                "sha256": sha256_file(REVOLUTION_CITIES),
            },
            "usCongressSeats": us.SEAT_SOURCES,
            "usHistoricalPlaces": {
                "census": us.CENSUS, "postOffices": us.POST,
                "populationIntervals": len(counts), "presenceIntervals": len(settlements),
            },
        },
    }
    # DATA-067. Preserve the day-gated, non-demographic sites on a full rebuild.
    from north_america.canada_colonial import city_package
    manifest, with_sites = city_package(manifest, tmp_bin.read_bytes())
    from north_america.colonial_america import colonial_cities
    manifest, with_sites = colonial_cities(manifest, with_sites)
    from storage.polity_capitals import separate_history,stage_appointments
    with_sites,appointments=separate_history(manifest,with_sites)
    stage_appointments('history',appointments)
    tmp_bin.write_bytes(with_sites)
    tmp_json.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        tmp_bin.replace(OUT_BIN)
        tmp_json.replace(OUT_JSON)
    except PermissionError as exc:
        raise RuntimeError(
            f"Cannot replace locked output file ({exc}). Run 'npm run stop' on Windows first."
        ) from exc

    print(
        f"Built {OUT_BIN.name} ({OUT_BIN.stat().st_size / (1024 * 1024):.2f} MiB, {manifest['cityCount']} cities) "
        f"in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )

    if args.verify:
        import bisect
        for y in (0, 117, 500, 800, 1000, 1500, 1775, 1783, 1815, 1855, 1860, 1900, 1914, 1950, 2000):
            active = []
            day = f"{y:04d}-01-01"
            seats = {s["city"] for s in capital_periods if s["start"] <= day < s["until"]}
            for index, r in enumerate(records):
                if not (r["fromYear"] <= y <= r["toYear"]):
                    continue
                ys = [s[0] for s in r["samples"]]
                ps = [s[1] for s in r["samples"]]
                i = bisect.bisect_left(ys, y)
                if not ys:
                    pop = 0
                elif i < len(ys) and ys[i] == y:
                    pop = ps[i]
                elif i == 0:
                    pop = ps[0]
                elif i >= len(ys):
                    pop = ps[-1]
                else:
                    t = (y - ys[i - 1]) / (ys[i] - ys[i - 1])
                    pop = int(round(ps[i - 1] + (ps[i] - ps[i - 1]) * t))
                if ys and pop <= 0:
                    continue
                disp_name = r["name"]
                for fy, ty, en, _ez in r["eras"]:
                    if fy <= y <= ty:
                        disp_name = en
                        break
                cap_kind = 0
                for fy, ty, k in r["caps"]:
                    if fy <= y <= ty:
                        cap_kind = k
                        break
                active.append((cap_kind == 1 or index in seats, pop, disp_name))
            active.sort(key=lambda x: (x[0], x[1]), reverse=True)
            top8 = ", ".join(f"{n}{'*' if c else ''}({p//1000}k)" for c, p, n in active[:8])
            print(f"  AD {y:4d}: {len(active):5d} cities | {top8}", flush=True)


if __name__ == "__main__":
    main()
