"""DATA-028. Morris sheet keys are distinct from the treaty numbers."""
from collections import defaultdict
import json

import shapely as sh
from shapely.geometry import shape

from north_america import historical_na_royce as archive

MAP = "https://www.arcgis.com/home/item.html?id=ae1d5367280d404c8d65e781da6cb506"
PROVINCE = "https://www.ontario.ca/page/map-ontario-treaties-and-reserves"
archive.SOURCES["ont.geojson"] = (
    "https://services8.arcgis.com/F4PZauczk4B8PwoA/arcgis/rest/services/Ontario_First_Nation_Treaties/FeatureServer"
    "/1/query?where=1%3D1&outFields=*&outSR=4326&geometryPrecision=5&maxAllowableOffset=0.0005&f=geojson",
    "63e6c57504ffdea06bdf1bca77f9510c4ce04934a7d758e7636bbac15c5a815f",
)
# Dates from the provincial narratives where available. Do not turn Morris's
# 1836 island agreement into the different, geographically narrower 1862 one.
AREAS = {
    1: ("1781-05-09", "尼亚加拉购地"),
    2: ("1783-10-09", "克劳福德购地 · 阿尔冈昆及易洛魁"),
    3: ("1783-10-09", "克劳福德购地 · 密西沙加"),
    4: ("1788", "约翰逊–巴特勒协议 · 枪声条约"),
    5: ("1785", "柯林斯购地"),
    6: ("1790-05-19", "麦基购地"),
    7: ("1792-12-07", "两湖之间购地 · 3 号确认"),
    8: ("1793", "六族授地 · 西姆科专利状"),
    9: ("1793", "泰恩迪纳加莫霍克授地"),
    10: ("1795-10-24", "约瑟夫·布兰特授地"),
    11: ("1796-09-07", "伦敦镇购地 · 6 号"),
    12: ("1796-09-07", "桑布拉镇购地 · 7 号"),
    13: ("1798-05-22", "佩内坦吉申购地"),
    14: ("1798-06-30", "圣约瑟夫岛购地"),
    15: ("1805-08-01", "多伦多购地确认"),
    16: ("1806-09-12", "安大略湖西端购地 · 14 号"),
    17: ("1815", "锡姆科湖购地"),
    18: ("1818-10-17", "诺塔瓦萨加购地"),
    19: ("1818-10-28", "阿杰坦斯购地"),
    20: ("1818-11-05", "赖斯湖购地"),
    21: ("1819-03-09", "长林购地"),
    22: ("1819-05-31", "里多购地"),
    23: ("1827-07-10", "休伦地带购地 · 29 号确认"),
    24: ("1833-08-13", "怀恩多特 · 35 号"),
    25: ("1836-08-09", "马尼图林岛安置协议（1836 年范围）"),
    26: ("1836-08-09", "索金地带购地"),
    27: ("1847-06-01", "圣里吉斯 · 57 号"),
    30: ("1854-10-30", "布鲁斯半岛 · 72 号"),
    31: ("1857-02-09", "萨拉瓦克镇 · 82 号"),
}


def build(emit):
    pieces = defaultdict(list)
    names = {}
    for feature in json.loads(archive.read("ont.geojson"))["features"]:
        p = feature["properties"]
        i = int(p["TREATY_ID"])
        if i in AREAS:
            pieces[i].append(sh.make_valid(shape(feature["geometry"]), method="structure", keep_collapsed=False))
            names[i] = p["MORRIS_NAM"].strip().replace("17873", "1783")
    assert set(pieces) == set(AREAS)
    for i, (when, label) in AREAS.items():
        if len(when) == 4:
            when += "-01-01"
            label += "（仅知年份）"
        emit(f"Morris {i:03d} · {names[i]}", label, sh.union_all(pieces[i]), when,
             "1901-01-01", "treaty", MAP)
