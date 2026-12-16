"""DATA-042. US assertions in the northern disputes, separate from treaty title.
Start dates identify supporting documents or the project's treaty date.
Generalised historical lines and recorded sites are not jurisdiction surveys.
"""
from io import BytesIO
from storage.field_sources import BuildPath
from zipfile import ZipFile
import json
import hashlib
import shapefile
import shapely as sh
from shapely.geometry import LineString, Point, Polygon, box, shape
from pyproj import Transformer
from north_america.historical_na_union import state, cut, window, PROJECT
from north_america.historical_na_frontiers import (ROOT, HYDRO, HYDRO_SHA256, MAINE_SOURCE,
                                      ALASKA_SOURCE)

OREGON = "https://history.state.gov/historicaldocuments/frus1872p2v5/d123"
PIG = "https://www.nps.gov/sajh/learn/historyculture/the-pig-war.htm"
IBC = "https://www.internationalboundarycommission.org/en/about/history.php"
AWARD = "https://history.state.gov/historicaldocuments/frus1872p2v5/d138"
END = "1901-01-01"
MAINE_START, MAINE_END = "1798-10-25", "1842-08-09"
RUSH, CALHOUN, POLK = "1824-06-29", "1844-09-20", "1845-03-04"
TREATY = "1846-06-15"
RULE = "1872-10-21"
WEB_TO_LL = Transformer.from_crs(3857, 4326, always_xy=True).transform


def outline(code, when):
    return sh.transform(state(code, when), WEB_TO_LL, interleaved=False)


def headwaters():
    # Only the part north of the documented minimum of 51° is additional.
    if hashlib.sha256(HYDRO.read_bytes()).hexdigest() != HYDRO_SHA256:
        raise ValueError("Unexpected HydroBASINS archive")
    with ZipFile(HYDRO) as archive:
        base = next(n[:-4] for n in archive.namelist() if n.endswith(".shp"))
        with shapefile.Reader(**{k: BytesIO(archive.read(base + "." + k))
                                 for k in ("dbf", "shp", "shx")}) as src:
            cells = []
            for r in src.iterRecords(fields=["MAIN_BAS"]):
                if r.MAIN_BAS == 7120014930:  # Columbia outlet
                    part = src.shape(r.oid)
                    if part.bbox[3] > 51:
                        cells.append(sh.make_valid(shape(part.__geo_interface__)))
    basin = sh.union_all(cells, grid_size=.00001).intersection(box(-122, 51, -114, 54))
    assert basin.contains(Point(-118.2, 52.1))
    return basin


def maine_lines():
    # Hart's graticule at 46–48 N. Trace the two *different* highland
    # chains. Use the shared western junction and the Mars Hill meridian.
    def grid(x, y):
        return -68 + (x-610)/(155+(y-576)*.015), 47+(576-y)/225
    us = [(267,776),(261,750),(257,721),(265,703),(237,678),(242,651),
          (250,607),(282,575),(330,541),(361,502),(379,451),(405,420),
          (432,434),(455,382),(463,355),(484,357),(512,337),(536,337),
          (527,387),(550,381),(591,394),(606,383),(569,342),(587,332),
          (605,338),(631,329)]
    uk = [(267,776),(284,754),(303,745),(298,802),(314,790),(329,749),
          (340,746),(337,718),(373,737),(391,765),(444,786),(435,723),
          (503,745),(529,712),(553,710),(583,725),(602,712),(605,681),
          (592,663),(612,645),(631,635)]
    def trace(points):
        return [grid(*p) for p in points[:-1]] + [(-67.79, grid(*points[-1])[1])]
    return trace(us), trace(uk)


def river_proposal():
    # Follow the named watercourse, not a straight chord across Washington.
    # Use the official 1824 description via McGillivray's (Kootenay).
    data = json.loads((BuildPath(ROOT) / "b-Data/水系场/named-rivers.geojson").read_bytes())
    streams = [part for f in data["features"] if f["properties"]["name"] in ("Columbia", "Kootenay")
               for part in sh.get_parts(shape(f["geometry"]))]
    def run(x, y):
        p = Point(x, y)
        line = min(streams, key=lambda g: min(p.distance(Point(g.coords[k])) for k in (0, -1)))
        assert p.distance(line) < .01
        return list(line.coords)[::1 if p.distance(Point(line.coords[0])) < .01 else -1]
    first = LineString(run(-115.2455, 49.1525)).intersection(box(-117, 48, -115, 49))
    path = [(-114.07, 49), *first.coords]
    for xy in [(-115.315,48.412),(-116.613,49.17),(-116.945,49.624),(-117.907,49.342),
               (-118.074,48.664),(-118.168,48.232),(-118.919,46.08),(-122.15,45.594)]:
        path.extend(run(*xy))
    path.extend([(-123.44,46.22),(-123.65,46.24),(-123.83,46.22),(-124.08,46.25)])
    return LineString(path)


def native_claims(country, us_west):
    """DATA-045: cut the original projected land, before any atlas simplification.
    Maine and the islands already inside the US still need the claimed ink.
    """
    us, uk = maine_lines()
    yield "maine", MAINE_START, MAINE_END, sh.transform(Polygon(us + uk[::-1]), PROJECT, interleaved=False)
    minimum = cut(country, window(-135, 41, -107, 51))
    basin = sh.transform(headwaters(), PROJECT, interleaved=False)
    yield "rush", RUSH, CALHOUN, minimum
    yield "calhoun", CALHOUN, POLK, minimum.union(cut(country, basin))
    yield "polk", POLK, TREATY, country
    # Use complete islands from the same coastline as the polity stencil.
    group = window(-123.32, 48.38, -122.73, 48.75)
    islands = sh.union_all([g for g in sh.get_parts(us_west) if group.covers(g)])
    assert islands.contains(Point(*PROJECT(-123.07, 48.54)))
    yield "islands", TREATY, RULE, islands


def build():
    rows = []
    def add(key, ink, title, note, geometry, day, stop, source, evidence=None, tol=.0003):
        g = sh.set_precision(geometry.simplify(tol), .00001)
        assert g.is_valid and not g.is_empty and day < stop, key
        assert g.geom_type in ("Polygon", "MultiPolygon", "Point", "LineString", "MultiLineString"), key
        if ink in ("settled", "usOffer"):
            g = g.segmentize(.125)
        row = dict(id="us-border-"+key, ink=ink, zh=title, name=note,
                   geometry=json.loads(sh.to_geojson(g)), start=day, until=stop,
                   kind="dispute" if ink in ("claimed", "shared") else "boundary", source=source)
        if evidence:
            row["evidence"] = evidence
        rows.append(row)

    start, stop = MAINE_START, MAINE_END
    us, uk = maine_lines()
    tract = Polygon(us+uk[::-1])
    assert tract.contains(Point(-68.3,47.2)) and not tract.contains(Point(-69,45.5))
    add("maine-early", "shared", "缅因东北界待勘", "仅示后来的高地争议范围，河源尚待确认",
        tract, "1783-09-03", start, MAINE_SOURCE, IBC)
    add("maine", "claimed", "缅因北部争议地", "河源确认后按美方高地主张复原的重叠范围，Hart 图概绘",
        tract, start, stop, MAINE_SOURCE, "https://docsteach.org/document/map-of-disputed-boundary-claims/")
    add("maine-us", "us", "美方高地线", "向北至圣劳伦斯河一侧分水高地，沿高地西折",
        LineString(us+[uk[-1]]), start, stop, MAINE_SOURCE)
    add("maine-uk", "uk", "英方高地线", "英方按马尔斯山一带向西解释高地位置，线位概略",
        LineString(uk), start, stop, MAINE_SOURCE)
    # Newberry uses the settled boundary for the entire Maine series.
    me = outline("me_state", "1843-01-01")
    add("maine-treaty", "settled", "缅因条约界", "争议地内的协定界段，按 Newberry 缅因州外缘概绘",
        me.boundary.intersection(tract), stop, END, "https://history.state.gov/milestones/1830-1860/webster-treaty")
    local = "https://www.upperstjohn.com/history/Campbell-2010-Forts-Writs-and-Logs-UNB-PhD-dissertation.pdf#page=191"
    add("aroostook", "usPost", "缅因巡守点", "阿鲁斯图克河谷，费尔菲尔德堡一带的巡守据点",
        Point(-67.83,46.77), "1839-03-25", stop, local)
    add("madawaska", "ukPost", "英属马达沃斯卡聚落", "新不伦瑞克实际管辖的圣约翰河聚落带，中段示意",
        LineString([(-68.38,47.28),(-68.32,47.30),(-68.24,47.35),(-68.16,47.35),(-68.05,47.30)]),
        "1839-03-25", stop, local)
    add("parallel-east", "settled", "伍兹湖至落基山", "由湖的西北端接北纬49度线，沿纬线西行",
        LineString([(-95.153,49.384),(-95.153,49),(-114.07,49)]).segmentize(.15),
        "1818-10-20", END, "https://avalon.law.yale.edu/19th_century/conv1818.asp")

    country = outline("or_country", "1825-01-01").intersection(box(-134,42,-108,54+40/60))
    first, basin, all_region = RUSH, CALHOUN, POLK
    add("open", "shared", "俄勒冈共同开放", "按 Newberry 历史地区概绘，北缘为后来的争议区范围。1818年公约没有划定西部国界",
        country, "1818-10-20", TREATY, "https://avalon.law.yale.edu/19th_century/conv1818.asp", OREGON, .005)
    minimum = country.intersection(box(-134,42,-108,51))
    add("rush", "claimed", "美国主张至少至北纬51度", "按1824年伦敦谈判复原可确认的最低范围，北缘仅为下限",
        minimum, first, basin, "https://www.gutenberg.org/cache/epub/38942/pg38942-images.html", "https://talentfriends.org/marshall/marshall_141-284.html", .004)
    extended = minimum.union(headwaters().intersection(country))
    add("calhoun", "claimed", "美国主张哥伦比亚河流域", "在前期明确范围上加入卡尔霍恩照会点名的流域，分水岭用 HydroBASINS 近似",
        extended, basin, all_region, OREGON, tol=.004)
    add("polk", "claimed", "美国主张整个俄勒冈", "按波尔克就职演说及布坎南八月照会，北界至北纬54度40分",
        country, all_region, TREATY, OREGON, "https://www.presidency.ucsb.edu/documents/inaugural-address-30", .004)
    add("british-plan", "ukOffer", "英方1824年提案", "由北纬49度经库特奈河、哥伦比亚河入海。仅供对照，未获接受，缺测河段概绘",
        river_proposal(), first, TREATY, OREGON, "https://talentfriends.org/marshall/marshall_141-284.html")
    add("american-plan", "usOffer", "美方49度提案", "1845年七月提案，八月底撤回，未改变美方领土要求",
        LineString([(-114.07,49),(-125.67,49)]).segmentize(.1),
        "1845-07-12", "1845-08-30", "https://history.state.gov/historicaldocuments/frus1872p2v5/d123", "https://history.state.gov/historicaldocuments/frus1872p2v5/d37")
    add("parallel-west", "settled", "俄勒冈条约陆界", "沿北纬49度至大陆与温哥华岛之间的水道，海峡段留待仲裁",
        LineString([(-114.07,49),(-123.32,49)]).segmentize(.1), TREATY, END, IBC)
    add("vancouver-old", "company", "英商温哥华堡旧址", "哈得孙湾公司首处贸易站，1824至1825年冬兴建，迁址年份概记",
        Point(-122.642,45.626), "1825-01-01", "1829-01-01",
        "https://irma.nps.gov/DataStore/FileSource/Get/2316951?filename=FOVA_FortVancouver_CLI_FINAL+508-2024.pdf#page=31")
    add("vancouver", "company", "英商温哥华堡", "哈得孙湾公司贸易站，按1829年迁址后的地点标出，起始年概记",
        Point(-122.661,45.622), "1829-01-01", TREATY,
        "https://irma.nps.gov/DataStore/FileSource/Get/2316951?filename=FOVA_FortVancouver_CLI_FINAL+508-2024.pdf#page=31")
    add("champoeg", "settlers", "尚波伊格移民会议", "当地移民表决组建临时政府的地点，非美国联邦管辖范围",
        Point(-122.89,45.25), "1843-05-02", TREATY, "https://www.oregonencyclopedia.org/articles/provisional_govt_conference_in_champoeg_1843/")

    # Select complete islands only. Do not treat the sea between the two
    # passages as American territory or divide the island between camps.
    wa = outline("wa_state", "1890-01-01")
    islands = sh.union_all([p for p in sh.get_parts(wa) if box(-123.32,48.38,-122.73,48.75).covers(p)])
    assert islands.contains(Point(-123.07,48.54)) and not islands.contains(Point(-123.35,48.43))
    haro = LineString([(-123.18,48.72),(-123.268,48.697),(-123.244,48.65),
                       (-123.235,48.58),(-123.19,48.49),(-123.12,48.42),(-123.09,48.32)])
    rosario = LineString([(-122.79,48.78),(-122.727,48.67),(-122.758,48.59),(-122.744,48.537),
                          (-122.76,48.49),(-122.775,48.42),(-122.82,48.36)])
    add("islands", "claimed", "圣胡安群岛", "按美国对条约水道的解释标出所主张的岛屿，双方均主张整组岛屿",
        islands, TREATY, RULE, PIG, "https://history.state.gov/historicaldocuments/frus1872p2v5/d128")
    add("haro", "us", "美方主张哈罗海峡", "美方所指水道，按海峡走向概绘", haro,
        "1846-12-28", RULE, "https://history.state.gov/historicaldocuments/frus1872p2v5/d128", AWARD)
    add("rosario", "uk", "英方主张罗萨里奥海峡", "英方勘界委员提出的东侧水道，按海峡走向概绘",
        rosario, "1857-10-28", RULE, "https://history.state.gov/historicaldocuments/frus1872p2v5/d115", AWARD)
    add("award", "settled", "哈罗海峡裁定界", "依1871年《华盛顿条约》仲裁，水道概绘", haro, RULE, END, AWARD)
    add("belle-vue", "company", "英商贝尔维尤牧场", "哈得孙湾公司在岛南经营的牧场，起点按设立月概记，止于仲裁展示期",
        Point(-123.012,48.461), "1853-12-01", RULE, PIG)
    add("us-camp", "usPost", "美军驻地", "圣胡安岛南部驻地，七月登陆后曾在附近迁营",
        Point(-123.021,48.464), "1859-07-27", "1874-07-01", PIG)
    add("english-camp", "ukPost", "英军驻地", "圣胡安岛西北驻地，裁决后至十一月撤营",
        Point(-123.152,48.585), "1860-03-23", "1872-11-25", "https://www.nps.gov/places/english-camp.htm", PIG)

    # The exchange of notes does not join the Dalton Trail and the two passes.
    for key, title, point in [("white", "怀特山口", (-135.1353,59.6331)),
                              ("chilkoot", "奇尔库特山口", (-135.2392,59.6969))]:
        add(key, "temporary", title, "林恩湾淘金通道的临时分界点，未定永久主权",
            Point(*point), "1899-10-20", "1903-10-20", ALASKA_SOURCE)
    add("dalton", "temporary", "道尔顿小道临时界", "克莱希尼河一带，按换文及山峰位置概绘",
        LineString([(-136.30,59.43),(-136.02,59.47),(-135.925,59.4125),(-135.80,59.45)]),
        "1899-10-20", "1903-10-20", ALASKA_SOURCE)
    assert len({r["id"] for r in rows}) == len(rows)
    for day, xy, wanted in [("1824-06-28",(-122,50),False), ("1824-06-29",(-122,50),True),
                            ("1844-09-19",(-118.2,52.1),False), ("1844-09-20",(-118.2,52.1),True),
                            ("1845-03-04",(-123,53),True), ("1845-07-12",(-123,53),True),
                            ("1846-06-15",(-123,53),False), ("1846-06-15",(-123.07,48.54),True),
                            ("1872-10-21",(-123.07,48.54),False), ("1842-08-08",(-68.3,47.2),True),
                            ("1842-08-09",(-68.3,47.2),False)]:
        active = [r for r in rows if r["ink"] == "claimed" and r["start"] <= day < r["until"]]
        assert any(shape(r["geometry"]).covers(Point(*xy)) for r in active) == wanted, (day, xy)
    # Land around both passages provides context at inset scale.
    coast = country.intersection(box(-123.65,48.25,-122.45,48.87)).simplify(.0008)
    for route in (haro, rosario):
        assert route.disjoint(coast) and route.disjoint(islands)
    return {"version": 1, "features": rows, "islandCoast": json.loads(sh.to_geojson(coast))}
