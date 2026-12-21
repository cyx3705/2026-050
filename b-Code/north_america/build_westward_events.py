"""DATA-046. Build shared historical events and the independent DATA-034 parcel catalogue."""
from project_paths import CODE_ROOT, PROJECT_ROOT
import argparse
import hashlib
from datetime import date, timedelta
import json
import re
from pathlib import Path
from storage.field_sources import BUILD
from tempfile import NamedTemporaryFile
from urllib.parse import urlparse
from urllib.request import urlopen

from shapely.geometry import shape, Point
from shapely.geometry.polygon import orient
from pyproj import Geod
from history.historical_land_places import PLACES, NATIONS, STATES
from history.historical_land_readings import DATES, SPECIAL, ACTORS, ACTIONS
from history.historical_land_early import NOTES as EARLY
from history.historical_land_middle import NOTES as MIDDLE
from history.historical_land_late import NOTES as LATE
from north_america.historical_us_cities import SEATS, SEAT_TOWNS, SEAT_SOURCES

GEOD = Geod(ellps="WGS84")

FIELD = BUILD / "事件场/historical-events.json"
PARCEL_FIELD = BUILD / "事件场/westward-parcels.json"
ATLAS = BUILD / "事件场/north-america-history.json"
PREFIX = "westward-"
# DATA-046. This is the sole editable event copy. The independent land
# catalogue below describes specific tracts, including their areas.
EVENTS = (CODE_ROOT / "historical-westward-events.json")
SERIES = "us-westward"
# Exact 79 reviewed pre-migration records, excluding unrelated map events.
PREVIOUS_DIGEST = "b3dc58dc6ab2dac4680aae712e983075680ee2b2cc06c07fc43e5bc3773a4a8e"

LAND = [
    ("R1", "1784-10-22", "美方与六族代表签订斯坦威克斯堡条约",
     "条约要求六族放弃规定界线以西的土地要求，签约代表的授权与条款受到质疑。",
     "https://home.nps.gov/articles/000/treaty-and-land-transaction-of-1784.htm"),
    ("R7", "1790-08-07", "《纽约条约》划定穆斯科吉土地边界",
     "美国与穆斯科吉代表约定佐治亚一带的边界，涉及奥科尼河沿岸土地。",
     "https://americanindian.si.edu/static/nationtonation/pdf/muscogee-treaty-1790.pdf#page=3"),
    ("R11", "1795-08-03", "《格林维尔条约》划分俄亥俄土地",
     "美国与多个原住民族代表约定新边界，美方取得今俄亥俄州大片土地及若干分散地块。",
     "https://www.nps.gov/articles/000/american-revolution-in-the-ohio-country.htm"),
    ("R50", "1804-11-03", "索克与福克斯代表签署割地条约",
     "圣路易斯条约涉及密西西比河以东大片土地。签约代表是否有权让出这些土地，后来引发争议。",
     "https://www.govinfo.gov/content/pkg/STATUTE-7/pdf/STATUTE-7.pdf#page=98"),
    ("R67", "1808-11-10", "奥塞奇代表在克拉克堡签约割地",
     "大奥塞奇和小奥塞奇代表签约，美国取得今密苏里和阿肯色一带的部分土地。",
     "https://www.govinfo.gov/content/pkg/STATUTE-7/pdf/STATUTE-7.pdf#page=121"),
    ("R75", "1814-08-09", "《杰克逊堡条约》迫使穆斯科吉割地",
     "战争结束后，美国要求穆斯科吉交出今阿拉巴马、佐治亚两州的大量土地，包括曾与美方结盟者的土地。",
     "https://www.nps.gov/articles/treaty-of-fort-jackson.htm"),
    ("R100", "1818-10-19", "奇克索割让田纳西河以西土地",
     "奇克索代表签约，向美国让出田纳西河与密西西比河之间的部分土地。",
     "https://www.govinfo.gov/content/pkg/STATUTE-7/pdf/STATUTE-7-Pg192.pdf#page=1"),
    ("R118", "1823-09-18", "佛罗里达原住民族被限居半岛内陆",
     "穆尔特里溪条约要求原住民族放弃对佛罗里达大部分土地的权利，并划定内陆保留地。",
     "https://www.govinfo.gov/content/pkg/STATUTE-7/pdf/STATUTE-7-Pg224.pdf#page=1"),
    ("R123", "1825-06-02", "奥塞奇割让大平原部分土地",
     "条约划出奥塞奇保留地，并规定向美国让出的土地范围。",
     "https://www.govinfo.gov/content/pkg/STATUTE-7/pdf/STATUTE-7-Pg240.pdf#page=1"),
    ("R156", "1830-09-27", "乔克托被迫割让密西西比河以东故土",
     "《舞兔溪条约》规定向美国割让东部土地，大批乔克托人随后被迫西迁。",
     "https://www.govinfo.gov/content/pkg/STATUTE-7/pdf/STATUTE-7-Pg333.pdf#page=1"),
    ("R203", "1835-12-29", "少数切罗基代表签署《新埃科塔条约》",
     "签约者未获切罗基民族政府授权。美方随后以这份割让东部土地的条约为依据强制迁徙。",
     "https://www.nps.gov/articles/000/cherokee-resistance-and-relocation.htm"),
    ("R205", "1836-03-28", "奥达瓦与奥吉布瓦割让密歇根土地",
     "条约涉及密歇根上、下半岛的部分土地，另列保留地及使用权条款。",
     "https://www.govinfo.gov/content/pkg/STATUTE-7/pdf/STATUTE-7-Pg490.pdf#page=2"),
    ("R261", "1842-10-04", "奥吉布瓦割让苏必利尔湖南岸土地",
     "拉普安特条约将湖岸大片土地划给美国，同时列有狩猎等使用权条款。",
     "https://www.archives.gov/research/native-americans/treaties/catalog-links"),
    ("R262", "1842-10-11", "索克与福克斯割让艾奥瓦土地",
     "条约将两族在艾奥瓦领地内的土地让给美国，并分阶段规定迁离期限。",
     "https://www.govinfo.gov/content/pkg/STATUTE-7/pdf/STATUTE-7-Pg596.pdf#page=1"),
    ("R289", "1851-07-23", "达科他代表签署明尼苏达割地条约",
     "西塞顿和瓦佩顿两个达科他群体在特拉弗斯德苏签约。该年另有一份涉及其他达科他群体的割地条约。",
     "https://www.mnhs.org/traversedessioux/learn"),
    ("R332", "1854-09-30", "奥吉布瓦割让苏必利尔湖西北土地",
     "美国与奥吉布瓦代表在拉普安特签约，约定割让范围并划出多处保留地。",
     "https://www.govinfo.gov/content/pkg/STATUTE-10/pdf/STATUTE-10-Pg1109.pdf#page=1"),
    ("R364", "1855-06-09", "雅卡马等族签约割让西北土地",
     "条约规定雅卡马等族让出的土地与保留地范围，同时保留部分传统捕鱼等权利。",
     "https://www.govinfo.gov/content/pkg/STATUTE-12/pdf/STATUTE-12-Pg951.pdf#page=1"),
    ("R408", "1857-09-24", "波尼割让内布拉斯加大片土地",
     "波尼代表在泰布尔溪签订条约，美国取得条约所列土地，另划定保留地。",
     "https://www.govinfo.gov/content/pkg/STATUTE-11/pdf/STATUTE-11-Pg729.pdf#page=1"),
    ("R410", "1858-04-19", "扬克顿达科他代表签约割地",
     "扬克顿代表签约，条约划定让出的土地和密苏里河沿岸保留地。",
     "https://ujs.sd.gov/media/mubfrjd2/31007_state_v_winckler_briefs_compressed-1.pdf#page=79"),
    ("R426", "1861-02-18", "部分夏延和阿拉帕霍代表签约割地",
     "《怀斯堡条约》缩小了美方承认的土地范围。签名代表并未取得所有群体的同意。",
     "https://www.govinfo.gov/content/pkg/STATUTE-12/pdf/STATUTE-12-Pg1163.pdf#page=1"),
    ("R441", "1863-06-09", "内兹珀斯保留地大幅缩小",
     "部分内兹珀斯代表签署新条约，多个群体拒绝承认签约者有权处置自己的土地。",
     "https://www.nps.gov/nepe/learn/historyculture/treaty-of-1863.htm"),
    ("R511", "1867-10-21", "基奥瓦与科曼奇签署梅迪辛洛奇条约",
     "条约规定新的保留地范围，同时附有保留地以外狩猎等条款。",
     "https://www.govinfo.gov/content/pkg/STATUTE-15/pdf/STATUTE-15-Pg581.pdf#page=1"),
    ("R517", "1868-05-07", "克罗族条约划定新保留地",
     "克罗族代表与美国签约，条约重新划定保留地，并规定保留地以外土地的使用条件。",
     "https://www.govinfo.gov/content/pkg/STATUTE-15/pdf/STATUTE-15-Pg649.pdf#page=1"),
    ("R597", "1877-02-28", "美国以法令强占黑山地区",
     "美国国会通过法令，强制取得黑山等地。此处区分1876年协议和1877年法令。",
     "https://www.govinfo.gov/app/details/STATUTE-19/STATUTE-19-Pg254"),
    ("R616", "1880-03-06", "犹特代表签署科罗拉多割地协议",
     "协议规定让出科罗拉多州内的大片土地，后续尚有国会立法和部族确认程序。",
     "https://www.govinfo.gov/content/pkg/SERIALSET-01885_00_00-016-0114-0000/pdf/SERIALSET-01885_00_00-016-0114-0000.pdf#page=1"),
    ("S3991", "1888-05-01", "国会批准蒙大拿北部割地协议",
     "法案批准涉及黑脚等多个原住民族的协议，缩小保留地范围。",
     "https://www.govinfo.gov/content/pkg/STATUTE-25/pdf/STATUTE-25-Pg113.pdf#page=1"),
    ("R699", "1889-03-02", "国会通过拆分大苏族保留地法案",
     "法案要求划分多个保留地，并就其余土地的让出规定同意条件。土地开放发生在其后。",
     "https://www.govinfo.gov/content/pkg/STATUTE-25/pdf/STATUTE-25-Pg888.pdf#page=1"),
    ("R717", "1892-07-01", "国会立法收回科尔维尔保留地北部",
     "法案涉及华盛顿州科尔维尔保留地北半部，对拨地与后续开放另作规定。",
     "https://www.govinfo.gov/content/pkg/STATUTE-27/pdf/STATUTE-27-Pg62.pdf#page=1"),
]

# Existing event IDs for the representative parcels of the featured treaties.
FEATURED = {
    "R1": "westward-treaty-fort-stanwix",
    "R7": "westward-treaty-new-york",
    "R11": "westward-treaty-greenville",
    "R50": "westward-treaty-st-louis",
    "R67": "westward-treaty-fort-clark",
    "R75": "westward-treaty-fort-jackson",
    "R100": "westward-treaty-chickasaw-cession",
    "R118": "westward-treaty-moultrie-creek",
    "R156": "westward-treaty-dancing-rabbit-creek",
    "R203": "westward-treaty-new-echota",
    "R205": "westward-treaty-washington-1836",
    "R261": "westward-treaty-la-pointe-1842",
    "R262": "westward-treaty-sauk-fox-iowa",
    "R289": "westward-treaty-traverse-des-sioux",
    "R332": "westward-treaty-la-pointe-1854",
    "R364": "westward-treaty-yakama",
    "R408": "westward-treaty-pawnee",
    "R441": "westward-treaty-nez-perce-1863",
    "R598": "westward-act-black-hills",
    "R511": "westward-treaty-medicine-lodge",
    "R699": "westward-act-great-sioux-reservation",
}
APPROVAL_IDS = {
    "ratification-b0743a68c4b4": "westward-act-blackfeet-cession-approval",
    "ratification-ec4db229cb42": "westward-act-fort-belknap-cession-approval",
    "ratification-c85f33c87be8": "westward-act-wind-river-cession-approval",
    "ratification-193179724ad4": "westward-act-fort-hall-cession-approval",
}


def event(key, day, location, days, title, description, source):
    start = date.fromisoformat(day)
    return dict(id=PREFIX+key, date=day, title=title, description=description,
                coordinates=location, source=source, until=(start+timedelta(days=days)).isoformat())


def parcel_records():
    rows = {f["id"]:f for f in json.loads(ATLAS.read_bytes())["features"]}
    records = {k:(f,e) for k,f in rows.items() if f["kind"]=="us" for e in f["events"]
               if e["kind"] in ("cession","taking")}
    assert set(records)==set(PLACES) and len(records)==420
    details = {**EARLY, **MIDDLE, **LATE, **SPECIAL}
    assert details.keys() <= records.keys(), details.keys()-records.keys()
    assert len(details)==sum(map(len,(EARLY,MIDDLE,LATE,SPECIAL)))
    assert records.keys() <= (details.keys() | {row[0] for row in LAND})
    assert sum(1 for f in rows.values() if f["kind"]=="us" for e in f["events"]
               if e["kind"] in ("cession","taking"))==len(records)
    groups = {}
    for key, (_, entry) in records.items():
        groups.setdefault(DATES.get(key,entry["date"]), []).append(key)
    group_titles = {
        "1795-08-03":"格林维尔条约", "1817-09-29":"迈阿密急流条约",
        "1819-02-27":"切罗基土地调整", "1826-01-24":"穆斯科吉土地调整",
        "1834-10-23":"迈阿密旧保留地", "1837-01-14":"萨吉诺奥吉布瓦让地",
        "1864-05-07":"奥吉布瓦保留地", "1886-10-01":"原有疆域记录",
    }
    for day, keys in sorted(groups.items()):
        for key in sorted(keys):
            feature,entry = records[key]
            old = next((row for row in LAND if row[0]==key),None)
            location,detail,url = details.get(key, ("","",""))
            if key not in ACTORS:
                actor = NATIONS[entry["nation"]]
            else:
                actor = ACTORS[key]
            states,county,leaf = PLACES[key]
            provinces = [STATES[code] for code in states.split(",")]
            tract = shape(feature["geometry"])
            point = tract.representative_point()
            coords = [round(point.x,6),round(point.y,6)]
            assert tract.contains(Point(*coords)), key
            parts = list(tract.geoms) if tract.geom_type=="MultiPolygon" else [tract]
            area = sum(abs(GEOD.geometry_area_perimeter(orient(part))[0]) for part in parts)/1e6
            assert area>0
            area_text = f"{area:,.1f}" if area<10 else f"{area:,.0f}"
            short = actor.split("（")[0].split("、")[0]
            if "、" in actor:
                short += "等"
            action = ACTIONS.get(key)
            if key=="R597":
                headline="美国强行取得保留地外围权利"
            elif key=="R598":
                headline="美国以法令强占黑山地区"
            elif old and not action:
                headline = old[2]
            elif action:
                headline = f"{short} · {action}"
            else:
                label = location.split("（")[0]
                if len(label)>17 and label.startswith(provinces[0]):
                    label = label[len(provinces[0]):]
                headline = f"{short} · {label}" if len(label)<=18 else f"{short} · {county}县一带"
            if not detail:
                detail = old[3] if old else entry.get("note","")
            assert detail.strip(), key
            source = url or (old[4] if old else "") or entry["sources"][0]
            if source=="https://www.loc.gov/item/13023487/":
                source=entry["sources"][0]
            if leaf and not url and not old and key not in SPECIAL:
                source = f"https://babel.hathitrust.org/cgi/pt?id=uc1.31210003349790;view=1up;seq={leaf}"
            where = "、".join(provinces)
            county_type = "堂区" if provinces[0]=="路易斯安那州" else "县"
            example = f"{provinces[0]}{county}{county_type}一带"
            geo = f"图示范围涉及今{where}，包括{example}。" if len(provinces)>1 else f"图示范围在今{example}。"
            if len(provinces)==1 and area>3000:
                geo = f"图示范围在今{where}，包括{county}{county_type}一带。"
            clauses = [f"{key} · {location or provinces[0]}。涉及{actor}。", detail.rstrip("。")+"。", geo,
                       f"按地图边界估算约{area_text}平方公里。"]
            earlier = sorted(e["date"] for e in feature["events"] if e["date"]<day and e["kind"]=="reserve")
            if earlier:
                clauses.append(f"同一地块在{earlier[-1]}已有保留地记录。")
            if len(keys)>1:
                clauses.append(f"同日另列{len(keys)-1}块，各有独立编号。")
            if key in DATES:
                clauses.append(f"原始资料索引日期为{entry['date']}，本事件按条约原文校正。")
            elif entry.get("variant"):
                clauses.append(f"研究表另记{entry['variant']}，与原表索引有出入。")
            elif entry.get("differentSchedule"):
                clauses.append("研究表与原表日期不一致，暂按研究表定位。")
            description = "".join(clauses)
            old_item = event("land-"+key.lower(), day, coords, 440 if old else 210,
                             f"{key} {headline}", description, source)
            if len(keys)>=4:
                old_item["groupTitle"]=group_titles.get(day, "同日土地记录")+" · {count}块"
            yield key, old_item


def event_digest(records):
    return hashlib.sha256(json.dumps(records, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def validate_copy(item):
    key = item["id"]
    for attr, low, high in (("title", 5, 18), ("description", 65, 96)):
        value = item.get(attr)
        if not isinstance(value, str) or "\n" in value or "\r" in value:
            raise ValueError(f"{key} {attr} 必须为单行文字")
        size = len("".join(value.split()))
        if not low <= size <= high:
            raise ValueError(f"{key} {attr} 应为 {low}–{high} 字，实际 {size} 字")
    if not item["description"].endswith(("。", "！", "？")):
        raise ValueError(f"{key} 正文缺少句末标点")
    for url in [item["source"], *item.get("additionalSources", [])]:
        parsed = urlparse(url)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError(f"{key} 史料链接无效 {url}")


def marker_metadata():
    """DATA-049. Explicit IDs only. Other series can coexist without a symbol."""
    data = json.loads(EVENTS.with_name("historical-event-kinds.json").read_bytes())
    kinds = {}
    for kind, ids in data["kinds"].items():
        if kind not in ("conflict seat claim diplomacy transfer dispute survey law ratification "
                        "union secession land rights relocation taking period surrender war_decl peace coup exile mobilize twist front attack encircle defend siege").split():
            raise ValueError(f"无效的事件类别 {kind}")
        for key in ids:
            if key in kinds:
                raise ValueError(f"事件分类重复 {key}")
            kinds[key] = kind
    for key, target in data["aliases"].items():
        if target in data["aliases"] or kinds[key] != kinds[target]:
            raise ValueError(f"重复事件映射不一致 {key}")
    return kinds, data["aliases"]


def illustration(key, note, record, fetch):
    """DATA-051. Archive scans are content-addressed and never fetched by a player."""
    if record["date"] != note["date"] or not re.fullmatch("[0-9a-f]{64}", record["sha256"]):
        raise ValueError(f"{key} 史料图日期或摘要不符")
    for attr, limit in (("title", 16), ("caption", 24), ("credit", 32)):
        text = record[attr]
        if not isinstance(text, str) or not text.strip() or len(text) > limit or len(text.splitlines()) != 1:
            raise ValueError(f"{key} 史料图 {attr} 无效")
    hosts = {"www.loc.gov", "www.archives.gov", "catalog.archives.gov",
             "schistory.org", "content.libraries.wsu.edu"}
    for attr, extra in (("source", {"commons.wikimedia.org"}), ("download", {"tile.loc.gov", "upload.wikimedia.org"})):
        url = urlparse(record[attr])
        if url.scheme != "https" or url.netloc not in hosts | extra:
            raise ValueError(f"{key} 史料图来源无效")
    path = FIELD.parent / "史料图" / (record["sha256"] + ".jpg")
    if path.exists():
        image = path.read_bytes()
    elif fetch:
        with urlopen(record["download"], timeout=45) as response:
            image = response.read(8 * 1024 * 1024 + 1)
    else:
        raise ValueError(f"{key} 缺少史料图，请运行 fetchEventIllustrations")
    if (len(image) > 8 * 1024 * 1024 or not image.startswith(b"\xff\xd8\xff") or
            not image.endswith(b"\xff\xd9") or hashlib.sha256(image).hexdigest() != record["sha256"]):
        raise ValueError(f"{key} 史料图校验失败")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as output:
            output.write(image)
    return {k: record[k] for k in ("sha256", "title", "caption", "credit", "source")}


def historical_events(parcels, fetch=False):
    def unique(pairs):
        values = {}
        for key, value in pairs:
            if key in values:
                raise ValueError(f"西进事件源稿包含重复编号或字段 {key}")
            values[key] = value
        return values

    kinds, _ = marker_metadata()
    notes = json.loads(EVENTS.read_bytes(), object_pairs_hook=unique)
    pictures = json.loads(EVENTS.with_name("historical-event-illustrations.json").read_bytes(), object_pairs_hook=unique)
    if pictures.keys() - notes.keys():
        raise ValueError(f"史料图没有对应事件 {pictures.keys() - notes.keys()}")
    seats = {start: (until, town) for start, until, town in SEATS}
    approvals = {APPROVAL_IDS[f["id"]]: f for f in json.loads(ATLAS.read_bytes())["features"]
                 if f["id"] in APPROVAL_IDS}
    featured = {eid: k for k, eid in FEATURED.items()}
    tract_ids = {row["id"]: key for key, row in parcels.items()}
    assert set(approvals) == set(APPROVAL_IDS.values()) <= notes.keys()
    assert featured.keys() <= notes.keys()
    for key, note in notes.items():
        day = note["date"]
        if not isinstance(note.get("sources"), list) or not note["sources"]:
            raise ValueError(f"{key} 缺少史料链接")
        source, *extra = note["sources"]
        row = dict(id=key, date=day, series=SERIES, kind=kinds[key], title=note["title"],
                   description=note["detail"], source=source)
        if key in pictures:
            record = pictures[key]
            if not isinstance(record.get("referenceOnly", False), bool):
                raise ValueError(f"{key} 史料图备选标记无效")
            picture = illustration(key, note, record, fetch)
            if not record.get("referenceOnly"):
                row["illustration"] = picture
        if extra:
            row["additionalSources"] = extra
        if key.startswith("westward-seat-"):
            # DATA-044. Follow the city field through one-day stays as well.
            end, town = seats[day]
            x, y, _ = SEAT_TOWNS[town]
            assert source == SEAT_SOURCES[1 if day >= "1790-12-06" else 0]
            row.update(coordinates=[x, y], until=min(end, (date.fromisoformat(day)+timedelta(days=90)).isoformat()))
        elif key in approvals:
            f = approvals[key]
            assert f["kind"] == "ratification" and f["geometry"]["type"] == "Point"
            assert day == f["start"] and source == f["source"], key
            row.update(coordinates=f["geometry"]["coordinates"], until=(date.fromisoformat(day)+timedelta(days=440)).isoformat())
        elif key in featured or key.startswith("westward-land-"):
            # One event per instrument. Its stable ID can reference the first
            # tract but never import a parcel title, area or description.
            tract = featured.get(key) or tract_ids[key]
            record = parcels[tract]
            assert record["date"] == day, key
            if tract != "R1":
                assert source == record["source"], key
            row.update(coordinates=record["coordinates"], until=record["until"])
        else:
            row["coordinates"] = note["coordinates"]
            if "until" in note:
                row["until"] = note["until"]
        validate_copy(row)
        yield row


def validate(field, required, parcels):
    assert field["schemaVersion"] == 1
    events = field["events"]
    assert len(events) == len({e["id"] for e in events})
    kinds, aliases = marker_metadata()
    index = {e["id"]: e for e in events}
    for key in kinds.keys() & index.keys():
        assert index[key]["kind"] == kinds[key], key
        if key in aliases:
            assert index[key]["canonicalId"] == aliases[key]
            assert index[key]["date"] == index[aliases[key]]["date"]
        else:
            assert "canonicalId" not in index[key], key
    current = {e["id"]: e for e in events if e.get("series") == SERIES or e["id"].startswith(PREFIX)}
    for item in current.values():
        validate_copy(item)
    assert len(current) == len(required)
    assert len({e["description"] for e in required}) == len(required)
    assert len({e["title"] for e in required}) == len(required)
    for e in required:
        assert current.get(e["id"]) == e, e["id"]
        assert date(1775, 4, 19) <= date.fromisoformat(e["date"]) <= date(1900, 12, 31)
        if "until" in e:
            assert date.fromisoformat(e["date"]) < date.fromisoformat(e["until"])
        x, y = e["coordinates"]
        assert (-169 <= x <= -25 or e["id"] == "paris-treaty-us-britain") and 5 <= y <= 75, e["id"]
    assert event_digest(current) == field["westwardSha256"]
    seats = [e for e in events if e["id"].startswith(PREFIX+"seat-")]
    assert {e["date"] for e in seats} == {start for start, _, _ in SEATS}
    assert len(seats) == 12 and len({tuple(e["coordinates"]) for e in seats}) == 9
    assert next(e["until"] for e in seats if e["date"] == "1777-09-27") == "1777-09-28"
    featured = {e["id"]: e for e in required}
    assert featured["westward-treaty-greenville"]["date"] == "1795-08-03"
    assert "战争" in featured["westward-treaty-greenville"]["description"]
    assert len(parcels) == 420 and set(parcels) == set(PLACES)
    assert len({item["description"] for item in parcels.values()}) == 420
    for key, item in parcels.items():
        assert item["id"] == PREFIX+"land-"+key.lower()
        assert item["title"].startswith(key+" ") and "平方公里" in item["description"]
        assert item["source"].startswith("https://")
    assert sum(e["date"] == "1795-08-03" for e in parcels.values()) == 17
    assert not any(e["title"].split(" ")[0] in parcels for e in required)
    assert not any("groupTitle" in e or "平方公里" in e["description"] for e in required)
    assert sum(e["date"] == "1795-08-03" for e in required) == 1
    assert sum(e["date"] == "1896-06-10" for e in required) == 2


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        handle.write((json.dumps(value, ensure_ascii=False, indent=2)+"\n").encode())
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main(check, fetch):
    original = FIELD.read_bytes() if FIELD.exists() else None
    field = json.loads(original) if original else dict(schemaVersion=1, events=[])
    parcels = dict(parcel_records())
    required = list(historical_events(parcels, fetch))
    catalogue = {"schemaVersion": 1, "events": [
        {k: v for k, v in row.items() if k != "groupTitle"} for row in parcels.values()
    ]}
    from north_america.historical_us_claims import build
    claims = build()
    from storage.political_assets import join_frontiers, split_frontiers
    if check:
        assert join_frontiers(lambda k: json.loads((BUILD/k).read_bytes())) == claims, "Stale frontier claims"
        validate(field, required, parcels)
        assert json.loads(PARCEL_FIELD.read_bytes()) == catalogue, "Stale parcel catalogue"
    else:
        # Only replace our own last verified output. Preserve unrelated events
        # and refuse concurrent or unreviewed changes to any managed row.
        ids = {e["id"] for e in required}
        previous = {e["id"]: e for e in field["events"] if e["id"] in ids or e.get("series") == SERIES}
        if previous and event_digest(previous) != field.get("westwardSha256", PREVIOUS_DIGEST):
            raise ValueError("Existing westward events differ, review before merging")
        if len({e["id"] for e in field["events"]}) != len(field["events"]):
            raise ValueError("Duplicate event ID in the historical field")
        by_id = {e["id"]: e for e in field["events"] if e["id"] not in previous}
        # Add display metadata to the named global records only. Keep
        # each source, date, text and coordinate independently queryable.
        kinds, aliases = marker_metadata()
        for key in by_id.keys() & kinds.keys():
            by_id[key]["kind"] = kinds[key]
            if key in aliases:
                by_id[key]["canonicalId"] = aliases[key]
            else:
                by_id[key].pop("canonicalId", None)
        by_id.update({e["id"]: e for e in required})
        field["westwardSha256"] = event_digest({e["id"]: e for e in required})
        field["events"] = sorted(by_id.values(), key=lambda e: e["date"])
        validate(field, required, parcels)
        if original is not None and FIELD.read_bytes() != original:
            raise RuntimeError("Event field changed during build")
        for name, payload in split_frontiers(claims).items():
            write_json(BUILD/name, payload)
        write_json(PARCEL_FIELD, catalogue)
        write_json(FIELD, field)
    print(f"DATA-046 {len(required)} historical events, {len(field['events'])} total, {len(parcels)} searchable parcels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--fetch-illustrations", action="store_true")
    args = parser.parse_args()
    main(args.check, args.fetch_illustrations)
