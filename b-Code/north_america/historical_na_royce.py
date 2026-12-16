"""DATA-028. Preserve Royce map numbers and every dated schedule reference.

USFS supplies the cartography and schedule. Crosswalk to Saunt's dated
classification, without treating every date on the same tract as a cession.
"""
from project_paths import PROJECT_ROOT
from collections import defaultdict
from datetime import date, timedelta
from hashlib import sha256
from io import BytesIO
import json
from storage.field_sources import BuildPath
from urllib.request import Request, urlopen
from zipfile import ZipFile

import shapefile
from shapely.geometry import shape

DATA = BuildPath(PROJECT_ROOT) / "b-Data"
CACHE = DATA / "源数据/NA-Royce"
FOREST = "https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_TribalCessionLands_01/MapServer/0"
ARCHIVE = "https://data.fs.usda.gov/geodata/edw/edw_resources/shp/S_USA.TRIBALCEDEDLANDS.zip"
SAUNT = "https://services2.arcgis.com/PYn6bWCjT6bhw1z3/arcgis/rest/services/IoA/FeatureServer"
IOA = "https://www.arcgis.com/home/item.html?id=8a57987eba544771b2da66a39039daf9"
SCHEDULE = "https://www.loc.gov/item/13023487/"
FIELDS = ",".join("edw.s_usa.BdyPol_TribalCededLandsTable." + key for key in [
    "cessnum", "schdtrb", *[f"cessdate{i}" for i in range(1, 6)],
    *[f"date{i}link_royce_schedule" for i in range(1, 6)], "mapurl1"])
PARTS = [
    "14e226e56f7764473746d11e72ebe31bb887a1158b2a33ecf9ebf1f4fd1a13bf",
    "ffda83198c2cbcdffc9cd8a203ddf9da06177784e1905de6a8b541dda398008c",
    "9770616604a12e6de452a414311959f9058f8b9bee062e31cc172ce4628716ed",
    "03f0153717a47957b921791a8a9611c08cd1b56a121790d6b5124d3d75be2c60",
    "379cb1864bcaee9435219e923e16fbcf1eddf74e12bbc5cb5016761f5c37011d",
    "4cb8646ee1586fd865f01b2d64db72869f46f96a1da7a62611f2515d87ed3bc7",
    "7a428c84ac3e5264ba28908d516077791cd7e12f3650663f13dde48fd00f1e28",
    "ed8237840b54de46b97866d1ed73cc8102fe8562a323051fbbff4e6c5fc84986",
    "58a9e59445dfc90d5580dfbd5ff36315a8c7c26a3fab9f11c99a8deed1fdbb7a",
]
SOURCES = {
    "original.zip": (ARCHIVE, "4169fad4084433dbcc06fab184cd6811eb6aba830034016e307d06c0a81fb3a0"),
    "saunt.json": (SAUNT + "/0/query?where=1%3D1&outFields=OBJECTID,CessionID,Cession_Date,Nation_Correct,Cession_Reservation,StartDate,EndDate,CreationDate,joinid,LinkRoyce&orderByFields=OBJECTID&returnGeometry=false&f=json",
                   "db2774b9f611bd7578b603a5910c84fb43c75275951eb6c675e707f6322435e0"),
    "extra.json": (SAUNT + "/0/query?where=CessionID%20IN%20(128,129,130,65,3991,47,4201,543,690)&outFields=OBJECTID,CessionID,joinid&orderByFields=OBJECTID&outSR=4326&geometryPrecision=5&f=geojson",
                   "937d6ff368c6b42bbbf4ee179a02d06931e847608f4d04aed2710832b2067ab9"),
}
for offset, digest in enumerate(PARTS):
    url = (f"{FOREST}/query?where=1%3D1&outFields={FIELDS}&resultOffset={offset*80}"
           "&resultRecordCount=80&returnGeometry=false&f=json")
    SOURCES[f"attrs{offset*80}"] = (url, digest)


def read(name, staging=None):
    url, expected = SOURCES[name]
    target = CACHE / name
    if target.is_file():
        data = target.read_bytes()
    elif staging is not None:
        data = (staging / name).read_bytes()
    else:
        with urlopen(Request(url, headers={"User-Agent": "Nomos historical cartography/1"}), timeout=180) as src:
            data = src.read()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Source changed, review the new edition: {name}")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as out:
            out.write(data)
    return data


def day(milliseconds):
    return (date(1970, 1, 1) + timedelta(days=milliseconds // 86400000)).isoformat()


def schedule():
    records = {}
    for i in range(len(PARTS)):
        for feature in json.loads(read(f"attrs{i*80}"))["features"]:
            fields = {key.split(".")[-1]: val for key, val in feature["attributes"].items()}
            number = fields["cessnum"]
            if not number:
                continue
            if number in records:
                raise ValueError(f"Duplicate schedule number {number}")
            records[number] = fields
    if len(records) != 717:
        raise ValueError("Incomplete Royce schedule")
    return records


def outlines():
    with ZipFile(BytesIO(read("original.zip"))) as archive:
        files = {k: BytesIO(archive.read("S_USA.TRIBALCEDEDLANDS." + k)) for k in ("dbf", "shp", "shx")}
    # NAD83 and WGS84 agree to much better than this atlas's digitising accuracy.
    with shapefile.Reader(**files) as source:
        for item in source.iterShapeRecords():
            if item.record.CESSNUM:  # One unnamed Arizona polygon has no schedule key.
                yield item.record.CESSNUM, shape(item.shape.__geo_interface__)


KINDS = {"Cession": "cession", "Reservation": "reserve",
         "Reservation (never ratified by Congress)": "unratified"}
SUFFIX = {781: "78a", 1501: "150a", 5401: "540a", 6581: "658a"}
# Cross-source disagreements. Prefer the schedule for a matching page and
# instrument. Keep other references unclassified when the act is ambiguous.
REVIEWED = {
    "259c": "1842-03-17", "260c": "1842-03-17", "328r": "1854-05-30",
    "565r": "1874-04-15", "590c": "1876-04-10",
}


# The Senate rejected the entire group of eighteen treaties, not only the
# proposed reservations that Saunt marks as "never ratified".
CA_UNRATIFIED = "https://www.archives.gov/research/native-americans/rolls/california-judgment-rolls"
CALIFORNIA = {str(i) for i in range(273, 311)} - {"289", "292", "300"}
SIOUX_ACT = "https://www.govinfo.gov/app/details/STATUTE-19/STATUTE-19-Pg254"


def annotate(number, events):
    if number in CALIFORNIA:
        for event in events.values():
            assert event["date"][:4] in {"1851", "1852"}
            event["proposal"] = event["kind"]
            event["kind"] = "unratified"
            event["sources"].append(CA_UNRATIFIED)
    elif number in {"632", "599"}:
        event = next(iter(events.values()))
        event.update(until="1890-02-10", note="1889 年分割法之后，1890 年 2 月 10 日公告开放部分土地")
        event["sources"].append("https://www.nps.gov/parkhistory/online_books/badl/hrs/chap5.pdf#page=16")
    elif number == "699":
        event = events["1889-03-02"]
        event.update(note="此为分割法日期。剩余土地的开放公告另见 1890 年 2 月 10 日")
        events["1890-02-10"] = dict(
            date="1890-02-10", slots=[], kind="opening",
            sources=["https://www.nps.gov/parkhistory/online_books/badl/hrs/chap5.pdf#page=16"],
            note="哈里森公告开放部分土地，不重复计入割让",
        )
    elif number == "300":
        # Article V names a geographical range. Do not retain this as a
        # permanent reservation in the 1900 frame.
        events["1851-09-17"].update(kind="record", note="拉勒米堡条约界定范围，详见条约分区")
    elif number == "96a":
        event = events["1818-09-25"]
        event.update(kind="cession", note="伊利诺伊各族于爱德华兹维尔确认与扩展此前的割让，部分范围重叠")
        event["sources"].append("https://digitreaties.org/treaties/treaty/163545480/")
    elif number == "544":
        event = events["1873-03-03"]
        event.update(kind="statute", note="圆谷保留地调整。法令将镇区分界线以南部分转为公地，图示为原表关联地块")
        event["sources"].append("https://www.govinfo.gov/content/pkg/STATUTE-17/pdf/STATUTE-17-Pg633.pdf#page=2")
    elif number in {"597", "598"}:
        event = events["1876-09-26"]
        event.update(kind="agreement", until="1877-02-28", note="协议未满足 1868 年条约规定的同意条件")
        event["sources"].append(SIOUX_ACT)
        events["1877-02-28"] = dict(
            date="1877-02-28", slots=[], kind="taking",
            sources=[SIOUX_ACT, "https://www.law.cornell.edu/supremecourt/text/448/371"],
            note="美国国会通过法案强制取得土地。包括黑山在内的协议涉及保留地和保留地外不同权利",
        )


def combine():
    index = schedule()
    areas = dict(outlines())
    if set(index) != set(areas):
        raise ValueError("Unmatched USFS shapes")
    extra = json.loads(read("extra.json"))["features"]
    for f in extra:
        if f["properties"]["joinid"].endswith("rd"):
            continue
        number = str(f["properties"]["CessionID"])
        if number in areas:
            raise ValueError("Duplicate supplemental area")
        areas[number] = shape(f["geometry"])
    actions = defaultdict(dict)
    for row in json.loads(read("saunt.json"))["features"]:
        s = row["attributes"]
        kind = KINDS.get(s["Cession_Reservation"])
        if not kind:
            continue  # Never backdate contemporary or future reservations.
        key = s["CessionID"]
        num = SUFFIX.get(key, str(key))
        if num not in areas:
            raise ValueError(f"Missing historical shape for {num}")
        if s["joinid"] == "178cd":
            continue  # Second reference to 178, not another entire conveyance.
        event = day(s["Cession_Date"])
        if kind in actions[num]:
            raise ValueError(f"Duplicate action {num} {kind}")
        actions[num][kind] = (event, s)
    for number, geom in areas.items():
        fields = index.get(number, {})
        events = {}
        for i in range(1, 6):
            stamp = fields.get(f"cessdate{i}")
            if stamp is None:
                continue
            when = day(stamp)
            entry = events.setdefault(when, dict(date=when, kind="record", slots=[], sources=[]))
            entry["slots"].append(i)
            link = fields[f"date{i}link_royce_schedule"]
            if link and link not in entry["sources"]:
                entry["sources"].append(link)
        people = fields.get("schdtrb")
        for kind, (when, saunt) in actions[number].items():
            chosen = when
            if when not in events and fields:
                matches = [a for a, r in events.items() if saunt["LinkRoyce"] in r["sources"]]
                chosen = REVIEWED.get(saunt["joinid"])
                if not chosen and len(matches) == 1 and number not in {"2", "292"}:
                    chosen = matches[0]
                if not chosen:
                    # The archive dates remain selectable. Do not equate two
                    # different instruments just because they share a number.
                    chosen = when
            row = events.setdefault(chosen, dict(date=chosen, kind="record", slots=[], sources=[]))
            row.update(kind=kind, nation=saunt["Nation_Correct"], ioa=saunt["joinid"])
            if chosen != when:
                row["variant"] = when
            elif fields and not row["slots"]:
                row["differentSchedule"] = True
            if saunt["LinkRoyce"] and saunt["LinkRoyce"] not in row["sources"]:
                row["sources"].append(saunt["LinkRoyce"])
            if kind == "reserve" and day(saunt["EndDate"]) != "1893-12-31":
                row["until"] = day(saunt["EndDate"])
            if not people:
                people = saunt["Nation_Correct"]
        annotate(number, events)
        for row in events.values():
            if not row["sources"]:
                row["sources"].append(SCHEDULE if row["slots"] else IOA)
        if not people or not events:
            raise ValueError(f"No schedule for {number}")
        yield dict(id=("R" if fields else "S") + number, name=people, kind="us",
                   source=fields.get("mapurl1") or IOA, events=sorted(events.values(), key=lambda e:e["date"])), geom
