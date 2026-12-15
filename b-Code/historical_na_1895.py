"""DATA-029: documented U.S. western land-cession events, 1895–1900.

No source located supplies reliable cession polygons for these four agreements.
The module therefore emits sourced EPSG:4326 Point markers, never inferred areas.
"""
from datetime import date
import hashlib
import json
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler

import shapely as sh
from shapely.geometry import Point, shape

SOURCE_DIRECTORY = Path(__file__).resolve().parent.parent / "b-Data" / "源数据" / "NA-1895"
LOCK_FILE = SOURCE_DIRECTORY / "source-lock.json"
UNTIL = "1901-01-01"

DOCUMENTS = {
    "stat29": "https://www.govinfo.gov/content/pkg/STATUTE-29/pdf/STATUTE-29-Pg321-3.pdf",
    "stat30": "https://www.govinfo.gov/content/pkg/STATUTE-30/pdf/STATUTE-30-Pg62.pdf",
    "stat31": "https://www.govinfo.gov/content/pkg/STATUTE-31/pdf/STATUTE-31-Pg672.pdf",
}

# USGS National Map Gazetteer/GNIS records queried in EPSG:4326. These named
# points locate treaty or affected localities; they are not cession boundaries.
PLACES = {
    # The treaty names the westernmost end of Lower Two Medicine Lake, but that
    # GNIS id is absent from the current service layer. This east-of-divide
    # Upper Two Medicine Lake point is only a regional locator, not that vertex.
    "blackfeet_site": (4, 777945, "Upper Two Medicine Lake"),
    "blackfeet_signing": (0, 802063, "Browning"),
    "belknap_site": (2, 773481, "Little Rocky Mountains"),
    "belknap_signing": (0, 771503, "Fort Belknap Agency"),
    "thermopolis_site": (4, 1794810, "Thermopolis Hot Springs"),
    "thermopolis_signing": (0, 1609092, "Fort Washakie"),
    "fort_hall_site": (0, 396503, "Fort Hall"),
}

STATUTE_SOURCE = {
    "blackfeet": DOCUMENTS["stat29"] + "#page=36",
    "fort_belknap": DOCUMENTS["stat29"] + "#page=36",
    "thermopolis": DOCUMENTS["stat30"] + "#page=32",
    "fort_hall": DOCUMENTS["stat31"] + "#page=1",
}


def _gnis_url(layer, feature_id):
    return (
        "https://carto-wfs.nationalmap.gov/arcgis/rest/services/geonames/"
        f"FeatureServer/{layer}/query?where=gaz_id%3D{feature_id}"
        "&outFields=*&outSR=4326&returnGeometry=true&f=geojson"
    )


def fetch_sources(force=False):
    """Fetch official Acts and GNIS point records into the dedicated archive."""
    if LOCK_FILE.exists() and not force:
        return verify_sources()
    SOURCE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    # The system proxy currently fails TLS handshakes to GovInfo. Direct HTTPS
    # succeeds here; make that behavior explicit instead of silently failing.
    opener = build_opener(ProxyHandler({}))
    manifest = {"documents": {}, "places": {}, "crs": "EPSG:4326",
                "retrieved": date.today().isoformat()}
    resources = {**{key: (url, key + ".pdf") for key, url in DOCUMENTS.items()}}
    for key, (layer, feature_id, _) in PLACES.items():
        resources[key] = (_gnis_url(layer, feature_id), key + ".geojson")
    for key, (url, filename) in resources.items():
        request = Request(url, headers={"User-Agent": "NomosData DATA-029 research/1.0"})
        with opener.open(request, timeout=90) as response:
            raw = response.read()
        if filename.endswith(".geojson"):
            payload = json.loads(raw)
            if payload.get("type") != "FeatureCollection" or len(payload.get("features", [])) != 1:
                raise ValueError(f"USGS GNIS query did not return one feature: {key}")
        (SOURCE_DIRECTORY / filename).write_bytes(raw)
        target = manifest["documents"] if filename.endswith(".pdf") else manifest["places"]
        target[key] = {"url": url, "file": filename, "bytes": len(raw),
                       "sha256": hashlib.sha256(raw).hexdigest()}
    LOCK_FILE.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_sources():
    manifest = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
    if manifest.get("crs") != "EPSG:4326":
        raise ValueError("NA-1895 source lock CRS mismatch")
    for group in ("documents", "places"):
        for key, item in manifest[group].items():
            raw = (SOURCE_DIRECTORY / item["file"]).read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest != item.get("sha256"):
                raise ValueError(f"NA-1895 source SHA-256 mismatch for {key}: {digest}")
            if len(raw) != item.get("bytes"):
                raise ValueError(f"NA-1895 source length mismatch for {key}")
    if set(manifest.get("places", {})) != set(PLACES):
        raise ValueError("NA-1895 GNIS place set mismatch")
    return manifest


def _points():
    points = {}
    for key, (layer, feature_id, expected_name) in PLACES.items():
        path = SOURCE_DIRECTORY / (key + ".geojson")
        payload = json.loads(path.read_text(encoding="utf-8"))
        feature, = payload["features"]
        properties = feature.get("properties", {})
        if properties.get("gaz_id") != feature_id or properties.get("gaz_name") != expected_name:
            raise ValueError(f"Unexpected GNIS feature for {key}: {properties}")
        geometry = shape(feature["geometry"])
        if geometry.geom_type == "MultiPoint":
            # A range/place can have several official map-sheet coordinates.
            # Its centroid is a locator only; it is not used as a boundary.
            geometry = geometry.centroid
        if geometry.geom_type != "Point" or geometry.is_empty or not geometry.is_valid:
            raise ValueError(f"GNIS record is not a valid point for {key}")
        if not (-180 <= geometry.x <= 180 and -90 <= geometry.y <= 90):
            raise ValueError(f"GNIS point outside WGS84 longitude/latitude: {key}")
        points[key] = geometry
    return points


def build(emit):
    """Emit signing-status and effective-date markers for four cession agreements.

    Each provisional-signature row ends on ratification day. The next row marks
    congressional approval, subject to any separate survey/opening conditions.
    """
    verify_sources()
    p = _points()
    rows = [
        ("Blackfeet Agreement 1895 — signed, pending Congress; representative point (not a boundary)",
         "Blackfeet 1895 年协议签署（待国会批准；Browning 代理点，非边界）", p["blackfeet_signing"],
         "1895-09-26", "1896-06-10", "agreement", STATUTE_SOURCE["blackfeet"]),
        ("Blackfeet Agreement 1895 — ratified; Upper Two Medicine Lake locator east of Continental Divide, not a boundary",
         "Blackfeet 1895 年割让经批准（Upper Two Medicine Lake 东侧区域定位点，非条约边界）", p["blackfeet_site"],
         "1896-06-10", UNTIL, "ratification", STATUTE_SOURCE["blackfeet"]),
        ("Fort Belknap Agreement 1895 — signed, pending Congress; representative point (not a boundary)",
         "Fort Belknap 1895 年协议签署（待国会批准；Agency 代理点，非边界）", p["belknap_signing"],
         "1895-10-09", "1896-06-10", "agreement", STATUTE_SOURCE["fort_belknap"]),
        ("Fort Belknap Agreement 1895 — ratified/effective; Little Rocky Mountains locator point, not a boundary",
         "Fort Belknap 1895 年割让经批准（Little Rocky Mountains 定位点，非边界）", p["belknap_site"],
         "1896-06-10", UNTIL, "ratification", STATUTE_SOURCE["fort_belknap"]),
        ("Thermopolis Purchase 1896 — signed, pending Congress; Shoshone Agency point, not a boundary",
         "Thermopolis 1896 年购地协议签署（待国会批准；Fort Washakie 代理点，非边界）", p["thermopolis_signing"],
         "1896-04-21", "1897-06-07", "agreement", STATUTE_SOURCE["thermopolis"]),
        ("Thermopolis Purchase 1896 — Congress ratified; amendment assent condition noted; hot-springs point, not a boundary",
         "Thermopolis 1896 年购地协议获国会批准（部族接受修订条件日期未明；温泉地标点，非边界）", p["thermopolis_site"],
         "1897-06-07", UNTIL, "ratification", STATUTE_SOURCE["thermopolis"]),
        ("Fort Hall Shoshone-Bannock Agreement 1898 — signed, pending Congress; representative point (not a boundary)",
         "Fort Hall 1898 年 Shoshone-Bannock 协议签署（待国会批准；Agency 代理点，非边界）", p["fort_hall_site"],
         "1898-02-05", "1900-06-06", "agreement", STATUTE_SOURCE["fort_hall"]),
        ("Fort Hall Shoshone-Bannock Agreement 1898 — ratified/effective; Fort Hall locator point, not a boundary",
         "Fort Hall 1898 年 Shoshone-Bannock 割让经批准（Fort Hall 定位点，非边界）", p["fort_hall_site"],
         "1900-06-06", UNTIL, "ratification", STATUTE_SOURCE["fort_hall"]),
    ]
    for name, zh, geometry, start, until, kind, source in rows:
        if not ("1895-01-01" <= start < until <= UNTIL):
            raise ValueError((name, start, until))
        emit(name, zh, geometry, start, until, kind, source)
