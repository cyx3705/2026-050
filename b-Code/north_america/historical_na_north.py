"""Northern North America overlays for the 1775–1900 westward-expansion map.

DATA-027.  The caller supplies Web Mercator land masks (CAN, XAK, GRL, SPM,
ORE); this module emits dated, mutually exclusive overlays and leaves source
country geometry untouched.  Colonial labels describe state claims/control,
not Indigenous consent or exclusive occupation.
"""

from functools import cache
import hashlib
import json
from urllib.request import urlopen
import numpy as np
from pathlib import Path
from zipfile import ZipFile

import shapefile
import shapely
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform
from north_america.historical_na_union import state, cut, minus


ADMIN1 = Path("b-Data/源数据/NaturalEarth/5.1.1/ne_10m_admin_1_states_provinces.zip")
WEB_MERCATOR = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True).transform


@cache
def admin1_shapes():
    """Read only the small Canada admin-1 source needed for island/province splits."""
    result = {}
    with ZipFile(ADMIN1) as archive:
        shp_name = next(name for name in archive.namelist() if name.endswith(".shp"))
        base = shp_name[:-4]
        reader = shapefile.Reader(shp=archive.open(shp_name), dbf=archive.open(base + ".dbf"),
                                  shx=archive.open(base + ".shx"), encoding="utf-8")
        for feature in reader.iterShapeRecords():
            row = feature.record
            if row.adm0_a3 == "CAN":
                key = (row.name, row.name_en)
                result[key] = transform(WEB_MERCATOR,
                                        shapely.make_valid(shape(feature.shape.__geo_interface__)))
        reader.close()
    return result


def _named_admin1(*names):
    wanted = {name.casefold() for name in names}
    shapes = [geom for (local, english), geom in admin1_shapes().items()
              if local.casefold() in wanted or english.casefold() in wanted]
    if not shapes:
        raise ValueError(f"Natural Earth Canada admin-1 feature missing: {names}")
    return shapely.union_all(shapes, grid_size=0.25)


NRCAN = Path("b-Data/源数据/NA-Frontiers/canada-1867-nrcan.geojson")
NRCAN_URL = ("https://geoappext.nrcan.gc.ca/arcgis/rest/services/FGP/TE/MapServer/8/query?"
             "where=START_TIME%3C%3D1867%20AND%20END_TIME%3E%3D1867&outFields=PROV_NAME,START_TIME,END_TIME"
             "&returnGeometry=true&outSR=4326&f=geoJSON")
NRCAN_SHA = "5087a497fc34c679ea1bb6859a9071144daf798e9fabedb2d8426852db824fe1"


def canada_1867():
    if NRCAN.exists():
        data = NRCAN.read_bytes()
    else:
        with urlopen(NRCAN_URL, timeout=150) as source:
            data = source.read()
    if hashlib.sha256(data).hexdigest() != NRCAN_SHA:
        raise ValueError("Unexpected NRCan 1867 edition")
    if not NRCAN.exists():
        NRCAN.parent.mkdir(parents=True, exist_ok=True)
        NRCAN.write_bytes(data)
    return {feature["properties"]["PROV_NAME"]: shapely.transform(
                shapely.make_valid(shape(feature["geometry"]), method="structure", keep_collapsed=False),
                WEB_MERCATOR, interleaved=False)
            for feature in json.loads(data)["features"]}


def _valid(geometry):
    return geometry if geometry.is_valid else shapely.make_valid(geometry)


def _emit(emit, polity_id, zh, geometry, start, until):
    if geometry is not None and not geometry.is_empty and geometry.area > 0:
        emit(polity_id, zh, _valid(geometry), start, until)


def build(land, emit):
    """Emit northern overlays, dates inclusive at start and exclusive at until."""
    required = {"CAN", "XAK", "GRL", "SPM", "ORE"}
    missing = required - land.keys()
    if missing:
        raise KeyError(f"Missing northern land masks: {sorted(missing)}")

    # Country and ADM1 archives differ slightly at the Alaska boundary. Give
    # the overlapping sliver to the Alaska polygon so no snapshot double-fills
    # it; modern geometry still does not encode the unresolved pre-1903 claims.
    alaska = _valid(land["XAK"])
    canada = minus(minus(land["CAN"], alaska), land["USA"])
    # Keep the Canadian mainland intact when assigning the Arctic islands.
    # Disconnected pieces are classified by a point on the land, not a latitude cut.
    parts = shapely.get_parts(canada)
    points = shapely.point_on_surface(parts)
    arctic = shapely.get_y(points) >= WEB_MERCATOR(0, 64.5)[1]
    arctic[np.argmax(shapely.area(parts))] = False
    islands = shapely.multipolygons(parts[arctic])
    other = shapely.multipolygons(parts[~arctic])
    # Assign whole coastal islands wherever possible, especially PEI. The
    # 1867 reconstruction supplies the disputed Labrador coast, not the 1927 award.
    pei_zone = _named_admin1("Prince Edward Island").buffer(1500)
    on_pei = shapely.contains(pei_zone, points[~arctic])
    pei = shapely.multipolygons(parts[~arctic][on_pei])
    other = shapely.multipolygons(parts[~arctic][~on_pei])
    historic = canada_1867()
    # Keep whole islands on the native coastline. The Labrador mainland is
    # split at the NRCan line. Offshore islets follow the historical outline.
    remaining_parts = shapely.get_parts(other)
    mainland = remaining_parts[np.argmax(shapely.area(remaining_parts))]
    coast = cut(mainland, historic["Newfoundland"])
    # Use an inland anchor; Mercator distorts the relative areas at high latitudes.
    island, = (g for g in shapely.get_parts(historic["Newfoundland"])
               if shapely.contains_xy(g, *WEB_MERCATOR(-56, 48.7)))
    island_points = shapely.point_on_surface(remaining_parts)
    near = shapely.contains(island.buffer(10000), island_points)
    insular = shapely.multipolygons(remaining_parts[near])
    coast_islands = shapely.contains(historic["Newfoundland"].buffer(2000), island_points) & ~near
    coast_islands[np.argmax(shapely.area(remaining_parts))] = False
    coast = shapely.union_all([coast, shapely.multipolygons(remaining_parts[coast_islands])])
    nfl = shapely.union_all([insular, coast])
    rest = minus(other, nfl)
    bc_mask = _named_admin1("British Columbia")
    bc, east = cut(rest, bc_mask), minus(rest, bc_mask)
    initial = shapely.union_all([historic["Ontario"], historic["Quebec"],
                                 historic["New Brunswick"], historic["Nova Scotia"]])
    # Transfer coastal residuals to Canada, not to the interior trading territory.
    unjoined = shapely.union_all([historic["Rupert's Land"], historic["Northwest Territories"]])
    initial = minus(east, minus(unjoined, initial))
    remainder = minus(east, initial)
    oregon = state("or_country", "1820-01-01")
    western = cut(rest, oregon)
    region = shapely.union_all([land["ORE"], western])
    emit("Pacific Northwest", "西北海岸与内陆（原住民诸族）", region, "1775-01-01", "1818-10-20")
    emit("Oregon Country", "俄勒冈地区（英美共同占用）", region, "1818-10-20", "1846-06-15")
    emit("United States of America", "美国", land["ORE"], "1846-06-15", "1901-01-01")
    emit("British North America", "英属北美", minus(rest, oregon), "1775-01-01", "1846-06-15")
    emit("British North America", "英属北美", rest, "1846-06-15", "1858-08-02")
    emit("British North America", "英属北美", east, "1858-08-02", "1867-07-01")
    emit("Newfoundland", "纽芬兰", insular, "1775-01-01", "1809-03-30")
    emit("British North America", "英属北美", coast, "1775-01-01", "1809-03-30")
    emit("Newfoundland", "纽芬兰", nfl, "1809-03-30", "1901-01-01")
    emit("British Columbia", "英属哥伦比亚", bc, "1858-08-02", "1871-07-20")
    emit("Prince Edward Island", "爱德华王子岛殖民地", pei, "1775-01-01", "1873-07-01")
    emit("Canada", "加拿大", initial, "1867-07-01", "1870-07-15")
    emit("Rupert's Land", "鲁珀特地", cut(remainder, historic["Rupert's Land"]), "1867-07-01", "1870-07-15")
    emit("North-Western Territory", "西北领地（英国）", minus(remainder, historic["Rupert's Land"]),
         "1867-07-01", "1870-07-15")
    emit("Canada", "加拿大", east, "1870-07-15", "1871-07-20")
    emit("Canada", "加拿大", rest, "1871-07-20", "1901-01-01")
    emit("Canada", "加拿大", pei, "1873-07-01", "1901-01-01")
    emit("Arctic Archipelago", "北极群岛（因纽特人居地）", islands, "1775-01-01", "1880-09-01")
    emit("Canada", "加拿大", islands, "1880-09-01", "1901-01-01")

    # Russia's claim was called Russian America. This overlay is conventional
    # cartography; it does not represent the distinct sovereignty and land
    # relationships of Alaska Native nations.
    _emit(emit, "Russian America", "俄属美洲", alaska,
          "1775-01-01", "1867-10-18")
    _emit(emit, "United States of America", "美国", alaska,
          "1867-10-18", "1901-01-01")

    # Denmark-Norway's union ended in 1814, but Greenland remained under the
    # Danish crown. Treat this as a colonial claim/control layer, with Inuit
    # governance and settlement explicitly outside the available geometry.
    _emit(emit, "Danish Greenland", "丹属格陵兰", land["GRL"],
          "1775-01-01", "1901-01-01")

    # French sovereignty was restored in 1763. Britain occupied the islands
    # in 1778–1783 and 1793–1816. The 1802 Treaty of Amiens promised return,
    # but the actual restoration followed the Napoleonic wars.
    spm = land["SPM"]
    _emit(emit, "Saint-Pierre and Miquelon", "圣皮埃尔和密克隆", spm,
          "1775-01-01", "1778-09-01")
    _emit(emit, "British Saint-Pierre and Miquelon", "英占圣皮埃尔和密克隆", spm,
          "1778-09-01", "1783-09-03")
    _emit(emit, "Saint-Pierre and Miquelon", "圣皮埃尔和密克隆", spm,
          "1783-09-03", "1793-01-01")
    _emit(emit, "British Saint-Pierre and Miquelon", "英占圣皮埃尔和密克隆", spm,
          "1793-01-01", "1816-03-20")
    _emit(emit, "Saint-Pierre and Miquelon", "圣皮埃尔和密克隆", spm,
          "1816-03-20", "1901-01-01")
