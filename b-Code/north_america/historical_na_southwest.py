"""Dated Mexican and southwestern US outlines for the North America atlas.

The Newberry atlas provides the state/territory geometry after the US acquired
the region. Before that, its outlines are claims-based approximations and do
not describe Indigenous sovereignty or effective control.
"""

from project_paths import PROJECT_ROOT
from datetime import date
from functools import cache
import hashlib
from io import BytesIO
from pathlib import Path
import zipfile

import shapefile
import shapely
from pyproj import Transformer
from shapely.geometry import box, shape
from shapely.ops import transform

from history.historical_hre import polygonal


ARCHIVE = PROJECT_ROOT / "b-Data/源数据/Newberry-AHCB/2011/US_AtlasHCB_StateTerr_Gen001.zip"
ARCHIVE_SHA256 = "d70a70307bc2dbd30145e35144d1643e5976f8f658b1ae545cbffcf6d9006b4d"
SOURCE_URL = "https://publications.newberry.org/ahcb/pages/United_States.html"
USA = "United States of America"
USA_ZH = "美国"
MEXICO = "Mexico"
MEXICO_ZH = "墨西哥"
TEXAS = "Republic of Texas"
TEXAS_ZH = "德克萨斯共和国"
NEW_SPAIN = "Viceroyalty of New Spain"
NEW_SPAIN_ZH = "新西班牙总督辖区"
FIRST_EMPIRE = "First Mexican Empire"
FIRST_EMPIRE_ZH = "墨西哥第一帝国"
FEDERAL_REPUBLIC = "United Mexican States (First Federal Republic)"
FEDERAL_REPUBLIC_ZH = "墨西哥合众国（第一联邦共和国）"
CENTRALIST = "Centralist Republic of Mexico"
CENTRALIST_ZH = "墨西哥中央集权共和国"
SECOND_REPUBLIC = "Second Federal Republic of Mexico"
SECOND_REPUBLIC_ZH = "墨西哥第二联邦共和国"
SECOND_EMPIRE = "Second Mexican Empire"
SECOND_EMPIRE_ZH = "墨西哥第二帝国"

# Event dates use the legal transfer/ratification date where a treaty states it.
BEGIN = date(1775, 1, 1)
INDEPENDENCE = date(1821, 9, 28)  # Mexico's declaration and independence consummation
FIRST_EMPIRE_START = date(1822, 5, 19)
EMPIRE_END = date(1823, 3, 19)
FEDERAL_START = date(1824, 10, 4)
CENTRALIST_START = date(1835, 10, 23)
SECOND_FEDERAL_START = date(1846, 8, 22)
TEXAS_INDEPENDENCE = date(1836, 3, 2)
TEXAS_ANNEXATION = date(1845, 12, 29)
CESSION_TRANSFER = date(1848, 5, 30)  # ratifications exchanged
GADSDEN_TRANSFER = date(1854, 6, 30)  # ratifications exchanged
SECOND_EMPIRE_START = date(1864, 4, 10)
RESTORATION = date(1867, 6, 19)
END = date(1901, 1, 1)

REMIT_IDS = {"tx_republic", "mx_cession", "gd_purchase"}
_PROJECT = Transformer.from_crs("EPSG:4269", "EPSG:3857", always_xy=True).transform


@cache
def _atlas_rows(archive_path):
    archive = Path(archive_path)
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != ARCHIVE_SHA256:
        raise ValueError(f"Unexpected Newberry atlas checksum: {archive}")
    with zipfile.ZipFile(archive) as package:
        prefix = "US_AtlasHCB_StateTerr_Gen001/US_HistStateTerr_Gen001_Shapefile/US_HistStateTerr_Gen001."
        reader = shapefile.Reader(
            shp=BytesIO(package.read(prefix + "shp")),
            shx=BytesIO(package.read(prefix + "shx")),
            dbf=BytesIO(package.read(prefix + "dbf")),
            encoding_errors="replace",
        )
        rows = []
        for entry in reader.iterShapeRecords():
            record = entry.record
            if record.ID not in REMIT_IDS:
                continue
            geometry = polygonal(shapely.make_valid(shape(entry.shape.__geo_interface__)))
            geometry = polygonal(transform(_PROJECT, geometry))
            rows.append((record.ID, record.START_DATE, record.END_DATE, geometry))
        reader.close()
    return tuple(rows)


def _valid_land(land, code):
    if code not in land or land[code] is None or land[code].is_empty:
        raise ValueError(f"Missing {code} land geometry")
    return polygonal(shapely.make_valid(land[code]))


def _clip(geometry, land_geometry):
    return polygonal(shapely.make_valid(geometry.intersection(land_geometry)))


def _feature_union(feature_id):
    """Union dated versions of one Newberry outline into its full land claim."""
    return _united([geometry for found_id, _, _, geometry in _atlas_rows(str(ARCHIVE))
                    if found_id == feature_id])


def _united(parts):
    nonempty = [part for part in parts if part is not None and not part.is_empty]
    return polygonal(shapely.union_all(nonempty)) if nonempty else shapely.GeometryCollection()


@cache
def _atlas_footprint(archive_path):
    # These three outlines bound the Mexican-origin land in the contiguous US:
    # the Republic's Texas claim, 1848 cession, and separately negotiated south.
    geometries = [geom for feature_id, _, _, geom in _atlas_rows(archive_path)
                  if feature_id in REMIT_IDS]
    return _united(geometries)


def footprint(land):
    """Return the Newberry remit plus coastal/border residuals, in EPSG:3857."""
    usa = _valid_land(land, "USA")
    windows = [(-130, 20, -115, 41.99), (-115, 20, -101, 31.65), (-101, 20, -94, 29.8)]
    residual_scope = _united([transform(_PROJECT, box(*bounds)) for bounds in windows])
    return _united([_clip(_atlas_footprint(str(ARCHIVE)), usa), _clip(residual_scope, usa)])


def _record_dates(day):
    if day < INDEPENDENCE:
        return NEW_SPAIN, NEW_SPAIN_ZH
    if day < FIRST_EMPIRE_START:
        return "Provisional Government of Mexico", "墨西哥临时政府"
    if day < EMPIRE_END:
        return FIRST_EMPIRE, FIRST_EMPIRE_ZH
    if day < FEDERAL_START:
        return "Provisional Government of Mexico", "墨西哥临时政府"
    if day < CENTRALIST_START:
        return FEDERAL_REPUBLIC, FEDERAL_REPUBLIC_ZH
    if day < SECOND_FEDERAL_START:
        return CENTRALIST, CENTRALIST_ZH
    if SECOND_EMPIRE_START <= day < RESTORATION:
        return SECOND_EMPIRE, SECOND_EMPIRE_ZH
    return SECOND_REPUBLIC, SECOND_REPUBLIC_ZH


def build(land, emit):
    """Emit exclusive Mexican / US southwest cuts for 1775-1900 (end exclusive)."""
    usa_land = _valid_land(land, "USA")
    mexico_land = _valid_land(land, "MEX")
    remit = footprint(land)
    texas_coast = transform(_PROJECT, box(-101, 20, -94, 29.8))
    texas_outline = _clip(_united([_feature_union("tx_republic"), texas_coast]), remit)
    gadsden = _clip(_feature_union("gd_purchase"), remit)
    dates = sorted({BEGIN, INDEPENDENCE, FIRST_EMPIRE_START, EMPIRE_END, FEDERAL_START,
                    CENTRALIST_START, SECOND_FEDERAL_START,
                    TEXAS_INDEPENDENCE, TEXAS_ANNEXATION, CESSION_TRANSFER,
                    GADSDEN_TRANSFER, SECOND_EMPIRE_START, RESTORATION, END})

    # Mexico's present-day footprint is stable through these regimes; the source
    # archive does not supply a comparable historical Mexican national coastline.
    for start, until in zip(dates, dates[1:]):
        if start >= END:
            continue
        polity, zh = _record_dates(start)
        southwest_mexico = remit
        us_area = shapely.GeometryCollection()
        if TEXAS_INDEPENDENCE <= start < TEXAS_ANNEXATION:
            southwest_mexico = _clip(remit.difference(texas_outline), remit)
            if not texas_outline.is_empty:
                emit(TEXAS, TEXAS_ZH, texas_outline, start.isoformat(), until.isoformat())
        elif start >= TEXAS_ANNEXATION:
            if start < CESSION_TRANSFER:
                us_area = texas_outline
            elif start < GADSDEN_TRANSFER:
                us_area = _clip(remit.difference(gadsden), remit)
            else:
                us_area = remit
            southwest_mexico = _clip(remit.difference(us_area), remit)

        emit(polity, zh, _united([mexico_land, southwest_mexico]), start.isoformat(), until.isoformat())
        if not us_area.is_empty:
            emit(USA, USA_ZH, us_area, start.isoformat(), until.isoformat())


if __name__ == "__main__":
    raise SystemExit("This module is called by the historical region compiler.")
