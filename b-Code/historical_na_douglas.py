"""Dated point references for the fourteen Vancouver Island (Douglas) treaties.

Points mark approximate geographic anchors described by archival records or the
official D1-D14 map. They are not treaty boundaries or exact signing locations.
"""

from shapely.geometry import Point
from datetime import date, timedelta


ARCHIVE = "https://bcarchives.ca/wp-content/uploads/sites/2/2025/11/fort_victoria_treaties.pdf"
NR_CANADA_MAP = "https://natural-resources.canada.ca/sites/nrcan/files/earthsciences/pdf/treaties_and_comprehensive_land_claims_in_canada_WCAG.pdf"
HISTORIC_TREATY_GIS = "https://data.sac-isc.gc.ca/geomatics/rest/services/Donnees_Ouvertes-Open_Data/Historic_Treaty_E/FeatureServer/0"

# id, display name, Chinese name, approximate WGS84 map anchor, date, archival PDF page.
# D1-D14 labels and names follow the NRCan map inset; individual dates follow BC Archives.
TREATIES = (
    ("D1_Queackar", "Queackar", "奎阿卡尔（Queackar）", -127.49, 50.69, "1851-02-08", 47),
    ("D2_Quakeolth", "Quakeolth", "奎科尔斯（Quakeolth）", -127.49, 50.69, "1851-02-08", 53),
    ("D3_Sarlequun", "Sarlequun", "萨莱昆（Sarlequun）", -123.94, 49.17, "1854-12-23", 60),
    ("D4_North_Saanich", "North Saanich", "北萨尼奇（North Saanich）", -123.42, 48.67, "1852-02-11", 43),
    ("D5_South_Saanich", "South Saanich", "南萨尼奇（South Saanich）", -123.42, 48.57, "1852-02-07", 40),
    ("D6_Chekonein", "Chekonein", "切科内因（Chekonein）", -123.37, 48.43, "1850-04-30", 25),
    ("D7_Chilcowitch", "Chilcowitch", "奇尔科威奇（Chilcowitch）", -123.36, 48.41, "1850-04-30", 18),
    ("D8_Swengwhung", "Swengwhung", "斯温洪（Swengwhung）", -123.36, 48.41, "1850-04-30", 13),
    ("D9_Kosampson", "Kosampson", "科桑普森（Kosampson）", -123.39, 48.49, "1850-04-30", 9),
    ("D10_Kakyaakan", "Kakyaakan", "卡基亚坎（Kakyaakan）", -123.57, 48.39, "1850-05-01", 30),
    ("D11_Chewhaytsum", "Chewhaytsum", "切怀特森（Chewhaytsum）", -123.72, 48.38, "1850-05-01", 34),
    ("D12_Soke", "Soke", "索克（Soke）", -123.72, 48.38, "1850-05-10", 38),
    ("D13_Teechamitsa", "Teechamitsa", "蒂查米察（Teechamitsa）", -123.40, 48.43, "1850-04-29", 6),
    ("D14_Whyomilth", "Whyomilth", "怀奥米尔斯（Whyomilth）", -123.45, 48.43, "1850-04-30", 21),
)


def _page_url(page):
    return f"{ARCHIVE}#page={page}"


def build(emit):
    """Emit archival treaty-site approximations as dated point features."""
    for identifier, name, zh, lon, lat, signed, page in TREATIES:
        # One-day interval records the dated event as a marker; it does not assert
        # that the treaty's legal or Indigenous effects ended the following day.
        event_until = (date.fromisoformat(signed) + timedelta(days=1)).isoformat()
        emit(
            f"Douglas_{identifier}", f"{zh}条约签署地约略位置",
            Point(lon, lat), signed, event_until, "treaty_site", _page_url(page),
        )


if __name__ == "__main__":
    raise SystemExit("Call build(emit) from the historical North America compiler.")
