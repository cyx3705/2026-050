"""Authoritative inputs shared by field rebuilds; paths are relative to this checkout."""
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / 'b-Data'
ARCHIVE = DATA / '源数据'
TERRARIUM = ARCHIVE / 'Terrarium'
HYDROBASINS = ARCHIVE / 'HydroBASINS' / 'v1c'
SENTINEL = ARCHIVE / 'Sentinel-2' / '2024'
CHINA_BOUNDARIES = ARCHIVE / 'China-Boundaries'
GHSL = ARCHIVE / 'GHSL' / 'R2023A' / 'GHS_BUILT_S_E2025_GLOBE_R2023A_4326_30ss_V1_0.zip'
EUROSTAT_GDP = ARCHIVE / 'Eurostat' / 'nama_10r_3gdp' / 'eurostat_nuts3_gdp.json'
CITY_PLACES = ARCHIVE / 'NaturalEarth' / '5.1.2' / 'ne_10m_populated_places_simple.zip'
ADMIN_LINES = ARCHIVE / 'NaturalEarth' / '5.1.0' / 'ne_10m_admin_0_boundary_lines_land.zip'

SHARED_DISPLAY = '共享显示'
RASTER_FIELDS = {'height': '高度场', 'landscape': '景观场', 'coast': '水系场', 'economy': '经济场'}
