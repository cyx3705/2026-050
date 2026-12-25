"""Authoritative inputs shared by field rebuilds; paths are relative to this checkout."""
from project_paths import PROJECT_ROOT
from pathlib import Path
import os
import sys
CORE = Path(os.environ.get('NOMOS_CORE_DIR', PROJECT_ROOT.parent / '2026-052-NomosCore'))
sys.path.insert(0, str(CORE / 'b-code-内核' / 'python'))
from nomos_fields import (FieldPath, BuildPath, native_array, read_array, cache,
                          logical_keys, logical_files, POINT_PREFIX)

require_staging = cache.require_staging
DATA = FieldPath(os.environ.get('NOMOS_DATA_DIR') or PROJECT_ROOT / 'b-Data')


def stage_root(data=DATA):
    """NOMOS-STAGE-001. Give each physical input catalog a separate overlay."""
    live = Path(data).resolve()
    folder = cache.workspace(live)
    return BuildPath(folder, stage=folder, live=live)


BUILD = stage_root()


COAST_RINGS = DATA / '边界场/exterior.bin'
INLAND_WATER = BUILD / '内水场'
ARCHIVE = DATA / '源数据'
EUROPE_INPUTS = ARCHIVE / 'Europe' / 'regional-grids'
TERRARIUM = ARCHIVE / 'Terrarium'
HYDROBASINS = ARCHIVE / 'HydroBASINS' / 'v1c'
SENTINEL = ARCHIVE / 'Sentinel-2' / '2024'
CHINA_BOUNDARIES = ARCHIVE / 'China-Boundaries'
GHSL = ARCHIVE / 'GHSL' / 'R2023A' / 'GHS_BUILT_S_E2025_GLOBE_R2023A_4326_30ss_V1_0.zip'
EUROSTAT_GDP = ARCHIVE / 'Eurostat' / 'nama_10r_3gdp' / 'eurostat_nuts3_gdp.json'
CITY_PLACES = ARCHIVE / 'NaturalEarth' / '5.1.2' / 'ne_10m_populated_places_simple.zip'
ADMIN_LINES = ARCHIVE / 'NaturalEarth' / '5.1.0' / 'ne_10m_admin_0_boundary_lines_land.zip'

SHARED_DISPLAY = '共享显示'
RASTER_FIELDS = {'height': '高度场', 'landscape': '景观场', 'river': '内水场', 'economy': '经济场'}
