"""Build tiered minor global cities index (NE 10m remainder + OSM place=city & major towns).

Reads:
- b-Data/城市场/europe-cities.json (existing major Europe cities, kept untouched)
- b-Data/城市场/global-cities.json (existing major Global cities, kept untouched)
- b-Data/源数据/NaturalEarth/5.1.2/ne_10m_populated_places_simple.zip (all 7,342 NE 10m places)
- b-Data/源数据/90g数据暂存/cities-only.osm.pbf (extracted via osmium from planet-261116.osm.pbf)

Writes:
- b-Data/城市场/minor-cities.bin (NMCT v1, sorted globally by priority descending)
- b-Data/城市场/minor-cities.meta.json (source hashes & counts)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
from storage.field_sources import BuildPath, ARCHIVE, CITY_PLACES
import re
import shutil
import struct
import subprocess
import time
import unicodedata
import zipfile

import osmium
import shapefile

from regions.region_index_io import MAX_LAT, RADIUS, ROOT, write_json

DATA = BuildPath(ROOT) / "b-Data"
CITY_DIR = DATA / "城市场"
STAGE_DIR = ARCHIVE / "90g数据暂存"
PLANET_PBF = STAGE_DIR / "planet-261116.osm.pbf"
CITIES_PBF = STAGE_DIR / "cities-only.osm.pbf"
NE_ZIP = CITY_PLACES
EUROPE_JSON = CITY_DIR / "europe-cities.json"
GLOBAL_JSON = CITY_DIR / "global-cities.json"
OUT_BIN = CITY_DIR / "minor-cities.bin"
OUT_META = CITY_DIR / "minor-cities.meta.json"

FLAG_OSM_CITY = 1
FLAG_NE_10M = 2
FLAG_ADMIN_CAP = 4

ADMIN_CAP_VALUES = frozenset({"2", "3", "4", "5", "6", "yes"})
POP_RE = re.compile(r"\d[\d\s,.]*")
NORM_RE = re.compile(r"[^a-z0-9]+")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def run_osmium(paths: list[Path], *args: str | int) -> None:
    if shutil.which("osmium"):
        cmd = ["osmium"]
        files = [str(p) for p in paths]
    else:
        cmd = ["wsl", "-e", "osmium"]
        files = [
            subprocess.check_output(["wsl", "-e", "wslpath", "-a", str(p)], text=True, encoding="utf-8").strip()
            for p in paths
        ]
    resolved = [files[a] if isinstance(a, int) else a for a in args]
    subprocess.run([*cmd, *resolved], check=True)


def stage_cities_pbf(force: bool = False) -> None:
    if CITIES_PBF.is_file() and not force:
        return
    if not PLANET_PBF.is_file():
        raise FileNotFoundError(f"OSM Planet PBF not found: {PLANET_PBF}")
    CITIES_PBF.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"[Stage] Filtering place=city,town from {PLANET_PBF.name} -> {CITIES_PBF.name}...", flush=True)
    run_osmium([PLANET_PBF, CITIES_PBF], "tags-filter", 0, "n/place=city,town", "--overwrite", "-o", 1)
    print(f"[Stage] Done in {time.perf_counter() - t0:.1f}s ({CITIES_PBF.stat().st_size / 1e6:.2f} MB)", flush=True)


def norm_name(s: str) -> str:
    folded = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").lower()
    return NORM_RE.sub("", folded)


def parse_pop(raw: str) -> int:
    if not raw:
        return 0
    m = POP_RE.search(raw)
    if not m:
        return 0
    digits = re.sub(r"\D", "", m.group(0))
    if not digits:
        return 0
    v = int(digits)
    return min(v, 50_000_000)


def load_existing_major_cities() -> list[tuple[float, float, str, int, bool]]:
    majors: list[tuple[float, float, str, int, bool]] = []
    if EUROPE_JSON.is_file():
        data = json.loads(EUROPE_JSON.read_text(encoding="utf-8"))
        for c in data.get("cities", []):
            x = float(c["x"])
            y = float(c["y"])
            lon = math.degrees(x / RADIUS)
            lat = math.degrees(2.0 * math.atan(math.exp(y / RADIUS)) - math.pi * 0.5)
            majors.append((lon, lat, norm_name(str(c.get("name", ""))), int(c.get("population", 0) or 0), bool(c.get("capital"))))
    if GLOBAL_JSON.is_file():
        data = json.loads(GLOBAL_JSON.read_text(encoding="utf-8"))
        for c in data.get("cities", []):
            majors.append((float(c["lon"]), float(c["lat"]), norm_name(str(c.get("name", ""))), int(c.get("pop", 0) or 0), bool(c.get("capital"))))
    return majors


def spatial_near(grid: dict[tuple[int, int], list[tuple[float, float, str, int]]], cell_deg: float,
                 lon: float, lat: float, nname: str, dist_deg: float, same_name_deg: float) -> bool:
    cos_lat = max(0.25, math.cos(math.radians(lat)))
    dlon = max(dist_deg, same_name_deg) / cos_lat
    dlat = max(dist_deg, same_name_deg)
    gx0 = math.floor((lon - dlon) / cell_deg)
    gx1 = math.floor((lon + dlon) / cell_deg)
    gy0 = math.floor((lat - dlat) / cell_deg)
    gy1 = math.floor((lat + dlat) / cell_deg)
    dist2 = dist_deg * dist_deg
    same2 = same_name_deg * same_name_deg
    for gx in range(gx0, gx1 + 1):
        for gy in range(gy0, gy1 + 1):
            for olon, olat, oname, _opop in grid.get((gx, gy), ()):
                dx = (lon - olon) * cos_lat
                dy = lat - olat
                d2 = dx * dx + dy * dy
                if d2 <= dist2:
                    return True
                if nname and oname and (nname == oname) and d2 <= same2:
                    return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force-pbf", action="store_true", help="Re-extract cities-only.osm.pbf from planet PBF")
    args = parser.parse_args()

    t0 = time.perf_counter()
    stage_cities_pbf(force=args.force_pbf)

    majors = load_existing_major_cities()
    major_grid: dict[tuple[int, int], list[tuple[float, float, str, int]]] = defaultdict(list)
    big_major_grid: dict[tuple[int, int], list[tuple[float, float, str, int]]] = defaultdict(list)
    CELL_DEG = 0.25
    for lon, lat, nn, pop, cap in majors:
        key = (math.floor(lon / CELL_DEG), math.floor(lat / CELL_DEG))
        major_grid[key].append((lon, lat, nn, pop))
        if cap or pop >= 400_000:
            big_major_grid[key].append((lon, lat, nn, pop))

    candidates: list[tuple[float, float, float, int, int, str, str]] = []

    # 1. All NE 10m populated places not already in majors
    with zipfile.ZipFile(NE_ZIP) as z:
        stem = "ne_10m_populated_places_simple"
        reader = shapefile.Reader(
            shp=io.BytesIO(z.read(stem + ".shp")),
            dbf=io.BytesIO(z.read(stem + ".dbf")),
            encoding="utf-8",
        )
        ne_total = 0
        for row in reader.iterShapeRecords():
            rec = {k.lower(): v for k, v in row.record.as_dict().items()}
            lon, lat = float(row.shape.points[0][0]), float(row.shape.points[0][1])
            if not (-180.0 <= lon <= 180.0 and -MAX_LAT <= lat <= MAX_LAT):
                continue
            name = str(rec.get("name") or rec.get("nameascii") or "").strip()
            if not name:
                continue
            ne_total += 1
            nn = norm_name(name)
            if spatial_near(major_grid, CELL_DEG, lon, lat, nn, 0.06, 0.20):
                continue
            pop = max(0, int(round(float(rec.get("pop_max") or 0))))
            fcla = str(rec.get("featurecla") or "")
            if fcla in ("Scientific station", "Meteorological Station") and pop <= 100:
                continue
            flags = FLAG_NE_10M | (FLAG_ADMIN_CAP if "capital" in fcla.lower() else 0)
            score = 120.0 + (20.0 if (flags & FLAG_ADMIN_CAP) else 0.0) + min(45.0, math.log10(max(pop, 1000)) * 6.5)
            candidates.append((score, lon, lat, pop, flags, name, nn))

    # 2. OSM place=city and major place=town (+ sparse cell fill for rural regions)
    sparse_pool: dict[tuple[int, int], list[tuple[float, float, float, int, int, str, str]]] = defaultdict(list)
    osm_city_cnt = 0
    osm_town_primary = 0

    class CityHandler(osmium.SimpleHandler):
        def node(self, n):
            nonlocal osm_city_cnt, osm_town_primary
            if not n.location.valid():
                return
            lon = n.location.lon
            lat = n.location.lat
            if not (-180.0 <= lon <= 180.0 and -MAX_LAT <= lat <= MAX_LAT):
                return
            tg = n.tags
            place = tg.get("place")
            if place not in ("city", "town"):
                return
            raw_name = (tg.get("name:en") or tg.get("int_name") or tg.get("name") or "").strip()
            if not raw_name:
                return
            name = " ".join(raw_name.split())
            name_bytes = name.encode("utf-8")
            if len(name_bytes) == 0 or len(name_bytes) > 96:
                return
            nn = norm_name(name)
            pop = parse_pop(tg.get("population", ""))
            cap = tg.get("capital", "")
            has_admin_cap = cap in ADMIN_CAP_VALUES
            is_city = place == "city"

            if spatial_near(major_grid, CELL_DEG, lon, lat, nn, 0.065 if is_city else 0.09, 0.22):
                return
            if not is_city and cap in ("7", "8", "9", "10"):
                if spatial_near(big_major_grid, CELL_DEG, lon, lat, nn, 0.16, 0.24):
                    return

            flags = (FLAG_OSM_CITY if is_city else 0) | (FLAG_ADMIN_CAP if has_admin_cap else 0)
            has_en = ("name:en" in tg or "int_name" in tg)
            score = (
                (55.0 if is_city else 0.0)
                + (24.0 if has_admin_cap else 0.0)
                + (14.0 if pop > 0 else 0.0)
                + (6.0 if has_en else 0.0)
                + min(45.0, math.log10(max(pop, 1000)) * 6.5)
            )
            item = (score, lon, lat, pop, flags, name, nn)
            if is_city:
                osm_city_cnt += 1
                candidates.append(item)
            elif pop >= 15000 or has_admin_cap:
                osm_town_primary += 1
                candidates.append(item)
            else:
                cos_lat = max(0.25, math.cos(math.radians(lat)))
                cell = (math.floor(lon * cos_lat / 0.65), math.floor(lat / 0.65))
                sparse_pool[cell].append(item)

    pbf_bytes = CITIES_PBF.read_bytes()
    handler = CityHandler()
    with osmium.io.Reader(osmium.io.FileBuffer(pbf_bytes, "pbf")) as rd:
        osmium.apply(rd, handler)

    # Sort primary candidates by descending importance and deduplicate
    candidates.sort(key=lambda r: (-r[0], -r[3], r[5]))
    accepted_grid: dict[tuple[int, int], list[tuple[float, float, str, int]]] = defaultdict(list)
    minor_rows: list[tuple[float, float, float, int, int, str]] = []

    for score, lon, lat, pop, flags, name, nn in candidates:
        min_deg = 0.045 if (flags & (FLAG_NE_10M | FLAG_OSM_CITY)) else 0.06
        if spatial_near(accepted_grid, CELL_DEG, lon, lat, nn, min_deg, 0.18):
            continue
        key = (math.floor(lon / CELL_DEG), math.floor(lat / CELL_DEG))
        accepted_grid[key].append((lon, lat, nn, pop))
        minor_rows.append((score, lon, lat, pop, flags, name))

    # Sparse fill for rural regions with no primary city nearby
    sparse_added = 0
    for cell, items in sparse_pool.items():
        items.sort(key=lambda r: (-r[0], -r[3], r[5]))
        best = items[0]
        score, lon, lat, pop, flags, name, nn = best
        if spatial_near(major_grid, CELL_DEG, lon, lat, nn, 0.45, 0.45):
            continue
        if spatial_near(accepted_grid, CELL_DEG, lon, lat, nn, 0.45, 0.45):
            continue
        key = (math.floor(lon / CELL_DEG), math.floor(lat / CELL_DEG))
        accepted_grid[key].append((lon, lat, nn, pop))
        minor_rows.append((score, lon, lat, pop, flags, name))
        sparse_added += 1

    # Re-sort final minor_rows globally descending so index = rank priority
    minor_rows.sort(key=lambda r: (-r[0], -r[3], r[5]))

    OUT_BIN.parent.mkdir(parents=True, exist_ok=True)
    tmp_bin = OUT_BIN.with_suffix(".bin.tmp")
    with tmp_bin.open("wb") as f:
        f.write(struct.pack("<4sII", b"NMCT", 1, len(minor_rows)))
        for _score, lon, lat, pop, flags, name in minor_rows:
            nb = name.encode("utf-8")
            f.write(struct.pack("<ffIBB", float(lon), float(lat), int(pop), int(flags), len(nb)))
            f.write(nb)
    tmp_bin.replace(OUT_BIN)

    meta = {
        "schemaVersion": 1,
        "format": "NMCT-v1",
        "majorUntouched": len(majors),
        "neTotal": ne_total,
        "osmCities": osm_city_cnt,
        "osmTownsPrimary": osm_town_primary,
        "osmTownsSparseAdded": sparse_added,
        "minorCount": len(minor_rows),
        "minorBinBytes": OUT_BIN.stat().st_size,
        "sources": {
            "ne10m": NE_ZIP.name,
            "osmCitiesPbf": CITIES_PBF.name,
            "osmCitiesSha256": sha256_file(CITIES_PBF),
        },
    }
    write_json(OUT_META, meta)
    print(
        f"Built minor-cities.bin: {len(minor_rows)} minor cities "
        f"({OUT_BIN.stat().st_size / 1e3:.1f} KB, sparse={sparse_added}) "
        f"in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
