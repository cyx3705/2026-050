"""Compile pure way-level OSM administrative boundaries from a Geofabrik PBF into region indexes."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import time

import osmium
from shapely.geometry import LineString

from regions.region_index_io import (
    PERIMETER_LEVELS,
    bin_segment,
    project_lonlat,
    update_perimeters_partial,
    update_region_field_partial,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pbf", type=Path)
    parser.add_argument("--iso", required=True)
    parser.add_argument("--prov-level", type=int, default=6)
    parser.add_argument("--county-level", type=int, default=8)
    args = parser.parse_args()

    t0 = time.perf_counter()
    target_iso = args.iso.upper()
    valid_levels = {2, args.prov_level, args.county_level}
    way_levels = defaultdict(set)

    class RelHandler(osmium.SimpleHandler):
        def relation(self, r):
            tags = r.tags
            if tags.get("boundary") != "administrative" or not tags.get("admin_level", "").isdigit():
                return
            lvl = int(tags["admin_level"])
            if lvl not in valid_levels:
                return
            for m in r.members:
                if m.type == "w":
                    way_levels[m.ref].add(lvl)

    RelHandler().apply_file(str(args.pbf))

    way_lines = {}

    class WayHandler(osmium.SimpleHandler):
        def way(self, w):
            if w.id not in way_levels:
                return
            tags = w.tags
            if tags.get("maritime") == "yes" or tags.get("natural") == "coastline":
                return
            coords = [project_lonlat(n.lon, n.lat) for n in w.nodes if n.location.valid()]
            if len(coords) >= 2:
                way_lines[w.id] = LineString(coords)

    WayHandler().apply_file(str(args.pbf), locations=True)
    t1 = time.perf_counter()

    perim_bins, region_bins = defaultdict(list), defaultdict(list)
    tier_counts = {0: 0, 1: 0, 2: 0}
    for wid, line in way_lines.items():
        lvls = way_levels[wid]
        tier = 0 if 2 in lvls else (1 if args.prov_level in lvls else 2)
        tier_counts[tier] += 1
        for lod, tol in enumerate(PERIMETER_LEVELS):
            if (tier > 0 and lod >= 3) or (tier == 2 and lod >= 2):
                continue
            geom = line if tol == 0 else line.simplify(tol, preserve_topology=False)
            coords = list(geom.coords)
            target = perim_bins if tier == 0 else region_bins
            for a, b in zip(coords, coords[1:]):
                bin_segment(target, (target_iso, tier, False, lod), a, b)

    with args.pbf.open("rb") as f:
        pbf_sha = hashlib.file_digest(f, "sha256").hexdigest()
    source_meta = {"source": "OpenStreetMap (Geofabrik)", "file": args.pbf.name, "sha256": pbf_sha, "ways": len(way_lines)}

    p_count, p_name = update_perimeters_partial({target_iso}, perim_bins, {target_iso: source_meta})
    r_count, r_name = update_region_field_partial({target_iso}, region_bins, {target_iso: False}, {target_iso: source_meta})
    t2 = time.perf_counter()
    print(f"OSM {target_iso}: parsed {len(way_lines)} ways in {t1 - t0:.2f}s (tiers={tier_counts})")
    print(f"Updated {p_name} ({p_count} chunks) & {r_name} ({r_count} chunks) in {t2 - t1:.2f}s")


if __name__ == "__main__":
    main()
