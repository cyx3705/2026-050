"""Read-only regional scan of historical gaps in Nomos."""

import argparse
from contextlib import redirect_stdout
from datetime import date
import importlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import historical_gaps as gaps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-year", type=int, default=gaps.FIRST.year)
    parser.add_argument("--to-year", type=int, default=gaps.UNTIL.year)
    parser.add_argument("--bounds", type=float, nargs=4, metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    parser.add_argument("--min-area-km2", type=float, default=0.01)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.from_year <= args.to_year <= 2000 or args.to_year - args.from_year >= 150:
        parser.error("Use a date range of at most 150 years in 1–2000")
    if not 0.001 <= args.min_area_km2 <= 100000 or not 1 <= args.limit <= 100:
        parser.error("Minimum gap area or result limit out of range")
    if args.bounds:
        west, south, east, north = args.bounds
        if not (-180 <= west < east <= 180 and -85 <= south < north <= 85
                and east - west <= 24 and north - south <= 20):
            parser.error("Bounds must form a WGS84 window no larger than 24° × 20°")
    scope = gaps.window(*args.bounds) if args.bounds else gaps.lonlat_polygon(gaps.BALKANS)
    first = date(args.from_year, 1, 1)
    until = gaps.UNTIL if args.to_year == gaps.UNTIL.year and not args.bounds else date(args.to_year + 1, 1, 1)
    atlas_builder = importlib.import_module("Prepare-HistoricalRegions")
    with redirect_stdout(sys.stderr):
        land, water_sha = gaps.prepare_land(scope, atlas_builder.load_tiled_coast_land,
                                             atlas_builder.clip_to_tiled_land, atlas_builder.COAST_BIN.parent,
                                             balkan=args.bounds is None)
    manifest = json.loads(atlas_builder.OUT_JSON.read_bytes())
    binary = atlas_builder.OUT_JSON.with_name(manifest["binFile"])
    with binary.open("rb") as stream:
        report = gaps.scan(gaps.AtlasWindow(manifest, stream, scope), land, first, until, args.min_area_km2, args.limit)
    print(json.dumps({**report, "region": "window" if args.bounds else "balkans", "bounds": args.bounds,
                      "atlasSha256": manifest["binSha256"], "inlandWaterSha256": water_sha}, ensure_ascii=True))


if __name__ == "__main__":
    main()
