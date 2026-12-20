#!/usr/bin/env python3
"""Extract compact HydroRIVERS reach IDs, length, and discharge attributes."""
from __future__ import annotations

from project_paths import PROJECT_ROOT
from storage.field_sources import BUILD, require_staging
import argparse
import csv
import gzip
import zipfile
from pathlib import Path

import shapefile

ROOT = PROJECT_ROOT
SOURCE = ROOT / "b-Data/源数据/HydroRIVERS/v1.0/HydroRIVERS_v10_shp.zip"
DEFAULT_OUTPUT = BUILD / "内水场/hydro-rivers.csv.gz"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, help="Optional row limit for a small validation sample")
    args = parser.parse_args()
    args.output = require_staging(args.output)
    if not args.source.is_file():
        raise SystemExit(f"HydroRIVERS source archive not found: {args.source}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.source) as archive:
        member = next(n for n in archive.namelist() if n.startswith("HydroRIVERS_v10_shp/") and n.lower().endswith(".dbf"))
        with archive.open(member) as dbf_stream:
            reader = shapefile.Reader(dbf=dbf_stream)
            fields = [field[0] for field in reader.fields[1:]]
            field_index = {name: fields.index(name) for name in ("HYRIV_ID", "LENGTH_KM", "DIS_AV_CMS")}
            with gzip.open(args.output, "wt", encoding="utf-8", newline="", compresslevel=6) as stream:
                writer = csv.writer(stream)
                writer.writerow(["HYRIV_ID", "LENGTH_KM", "DIS_AV_CMS"])
                row_number = 0
                for row_number, record in enumerate(reader.iterRecords(), 1):
                    writer.writerow([record[field_index[k]] for k in ("HYRIV_ID", "LENGTH_KM", "DIS_AV_CMS")])
                    if row_number % 500000 == 0:
                        print(f"Processed {row_number:,} HydroRIVERS reaches", flush=True)
                    if args.limit is not None and row_number >= args.limit:
                        break
            reader.close()
    print(f"Wrote {row_number:,} reaches to {args.output}")


if __name__ == "__main__":
    main()
