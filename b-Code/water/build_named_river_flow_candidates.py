#!/usr/bin/env python3
"""Match named river centerlines to nearby HydroRIVERS reach flow samples.

The output is a candidate evidence layer. It does not rewrite named-rivers.geojson
or assert that a nearby modeled reach is the named river's main stem.
"""
from __future__ import annotations

from project_paths import PROJECT_ROOT
import argparse
import csv
import json
import math
import shutil
import struct
import tempfile
import zipfile
from pathlib import Path
from storage.field_sources import BuildPath

import numpy as np
import shapefile
from shapely.geometry import Point, shape as make_geometry
from shapely.ops import nearest_points
from shapely import box as boxes
from shapely.strtree import STRtree

ROOT = PROJECT_ROOT
SOURCE = BuildPath(ROOT) / "b-Data/源数据/HydroRIVERS/v1.0/HydroRIVERS_v10_shp.zip"
NAMED = BuildPath(ROOT) / "b-Data/水系场/named-rivers.geojson"
OUT_POINTS = BuildPath(ROOT) / "b-Data/水系场/named-river-flow-candidates.geojson"
OUT_SUMMARY = BuildPath(ROOT) / "b-Data/水系场/named-river-flow-summary.csv"


def sample_line(coords, spacing_m):
    """Return (lon, lat) points at near-uniform geodesic spacing."""
    if not coords:
        return []
    result = [tuple(coords[0][:2])]
    carry = 0.0
    for start, end in zip(coords, coords[1:]):
        lon1, lat1 = start[:2]
        lon2, lat2 = end[:2]
        dy = (lat2 - lat1) * 111195.0
        dx = (lon2 - lon1) * 111195.0 * math.cos(math.radians((lat1 + lat2) / 2))
        length = math.hypot(dx, dy)
        if length == 0:
            continue
        d = spacing_m - carry
        while d < length:
            f = d / length
            result.append((lon1 + (lon2 - lon1) * f, lat1 + (lat2 - lat1) * f))
            d += spacing_m
        carry = max(0.0, length - (d - spacing_m))
    if result[-1] != tuple(coords[-1][:2]):
        result.append(tuple(coords[-1][:2]))
    return result


def feature_samples(feature, spacing_m):
    geometry = feature["geometry"]
    if geometry["type"] == "LineString":
        lines = [geometry["coordinates"]]
    elif geometry["type"] == "MultiLineString":
        lines = geometry["coordinates"]
    else:
        return []
    samples = []
    sample_index = 0
    for line in lines:
        points = sample_line(line, spacing_m)
        samples.extend((lon, lat, sample_index + i) for i, (lon, lat) in enumerate(points))
        sample_index += len(points) + 1  # leave a gap between disconnected line parts
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--named", type=Path, default=NAMED)
    parser.add_argument("--output-points", type=Path, default=OUT_POINTS)
    parser.add_argument("--output-summary", type=Path, default=OUT_SUMMARY)
    parser.add_argument("--spacing-km", type=float, default=5.0)
    parser.add_argument("--max-distance-km", type=float, default=3.0)
    args = parser.parse_args()
    if args.spacing_km <= 0:
        parser.error("--spacing-km must be greater than zero")
    if args.max_distance_km <= 0:
        parser.error("--max-distance-km must be greater than zero")
    named_doc = json.loads(args.named.read_text(encoding="utf-8-sig"))
    named_features = named_doc["features"]
    sample_rows = []
    for feature_index, feature in enumerate(named_features):
        props = feature.get("properties", {})
        river_id = str(props.get("river_id") or "")
        if not river_id or props.get("is_lake_centerline") is True:
            continue
        for lon, lat, sample_index in feature_samples(feature, args.spacing_km * 1000):
            source_feature_id = str(props.get("source_feature_id") or props.get("source_id") or "")
            sample_rows.append({"feature_index": feature_index, "sample_index": sample_index, "river_id": river_id, "source_feature_id": source_feature_id, "name": str(props.get("name") or ""), "lon": lon, "lat": lat, "geometry": Point(lon, lat), "best": None})
    tree = STRtree([row["geometry"] for row in sample_rows])
    print(f"Prepared {len(sample_rows):,} samples across {len(named_features):,} named features", flush=True)
    args.output_points.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="nomos-hydrorivers-match-") as directory:
        temp = Path(directory)
        with zipfile.ZipFile(args.source) as archive:
            prefix = "HydroRIVERS_v10_shp/"
            for suffix in (".shp", ".shx", ".dbf"):
                member = next(n for n in archive.namelist() if n.startswith(prefix) and n.lower().endswith(suffix))
                with archive.open(member) as source, (temp / ("rivers" + suffix)).open("wb") as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
        shp_path = temp / "rivers.shp"
        shx_path = temp / "rivers.shx"
        reader = shapefile.Reader(str(shp_path))
        fields = [field[0] for field in reader.fields[1:]]
        field_index = {key: fields.index(key) for key in ("HYRIV_ID", "LENGTH_KM", "DIS_AV_CMS")}
        max_m = args.max_distance_km * 1000
        shx_size = shx_path.stat().st_size
        reach_count = (shx_size - 100) // 8
        shx = np.memmap(shx_path, mode="r", dtype=">i4", offset=100, shape=(reach_count, 2))
        offsets = shx[:, 0].astype(np.int64) * 2
        shp = np.memmap(shp_path, mode="r", dtype=np.uint8)
        block_size = 50_000
        for start in range(0, reach_count, block_size):
            stop = min(reach_count, start + block_size)
            block_offsets = offsets[start:stop]
            bboxes = np.empty((stop - start, 4), dtype=np.float64)
            for local_index, offset in enumerate(block_offsets):
                # Shapefile record headers are big endian, geometry coordinates are little endian.
                bboxes[local_index] = struct.unpack_from("<4d", shp, int(offset) + 12)
            center_lat = (bboxes[:, 1] + bboxes[:, 3]) * 0.5
            lat_radius = max_m / 111195.0
            lon_radius = np.minimum(180.0, max_m / (111195.0 * np.maximum(0.02, np.cos(np.radians(center_lat)))))
            valid = np.isfinite(bboxes).all(axis=1) & (bboxes[:, 0] <= bboxes[:, 2]) & (bboxes[:, 1] <= bboxes[:, 3])
            valid_local = np.flatnonzero(valid)
            query_boxes = boxes(bboxes[valid, 0] - lon_radius[valid], bboxes[valid, 1] - lat_radius, bboxes[valid, 2] + lon_radius[valid], bboxes[valid, 3] + lat_radius)
            pairs = tree.query(query_boxes)
            if pairs.size:
                order = np.argsort(pairs[0], kind="stable")
                sorted_boxes = pairs[0][order]
                sorted_samples = pairs[1][order]
                group_starts = np.r_[0, np.flatnonzero(np.diff(sorted_boxes)) + 1]
                group_ends = np.r_[group_starts[1:], len(sorted_boxes)]
                for group_start, group_end in zip(group_starts, group_ends):
                    local_index = valid_local[int(sorted_boxes[group_start])]
                    reach_id = start + int(local_index)
                    geom = make_geometry(reader.shape(reach_id).__geo_interface__)
                    record = reader.record(reach_id)
                    for index in sorted_samples[group_start:group_end]:
                        sample = sample_rows[int(index)]
                        on_reach, on_sample = nearest_points(geom, sample["geometry"])
                        dx = (on_reach.x - on_sample.x) * 111195.0 * max(0.02, math.cos(math.radians(sample["lat"])))
                        dy = (on_reach.y - on_sample.y) * 111195.0
                        distance_m = math.hypot(dx, dy)
                        if distance_m > max_m:
                            continue
                        if sample["best"] is None or distance_m < sample["best"]["distance_m"]:
                            sample["best"] = {"HYRIV_ID": int(record[field_index["HYRIV_ID"]]), "length_km": float(record[field_index["LENGTH_KM"]]), "flow_cms": float(record[field_index["DIS_AV_CMS"]]), "distance_m": distance_m}
            scanned = stop
            if scanned % 50000 == 0 or scanned == reach_count:
                print(f"Indexed {scanned:,}/{reach_count:,} HydroRIVERS reach bounds", flush=True)
        reader.close()
        del offsets, shx, shp

    points = []
    summary = {}
    for row in sample_rows:
        key = (row["river_id"], row["source_feature_id"])
        item = summary.setdefault(key, {"river_id": row["river_id"], "source_feature_id": row["source_feature_id"], "name": row["name"], "samples": 0, "hits": 0, "distances": [], "flows": [], "lengths": [], "reach_ids": set()})
        item["samples"] += 1
        best = row["best"]
        if best is None:
            continue
        item["hits"] += 1
        item["distances"].append(best["distance_m"])
        item["flows"].append(best["flow_cms"])
        item["lengths"].append(best["length_km"])
        item["reach_ids"].add(best["HYRIV_ID"])
        points.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [row["lon"], row["lat"]]}, "properties": {"river_id": row["river_id"], "source_feature_id": row["source_feature_id"], "name": row["name"], "sample_index": row["sample_index"], **best, "distance_m": round(best["distance_m"], 1)}})
    args.output_points.write_text(json.dumps({"type": "FeatureCollection", "source": "HydroRIVERS v1.0; HydroSHEDS, Lehner & Grill (2013), https://doi.org/10.1002/hyp.9740; candidates sampled from named line geometry. DIS_AV_CMS is a modeled long-term average discharge estimate in m³/s, not a local gauge observation.", "features": points}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    with args.output_summary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["river_id", "source_feature_id", "name", "sample_count", "matched_sample_count", "match_fraction", "unique_hyriv_count", "median_distance_m", "max_distance_m", "mean_flow_cms", "median_flow_cms", "max_flow_cms", "confidence", "accepted"])
        writer.writeheader()
        for item in summary.values():
            hits = item["hits"]
            flows = sorted(item["flows"])
            distances = sorted(item["distances"])
            median_flow = flows[len(flows) // 2] if flows else ""
            median_distance = distances[len(distances) // 2] if distances else ""
            fraction = hits / item["samples"] if item["samples"] else 0
            confidence = "high" if hits >= 3 and fraction >= 0.85 and median_distance != "" and median_distance <= 250 else "medium" if hits >= 3 and fraction >= 0.5 and median_distance != "" and median_distance <= 1000 else "low"
            # Keep all automated matches reviewable candidates; proximity alone
            # cannot establish a river's named main stem or a country's boundary.
            writer.writerow({"river_id": item["river_id"], "source_feature_id": item["source_feature_id"], "name": item["name"], "sample_count": item["samples"], "matched_sample_count": hits, "match_fraction": round(fraction, 4), "unique_hyriv_count": len(item["reach_ids"]), "median_distance_m": round(median_distance, 1) if median_distance != "" else "", "max_distance_m": round(max(distances), 1) if distances else "", "mean_flow_cms": round(sum(item["flows"]) / hits, 4) if hits else "", "median_flow_cms": round(median_flow, 4) if median_flow != "" else "", "max_flow_cms": round(max(item["flows"]), 4) if hits else "", "confidence": confidence, "accepted": "false"})
    print(f"Wrote {len(points):,} matched samples across {len(summary):,} named lines")


if __name__ == "__main__":
    main()
