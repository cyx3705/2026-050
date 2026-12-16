"""Water vector v3 geometry: geographic midpoint buckets and tile-local f32 records."""
import math
from pathlib import Path

import numpy as np

RADIUS = 6378137.0


def midpoint_cells(a, b, step):
    midpoint = (a + b) * 0.5
    lon = np.degrees(midpoint[:, 0] / RADIUS)
    lat = np.degrees(2.0 * np.arctan(np.exp(midpoint[:, 1] / RADIUS)) - math.pi * 0.5)
    cols = np.clip(((lon + 180.0) // step).astype(np.int32), 0, 360 // step - 1)
    rows = np.clip(((lat + 90.0) // step).astype(np.int32), 0, 180 // step - 1)
    return rows, cols


def write_tiled_binaries(out_path: Path, groups: list[tuple[int, dict[tuple[int, int], np.ndarray | list[np.ndarray]]]], x_cols: list[int], y_cols: list[int]):
    all_tiles = []
    tmp = out_path.with_suffix(".tmp")
    with tmp.open("wb") as dst:
        for step, buckets in groups:
            tiles = []
            for key in sorted(buckets.keys()):
                raw_val = buckets.pop(key)
                if isinstance(raw_val, list):
                    if not raw_val:
                        continue
                    geom = np.vstack(raw_val).astype(np.float64, copy=False)
                else:
                    if len(raw_val) == 0:
                        continue
                    geom = np.asarray(raw_val, dtype=np.float64).copy()
                del raw_val
                row, col = key
                west, south = col * step - 180, row * step - 90
                origin = [
                    RADIUS * math.radians(west + step * 0.5),
                    RADIUS * math.asinh(math.tan(math.radians(south + step * 0.5))),
                ]
                bounds = [
                    float(geom[:, x_cols].min()),
                    float(geom[:, y_cols].min()),
                    float(geom[:, x_cols].max()),
                    float(geom[:, y_cols].max()),
                ]
                geom[:, x_cols] -= origin[0]
                geom[:, y_cols] -= origin[1]
                tiles.append({
                    "origin": origin,
                    "bounds": [west, south, west + step, south + step],
                    "mercatorBounds": bounds,
                    "offset": dst.tell() // 24,
                    "count": len(geom),
                })
                dst.write(geom.astype("<f4").tobytes())
                del geom
            all_tiles.append(tiles)
    tmp.replace(out_path)
    return all_tiles
