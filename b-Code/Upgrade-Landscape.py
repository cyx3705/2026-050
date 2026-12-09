"""Build Sentinel-2 landscape grids aligned to the detailed DEM observations."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from landcover import AXIS, AXIS_LOOKUP, mosaic

ROOT = Path(__file__).resolve().parents[1] / 'b-Data' / 'EuropeMediterranean'


def upgrade(region):
    out = ROOT / 'higher-resolution'
    meta = json.loads((out / f'{region}.json').read_text(encoding='utf8'))
    w, h = meta['size']
    x0, y0, x1, y1 = meta['bounds']
    dx, dy = (x1 - x0) / (w - 1), (y1 - y0) / (h - 1)
    edges = x0 - dx / 2, y0 - dy / 2, x1 + dx / 2, y1 + dy / 2

    def filename(row, col):
        suffix = f'4x4-{row}-{col}' if region == 'europe' else '2048'
        return f'sentinel2-2024-{region}-{suffix}.tif'

    classes, sources = mosaic(ROOT / 'original', filename, w, h, edges, 3857)
    hashes = {}
    # Convert categorical observations to the shared continuous axis before
    # reconstruction. The small observation-scale blur removes block edges
    # while retaining the independent categorical grid for class weights.
    landscape = gaussian_filter(AXIS_LOOKUP[classes], sigma=1.35, mode='nearest')
    for name in ('landscape', 'classes'):
        target = out / f'{region}-{name}.grid'
        temp = target.with_suffix('.tmp')
        with temp.open('wb') as stream:
            stream.write(struct.pack('<II4d', w, h, x0, y0, x1, y1))
            for row in range(0, h, 128):
                values = landscape[row:row + 128] if name == 'landscape' else classes[row:row + 128]
                values.astype('<f4', copy=False).tofile(stream)
        with temp.open('rb') as stream:
            hashes[target.name] = hashlib.file_digest(stream, 'sha256').hexdigest()
        temp.replace(target)
    info = dict(region=region, year=2024, crs='EPSG:3857', size=[w, h], bounds=meta['bounds'],
                sampleSpacing=meta['sampleSpacing'], axis=AXIS, sources=sources, generatedHashes=hashes,
                attribution='Impact Observatory, Microsoft, Esri; CC BY 4.0')
    (out / f'{region}-landscape.json').write_text(json.dumps(info, indent=2) + '\n', encoding='utf8')
    print(f'{region}: {w}x{h} from {len(sources)} Sentinel-2 exports', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--region', choices=('europe', 'alps', 'corsica'))
    args = parser.parse_args()
    for selected in [args.region] if args.region else ['europe', 'alps', 'corsica']:
        upgrade(selected)
