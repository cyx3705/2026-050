"""Build Sentinel-2 landscape grids aligned to the detailed DEM observations."""
import hashlib
import json
import struct
from pathlib import Path

from scipy.ndimage import gaussian_filter

from terrain.landcover import AXIS, AXIS_LOOKUP, mosaic

from storage.field_sources import DATA, EUROPE_INPUTS, SENTINEL
from terrain.europe_grid import CENTRES, SIDE, SPACING


def main():
    EUROPE_INPUTS.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = CENTRES
    dx = (x1 - x0) / (SIDE - 1)
    dy = (y1 - y0) / (SIDE - 1)
    edges = x0 - dx / 2, y0 - dy / 2, x1 + dx / 2, y1 + dy / 2
    classes, sources = mosaic(SENTINEL, lambda y, x: f'sentinel2-2024-europe-4x4-{y}-{x}.tif',
                              SIDE, SIDE, edges, 3857)
    for source in sources:
        source['file'] = (SENTINEL / Path(source['file']).name).relative_to(DATA).as_posix()
    landscape = gaussian_filter(AXIS_LOOKUP[classes], sigma=1.35, mode='nearest')
    target = EUROPE_INPUTS / 'europe-landscape.grid'
    temp = target.with_suffix('.tmp')
    with temp.open('wb') as stream:
        stream.write(struct.pack('<II4d', SIDE, SIDE, *CENTRES))
        landscape.astype('<f4', copy=False).tofile(stream)
    with temp.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    temp.replace(target)
    info = dict(region='europe', year=2024, crs='EPSG:3857', size=[SIDE, SIDE], bounds=CENTRES,
                sampleSpacing=SPACING, axis=AXIS, sources=sources, generatedHashes={target.name: digest},
                attribution='Impact Observatory, Microsoft, Esri; CC BY 4.0')
    target.with_suffix('.json').write_text(json.dumps(info, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
