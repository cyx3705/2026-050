"""Prepare a native Terrarium elevation window for a high-resolution still render."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.request import urlopen

import numpy as np
from PIL import Image

from storage.field_sources import TERRARIUM


ORIGIN = math.pi * 6378137
TILE_SIZE = 256
ENDPOINT = 'https://s3.amazonaws.com/elevation-tiles-prod/terrarium'


def load_tile(task):
    zoom, x, y = task
    name = f'terrarium-{zoom}-{x}-{y}.png'
    source = TERRARIUM / name
    url = f'{ENDPOINT}/{zoom}/{x}/{y}.png'
    for attempt in range(3):
        try:
            cached = source.is_file()
            if cached:
                data = source.read_bytes()
            else:
                with urlopen(url, timeout=25) as response:
                    data = response.read()
            with Image.open(BytesIO(data)) as image:
                if image.format != 'PNG' or image.size != (TILE_SIZE, TILE_SIZE):
                    raise ValueError(f'Invalid tile dimensions at {url}')
                rgb = np.asarray(image.convert('RGB'), dtype=np.float32)
            if not cached:
                with NamedTemporaryFile(dir=TERRARIUM, prefix=f'{name}.', delete=False) as staging:
                    staging.write(data)
                Path(staging.name).replace(source)
            heights = rgb[..., 0] * 256 + rgb[..., 1] + rgb[..., 2] / 256 - 32768
            return x, y, heights, {'x': x, 'y': y, 'file': name, 'sha256': sha256(data).hexdigest()}
        except OSError:
            if attempt == 2:
                raise
            sleep(attempt + 1)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--bounds', nargs=4, type=float, required=True, metavar=('WEST', 'SOUTH', 'EAST', 'NORTH'))
    parser.add_argument('--zoom', type=int, default=9, choices=range(8, 12))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    west, south, east, north = args.bounds
    if not (-180 <= west < east <= 180 and -85 <= south < north <= 85):
        parser.error('--bounds must be a non-wrapping longitude/latitude extent')
    if args.output.suffix != '.json':
        parser.error('--output must name a JSON descriptor')
    side = 2 ** args.zoom
    west_column = math.floor((west + 180) / 360 * side)
    east_column = math.ceil((east + 180) / 360 * side)
    north_row = math.floor((1 - math.asinh(math.tan(math.radians(north))) / math.pi) / 2 * side)
    south_row = math.ceil((1 - math.asinh(math.tan(math.radians(south))) / math.pi) / 2 * side)
    width, height = (east_column - west_column) * TILE_SIZE, (south_row - north_row) * TILE_SIZE
    if max(width, height) > 8192:
        parser.error('The requested extent spans more than 8192 samples on a side')

    TERRARIUM.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    grid = np.empty((height, width), dtype='<f4')
    tasks = [(args.zoom, x, y) for y in range(north_row, south_row) for x in range(west_column, east_column)]
    records = []
    with ThreadPoolExecutor(max_workers=24) as pool:
        for x, y, heights, record in pool.map(load_tile, tasks):
            col, row = (x - west_column) * TILE_SIZE, (y - north_row) * TILE_SIZE
            grid[row:row + TILE_SIZE, col:col + TILE_SIZE] = heights
            records.append(record)
            if len(records) % 64 == 0:
                print(f'Read {len(records)}/{len(tasks)} Terrarium tiles', flush=True)

    spacing = 2 * ORIGIN / side / TILE_SIZE
    tile_span = spacing * TILE_SIZE
    bounds = [west_column * tile_span - ORIGIN, ORIGIN - south_row * tile_span,
              east_column * tile_span - ORIGIN, ORIGIN - north_row * tile_span]
    digest = sha256(memoryview(grid)).hexdigest()
    payload = args.output.with_name(f'{args.output.stem}-{digest}.f32')
    if not payload.exists():
        with NamedTemporaryFile(dir=payload.parent, prefix=f'{payload.stem}.', delete=False) as staging:
            grid.tofile(staging)
        Path(staging.name).replace(payload)
    descriptor = {
        'version': 1, 'product': 'Mapzen Terrarium', 'zoom': args.zoom, 'crs': 'EPSG:3857',
        'encoding': 'r32-f32le', 'file': payload.name, 'sha256': digest, 'bounds': bounds,
        'width': width, 'height': height, 'spacing': spacing,
        'source': f'{ENDPOINT}/{{z}}/{{x}}/{{y}}.png', 'tiles': records,
        'attribution': 'https://github.com/tilezen/joerd/blob/master/docs/attribution.md',
    }
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=args.output.parent, delete=False) as staging:
        json.dump(descriptor, staging, ensure_ascii=False, separators=(',', ':'))
    Path(staging.name).replace(args.output)
    print(f'{args.output}: {width} x {height}, {spacing:.1f} projected metres per sample', flush=True)


if __name__ == '__main__':
    main()
