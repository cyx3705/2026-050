"""Cache native global Terrarium z7 source tiles and publish their provenance."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from field_sources import TERRARIUM
from time import sleep
from urllib.request import urlopen

from PIL import Image

DATA = Path(__file__).resolve().parents[1] / 'b-Data'
EUROPE = DATA / 'EuropeMediterranean' / 'original'
OUTPUT = TERRARIUM
URL = 'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/7'
SIDE = 128


def fetch(xy):
    x, y = xy
    name = f'terrarium-7-{x}-{y}.png'
    url = f'{URL}/{x}/{y}.png'
    cached = OUTPUT / name
    for attempt in range(3):
        source = cached if cached.is_file() else EUROPE / name
        try:
            exists = source.is_file()
            if exists:
                data = source.read_bytes()
            else:
                with urlopen(url, timeout=20) as response:
                    data = response.read()
            with Image.open(BytesIO(data)) as image:
                if image.format != 'PNG' or image.size != (256, 256):
                    raise ValueError('Unexpected Terrarium tile')
                image.load()
            if not cached.is_file():
                temp = cached.with_suffix('.tmp')
                temp.write_bytes(data)
                temp.replace(cached)
            return {'file': cached.relative_to(DATA).as_posix(), 'sha256': sha256(data).hexdigest()}
        except (OSError, ValueError) as error:
            if attempt == 2:
                raise RuntimeError(f'{url}: {error}') from error
            sleep(attempt + 1)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = []
    with ThreadPoolExecutor(max_workers=24) as pool:
        for y in range(SIDE):
            records.extend(pool.map(fetch, ((x, y) for x in range(SIDE))))
            if (y + 1) % 8 == 0:
                print(f'z7 source tiles {len(records)}/{SIDE * SIDE}', flush=True)
    manifest = dict(product='Mapzen Terrarium', zoom=7, crs='EPSG:3857',
                    tileSize=256, gridSize=[32768, 32768],
                    sampleSpacing=40075016.68557849 / 32768,
                    sourceURL=URL + '/{x}/{y}.png',
                    attribution='https://github.com/tilezen/joerd/blob/master/docs/attribution.md',
                    tiles=records)
    temp = OUTPUT / 'terrarium-z7.tmp'
    temp.write_text(json.dumps(manifest, separators=(',', ':')) + '\n', encoding='utf8', newline='\n')
    temp.replace(temp.with_suffix('.json'))


if __name__ == '__main__':
    main()
