"""Read cached Sentinel-2 2024 categorical export tiles."""
import hashlib
import io
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

AXIS = {0: .5, 1: .5, 2: 1., 4: .85, 5: .6, 7: .25, 8: 0., 9: .15, 10: .5, 11: .4, 255: .5}
AXIS_LOOKUP = np.full(256, np.nan, dtype=np.float32)
for code, value in AXIS.items():
    AXIS_LOOKUP[code] = value
URL = 'https://ic.imagery1.arcgis.com/arcgis/rest/services/Sentinel2_10m_LandCover/ImageServer/exportImage'


def decode(data, width, height):
    with Image.open(io.BytesIO(data)) as image:
        if image.size != (width, height):
            raise ValueError(f'Unexpected Sentinel-2 image size: {image.size}')
        tags = image.tag_v2
        if tags.get(259) != 1 or 324 not in tags:
            classes = np.asarray(image)
        else:
            tw, th = tags[322], tags[323]
            columns = (width + tw - 1) // tw
            classes = np.zeros((height, width), np.uint8)
            for index, (offset, count) in enumerate(zip(tags[324], tags[325], strict=True)):
                if not offset or not count:
                    continue
                tile = np.frombuffer(data, np.uint8, tw * th, offset).reshape(th, tw)
                y, x = index // columns * th, index % columns * tw
                target = classes[y:y + th, x:x + tw]
                target[:] = tile[:target.shape[0], :target.shape[1]]
    if classes.shape != (height, width) or classes.dtype != np.uint8 or not np.isin(np.unique(classes), list(AXIS)).all():
        raise ValueError('Invalid Sentinel-2 class grid')
    return classes


def mosaic(directory, filename, width, height, edges, crs):
    """Use pixel-edge bounds and stitch exports in north-first order."""
    tile_size = 2048
    xmin, ymin, xmax, ymax = edges
    dx, dy = (xmax - xmin) / width, (ymax - ymin) / height

    def fetch(position):
        y, x = position
        w, h = min(tile_size, width - x), min(tile_size, height - y)
        bbox = xmin + x * dx, ymax - (y + h) * dy, xmin + (x + w) * dx, ymax - y * dy
        path = directory / filename(y // tile_size, x // tile_size)
        params = dict(bbox=','.join(map(str, bbox)), bboxSR=crs, imageSR=crs,
                      size=f'{w},{h}', format='tiff', pixelType='U8', f='image',
                      adjustAspectRatio='false', interpolation='RSP_NearestNeighbor',
                      renderingRule=json.dumps({'rasterFunction': 'None'}),
                      mosaicRule=json.dumps({'mosaicMethod': 'esriMosaicAttribute', 'where': 'Year = 2024'}))
        url = URL + '?' + urllib.parse.urlencode(params)
        for attempt in range(3):
            try:
                if path.exists():
                    data = path.read_bytes()
                    classes = decode(data, w, h)
                else:
                    with urllib.request.urlopen(url, timeout=45) as response:
                        data = response.read()
                    classes = decode(data, w, h)
                    temp = path.with_suffix('.tmp')
                    temp.write_bytes(data)
                    temp.replace(path)
                return y, x, classes, dict(file=f'original/{path.name}', url=url, sha256=hashlib.sha256(data).hexdigest())
            except (OSError, ValueError) as error:
                if attempt == 2:
                    raise RuntimeError(f'Sentinel-2 export failed for {path.name}: {error}') from error
                time.sleep(attempt + 1)

    directory.mkdir(parents=True, exist_ok=True)
    classes = np.empty((height, width), np.uint8)
    sources = []
    positions = [(y, x) for y in range(0, height, tile_size) for x in range(0, width, tile_size)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for y, x, tile, source in pool.map(fetch, positions):
            classes[y:y + tile.shape[0], x:x + tile.shape[1]] = tile
            sources.append(source)
    return classes, sources
