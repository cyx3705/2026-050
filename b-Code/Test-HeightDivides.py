"""DATA-010 acceptance: provenance, paired basin edges, native heights and display halos."""
import hashlib
import json
from pathlib import Path
from field_sources import TERRARIUM, SHARED_DISPLAY
from raster_tiles import read_tile

import numpy as np
import shapefile
import shapely
from PIL import Image
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[1] / 'b-Data' / '高度场'


def digest(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def check_divides():
    meta = json.loads((ROOT/'global-divides.json').read_bytes())
    assert {s['region'] for s in meta['sources']} == set('af ar as au eu gr na sa si'.split())
    for source in meta['sources']:
        assert digest(ROOT.parent/source['file']) == source['sha256']
    binary = ROOT/'global-divides.bin'
    assert digest(binary) == meta['sha256']
    data = np.memmap(binary,dtype='<f4',mode='r').reshape(-1,6)
    offset = 0
    for tile in sorted(meta['tiles']+meta['overviewTiles'],key=lambda t:t['offset']):
        assert tile['offset'] == offset and tile['count'] > 0
        offset += tile['count']
        assert np.isfinite(data[tile['offset']:offset]).all()
    assert offset == len(data) and meta['overviewTiles']

    # Compare reconstructed EPSG:3857 endpoints with two independent polygon owners.
    source = next(s for s in meta['sources'] if s['region']=='eu')
    with shapefile.Reader(str(ROOT.parent/source['file'])) as reader:
        owners = [shape(s.__geo_interface__).boundary for s in reader.iterShapes(bbox=(9.6,46.6,10.4,47.4))]
    tree = shapely.STRtree(owners)
    matched = 0
    for tile in meta['tiles']:
        w,s,e,n = tile['bounds']
        if e < 9.8 or w > 10.2 or n < 46.8 or s > 47.2:
            continue
        offset = tile['offset']
        xy = data[offset:offset+tile['count'],:4].reshape(-1,2,2) + np.array(tile['origin'])
        xy[:,:,0] = np.degrees(xy[:,:,0]/6378137)
        xy[:,:,1] = np.degrees(np.arctan(np.sinh(xy[:,:,1]/6378137)))
        x,y = xy.mean(axis=1).T
        inside = (x>9.8)&(x<10.2)&(y>46.8)&(y<47.2)
        points = shapely.points(x[inside][::2],y[inside][::2])
        hits = tree.query(points,predicate='dwithin',distance=.000002)
        assert np.all(np.bincount(hits[0],minlength=len(points)) >= 2)
        matched += len(points)
    assert matched > 100
    print(f'{matched} Alpine segment midpoints verified on adjacent source polygons')


def check_height():
    meta = json.loads((ROOT/'field.json').read_bytes())
    assert 'divideSource' not in meta and 'OSM' not in meta['generation']
    assert len(meta['sha256']) == 8192
    for name, expected in meta['sha256'].items():
        row, col = map(int, Path(name).stem.split('-'))
        assert hashlib.sha256(read_tile(ROOT, row, col, 128, 256*256*4)).hexdigest() == expected, name

    def native(row,col):
        lat = 90-(row+.5)*180/16384
        if abs(lat) > 85.05112878:
            return np.nan
        y = np.clip((1-np.arcsinh(np.tan(np.radians(lat)))/np.pi)*16384-.5,0,32767)
        def pixel(iy):
            with Image.open(TERRARIUM/f'terrarium-7-{col//256}-{iy//256}.png') as img:
                r,g,b = img.convert('RGB').getpixel((col%256,iy%256))
            return np.float32(r*256+g+b/256-32768)
        f = np.float32(y-int(y))
        return pixel(int(y))*(1-f)+pixel(min(32767,int(y)+1))*f

    for ty,tx in [(0,0),(63,127),(15,67),(32,0),(32,127),(36,41),(18,94)]:
        tile = np.frombuffer(read_tile(ROOT.parent/SHARED_DISPLAY, ty, tx, 128, 260*260*16, pack_name='display.bin'), '<f4').reshape(260,260,4)[:,:,0]
        field = np.frombuffer(read_tile(ROOT, ty, tx, 128, 256*256*4), '<f4').reshape(256,256)
        assert np.array_equal(tile[2:-2,2:-2],field,equal_nan=True)
        for y,x in [(0,0),(130,130),(259,259)]:
            row = max(0,min(16383,ty*256+y-2))
            col = (tx*256+x-2)%32768
            np.testing.assert_allclose(tile[y,x],native(row,col),rtol=0,atol=.001)
    print('8192 height block hashes and native z7 display samples including halos verified')


if __name__ == '__main__':
    check_divides()
    check_height()
