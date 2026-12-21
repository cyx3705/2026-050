"""DATA-053 edge tests and DATA-DISPLAY-001 comparison with independent source windows."""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import unittest

import numpy as np

from contextlib import closing
from storage.field_store import chunks, reader, stored
from storage.compile_display import GLOBAL
from storage.field_store import DATA, GRID

WIDTH, HEIGHT, TILE = GRID['width'], GRID['height'], GRID['tile']
HALO, STEP = 2, 16


# Independent numerical references used only on small validation windows.
def bordered(rows, halo=HALO):
    """One band of lookahead. Clamp latitude, wrap longitude including the four corners."""
    it = iter(rows)
    current = next(it)
    top = np.repeat(current[:1], halo, axis=0)
    while current is not None:
        following = next(it, None)
        bottom = following[:halo] if following is not None else np.repeat(current[-1:], halo, axis=0)
        band = np.concatenate((top, current, bottom))
        yield np.concatenate((band[:, -halo:], band, band[:, :halo]), axis=1)
        top, current = current[-halo:].copy(), following


def reduce_overview(band, step=STEP):
    # Keep the original Float32 reduction order, including the Terrarium polar mask.
    h, w, channels = band.shape
    result = np.empty((h//step, w//step, channels), "<f4")
    for i in range(channels):
        cells = band[:, :, i].reshape(h//step, step, w//step, step)
        if i == 0:
            count = np.isfinite(cells).sum(axis=(1, 3))
            result[:, :, i] = np.divide(np.nansum(cells, axis=(1, 3)), count,
                                        out=np.full(count.shape, np.nan, np.float32), where=count > 0)
        else:
            if i == 3:
                cells = np.nan_to_num(cells, nan=0.)
            result[:, :, i] = cells.mean(axis=(1, 3), dtype=np.float32)
    return result


class DisplayCacheTests(unittest.TestCase):
    def test_wrap_and_poles(self):
        grid = np.arange(12*8*5, dtype="<u4").reshape(12, 8, 5)
        grid[4, 7, 0] = 0x7fc00001
        grid[0, 0, 1] = 0x80000000
        for y, band in enumerate(bordered(np.split(grid.view("<f4"), 3))):
            rows = np.arange(y*4-2, y*4+6).clip(0, 11)
            cols = np.arange(-2, 10) % 8
            np.testing.assert_array_equal(band.view("<u4"), grid[np.ix_(rows, cols)])

    def test_overview(self):
        data = np.arange(4*6*5, dtype="<f4").reshape(4, 6, 5)
        data[:2, :2, 0] = np.nan
        data[0, 2, 0] = np.nan
        data[0, 0, 3] = np.nan
        result = reduce_overview(data, step=2)
        self.assertEqual(result[0, 0, 3], np.nansum(data[:2, :2, 3])/4)
        self.assertTrue(np.isnan(result[0, 0, 0]))
        self.assertEqual(result[0, 1, 0], np.nanmean(data[:2, 2:4, 0]))
        for i in range(1, 5):
            self.assertEqual(result[1, 1, i], data[2:, 2:4, i].mean())

    def test_gdp_source_amounts_at_seam_and_high_latitude(self):
        from terrain.build_economy import fractions, GRID, pixel_areas
        step = GRID['step']
        x = fractions(-step/4, step/2, 1, False)
        self.assertEqual(x[-1, 0], .5)
        self.assertEqual(x[0, 0], .5)
        y = fractions(15+step*.25, step*.5, 10, True)
        np.testing.assert_allclose(np.asarray(y.sum(axis=0)), 1.)
        amounts = np.arange(10.) * 12345.
        area = pixel_areas()
        density = y.dot(amounts) / area
        self.assertAlmostEqual(density @ area, amounts.sum())

    def test_coast_index_matches_active_exterior(self):
        from storage.compile_display import COAST, EXTERIOR, check_manifest, display_revision, validate_files
        with closing(reader(DATA)) as db:
            inputs, key, folder = display_revision(db, COAST)
            self.assertEqual(inputs, {EXTERIOR: stored(db, EXTERIOR)})
            manifest = check_manifest(folder, inputs)
            validate_files(COAST, folder, manifest['files'], key)
            with self.assertRaises(ValueError):
                validate_files(COAST, folder, manifest['files'], '0'*64)
            size, = db.execute('SELECT size FROM objects WHERE hash=?', (key,)).fetchone()
            rings, = struct.unpack('<I', b''.join(chunks(db, DATA, key, end=4, layer='边界场')))
            with (folder/'index.bin').open('rb') as stream:
                header = json.loads(stream.read(4096).split(b'\0', 1)[0])
            self.assertEqual(4+20*rings+16*header['metrics']['sourceEdges'], size)

    def test_global_source_geometry(self):
        from storage.compile_display import EXTERIOR, sources
        with closing(reader(DATA)) as db:
            inputs = sources(db, 'global')
            self.assertEqual(inputs[EXTERIOR], stored(db, '边界场/exterior.bin'))
            self.assertNotIn('边界场/tiles.bin', inputs)


def request(compute, root, operation, **params):
    raw = json.dumps(dict(version=1, id=1, operation=operation, params=params, payloadBytes=0),
                     separators=(",", ":")).encode()
    result = subprocess.run([compute, root], input=struct.pack("<I", len(raw))+raw,
                            stdout=subprocess.PIPE, check=True, timeout=60,
                            env=dict(os.environ, NOMOS_CPP_THREADS="8")).stdout
    size, = struct.unpack_from("<I", result)
    header = json.loads(result[4:4+size])
    body = result[4+size:]
    if header["outcome"] or header["payloadBytes"] != len(body):
        raise RuntimeError((operation, header, body[:120]))
    return body


def compare_windows(compute):
    from unittest.mock import patch
    for forbidden in ('relative', 'C:/invalid-cache'):
        with patch.dict(os.environ, NOMOS_GRID_CACHE=forbidden):
            try:
                request(compute, DATA, 'field.catalog')
            except RuntimeError as exc:
                if 'F:' not in str(exc):
                    raise
            else:
                raise AssertionError('Native cache drive gate failed')
    catalog = json.loads(request(compute, DATA, "field.catalog"))
    count = 0
    with closing(reader(DATA)) as db:
        for level in range(catalog['overviewLevel'] + 1):
            step = 1 << level
            cols, rows = WIDTH//step, HEIGHT//step
            for x, y in [(-2, -2), (cols-17, rows-30), (TILE-9, TILE-3),
                         (cols//2-16, rows//2-16), (int(cols*.84), int(rows*.33)),
                         (int(cols*.24), int(rows*.29))]:
                raw = request(compute, DATA, "field.window", revision=catalog['revision'],
                              level=str(level), x=str(x), y=str(y), w='32', h='32',
                              fields='height,landscape,coast,economy', layout='planar')
                actual = np.frombuffer(raw, '<f4').reshape(4,32,32)
                # Independent validation only. Reconstruct these small windows
                # from source floats without reading the compiled tile files.
                delta = np.arange(32*step)
                xx = (x*step+delta) % WIDTH
                yy = (y+delta//step).clip(0,rows-1)*step+delta%step
                for c, layer in enumerate(GLOBAL[:4]):
                    if layer=='边界场':
                        # GPU distance is derived from vectors, with no source tile grid.
                        if not np.isfinite(actual[c]).all():
                            raise AssertionError('Invalid exterior distance')
                        continue
                    key = stored(db, layer+'/tiles.bin')
                    stride = 1
                    pixels = np.empty((len(yy), len(xx)), '<f4')
                    for ty in np.unique(yy//TILE):
                        for tx in np.unique(xx//TILE):
                            n = TILE*TILE*stride*4
                            start = int(ty*128+tx)*n
                            buf = b''.join(chunks(db, DATA, key, start, start+n, layer=layer))
                            tile = np.frombuffer(buf, '<f4').reshape(TILE,TILE,stride)
                            a, b = yy//TILE==ty, xx//TILE==tx
                            pixels[np.ix_(a,b)] = tile[np.ix_(yy[a]%TILE, xx[b]%TILE)][:,:,0]
                    if level==4:
                        expected = reduce_overview(np.broadcast_to(pixels[:,:,None], (*pixels.shape,4)))[:,:,c]
                    else:
                        cells = pixels.reshape(32,step,32,step)
                        total = np.nansum(cells, axis=(1,3), dtype=np.float64)
                        valid = np.full_like(total,step*step) if c==3 else np.isfinite(cells).sum(axis=(1,3))
                        expected = np.divide(total, valid, where=valid>0,
                                             out=np.full(total.shape,np.nan if c==0 else 0.)).astype('<f4')
                    np.testing.assert_array_equal(actual[c],expected,err_msg=str((level,x,y,layer)))
                count += 1
    print('Verified',count,'planar windows against original fields')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compute", type=Path)
    args = parser.parse_args()
    tests = unittest.defaultTestLoader.loadTestsFromTestCase(DisplayCacheTests)
    if not unittest.TextTestRunner().run(tests).wasSuccessful():
        raise SystemExit(1)
    if args.compute:
        compare_windows(args.compute.resolve())
