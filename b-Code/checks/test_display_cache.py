"""DATA-053. Grid edge tests and optional end-to-end comparison using the existing map kernel."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from storage.field_sources import SHARED_DISPLAY
from storage.display_cache import DATA, WIDTH, HEIGHT, TILE, HALO, bordered, cache_directory, reduce_overview, sources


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

    def test_cache_location(self):
        with self.assertRaises(ValueError):
            cache_directory(Path("local-cache"))
        if os.name == "nt":
            with self.assertRaises(ValueError):
                cache_directory(Path("C:/local-cache"))


def request(compute, root, operation, **params):
    raw = json.dumps(dict(version=1, id=1, operation=operation, params=params, payloadBytes=0),
                     separators=(",", ":")).encode()
    result = subprocess.run([compute, root], input=struct.pack("<I", len(raw))+raw,
                            stdout=subprocess.PIPE, check=True, timeout=60,
                            env=dict(os.environ, NOMOS_GRID_CACHE="", NOMOS_CPP_THREADS="8")).stdout
    size, = struct.unpack_from("<I", result)
    header = json.loads(result[4:4+size])
    body = result[4+size:]
    if header["outcome"] or header["payloadBytes"] != len(body):
        raise RuntimeError((operation, header, body[:120]))
    return body


def hot_cache(compute, cache):
    """Exercise all transitions without restarting the reader or altering the real cache."""
    identity = sources(DATA)[1]
    folder = cache_directory(cache)
    with TemporaryDirectory(dir=folder) as tmp:
        root = Path(tmp)
        env = dict(os.environ, NOMOS_GRID_CACHE=str(root), NOMOS_CPP_THREADS="8")
        with subprocess.Popen([compute, DATA], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as proc:
            def query(op, **params):
                raw = json.dumps(dict(version=1, id=1, operation=op, params=params, payloadBytes=0),
                                 separators=(",", ":")).encode()
                proc.stdin.write(struct.pack("<I", len(raw))+raw)
                proc.stdin.flush()
                size, = struct.unpack("<I", proc.stdout.read(4))
                head = json.loads(proc.stdout.read(size))
                body = proc.stdout.read(head["payloadBytes"])
                if head["outcome"] or len(body) != head["payloadBytes"]:
                    raise ValueError((head, body[:120]))
                return body

            rev = json.loads(query("field.catalog"))["revision"]

            def sample(col):
                return query("field.window", revision=rev, fields="landscape", level="0",
                             x=str(col*TILE), y="0", w="4", h="4")

            original = folder / identity / SHARED_DISPLAY
            if query("field.overview") != (original / "overview.bin").read_bytes():
                raise ValueError("Native overview reconstruction differs")
            edge = TILE + 2*HALO
            with (original / "display.bin").open("rb") as stream:
                tiles = np.frombuffer(stream.read(6*edge*edge*16), "<f4").reshape(6, edge, edge, 4)
            raw = [t[2:6, 2:6, 1].tobytes() for t in tiles]
            # Distinct values in this isolated fixture identify positive cache hits.
            marker = np.full((edge, edge, 4), 0.125, "<f4").tobytes()
            hit = np.full((4, 4), 0.125, "<f4").tobytes()
            if hit in raw or sample(0) != raw[0]:
                raise ValueError("Cold native tile failed")
            test = cache_directory(root) / identity / SHARED_DISPLAY
            test.mkdir(parents=True)
            manifest = bytes.fromhex(identity)+bytes(32)+sha256(marker).digest()*6
            (test / "blocks.sha256").write_bytes(manifest)
            (test / "display.bin").write_bytes(marker*2 + bytes(len(marker)) + marker*3)
            if sample(1) != hit or sample(2) != raw[2]:
                raise ValueError("Hot cache pickup or corrupt-block fallback failed")
            (test / "display.bin").unlink()
            if sample(3) != raw[3]:
                raise ValueError("Cache removal fallback failed")
            (test / "display.bin").write_bytes(marker*6)
            if sample(4) != hit:
                raise ValueError("Cache recovery failed")
            (test / "blocks.sha256").write_bytes(bytes(32)+manifest[32:])
            if sample(5) != raw[5]:
                raise ValueError("Stale source identifier accepted")
        print("Hot cache transitions and full uncached overview passed")


def compare_windows(compute, cache):
    roots = [DATA, cache_directory(cache)/sources(DATA)[1]]
    catalogs = [json.loads(request(compute, r, "field.catalog")) for r in roots]
    revisions = [c.pop("revision") for c in catalogs]
    if catalogs[0] != catalogs[1]:
        raise ValueError("Catalog mismatch")
    count = 0
    for level in range(catalogs[0]["overviewLevel"] + 1):
        w, h = WIDTH >> level, HEIGHT >> level
        edge = TILE + 2*HALO
        for x, y in [(-HALO, -HALO), (w-17, h-edge+HALO), (TILE-9, TILE-3),
                     (w//2-130, h//2-130), (int(w*0.84)-130, int(h*0.33)-130),
                     (int(w*0.24)-130, int(h*0.29)-130)]:
            params = dict(level=str(level), x=str(x), y=str(y), w=str(edge), h=str(edge),
                          fields="height,landscape,coast,economy")
            a, b = [request(compute, root, "field.window", revision=rev, **params)
                    for root, rev in zip(roots, revisions)]
            if len(a) != edge*edge*16 or a != b:
                raise ValueError(f"Different native window: {params}")
            count += 1
    print(f"Identical NomosCompute output for {count} windows. Revisions: {revisions}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compute", type=Path)
    parser.add_argument("--cache-root", type=Path, default=os.environ.get("NOMOS_GRID_CACHE"))
    args = parser.parse_args()
    tests = unittest.defaultTestLoader.loadTestsFromTestCase(DisplayCacheTests)
    if not unittest.TextTestRunner().run(tests).wasSuccessful():
        raise SystemExit(1)
    if args.compute:
        if not args.cache_root:
            parser.error("Supply --cache-root or NOMOS_GRID_CACHE for the native comparison")
        compare_windows(args.compute.resolve(), args.cache_root)
        hot_cache(args.compute.resolve(), args.cache_root)
