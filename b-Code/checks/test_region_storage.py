"""Synthetic, offline DATA-052 regression tests."""
from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from history.historical_hre import write_atlas
from storage.region_storage import (BLOCK, Delta, StoredAtlas, archive, compact, connect, header, open_atlas,
                            materialize, retire_view)

from storage import maintain_region_storage as maintenance


class RegionStorage(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.index = self.root / "history-regions.json"
        shape = dict(byteOffset=19, byteLength=3, fromYear=1, toYear=2)
        self.data = dict(records=[shape, shape.copy()], minYear=0, maxYear=2000, polities=[],
                         binFile="history-regions-original-123456789012.bin",
                         modernSnapshot=dict(byteOffset=27, byteLength=4),
                         source=dict(extra=[dict(byteOffset=24, byteLength=3)]))
        self.raw = header(self.data) + b"gapABCxxDEFNMCCunused"
        self.data["binSha256"] = sha256(self.raw).hexdigest()
        self.binary = self.root / self.data["binFile"]
        self.binary.write_bytes(self.raw)
        self.index.write_text(json.dumps(self.data))
        for kind, key in zip(maintenance.ADMIN, ["segments", "perimeters"]):
            name = f"region-{key}.bin"
            (self.root / name).write_bytes(b"admin")
            (self.root / kind).write_text(json.dumps(dict(segments=name, segmentSha256=sha256(b"admin").hexdigest())))

    def count(self):
        with closing(connect(self.root)) as db:
            return db.execute("SELECT count(*) FROM history_blocks").fetchone()[0]

    def test_compaction_and_candidate(self):
        maintenance.compact_active(self.root)
        base = json.loads(self.index.read_bytes())
        old = self.root / base["binFile"]
        self.assertEqual(old.read_bytes(), header(base) + b"ABCDEFNMCC")
        self.assertEqual(base["records"][0]["byteOffset"], 16)
        self.assertEqual(base["records"][1]["byteOffset"], 16)
        previous = self.index.read_bytes()
        before = self.count()

        def build(stream, delta):
            rows = base["records"]
            rows[1].update(byteOffset=delta.tell())
            delta.write(b"XYZ")
            return [], rows, {}

        target = self.root / maintenance.CANDIDATE
        write_atlas(target, base, old, build, "northAmerica1775", dict, "north-america")
        self.assertEqual(self.index.read_bytes(), previous)
        self.assertEqual(self.count(), before + 1)
        new = json.loads(target.read_bytes())
        self.assertEqual(new["changeYears"], [0, 1, 3, 2000])
        self.assertFalse((self.root / new["binFile"]).exists())
        with open_atlas(self.root / new["binFile"]) as reader:
            reader.seek(18)
            self.assertEqual(reader.read(11), b"CDEFNMCCXYZ")
        materialize(self.root, new)
        target.replace(self.index)
        retire_view(self.root, previous)
        self.assertFalse(old.exists())
        with open_atlas(old) as reader:
            self.assertEqual(reader.read(), header(base) + b"ABCDEFNMCC")

    def test_prune_and_corruption(self):
        saved = self.root / "history-regions-base-0123456789abcdef.json"
        saved.write_bytes(self.index.read_bytes())
        data = self.data
        data["source"]["a"] = dict(baseIndex=saved.name, baseIndexSha256=sha256(saved.read_bytes()).hexdigest())
        self.index.write_text(json.dumps(data))
        unrelated = self.root / "unrelated.bin"
        unrelated.touch()
        maintenance.compact_active(self.root)
        maintenance.maintain(self.root, "prune")
        self.assertTrue(unrelated.exists())
        self.assertFalse(self.binary.exists())
        with StoredAtlas(self.binary) as stream:
            self.assertEqual(stream.read(), self.raw)
        unused = self.root / "history-regions-old-123456789abc.bin"
        unused.touch()
        with closing(connect(self.root)) as db, db:
            db.execute("DELETE FROM history_blocks")
        with self.assertRaises(ValueError):
            maintenance.maintain(self.root, "prune")
        self.assertTrue(unused.exists())

    def test_timeline_snapshot_and_claims(self):
        from history.compile_region_timeline import compile_country_snapshot as compile_snapshot
        data = self.data
        data["changeYears"] = [0, 1, 2000]
        snap = b"NMCC" + bytes(BLOCK) + b"tail"
        with self.binary.open("rb") as base:
            delta = Delta(base, BytesIO())
            compile_snapshot(data, data["records"][:1], delta, snap, {}, {},
                             [("AAA", "Test", [1, 2, 3, 4], 0, 32, 48)])
            compact(self.root, data, base, "timeline", delta)
        with open_atlas(self.root / data["binFile"]) as reader:
            reader.seek(data["source"]["extra"][0]["byteOffset"])
            self.assertEqual(reader.read(3), b"DEF")
            reader.seek(data["modernSnapshot"]["byteOffset"])
            self.assertEqual(reader.read(len(snap)), snap)
            reader.seek(-4, 2)
            self.assertEqual(reader.read(), b"tail")
        self.assertEqual(data["changeYears"], [0, 1, 3, 2000])

    def test_modern_refresh_preserves_dated_suffix(self):
        from history.compile_region_timeline import compile_country_snapshot
        data = self.data
        data["changeYears"] = [0, 1, 2000]
        north = data["source"]["northAmerica1775"] = dict(firstRecord=2, datedRecords=1)
        dated = dict(data["records"][1], fromDate="1775-04-19", fromYear=1775, toYear=1782)
        rows = [data["records"][0], dated]
        with self.binary.open("rb") as base:
            compile_country_snapshot(data, rows, Delta(base, BytesIO()), bytes(96), {}, {},
                                     [(iso, iso, [1, 2, 3, 4], 0, 32, 48) for iso in ("AAA", "BBB")])
        self.assertEqual(north["firstRecord"], 3)
        self.assertEqual(data["records"][north["firstRecord"]:], [dated])
        self.assertEqual([r["fromYear"] for r in rows], [1, 2000, 2000, 1775])

    def test_corrupt_input_does_not_publish(self):
        before = self.index.read_bytes()
        self.binary.write_bytes(self.raw[:-1])
        with self.assertRaises(ValueError):
            maintenance.compact_active(self.root)
        with self.assertRaises(ValueError):
            archive(self.root, self.data)
        self.assertEqual(self.index.read_bytes(), before)
        self.assertEqual(self.count(), 0)


if __name__ == "__main__":
    unittest.main()
