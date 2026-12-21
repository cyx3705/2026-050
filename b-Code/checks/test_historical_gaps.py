"""Fast numerical checks for the historical gap scanner and attribution rules."""

from datetime import date
from io import BytesIO
from pathlib import Path
import struct
from storage.field_sources import cache as products
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy import ndimage
import shapely
from shapely.geometry import LineString, Point, Polygon, box

from history.historical_frontier_gaps import repair_regions
from history.historical_county_fit import allocate_parcels
from history.historical_gap_repair import distribute
from history.historical_gaps import AtlasWindow, LandTiles, uncovered
from history.historical_global_counties import modern_footprints, packed_shape, parcel_faces
from history.historical_hre import decode_shape, iter_shape_parts
from regions.region_index_io import pack_parts


from history import prepare_historical_regions as coast_compiler


class CoastalWashTests(unittest.TestCase):
    def test_partial_coast_and_islands_keep_existing_claims_and_inland_gaps(self):
        land = np.zeros((30, 65), dtype=bool)
        land[2:22, 2:20] = True  # mainland with an unclaimed strip
        land[2, 24:34] = True  # partly claimed island
        land[2:4, 37:39] = True  # wholly unclaimed island
        land[2:4, 60:62] = True  # too far away
        land[10:14, 24:28] = True  # larger than the island cap
        inner = np.zeros_like(land)
        inner[5:19, 5:17] = True
        owner = np.zeros_like(land, dtype=np.int32)
        owner[2:22, 2:14] = 1
        owner[2, 24] = 2
        labels, _ = ndimage.label(land)
        areas = np.bincount(labels.ravel())
        cell = SimpleNamespace(dx=1, dy=1, scale=0.001, r_snap=5, r_islet=15, islet_max_area=10)

        result = coast_compiler._wash_coastal_ownership(owner, land, inner, labels, areas, cell)

        self.assertEqual(result[2, 18], 1)
        self.assertEqual(result[10, 15], 0)
        self.assertTrue(np.all(result[2, 24:34] == 2))
        self.assertTrue(np.all(result[2:4, 37:39] == 2))
        self.assertFalse(result[2:4, 60:62].any())
        self.assertFalse(result[10:14, 24:28].any())
        self.assertFalse(result[~land].any())
        np.testing.assert_array_equal(result[owner > 0], owner[owner > 0])

    def test_historical_owner_in_neighboring_cell_can_cover_an_offshore_island(self):
        claim = box(-92_000, 100_000, -75_000, 120_000)
        island = box(50_000, 105_000, 56_000, 115_000)
        tiny_island = box(63_000, 108_000, 63_600, 108_800)
        read_coast = coast_compiler.load_tiled_coast_land
        with products.temporary_directory() as directory:
            path = Path(directory) / "exterior.bin"
            rings = [np.asarray(poly.exterior.coords[:-1], dtype="<f8") for poly in (claim, island, tiny_island)]
            path.write_bytes(struct.pack("<I", len(rings)) + b"".join(
                struct.pack("<I", len(ring)) + ring.tobytes() for ring in rings
            ))
            with patch.dict(read_coast.__globals__, COAST_BIN=path):
                cells = read_coast(workers=1, clip_bounds=island.union(tiny_island).bounds)
        records = [("Polity", 1900, 1901, 1, 0)]
        packed = coast_compiler.wash_and_pack_records(
            records, [claim], [claim.bounds], [claim.area], cells, 1, 200.0,
        )

        self.assertEqual(len(packed), 1)
        _, _, _, _, bounds, blob = packed[0]
        shapes = list(iter_shape_parts(BytesIO(blob), {"byteOffset": 0, "byteLength": len(blob)}, bounds))
        assigned = shapely.union_all(shapes)
        self.assertTrue(assigned.covers(Point(53_000, 110_000)))
        self.assertTrue(assigned.covers(tiny_island.centroid))
        self.assertEqual(assigned.difference(island.union(tiny_island)).area, 0)


class GapTests(unittest.TestCase):
    def test_county_fit_rounds_outside_and_matches_balanced_areas(self):
        parcel = box(0, 0, 10_000, 8000)
        for fraction in (0.29, 0.30, 0.49, 0.70, 0.71):
            with self.subTest(fraction=fraction):
                left = box(0, 0, 10_000 * fraction, 8000)
                owners = {"West": left, "East": parcel.difference(left)}
                fitted, counts = allocate_parcels([parcel], owners, None)
                self.assertEqual(counts["split"], int(0.30 <= fraction <= 0.70))
                self.assertTrue(shapely.union_all(list(fitted.values())).equals(parcel))
                self.assertAlmostEqual(sum(geom.area for geom in fitted.values()), parcel.area)
                if counts["split"]:
                    self.assertAlmostEqual(fitted["West"].area / parcel.area, fraction, delta=0.001)
                else:
                    self.assertEqual(set(fitted), {"West" if fraction > 0.50 else "East"})

    def test_county_fit_copies_native_arc_through_the_packed_country_shapes(self):
        land = box(0, 0, 100_000, 100_000)
        arc = LineString([(50_000, 0), (58_000, 17_000), (45_000, 43_000),
                          (54_000, 91_000), (50_000, 100_000)])
        west = box(0, 0, 51_000, 100_000)
        parcels = parcel_faces(land, arc)
        self.assertEqual(len(parcels), 2)
        fitted, counts = allocate_parcels(parcels, {"West": west, "East": land.difference(west)}, None)
        self.assertEqual(counts["split"], 0)
        countries = []
        for geometry in fitted.values():
            blob, _ = packed_shape([geometry])
            countries.append(decode_shape(BytesIO(blob), {"byteOffset": 0, "byteLength": len(blob)}))
        shared = countries[0].boundary.intersection(countries[1].boundary)
        self.assertTrue(shared.equals(arc))
        self.assertTrue(shapely.coverage_is_valid(countries))

    def test_county_fit_uses_the_primary_iso_for_shared_modern_aliases(self):
        blob, _ = pack_parts([box(0, 0, 100, 100)])
        modern = [dict(polityIndex=0, fromYear=2000, byteOffset=0, byteLength=len(blob))]
        codes = {"TWN": "China", "CHN": "China"}
        [(iso, geom)] = list(modern_footprints(BytesIO(blob), modern, [{"id": "China"}], codes))
        self.assertEqual(iso, "CHN")
        self.assertEqual(geom.area, 10_000)

    def test_frontier_gap_vertex_limit_requires_two_anchors(self):
        modern = LineString([(0, -1000), (0, 0), (-300, 700), (-800, 1400), (0, 2000), (0, 4000)])
        polities = [{"id": "West"}, {"id": "East"}]
        for count, anchored, expected in [(1, True, 1), (20, True, 1), (21, True, 0), (2, False, 0)]:
            with self.subTest(count=count, anchored=anchored):
                interior = [(500, 2000 * i / (count + 1)) for i in range(1, count + 1)]
                shared = [(0 if anchored else 20, -1000), (0, 0), *interior, (0, 2000), (0, 4000)]
                left = Polygon([(-2000, -1000), *shared, (-2000, 4000)])
                right = Polygon([(2000, 4000), *shared[::-1], (2000, -1000)])
                base, output = BytesIO(), BytesIO()
                records = []
                for index, polygon in enumerate((left, right)):
                    blob, bounds = pack_parts([polygon])
                    records.append(dict(polityIndex=index, fromYear=1920, toYear=1999, area=20,
                                        bounds=bounds, byteOffset=base.tell(), byteLength=len(blob)))
                    base.write(blob)
                patched, repaired, pairs = repair_regions(base, output, records, polities, [modern])
                self.assertEqual((repaired, pairs), (expected, expected))
                if expected:
                    west, east = [decode_shape(output, row) for row in patched]
                    self.assertTrue(west.boundary.intersection(east.boundary).equals(modern))
                    self.assertTrue(west.union(east).equals(left.union(right)))
                else:
                    self.assertEqual(patched, records)

    def test_lakes_are_excluded_and_both_land_owners_share_the_seam(self):
        water = box(4200, 1200, 5800, 3800)
        land = box(0, 0, 10000, 5000).difference(water)
        original = {"West": box(0, 0, 4000, 5000), "East": box(6000, 0, 10000, 5000)}
        missing = uncovered(land, original)
        self.assertAlmostEqual(missing.area, 5840000)
        tiles = LandTiles(land, step=1700)
        tiled = tiles.uncovered(original)
        self.assertEqual(tiled.symmetric_difference(missing).area, 0)
        self.assertTrue(tiles.uncovered({"Whole": box(-1, -1, 10001, 5001)}).is_empty)
        self.assertEqual(tiles.uncovered(original).symmetric_difference(missing).area, 0)
        additions = distribute(shapely.get_parts(missing), original, ())
        self.assertEqual(set(additions), {"West", "East"})
        west = shapely.union_all(additions["West"])
        east = shapely.union_all(additions["East"])
        self.assertEqual(west.intersection(east).area, 0)
        self.assertEqual(west.union(east).symmetric_difference(missing).area, 0)
        self.assertEqual(west.union(east).intersection(water).area, 0)

    def test_atlas_date_cut_preserves_real_record_priority(self):
        before, change, until = date(1939, 1, 1), date(1939, 4, 16), date(1939, 9, 1)
        row = {"bounds": [0, 0, 100, 100], "fromYear": 1939, "toYear": 1939, "area": 1}
        manifest = {"polities": [{"id": "Italy"}, {"id": "Albania"}], "records": [
            {**row, "polityIndex": 1, "untilDate": change.isoformat()},
            {**row, "polityIndex": 0, "fromDate": change.isoformat()},
        ]}
        window = AtlasWindow(manifest, None, box(0, 0, 50, 50))
        actual = [(start, end, list(records)) for start, end, records in window.frames(before, until)]
        self.assertEqual(actual, [(before, change, ["Albania"]), (change, until, ["Italy"])])


if __name__ == "__main__":
    unittest.main()
