"""NOMOS-KERNEL-002. Ranges own edges, including those crossing run ends."""
from struct import pack
from unittest import TestCase

from storage.exterior_ranges import ranges, ROW, STEP


class ExteriorRanges(TestCase):
    def test_runs(self):
        first = [(float(i), -float(i)) for i in range(STEP+1)] + [(0., 0.)]
        second = [(5., 1.), (3., -4.), (2., 1.), (5., 1.)]
        data = pack('<I', 2)
        for ring in (first, second):
            data += pack('<I', len(ring)) + b''.join(pack('<dd', *p) for p in ring)
        runs = [ROW.unpack(b) for b in ranges(data)]
        self.assertEqual([r[1] for r in runs], [STEP+1, 2, 4])
        self.assertEqual(runs[1][0], 8+16*STEP)
        self.assertEqual(runs[2][2:], (2., -4., 5., 1., 1., 1.))
        for bad in (b'', data[:-1], data+b'x', data[:-8]+pack('<d', 2.)):
            with self.assertRaises(ValueError):
                list(ranges(bad))
