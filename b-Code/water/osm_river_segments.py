"""Reproduce the DATA-012 line order without modifying the original water field."""
import numpy as np
from storage.field_sources import native_array
import osmium
import shapely
from water.water_vector_tiles import RADIUS, midpoint_cells


class LineGroup:
    """Existing v3 tiles contain shorelines followed by river/canal segments in PBF order."""
    def __init__(self, lines, tiles, step):
        self.lines = lines
        self.step = step
        self.cols = 360 // step
        size = self.cols * (180 // step)
        self.next = np.zeros(size, dtype=np.int64)
        self.end = np.zeros_like(self.next)
        self.origins = np.zeros((size, 2))
        for tile in tiles:
            w, s, e, n = tile['bounds']
            if e-w != step or n-s != step:
                raise ValueError("Unexpected water tile size")
            key = ((s + 90) // step) * self.cols + (w + 180) // step
            first = tile['offset']
            end = first + tile['count']
            if self.end[key] or end > len(lines):
                raise ValueError("Invalid water tile directory")
            widths = lines[first:end, 4:]
            river = widths[:, 0] > 0
            count = int(river.sum())
            if (river[:len(river)-count].any() or not np.array_equal(river, widths[:, 1] > 0)):
                raise ValueError("Expected shorelines before river ways")
            self.next[key], self.end[key] = end-count, end
            self.origins[key] = tile['origin']
        self.count = int((self.end-self.next).sum())

    def runs(self, geometry, ids):
        points, group = shapely.get_coordinates(geometry, return_index=True)
        connected = group[:-1] == group[1:]
        a, b = points[:-1][connected], points[1:][connected]
        if not len(a):
            return
        group = group[:-1][connected]
        row, col = midpoint_cells(a, b, self.step)
        keys = row*self.cols + col
        # For each tile advance a separate cursor, preserving original traversal order.
        order = np.argsort(keys, kind='stable')
        ordered = keys[order]
        first = np.r_[0, np.flatnonzero(np.diff(ordered))+1]
        tiles = ordered[first]
        counts = np.diff(np.r_[first, len(order)])
        if np.any(self.next[tiles]+counts > self.end[tiles]):
            raise ValueError(f"More segments than expected at way {ids[0]}")
        records = np.empty(len(order), dtype=np.int64)
        records[order] = np.arange(len(order)) + np.repeat(self.next[tiles]-first, counts)
        self.next[tiles] += counts
        origin = self.origins[keys]
        expected = np.column_stack((a-origin, b-origin)).astype('<f4')
        actual = self.lines[records, :4]
        mismatch = np.flatnonzero(np.any(actual != expected, axis=1))
        if len(mismatch):
            i = mismatch[0]
            raise ValueError(f"Endpoint mismatch at record {records[i]} way {ids[group[i]]}: "
                             f"{actual[i]} vs {expected[i]}")
        # Split at tile boundaries even if two tiles happen to be contiguous on disk.
        starts = np.r_[0, np.flatnonzero((np.diff(group)!=0) | (np.diff(keys)!=0))+1]
        sizes = np.diff(np.r_[starts, len(records)])
        offsets = starts - np.maximum.accumulate(np.where(np.r_[True, np.diff(group[starts])!=0], starts, 0))
        for start, length, way, seq in zip(records[starts], sizes, ids[group[starts]], offsets):
            yield int(start), int(length), int(way), int(seq)


def align_batch(raw, ids, named, detail, overview, tolerance, db):
    source = shapely.from_wkb(raw)
    coords, group = shapely.get_coordinates(source, return_index=True)
    # Match the hydrology builder's exclusion of ways jumping the date line.
    valid = np.ones(len(ids), dtype=bool)
    jumps = (group[:-1] == group[1:]) & (np.abs(np.diff(coords[:, 0])) > 180)
    valid[group[:-1][jumps]] = False
    coords[:, 0] = RADIUS * np.radians(coords[:, 0])
    coords[:, 1] = RADIUS * np.arcsinh(np.tan(np.radians(np.clip(coords[:, 1], -85.05112878, 85.05112878))))
    lines = shapely.set_coordinates(source, coords)[valid]
    ids = np.asarray(ids)[valid]
    named = np.asarray(named)[valid]
    if tolerance > 0:
        lines = shapely.simplify(lines, tolerance, preserve_topology=False)
    db.executemany('INSERT INTO runs VALUES(?,?,?,?,0)', detail.runs(lines, ids))
    if np.any(named):
        coarse = shapely.simplify(lines[named], 300, preserve_topology=False)
        db.executemany('INSERT INTO runs VALUES(?,?,?,?,1)', overview.runs(coarse, ids[named]))


def align(ways, nodes, folder, meta, db):
    if meta['version'] != 3 or meta['parameters']['includeStreams']:
        raise ValueError('Expected v3 river and canal geometry')
    data = native_array(folder / 'water-lines.bin', '<f4', 'r').reshape(-1, 6)
    detail = LineGroup(data, meta['tiles'], meta['parameters']['stepDegrees'])
    overview = LineGroup(data, meta['overviewTiles'], 10)
    if detail.count != meta['counts']['river']:
        raise ValueError("River count mismatch")
    db.execute("""CREATE TABLE runs (
        start INTEGER PRIMARY KEY, count INTEGER NOT NULL, way_id INTEGER NOT NULL,
        seq INTEGER NOT NULL, overview INTEGER NOT NULL)""")
    db.execute("PRAGMA cache_size=-196608")
    tolerance = meta['parameters']['riverToleranceMetres']
    print("Loading waterway coordinates", flush=True)
    locations = osmium.index.create_map('sparse_file_array')
    attach = osmium.NodeLocationsForWays(locations)
    pool = osmium.io.ThreadPool(8)
    with osmium.io.Reader(nodes, osmium.osm.NODE, pool) as reader:
        osmium.apply(reader, attach)
    factory = osmium.geom.WKBFactory()
    print("Checking line endpoints", flush=True)
    raw, ids, named = [], [], []
    points = total = 0
    with osmium.io.Reader(ways, osmium.osm.WAY, pool) as reader:
        for w in osmium.OsmFileIterator(reader, attach):
            kind = w.tags.get('waterway')
            if kind not in ('river', 'canal') or len(w.nodes) < 2:
                continue
            raw.append(bytes.fromhex(factory.create_linestring(w, osmium.geom.use_nodes.ALL)))
            ids.append(w.id)
            named.append(kind == 'river' and bool(w.tags.get('name')))
            points += len(w.nodes)
            total += 1
            if points >= 350_000:
                align_batch(raw, ids, named, detail, overview, tolerance, db)
                raw.clear()
                ids.clear()
                named.clear()
                points = 0
            if total % 250000 == 0:
                print(f"Checked {total:,} ways", flush=True)
    if raw:
        align_batch(raw, ids, named, detail, overview, tolerance, db)
    if any(np.any(g.next != g.end) for g in (detail, overview)):
        raise ValueError('Unmatched geometry in water field')
    db.execute("CREATE UNIQUE INDEX by_way ON runs(way_id,overview,seq)")
    print(f"Linked {detail.count:,} detail, {overview.count:,} overview segments", flush=True)
    return detail.count, overview.count
