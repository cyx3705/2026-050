"""DATA-ATLANTIC-002. Extract dated provincial seams from packed early units."""
from collections import defaultdict
from hashlib import file_digest, sha256
from itertools import combinations
import json
import struct
from uuid import uuid4

import numpy as np

from storage.boundary_field import canonical
from storage.field_sources import cache
from storage.operator_library import operators


class _Face:
    def __init__(self, path):
        raw = path.read_bytes()
        west, south, east, north, parts = struct.unpack_from('<4dI', raw)
        self.bounds = west, south, east, north
        head = 36 + parts * 24
        nr, count = struct.unpack_from('<II', raw, head)
        sizes = np.frombuffer(raw, '<u4', nr, head + 8)
        self.ends = sizes.cumsum(dtype='i8')
        self.xy = np.frombuffer(raw, '<f4', offset=head + 8 + 4 * nr).reshape(-1, 2)
        if not nr or self.ends[-1] != count or len(self.xy) != count or sizes.min() < 3:
            raise ValueError('Invalid colonial unit rings')
        # Keep the original absolute vertex offsets, including ring closures.
        self.keys = self.xy.view('<u8').ravel()
        self.next = np.roll(self.keys, -1)
        self.next[self.ends - 1] = self.keys[self.ends - sizes]

    def candidates(self, bounds):
        w, s, e, n = bounds
        x, y = self.xy.T
        return np.flatnonzero((x >= w) & (x <= e) & (y >= s) & (y <= n))


def _shared(left, right):
    # A shared directed edge has both endpoints inside both bounds. Limit
    # the operator's sort to this pair, never to the entire historical atlas.
    a = left.candidates(right.bounds)
    b = right.candidates(left.bounds)
    if not len(a) or not len(b):
        return
    graph = np.empty((len(a) + len(b), 4), '<u8')
    for side, (face, idx, block) in enumerate(((left, a, graph[:len(a)]),
                                               (right, b, graph[len(a):]))):
        block[:, 0] = face.keys[idx]
        block[:, 1] = face.next[idx]
        block[:, 2] = side
        block[:, 3] = idx
    # This pair already passed the calendar intersection. The shared
    # jurisdiction operator matches only opposite nonzero half-edges.
    for _, _, first, size in operators().vector(
            'jurisdictionLines', graph, periods=[[(0, 1)], [(0, 1)]]):
        # A shell and a touching hole may start at the same coordinate.
        # A packed arc is always local to a single ring.
        pos, stop = int(first), int(first + size)
        while pos < stop:
            end = min(stop, int(left.ends[left.ends.searchsorted(pos, side='right')]))
            edges = np.column_stack((left.keys[pos:end], left.next[pos:end]))
            yield pos, end - pos, canonical(edges.view('<f4'))
            pos = end


def _periods(mask, dates):
    while mask:
        first = (mask & -mask).bit_length() - 1
        start, until = dates[first]
        mask ^= 1 << first
        i = first + 1
        while mask & (1 << i) and dates[i][0] == until:
            until = dates[i][1]
            mask ^= 1 << i
            i += 1
        yield start, until


def contacts(root, rows):
    """Return directed digest arcs and undirected maximal segment lifetimes."""
    dates = []
    pairs = defaultdict(int)
    for start, until, _, cells in sorted(rows, key=lambda row: row[0]):
        if start >= until or (dates and dates[-1][1] > start):
            raise ValueError('Overlapping or empty colonial periods')
        bit = 1 << len(dates)
        dates.append((start, until))
        for a, b in combinations(sorted(cell[0] for cell in cells.values()), 2):
            if a == b:
                raise ValueError('Two active provinces occupy one colonial face')
            pairs[a, b] |= bit

    arcs = []
    life = defaultdict(int)
    # Pairs are in first appearance order. Retain only a small working set
    # of immutable faces as one jurisdiction changes and its neighbours stay.
    faces = {}
    size = 0

    def load(digest):
        nonlocal size
        if digest in faces:
            face = faces.pop(digest)
        else:
            face = _Face(root / digest)
            size += face.xy.nbytes + face.next.nbytes + face.ends.nbytes
            while faces and size > 96 << 20:
                old = faces.pop(next(iter(faces)))
                size -= old.xy.nbytes + old.next.nbytes + old.ends.nbytes
        faces[digest] = face
        return face

    for (a, b), mask in pairs.items():
        left, right = load(a), load(b)
        w, s, e, n = left.bounds
        x, y, u, v = right.bounds
        if w > u or x > e or s > v or y > n:
            continue
        for pos, count, xy in _shared(left, right):
            arcs.append((a, b, pos, count))
            # The source was float32. Reusing its exact bytes avoids a
            # second copy of the full shore and coalesces changed owners.
            for key in xy.astype('<f4').view('V16').ravel():
                life[bytes(key)] |= mask

    segments = defaultdict(bytearray)
    for key, mask in life.items():
        for interval in _periods(mask, dates):
            segments[interval].extend(key)
    return arcs, {k: np.frombuffer(v, '<f4').reshape(-1, 4).astype('<f8')
                  for k, v in segments.items()}


def _restore(path, key, addresses):
    raw = path.read_bytes()
    payload = memoryview(raw)[32:]
    if sha256(payload).digest() != raw[:32] or payload[:32] != key:
        raise ValueError('Unverified colonial contacts')
    size, = struct.unpack_from('<I', payload, 32)
    table, periods = json.loads(bytes(payload[36:36 + size]))
    arcs = [(addresses[a], addresses[b], pos, n) for a, b, pos, n in table]
    off = 36 + size
    segments = {}
    for start, until, count in periods:
        xy = np.frombuffer(payload, '<f4', count * 4, off).reshape(-1, 4)
        segments[start, until] = xy.astype('<f8')
        off += count * 16
    if off != len(payload):
        raise ValueError('Invalid colonial contact ranges')
    return arcs, segments


def stored(root, rows):
    """Reuse an immutable seam table within one verified staging calendar."""
    root = cache.require_staging(root)
    calendar = (root / 'calendar.json').read_bytes()
    if json.loads(calendar)['rows'] != rows:
        raise ValueError('Colonial calendar mismatch')
    addresses = sorted({v[0] for _, _, _, cells in rows for v in cells.values()})
    for digest in addresses:
        if len(digest) != 64 or bytes.fromhex(digest).hex() != digest:
            raise ValueError('Invalid colonial face key')
        with (root / digest).open('rb') as src:
            if file_digest(src, 'sha256').hexdigest() != digest:
                raise ValueError('Changed colonial face ' + digest)
    key = sha256(calendar).digest()
    path = cache.require_staging(root / ('contacts-v1-' + key.hex() + '.bin'))
    if path.exists():
        return _restore(path, key, addresses)

    arcs, segments = contacts(root, rows)
    ids = {value: i for i, value in enumerate(addresses)}
    table = [(ids[a], ids[b], pos, n) for a, b, pos, n in arcs]
    periods = [(s, t, len(xy)) for (s, t), xy in segments.items()]
    index = json.dumps([table, periods], separators=(',', ':')).encode()
    size = 68 + len(index) + sum(n * 16 for _, _, n in periods)
    temp = cache.require_staging(root / ('contacts-' + uuid4().hex + '.tmp'))
    with cache.write_space(size):
        with temp.open('xb') as stream:
            stream.write(bytes(32))
            checksum = sha256()

            def append(data):
                checksum.update(data)
                stream.write(data)

            append(key)
            append(struct.pack('<I', len(index)))
            append(index)
            for xy in segments.values():
                append(xy.astype('<f4').tobytes())
            stream.seek(0)
            stream.write(checksum.digest())
        temp.rename(path)
    return arcs, segments
