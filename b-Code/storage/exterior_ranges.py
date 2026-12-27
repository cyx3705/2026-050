"""NOMOS-KERNEL-002. Seek exact directed coastline runs without copying geometry."""
from hashlib import sha256
from struct import Struct

import numpy as np

# Header contains the logical source length, digest and hash of all records.
HEADER = Struct('<8sQ32s32s')
ROW = Struct('<QI4x6d')
U32 = Struct('<I')
MAGIC = b'NOMRNG01'
STEP = 512


def ranges(data):
    size = len(data)
    if size < 4:
        raise ValueError('Truncated exterior header')
    count, = U32.unpack_from(data)
    pos = 4
    for _ in range(count):
        if pos+4 > size:
            raise ValueError('Truncated ring count')
        n, = U32.unpack_from(data, pos)
        pos += 4
        if n < 4 or pos+n*16 > size:
            raise ValueError('Invalid exterior ring')
        xy = np.frombuffer(data, '<f8', n*2, pos).reshape(n, 2)
        if not np.isfinite(xy).all() or not np.array_equal(xy[0], xy[-1]):
            raise ValueError('Nonfinite or open exterior ring')
        for i in range(0, n-1, STEP):
            part = xy[i:i+STEP+1]
            yield ROW.pack(pos+i*16, len(part), *part.min(axis=0), *part.max(axis=0),
                           part[0, 1], part[-1, 1])
        pos += n*16
    if pos != size or not count:
        raise ValueError('Invalid exterior length')


def compile_ranges(blocks, key, path):
    from storage.field_sources import cache
    data = b''.join(blocks)
    if sha256(data).hexdigest() != key:
        raise ValueError('Stale exterior geometry')
    rows = bytearray()
    for row in ranges(data):
        rows.extend(row)
    header = HEADER.pack(MAGIC, len(data), bytes.fromhex(key), sha256(rows).digest())
    with cache.write_space(len(header)+len(rows)), path.open('xb') as out:
        out.write(header)
        out.write(rows)


def validate(path, key):
    with path.open('rb') as stream:
        magic, size, source, digest = HEADER.unpack(stream.read(HEADER.size))
        rows = stream.read()
    if (magic != MAGIC or source.hex() != key or not rows or len(rows) % ROW.size
            or sha256(rows).digest() != digest):
        raise ValueError('Stale or damaged exterior ranges')
    end = 4
    for at, n, west, south, east, north, first, last in ROW.iter_unpack(rows):
        if (at not in (end+4, end-16) or not 2 <= n <= STEP+1 or west > east
                or not south <= first <= north or not south <= last <= north):
            raise ValueError('Invalid exterior range')
        end = at+n*16
    if end != size:
        raise ValueError('Incomplete exterior ranges')
