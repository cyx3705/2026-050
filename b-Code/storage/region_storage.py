"""DATA-052. Immutable NMHR versions backed by shared, lossless geometry blocks."""
from contextlib import closing
from hashlib import file_digest, sha256
import io
import json
import os
from pathlib import Path
import sqlite3
import struct
from tempfile import TemporaryDirectory
import zlib

from storage import field_store as storage
from storage.field_sources import BuildPath

def data_root(root):
    root=Path(root)
    return root.parent if root.name in ('区域场','政权场') else root
BLOCK = 2 << 20


def header(atlas):
    return struct.pack("<4s3I", b"NMHR", 1, len(atlas["records"]), 0)


def references(value):
    """Include non-polity shapes (claims), the native NMCC snapshot and future ranges."""
    if isinstance(value, dict):
        if "byteOffset" in value or "byteLength" in value:
            yield value
        for child in value.values():
            yield from references(child)
    elif isinstance(value, list):
        for child in value:
            yield from references(child)


def ranges(atlas):
    spans = {}
    # A compiler can put the same dictionary in several records.
    for item in references(atlas):
        start, length = item["byteOffset"], item["byteLength"]
        if start < 16 or length <= 0:
            raise ValueError("Invalid history range")
        spans.setdefault((start, length), []).append(item)
    end = 16
    for (start, length), refs in sorted(spans.items()):
        if start < end:
            raise ValueError("Overlapping history ranges")
        yield start, length, refs
        end = start + length


def connect(root):
    path=storage.catalog(data_root(root))
    path.parent.mkdir(exist_ok=True,parents=True)
    db = sqlite3.connect(path,timeout=120)
    db.executescript(storage.SCHEMA)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS history_blocks(id INTEGER PRIMARY KEY, hash BLOB UNIQUE, object TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS history_versions(name TEXT PRIMARY KEY, digest TEXT NOT NULL, size INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS history_pieces(name TEXT, start INTEGER, block INTEGER NOT NULL,
                                         PRIMARY KEY(name, start)) WITHOUT ROWID;
    """)
    return db


class StoredAtlas(io.RawIOBase):
    """Random access with the very same offsets as the archived index."""
    def __init__(self, path):
        self.name = str(path)
        self.key = path.name
        self.root = data_root(path.parent)
        self.db = storage.reader(self.root)
        info = self.db.execute("SELECT size FROM history_versions WHERE name=?", (self.key,)).fetchone()
        if not info:
            self.close()
            raise FileNotFoundError(path)
        self.size, self.pos = info[0], 0
        self.start, self.data = 0, b""

    def close(self):
        if hasattr(self, "db"):
            self.db.close()
        super().close()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=os.SEEK_SET):
        pos = (0, self.pos, self.size)[whence] + offset
        if pos < 0:
            raise ValueError("Negative atlas offset")
        self.pos = pos
        return pos

    def readinto(self, buffer):
        target = memoryview(buffer)
        done = 0
        while done < len(target) and self.pos < self.size:
            if not self.start <= self.pos < self.start + len(self.data):
                row = self.db.execute("""
                    SELECT start, hash, object FROM history_pieces JOIN history_blocks ON block=id
                    WHERE name=? AND start<=? ORDER BY start DESC LIMIT 1
                """, (self.key, self.pos)).fetchone()
                if row is None:
                    raise ValueError("Missing history block")
                self.start, digest, obj = row
                packed = b"".join(storage.chunks(self.db,self.root,obj,layer='政权场'))
                self.data = zlib.decompress(packed)
                if sha256(self.data).digest() != digest or self.pos >= self.start + len(self.data):
                    raise ValueError("Corrupt history block")
            offset = self.pos - self.start
            n = min(len(target)-done, len(self.data)-offset, self.size-self.pos)
            target[done:done+n] = memoryview(self.data)[offset:offset+n]
            self.pos += n
            done += n
        return done


def open_atlas(path):
    path=BuildPath(path)
    if path.is_file():
        return path.open("rb")
    if not storage.catalog(data_root(path.parent)).is_file():
        raise FileNotFoundError(path)
    return StoredAtlas(path)


def read_parts(stream, start, length):
    stream.seek(start)
    while length:
        data = stream.read(min(length, BLOCK))
        if not data:
            raise ValueError("Truncated history data")
        yield data
        length -= len(data)


def original_parts(stream, atlas):
    """Preserve even old unindexed bytes for exact reproduction of signed baselines."""
    stream.seek(0)
    first = stream.read(16)
    if first != header(atlas):
        raise ValueError("Unexpected NMHR header")
    yield first
    end = 16
    for start, length, _ in ranges(atlas):
        yield from read_parts(stream, end, start-end)
        yield from read_parts(stream, start, length)
        end = start + length
    size = stream.seek(0, os.SEEK_END)
    yield from read_parts(stream, end, size-end)


def save(root, parts, *, atlas=None, suffix=None):
    """Intern by raw bytes. A version becomes readable only at transaction commit."""
    with closing(connect(root)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        digest, layout, pos = sha256(), [], 0
        with storage.pack_path(data_root(root),'政权场').open("ab") as pack:
            for data in parts:
                digest.update(data)
                key = sha256(data).digest()
                found = db.execute("SELECT id FROM history_blocks WHERE hash=?", (key,)).fetchone()
                if found:
                    block=found[0]
                else:
                    obj=storage.intern(db,pack,io.BytesIO(zlib.compress(data,1)))
                    block=db.execute("INSERT INTO history_blocks(hash,object) VALUES(?,?)",(key,obj)).lastrowid
                layout.append((pos, block))
                pos += len(data)
            pack.flush()
            os.fsync(pack.fileno())
        checksum = digest.hexdigest()
        if atlas is not None:
            name = atlas["binFile"]
            if checksum != atlas["binSha256"]:
                raise ValueError(f"Invalid source checksum for {name}")
        else:
            name = f"history-regions-{suffix}-{checksum[:20]}.bin"
        previous = db.execute("SELECT digest FROM history_versions WHERE name=?", (name,)).fetchone()
        if previous and previous[0] != checksum:
            raise ValueError(f"Conflicting immutable atlas {name}")
        if not previous:
            db.execute("INSERT INTO history_versions VALUES(?,?,?)", (name, checksum, pos))
            db.executemany("INSERT INTO history_pieces VALUES(?,?,?)", ((name, n, i) for n, i in layout))
        return name, checksum


def archive(root, atlas):
    path = root / atlas["binFile"]
    if path.parent != root:
        raise ValueError("Unexpected atlas path")
    if path.is_file():
        with path.open("rb") as stream:
            save(root, original_parts(stream, atlas), atlas=atlas)


class Delta:
    """Compiler writes only the additions, using offsets beyond the source's EOF."""
    def __init__(self, base, spool):
        self.start = base.seek(0, os.SEEK_END)
        self.spool = spool
        base.seek(16)

    def tell(self):
        return self.start + self.spool.tell()

    def write(self, data):
        return self.spool.write(data)


def compact(root, atlas, base, suffix, delta=None):
    def parts():
        yield header(atlas)
        pos = 16
        for start, length, refs in ranges(atlas):
            if delta and start >= delta.start:
                yield from read_parts(delta.spool, start-delta.start, length)
            else:
                yield from read_parts(base, start, length)
            for ref in refs:
                ref["byteOffset"] = pos
            pos += length

    name, digest = save(root, parts(), suffix=suffix)
    atlas.update(binFile=name, binSha256=digest)
    north = atlas.get("source", {}).get("northAmerica1775")
    if north and suffix in ("north-america", "compact"):
        north["outputSha256"] = digest


def retire_view(root, previous):
    """After switching, release the old runtime copy only if it is reproducible."""
    if not previous:
        return
    old = json.loads(previous)
    path = root / old["binFile"]
    index = root / "history-regions.json"
    if (path.parent != root or not path.name.startswith("history-regions-")
            or path.is_symlink() or not Path(path).is_file()
            or path.name == json.loads(index.read_bytes())["binFile"]):
        return
    try:
        with StoredAtlas(path) as stream:
            if file_digest(stream, "sha256").hexdigest() != old["binSha256"]:
                raise ValueError("Previous version failed verification")
        if path.name != json.loads(index.read_bytes())["binFile"]:
            path.unlink()
    except (FileNotFoundError, PermissionError, sqlite3.Error) as error:
        print(f"Retaining legacy or busy view {path.name}: {error}", flush=True)


def materialize(root, atlas):
    """Offline build staging only. Publication is via field_store.sync."""
    root.mkdir(exist_ok=True,parents=True)
    path = root / atlas["binFile"]
    if path.parent != root:
        raise ValueError("Unexpected atlas path")
    with TemporaryDirectory(dir=root) as directory:
        stage = Path(directory) / path.name
        if not path.exists():
            with StoredAtlas(path) as stream, stage.open("wb") as target:
                for data in iter(lambda: stream.read(BLOCK), b""):
                    target.write(data)
        with (path if path.exists() else stage).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != atlas["binSha256"]:
                raise ValueError(f"Invalid materialized atlas {path}")
        if stage.exists():
            stage.replace(path)
