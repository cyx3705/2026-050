"""NOMOS-KERNEL-002. Produce immutable display geometry from the active point partition."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import subprocess

from storage.field_sources import cache
from storage.field_store import DATA, reader, stored

PRODUCTS = {"units": "region-units-v1", "cities": "city-index-v1"}
PREFIX = "内点政权场/"
KERNEL = Path(__file__).resolve().parents[3] / "2026-052-NomosCore/b-code-内核"


def inputs(db, part):
    if part == "units":
        names = [PREFIX + name for name in ("units.idx", "units.bin", "overseas.tsv")]
        return {name: stored(db, name) for name in [*names, "政权归属场/points.json"]}
    if part == "cities":
        return {name: stored(db, name) for name in ("城市场/global-cities.json", "城市场/minor-cities.bin")}
    raise ValueError("Unknown topology product "+part)


def inherited_ranges(path):
    # The reader concatenates each inherited prefix and the active local tail.
    refs = path.with_name('ranges.txt')
    if refs.exists():
        for row in refs.read_text('ascii').splitlines():
            length, key = row.split()
            n = int(length)
            if n <= 0 or len(key) != 64 or any(c not in '0123456789abcdef' for c in key):
                raise ValueError('Invalid topology origin')
            yield key, n


def topology_digest(path, product, requires):
    segments = []
    for key, length in inherited_ranges(path):
        if key not in requires:
            raise ValueError('Unregistered topology origin')
        parent = cache.asset('display.tiles', product, key) / path.name
        if parent.resolve() != parent or parent.stat().st_size < length:
            raise ValueError('Invalid topology segment')
        segments.append((parent, length))
    segments.append((path, path.stat().st_size))
    checksum = sha256()
    for source, length in segments:
        with source.open('rb') as stream:
            while length:
                block = stream.read(min(length, 1 << 20))
                if not block:
                    raise ValueError('Truncated topology segment')
                checksum.update(block)
                length -= len(block)
    return checksum.hexdigest()


def verify(path, revision, part):
    size = path.stat().st_size + sum(length for _, length in inherited_ranges(path))
    with path.open("rb") as stream:
        stream.seek(-88, 2)
        key, length, offset, count = struct.unpack("<64s3Q", stream.read(88))
        stride = {"units": 120, "cities": 64}[part]
        if (key.decode() != revision or size != length or not count or offset % 8 or
                offset + count * stride != size - 88 or (part != "units" and count != 1)):
            raise ValueError("Invalid topology index")


def compiler(part):
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                    str(Path(__file__).with_name("BuildTopology.ps1")), "-Part", part], check=True)
    return KERNEL / "build" / f"NomosTopology-{part}.exe"


def build(data, part, check, reproduce=False):
    from storage.compile_display import check_manifest, digest, display_revision
    product = PRODUCTS[part]
    with closing(reader(data)) as db:
        db.execute("BEGIN")
        sources, revision, target = display_revision(db, product)
    filename = "topology.bin"
    env = dict(os.environ, NOMOS_CPP_THREADS="6")
    if check or reproduce or target.exists():
        manifest = check_manifest(target, sources)
        verify(target / filename, revision, part)
        names=[filename]
        if (target/'ranges.txt').exists():names.append('ranges.txt')
        if manifest["files"] != {k:digest(target/k) for k in names}:
            raise ValueError("Topology digest mismatch")
        if reproduce:
            # Stream the independent rebuild into a hash. Never overwrite a published member.
            with subprocess.Popen([compiler(part), data, revision], stdout=subprocess.PIPE, env=env) as child:
                checksum = sha256()
                while block := child.stdout.read(1 << 20):
                    checksum.update(block)
                if child.wait() or checksum.hexdigest() != topology_digest(
                        target / filename, product, manifest.get("requires", ())):
                    raise ValueError("Non-reproducible topology " + part)
    else:
        exe = compiler(part)
        with cache.publication("display.tiles", product, revision) as stage:
            path = stage / filename
            with cache.binary_writer(path) as out, subprocess.Popen(
                    [exe, data, revision], stdout=subprocess.PIPE, env=env) as child:
                with child.stdout as stream:
                    while block := stream.read(8 << 20):
                        out.write(block)
                if child.wait():
                    raise RuntimeError("Topology compiler failed: " + part)
            verify(path, revision, part)
            manifest = dict(inputs=sources, files={filename: digest(path)})
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), "utf8")
            with closing(reader(data)) as db:
                db.execute("BEGIN")
                if inputs(db, part) != sources:
                    raise ValueError("Topology sources changed during compilation")
    print(product, revision, (target / filename).stat().st_size, "bytes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=PRODUCTS)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--reproduce", action="store_true")
    parser.add_argument("--data", type=Path, default=Path(DATA))
    args = parser.parse_args()
    for part in ([args.part] if args.part else PRODUCTS):
        build(args.data.resolve(), part, args.check, args.reproduce)
