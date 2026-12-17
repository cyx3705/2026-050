"""DATA-052. Offline maintenance, restricted to generated region artifacts."""
from project_paths import PROJECT_ROOT
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from hashlib import file_digest, sha256
import json
from pathlib import Path
from storage.field_sources import BuildPath, admin_directory
import re
from tempfile import TemporaryDirectory

from storage.region_storage import (StoredAtlas, archive, compact, connect, header,
                            materialize, ranges, read_parts)

ROOT = BuildPath(PROJECT_ROOT) / "b-Data" / "政权场"
ACTIVE = "history-regions.json"
CANDIDATE = "history-regions-north-america-candidate.json"
ADMIN = ("region-field.json", "region-perimeters.json")
OLD_INDEX = re.compile(r"history-regions-(?:[a-z0-9-]+-(?:base|input)|base|before-[a-z-]+)-[0-9a-f]{16,20}\.json")
PAYLOAD = re.compile(r"(?:history-regions(?:-(?:[a-z0-9-]+-)?[a-f0-9]{12,24})?|region-(?:segments|perimeters)(?:-[a-f0-9]{24})?)\.bin")


def checked(stream, digest):
    if file_digest(stream, "sha256").hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {stream.name}")


def verify_equivalent(root, old, new):
    """Compare every original byte, including the modern snapshot and claims."""
    expected = deepcopy(old)
    expected.update(binFile=new["binFile"], binSha256=new["binSha256"])
    north = expected["source"].get("northAmerica1775")
    if north:
        if north["outputSha256"] != old["binSha256"]:
            raise ValueError("Rebase North America before compaction")
        north["outputSha256"] = new["binSha256"]
    offset = 16
    for _, length, refs in ranges(expected):
        for item in refs:
            item["byteOffset"] = offset
        offset += length
    if expected != new:
        raise ValueError("Non-storage metadata changed")
    with (root / old["binFile"]).open("rb") as source, (root / new["binFile"]).open("rb") as target:
        if target.read(16) != header(new):
            raise ValueError("Bad compacted header")
        for start, length, _ in ranges(old):
            for part in read_parts(source, start, length):
                if target.read(len(part)) != part:
                    raise ValueError(f"Changed shape at {start}")
        if target.read(1):
            raise ValueError("Unreferenced data at EOF")
    end = 16
    for start, length, _ in ranges(new):
        if start != end:
            raise ValueError("Gap in compacted file")
        end += length


def compact_active(root):
    path = root / ACTIVE
    raw = path.read_bytes()
    old = json.loads(raw)
    new = deepcopy(old)
    with (root / old["binFile"]).open("rb") as stream:
        checked(stream, old["binSha256"])
        stream.seek(0)
        if stream.read(16) != header(old):
            raise ValueError("Invalid current NMHR header")
        compact(root, new, stream, "compact")
    materialize(root, new)
    verify_equivalent(root, old, new)
    if old == new:
        return
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / ACTIVE
        stage.write_text(json.dumps(new, ensure_ascii=False, separators=(",", ":")), encoding="utf8")
        if path.read_bytes() != raw or (root / CANDIDATE).exists():
            raise ValueError("Atlas changed or candidate pending")
        stage.replace(path)
    print("Byte-identical ranges verified:", old["binFile"], "->", new["binFile"], flush=True)


def inventory(root):
    """Walk both regeneration and evidence edges. Unknown indexes are roots."""
    indexes = {p.name: p.read_bytes() for p in root.glob("history-regions*.json")}
    if ACTIVE not in indexes:
        raise FileNotFoundError(ACTIVE)
    keep, versions, hashes = set(), {}, set()
    pending = [name for name in indexes if not OLD_INDEX.fullmatch(name)]
    legacy = "history-regions-na-candidate.json"
    if legacy in indexes:
        old = json.loads(indexes[legacy])["source"]["northAmerica1775"]
        live = json.loads(indexes[ACTIVE])["source"]["northAmerica1775"]
        if old["edition"] < live["edition"] and "inputSha256" not in old:
            pending.remove(legacy)
    while pending:
        name = pending.pop()
        if name in keep:
            continue
        keep.add(name)
        raw = indexes[name]
        atlas = json.loads(raw)
        binary = atlas["binFile"]
        if Path(binary).name != binary or not binary.startswith("history-regions"):
            raise ValueError(binary)
        if versions.setdefault(binary, atlas)["binSha256"] != atlas["binSha256"]:
            raise ValueError("Conflicting version hashes")
        for info in atlas["source"].values():
            if not isinstance(info, dict):
                continue
            for key in ("baseIndex", "inputIndex"):
                if key in info:
                    digest = sha256(indexes[info[key]]).hexdigest()
                    if info.get(key+"Sha256", digest) != digest:
                        raise ValueError(f"Invalid baseline {info[key]}")
        pending.extend(re.findall(r'"(history-regions[-a-z0-9]*\.json)"', raw.decode()))
        hashes.update(re.findall(r'"([a-f0-9]{64})"', raw.decode()))
        keep.update(re.findall(r'"(history-regions[-a-z0-9]*\.bin)"', raw.decode()))
    for name in ADMIN:
        folder = admin_directory(root) if name == "region-field.json" else root
        indexes[name] = (folder / name).read_bytes()
        data = json.loads(indexes[name])
        keep.add(data["segments"])
        with (folder / data["segments"]).open("rb") as stream:
            checked(stream, data["segmentSha256"])
    active = json.loads(indexes[ACTIVE])["binFile"]
    with (root / active).open("rb") as stream:
        checked(stream, versions[active]["binSha256"])
    # Hash-only references to old administrative line inputs remain protected.
    for path in root.glob("*.bin"):
        suffix = path.stem.rsplit("-", 1)[-1]
        if len(suffix) >= 12 and any(h.startswith(suffix) for h in hashes):
            keep.add(path.name)
    keep.update(ADMIN)
    keep.add(active)
    obsolete = set(indexes) - keep
    obsolete.update(p.name for p in root.glob("*.bin") if PAYLOAD.fullmatch(p.name) and p.name not in keep)
    archived = set(versions) - {active}
    return indexes, versions, obsolete, archived


def maintain(root, mode):
    root = root.resolve()
    indexes, versions, obsolete, archived = inventory(root)
    files = sorted(root / n for n in obsolete | archived if Path(root / n).is_file())
    print(f"{len(versions)} versions, {len(files)} removable files, "
          f"{sum(f.stat().st_size for f in files):,} bytes", flush=True)
    if mode == "plan":
        print(*(p.name for p in files), sep="\n")
        return
    if mode == "prune":
        stamps = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in files}
        with closing(connect(root)) as db:
            existing = dict(db.execute("SELECT name,digest FROM history_versions"))
        for name in sorted(versions):
            if existing.get(name) != versions[name]["binSha256"]:
                archive(root, versions[name])

    def verify(name):
        with StoredAtlas(root / name) as stream:
            checked(stream, versions[name]["binSha256"])
        print("Verified", name, flush=True)

    with ThreadPoolExecutor(max_workers=3) as workers:
        list(workers.map(verify, versions))
    if mode != "prune":
        return
    if indexes != inventory(root)[0]:
        raise ValueError("Indexes changed during maintenance")
    for path in files:
        if (path.is_symlink() or path.resolve().parent != root
                or (path.stat().st_size, path.stat().st_mtime_ns) != stamps[path]):
            raise ValueError(f"Unsafe generated path: {path}")
    for path in files:
        path.unlink()
    # Discard only unused layouts. SQLite reuses their freed pages on the next build.
    with closing(connect(root)) as db, db:
        for name in existing:
            if name not in versions:
                db.execute("DELETE FROM history_pieces WHERE name=?", (name,))
                db.execute("DELETE FROM history_versions WHERE name=?", (name,))
        db.execute("DELETE FROM history_blocks WHERE id NOT IN (SELECT block FROM history_pieces)")
    print("Removed", len(files), "files", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "compact", "prune", "check"], nargs="?", default="plan")
    args = parser.parse_args()
    if args.action == "compact":
        compact_active(ROOT.resolve())
    else:
        maintain(ROOT.resolve(), args.action)
