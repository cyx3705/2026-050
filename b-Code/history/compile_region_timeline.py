"""Compile the modern snapshot, reference lines, and global historical county fit."""

import argparse
from contextlib import closing, contextmanager
import hashlib
import json
import math
from pathlib import Path
import struct
from uuid import uuid4
from tempfile import TemporaryFile

from storage.region_storage import Delta, compact, header, materialize, open_atlas, retire_view
from storage.field_sources import stage_root

from history.historical_global_counties import SOURCE_KEY as COUNTY_FIT, build as build_county_fit
from regions.region_index_io import ROOT, current_region_chunks, project_lonlat, read_json, write_json


REFERENCE_FROM_YEAR = 1900
MODERN_YEAR = 2000
STRIDE = 32


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def modern_snapshot(data):
    """Assemble NMCC from one active revision. Copy complete rings, including holes."""
    def rounded(values):
        return tuple(math.floor(v * 100 + 0.5) / 100 for v in values)

    from storage.field_store import chunks, reader, stored
    with closing(reader(data)) as db:
        db.execute("BEGIN")
        def read(path):
            return b"".join(chunks(db, data, stored(db, path)))

        points = json.loads(read("政权归属场/points.json"))
        codes, aliases = points["codes"], points["aliases"]
        names = {row["id"]: row["modernName"] for row in points["polities"] if "modernName" in row}
        prefix = "省份归属场/cache/"
        index = read(prefix + "units.idx").decode("ascii")
        obj = stored(db, prefix + "units.bin")
        rules, bounds, groups, transfers = {}, {}, {}, []
        for source, target, w, s, e, n, *anchor in points["territoryRules"]:
            if not anchor and source != target:
                rules.setdefault(source, []).append((codes[target], *project_lonlat(w, s), *project_lonlat(e, n)))
        for line in index.splitlines():
            tier, iso, offset, size = line.split()
            if int(tier) != 0:
                continue
            key = codes[iso]
            start, length = int(offset), int(size)
            if key in groups or start < 0 or not 44 <= length <= 256 << 20:
                raise ValueError("Invalid modern unit " + iso)
            raw = b"".join(chunks(db, data, obj, start, start + length))
            if len(raw) != length:
                raise ValueError("Truncated modern unit " + iso)
            groups[key] = []
            bounds[key] = struct.unpack_from("<4d", raw)
            parts, = struct.unpack_from("<I", raw, 32)
            header = 44 + 24 * parts
            if not parts or header > length:
                raise ValueError("Invalid modern geometry " + iso)
            nr, np = struct.unpack_from("<II", raw, header - 8)
            if length != header + 4 * nr + 8 * np:
                raise ValueError("Invalid modern geometry " + iso)
            counts = memoryview(raw)[header:header + 4 * nr].cast("I")
            vertices = memoryview(raw)[header + 4 * nr:]
            ring = pos = 0
            for j in range(parts):
                x, y, xx, yy, first, count = struct.unpack_from("<4fII", raw, 36 + j * 24)
                if first != ring or not count or ring + count > nr:
                    raise ValueError("Invalid component " + iso)
                sizes = counts[ring:ring + count]
                end = pos + 8 * sum(sizes)
                if min(sizes) < 3 or end > len(vertices):
                    raise ValueError("Invalid rings " + iso)
                part = (x, y, xx, yy), sizes, vertices[pos:end]
                # DATA-020 matches the native TerritoryCatalog before rounding.
                for target, w, s, e, n in rules.get(iso, ()):
                    if x >= w - 1 and y >= s - 1 and xx <= e + 1 and yy <= n + 1:
                        transfers.append((key, target, part))
                        break
                else:
                    groups[key].append(part)
                ring, pos = ring + count, end
            if ring != nr or pos != len(vertices) or not groups[key]:
                raise ValueError("Incomplete modern unit " + iso)
    if set(groups) != set(codes.values()):
        raise ValueError("Incomplete modern units")
    for source, target, part in transfers:
        groups[target].append(part)
    for key in {k for a, b, _ in transfers for k in (a, b)}:
        w, s, e, n = zip(*(box for box, _, _ in groups[key]))
        bounds[key] = min(w), min(s), max(e), max(n)
    west, south, east, north = zip(*(rounded(b) for b in bounds.values()))
    out = bytearray(struct.pack("<4s5I4d", b"NMCC", 1, len(groups), 0, len(codes), len(aliases),
                                min(west), min(south), max(east), max(north)))

    def pair(a, b):
        for value in (a, b):
            encoded = value.encode()
            out.extend(struct.pack("<H", len(encoded)))
            out.extend(encoded)

    for table in (codes, aliases):
        for key, value in sorted(table.items()):
            pair(key, value)
    for key, parts in sorted(groups.items()):
        pair(key, names[key])
        out.extend(bytes(-len(out) % 4))
        out.extend(struct.pack("<4dII", *rounded(bounds[key]), 0, len(parts)))
        ring = vertices = 0
        for box, sizes, coords in parts:
            out.extend(struct.pack("<4fII", *rounded(box), ring, len(sizes)))
            ring += len(sizes)
            vertices += len(coords) // 8
        out.extend(struct.pack("<II", ring, vertices))
        for _, sizes, _ in parts:
            out.extend(sizes.cast("B"))
        for _, _, coords in parts:
            out.extend(coords)
    return bytes(out), points["territories"]


def nmcc_records(payload):
    countries, borders, codes, aliases = struct.unpack_from("<4I", payload, 8)
    pos = 56

    def text():
        nonlocal pos
        size, = struct.unpack_from("<H", payload, pos)
        pos += 2
        value = payload[pos:pos + size].decode("utf-8")
        pos += size
        return value

    code_map = dict((text(), text()) for _ in range(codes))
    alias_map = dict((text(), text()) for _ in range(aliases))
    records = []
    for _ in range(countries):
        code, name = text(), text()
        pos = (pos + 3) & ~3
        bounds = struct.unpack_from("<4d", payload, pos)
        bounds_end = pos + 32
        neighbors, = struct.unpack_from("<I", payload, bounds_end)
        geometry = bounds_end + 4 + 4 * neighbors
        components, = struct.unpack_from("<I", payload, geometry)
        rings, points = struct.unpack_from("<2I", payload, geometry + 4 + 24 * components)
        pos = geometry + 12 + 24 * components + rings * 4 + points * 8
        records.append((code, name, bounds, bounds_end - 32, geometry, pos))

    for _ in range(borders):
        pos = (pos + 3) & ~3
        count, = struct.unpack_from("<I", payload, pos + 40)
        pos += 44 + count * 8
    if pos != len(payload) or not {"CHN", "IND", "DEU"} <= code_map.keys():
        raise ValueError("Incomplete native country snapshot")
    return code_map, alias_map, records


def historical_records(history):
    rows = []
    for record in history["records"]:
        if record["fromYear"] >= 2000:
            continue
        row = dict(record, toYear=min(1999, record["toYear"]))
        if row.get("untilDate", "") >= "2000-01-01":
            del row["untilDate"]
        rows.append(row)
    return rows


def compile_country_snapshot(history, rows, target, payload, codes, aliases, modern_records):
    polities = history["polities"]
    # Regional additions are a dated suffix. Replacing ADM0 must not make
    # modern countries part of that suffix or move a historical row into it.
    north = history.get("source", {}).get("northAmerica1775")
    start = len(rows)
    lookup = {row["id"]: i for i, row in enumerate(polities)}
    for code, name, bounds, bounds_start, geometry, end in modern_records:
        if code not in lookup:
            lookup[code] = len(polities)
            row = dict(id=code, name=name)
            if code in aliases:
                row["zhName"] = aliases[code]
            polities.append(row)
        offset = target.tell()
        target.write(payload[bounds_start:bounds_start + 32])
        target.write(payload[geometry:end])
        rows.append(dict(polityIndex=lookup[code], name=name, fromYear=2000, toYear=2000,
                         area=(bounds[2] - bounds[0]) * (bounds[3] - bounds[1]) / 1e6,
                         bounds=bounds, byteOffset=offset, byteLength=target.tell() - offset))
    if north:
        split = start - north["datedRecords"]
        if split < 0 or any("fromDate" not in row for row in rows[split:start]):
            raise ValueError("Invalid North America timeline suffix")
        rows[split:] = rows[start:] + rows[split:start]
        north["firstRecord"] = len(rows) - north["datedRecords"]
    change_years = {year for row in rows for year in (row["fromYear"], row["toYear"] + 1)}
    history.update(records=rows, recordCount=len(rows), polityCount=len(polities),
                   uniqueShapeCount=len({row["byteOffset"] for row in rows}),
                   changeYears=sorted((change_years | set(history["changeYears"])) - {MODERN_YEAR + 1}),
                   countryCodes=codes, countryAliases=aliases,
                   modernSnapshot=dict(byteOffset=target.tell(), byteLength=len(payload)))
    target.write(payload)


def copy_bytes(source, target, size):
    while size:
        piece = source.read(min(size, 8 << 20))
        if not piece:
            raise ValueError("Segment or shape range extends past end of file")
        target.write(piece)
        size -= len(piece)


def reference_chunks(index):
    # The historical background and the modern view share the same stored bytes.
    chunks = []
    for chunk in current_region_chunks(index):
        reference = dict(chunk, fromYear=REFERENCE_FROM_YEAR, toYear=MODERN_YEAR)
        reference.pop("fromDate", None)
        reference.pop("untilDate", None)
        chunks.append(reference)
    return chunks


def publish_payload(path, directory, prefix):
    digest = sha256_file(path)
    name = f"{prefix}-{digest[:24]}.bin"
    try:
        path.rename(directory / name)
    except FileExistsError:
        if sha256_file(directory / name) != digest:
            raise ValueError(f"Existing payload checksum mismatch: {name}")
    return name, digest


@contextmanager
def staging_directory(directory):
    path = directory / f".region-timeline-{uuid4().hex}"
    # Inherit the runtime directory ACL. Windows rename preserves the source ACL.
    path.mkdir()
    try:
        yield path
    finally:
        for file in path.iterdir():
            file.unlink()
        path.rmdir()


def publish_indexes(directory, staging, indexes):
    for name, index in indexes:
        write_json(staging / name, index)
        destination = directory / name
        if (staging / name).read_bytes() != destination.read_bytes():
            (staging / name).replace(destination)


def compile_timeline(data, reference_only=False, modern_only=False):
    directory = stage_root(data) / "政权场"
    if not (directory / "region-field.json").is_file():
        directory /= "fields"
    Path(directory).mkdir(exist_ok=True)
    fields = read_json(directory / "region-field.json")
    perimeters = read_json(directory / "region-perimeters.json")
    if reference_only:
        for index in (fields, perimeters):
            index.update(schemaVersion=2, chunks=reference_chunks(index))
        with staging_directory(directory) as staging:
            publish_indexes(directory, staging, (("region-field.json", fields), ("region-perimeters.json", perimeters)))
        print(f"Published all administrative reference lines from {REFERENCE_FROM_YEAR}", flush=True)
        return
    same_modern, history = publish_timeline(directory, data, modern_only, fields, perimeters)
    if modern_only:
        return
    fitted = history["source"].get(COUNTY_FIT)
    if not fitted or not same_modern or fitted["referenceSha256"] != fields["segmentSha256"]:
        build_county_fit(data, workers=3, force=not same_modern)


def refresh_snapshot(directory, staging, history, payload, codes, aliases, countries):
    with open_atlas(directory / history["binFile"]) as base, TemporaryFile(dir=staging) as spool:
        if base.read(16) != header(history):
            raise ValueError("Invalid NMHR source")
        target = Delta(base, spool)
        compile_country_snapshot(history, historical_records(history), target, payload, codes, aliases, countries)
        compact(directory, history, base, "timeline", target)


def publish_timeline(directory, data, modern_only, fields, perimeters):
    previous = (directory / "history-regions.json").read_bytes()
    history = json.loads(previous)
    history_binary = directory / history["binFile"]
    print("Reading point-based ADM0 snapshot", flush=True)
    payload, catalog = modern_snapshot(data)
    codes, aliases, countries = nmcc_records(payload)
    names = {key: name for key, name, *_ in countries}
    missing = catalog.keys() - codes.keys()
    if missing:
        raise ValueError(f'Missing overseas components, check point data: {sorted(missing)}')
    for code, entry in catalog.items():
        parent = codes.get(entry['parent'])
        if not parent or codes[code] == parent or names[codes[code]] != entry['name']:
            raise ValueError('Inconsistent territory metadata ' + code)
    history['territories'] = catalog
    old_modern = history.get("modernSnapshot")
    same_modern = False
    if old_modern and old_modern["byteLength"] == len(payload):
        with history_binary.open("rb") as source:
            source.seek(old_modern["byteOffset"])
            same_modern = source.read(old_modern["byteLength"]) == payload
    with staging_directory(directory) as staging:
        chunks = reference_chunks(fields)
        if modern_only:
            segments, digest = fields["segments"], fields["segmentSha256"]
        else:
            field_payload = staging / "segments.bin"
            reference_size = max(chunk["offset"] + chunk["count"] * STRIDE for chunk in chunks)
            with field_payload.open("wb") as target, (directory / fields["segments"]).open("rb") as source:
                copy_bytes(source, target, reference_size)
            segments, digest = publish_payload(field_payload, directory, "region-segments")
        fields.update(schemaVersion=2, segments=segments, segmentSha256=digest, modernSegmentSha256=digest,
                      chunks=chunks)
        perimeters.update(schemaVersion=2, chunks=reference_chunks(perimeters))
        north = history["source"].get("northAmerica1775")
        if north:
            # Keep the immutable pre-NA input reproducible with exactly the
            # same modern NMCC as the current timeline (DATA-062).
            raw = (directory / north["baseIndex"]).read_bytes()
            if (hashlib.sha256(raw).hexdigest() != north["baseIndexSha256"]
                    or north["outputSha256"] != history["binSha256"]):
                raise ValueError("North America baseline changed")
            if not same_modern:
                baseline = json.loads(raw)
                baseline["territories"] = catalog
                refresh_snapshot(directory, staging, baseline, payload, codes, aliases, countries)
                write_json(staging / "baseline.json", baseline)
                digest = sha256_file(staging / "baseline.json")
                name = f"history-regions-before-na-{digest[:20]}.json"
                if not (directory / name).exists():
                    (staging / "baseline.json").rename(directory / name)
                if sha256_file(directory / name) != digest:
                    raise ValueError("Invalid refreshed baseline")
                north.update(baseIndex=name, baseIndexSha256=digest)
        refresh_snapshot(directory, staging, history, payload, codes, aliases, countries)
        if north:
            north["outputSha256"] = history["binSha256"]
        materialize(directory, history)
        if (directory / "history-regions.json").read_bytes() != previous:
            raise ValueError("History index changed during compilation")
        # Publish immutable, verified payloads before any index refers to them.
        publish_indexes(directory, staging, (("region-perimeters.json", perimeters), ("region-field.json", fields),
                                              ("history-regions.json", history)))
    retire_view(directory, previous)
    print(f"Published administrative references from {REFERENCE_FROM_YEAR} and {len(countries)} modern ADM0 records", flush=True)
    return same_modern, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "b-Data")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reference-only", action="store_true", help="Update the reference dates in the existing administrative line indexes")
    mode.add_argument("--modern-only", action="store_true", help="Refresh the 2000 snapshot and references without refitting previous years")
    args = parser.parse_args()
    compile_timeline(args.data.resolve(), args.reference_only, args.modern_only)
