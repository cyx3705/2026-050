"""Compile the native modern snapshot, reference lines, and global historical county fit."""

from project_paths import CODE_ROOT
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
from uuid import uuid4
from tempfile import TemporaryFile

from storage.region_storage import Delta, compact, header, materialize, open_atlas, retire_view
from storage.field_sources import BuildPath, admin_directory

from history.historical_global_counties import SOURCE_KEY as COUNTY_FIT, build as build_county_fit
from regions.region_index_io import ROOT, current_region_chunks, read_json, write_json


REFERENCE_FROM_YEAR = 1900
MODERN_YEAR = 2000
STRIDE = 32


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_native_countries(compute, data):
    request = b'{"version":1,"id":1,"operation":"region.world","params":{"format":"bin"},"payloadBytes":0}'
    # Thread scheduling can change the traversal order of undirected land edges.
    env = dict(os.environ, NOMOS_CPP_THREADS="1")
    result = subprocess.run([str(compute), str(data)], input=struct.pack("<I", len(request)) + request,
                            stdout=subprocess.PIPE, check=True, env=env)
    size, = struct.unpack_from("<I", result.stdout)
    header = json.loads(result.stdout[4:4 + size])
    payload = result.stdout[4 + size:]
    if header["outcome"] != 0 or header["payloadBytes"] != len(payload) or payload[:8] != b"NMCC\x01\0\0\0":
        raise ValueError(f"Native ADM0 snapshot failed: {payload[:300]!r}")
    return payload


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
        destination = (admin_directory(directory) if name == "region-field.json" else directory) / name
        if (staging / name).read_bytes() != destination.read_bytes():
            (staging / name).replace(destination)


def territory_catalog():
    text = (CODE_ROOT / 'overseas.tsv').read_text(encoding='utf8')
    catalog = {}
    for line in text.splitlines():
        if not line or line.startswith('#'):
            continue
        source, code, parent, west, south, east, north, name, *anchor = line.split()
        if anchor and (len(anchor) != 2 or not (float(west) < float(anchor[0]) < float(east)
                                                and float(south) < float(anchor[1]) < float(north))):
            raise ValueError(line)
        if not all(len(k) == 3 and k.isascii() and k.isalpha() and k.isupper() for k in (source, code, parent)):
            raise ValueError(line)
        if not (-180 <= float(west) < float(east) <= 180 and -90 <= float(south) < float(north) <= 90):
            raise ValueError(line)
        entry = dict(source=source, parent=parent, name=name)
        previous = catalog.setdefault(code, entry)
        if previous['name'] != name or previous['parent'] != parent:
            raise ValueError('Inconsistent territory ' + code)
    return text, catalog


@contextmanager
def installed_rules(directory):
    # Native footprint, detail and atlas compilation must see the same rules.
    text, catalog = territory_catalog()
    rules = directory / 'overseas.tsv'
    previous = rules.read_bytes() if rules.exists() else None
    content = text.encode('utf8')
    if previous == content:
        yield catalog
        return
    with staging_directory(directory) as staging:
        candidate = staging / rules.name
        candidate.write_bytes(content)
        candidate.replace(rules)
        try:
            yield catalog
        except BaseException:
            if previous is None:
                rules.unlink()
            else:
                candidate.write_bytes(previous)
                candidate.replace(rules)
            raise


def compile_timeline(data, compute, reference_only=False, modern_only=False):
    directory = BuildPath(data) / "政权场"
    if not (admin_directory(directory) / "region-field.json").is_file():
        directory /= "fields"
    Path(directory).mkdir(exist_ok=True)
    Path(admin_directory(directory)).mkdir(exist_ok=True)
    fields = read_json(admin_directory(directory) / "region-field.json")
    perimeters = read_json(directory / "region-perimeters.json")
    if reference_only:
        for index in (fields, perimeters):
            index.update(schemaVersion=2, chunks=reference_chunks(index))
        with staging_directory(directory) as staging:
            publish_indexes(directory, staging, (("region-field.json", fields), ("region-perimeters.json", perimeters)))
        print(f"Published all administrative reference lines from {REFERENCE_FROM_YEAR}", flush=True)
        return
    with installed_rules(directory) as catalog:
        same_modern, history = publish_timeline(directory, data, compute, modern_only, fields, perimeters, catalog)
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


def publish_timeline(directory, data, compute, modern_only, fields, perimeters, catalog):
    previous = (directory / "history-regions.json").read_bytes()
    history = json.loads(previous)
    history_binary = directory / history["binFile"]
    print("Reading native ADM0 snapshot", flush=True)
    payload = read_native_countries(compute, data)
    codes, aliases, countries = nmcc_records(payload)
    names = {key: name for key, name, *_ in countries}
    missing = catalog.keys() - codes.keys()
    if missing:
        raise ValueError(f'Missing overseas components, check NomosCore and region data: {sorted(missing)}')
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
            with field_payload.open("wb") as target, (admin_directory(directory) / fields["segments"]).open("rb") as source:
                copy_bytes(source, target, reference_size)
            segments, digest = publish_payload(field_payload, admin_directory(directory), "region-segments")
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
    parser.add_argument("--compute", type=Path, default=ROOT.parent / "2026-052-NomosCore/b-code-内核/build/NomosCompute.exe")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reference-only", action="store_true", help="Update the reference dates in the existing administrative line indexes")
    mode.add_argument("--modern-only", action="store_true", help="Refresh the 2000 snapshot and references without refitting previous years")
    args = parser.parse_args()
    compile_timeline(args.data.resolve(), args.compute.resolve(), args.reference_only, args.modern_only)
