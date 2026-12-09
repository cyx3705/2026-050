"""Build global boundary evidence using the European coefficient format."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import importlib.util
import json
import math
import re
from pathlib import Path
import subprocess
import tempfile
import zipfile

import numpy as np
import shapely
from shapely.geometry import MultiLineString, box, shape

REGION_REVISION = "9469f09"


def load_importer():
    spec = importlib.util.spec_from_file_location("detail", Path(__file__).with_name("Upgrade-BoundaryEvidence.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def hydro_archive(library, cache, name, url, offline):
    original = library / "detail/original" / name
    if original.is_file():
        return original
    target = cache / name
    if target.is_file():
        return target
    partial = target.with_suffix(".zip.part")
    for attempt in range(2):
        if partial.is_file() and zipfile.is_zipfile(partial):
            with zipfile.ZipFile(partial) as archive:
                valid = archive.testzip() is None
            if valid:
                partial.replace(target)
                return target
        if offline or attempt:
            break
        subprocess.run(["curl.exe", "--noproxy", "*", "-fsSL", "--connect-timeout", "15",
                        "--max-time", "240", "--retry", "2", "--retry-all-errors",
                        "-C", "-", "-o", str(partial), url], check=True)
    raise ValueError(f"Missing or incomplete HydroSHEDS archive: {name}")


def shared_divides(importer, archive, writer, work):
    edge_file = work / "basin-edges.bin"
    with edge_file.open("wb") as output:
        for geometry, _ in importer.archive_geometries(archive, (-180, -90, 180, 90)):
            for ring in importer.base.lines(geometry):
                points = np.rint(np.asarray(ring.coords)[:, :2] * 1e7).astype("<i4")
                a, b = points[:-1], points[1:]
                swap = (a[:, 0] > b[:, 0]) | ((a[:, 0] == b[:, 0]) & (a[:, 1] > b[:, 1]))
                edges = np.column_stack((a, b))
                edges[swap] = edges[swap][:, [2, 3, 0, 1]]
                output.write(edges[np.any(a != b, axis=1)].tobytes())
    if not edge_file.stat().st_size:
        return
    dtype = np.dtype([(key, "<i4") for key in ("ax", "ay", "bx", "by")])
    with edge_file.open("r+b") as stream:
        ordered = np.memmap(stream, dtype=dtype, mode="r+")
        ordered.sort()
        for start in range(0, len(ordered)-1, 50000):
            end = min(len(ordered)-1, start+50000)
            current = ordered[start:end]
            keep = current == ordered[start+1:end+1]
            previous = ordered[max(0, start-1):end-1]
            if start:
                keep &= current != previous
            else:
                keep[1:] &= current[1:] != previous
            lines = np.array(current[keep]).view("<i4").reshape(-1, 2, 2) / 1e7
            if len(lines):
                writer.add(shapely.line_merge(MultiLineString(lines.tolist())))
        del current, previous
        ordered._mmap.close()
    edge_file.unlink()


def admin_sources(cache, region_cache, offline, available_only):
    with (region_cache / f"{REGION_REVISION}.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = {(row["boundaryISO"], row["boundaryType"]): row for row in csv.DictReader(stream)}

    def get_adm3(row):
        iso = row["boundaryISO"]
        name = f"geoBoundaries-{iso}-ADM3.geojson"
        url = f"https://media.githubusercontent.com/media/wmgeolab/geoBoundaries/{REGION_REVISION}/releaseData/gbOpen/{iso}/ADM3/{name}"
        path = cache / name
        stamp = path.with_suffix(".sha256")
        def digest(file):
            with file.open("rb") as stream:
                return hashlib.file_digest(stream, "sha256").hexdigest()
        if not (path.is_file() and stamp.is_file() and digest(path) == stamp.read_text(encoding="ascii")):
            if available_only:
                return None
            if offline:
                raise ValueError(f"Missing verified ADM3 source: {name}")
            part = path.with_suffix(".part")
            command = ["curl.exe", "--noproxy", "*", "-fsSL", "--connect-timeout", "15"]
            headers = subprocess.check_output([*command, "-I", "--max-time", "45", url], text=True)
            etags = re.findall(r'^ETag: "([0-9a-f]{64})"\s*$', headers, re.MULTILINE | re.IGNORECASE)
            if not etags:
                raise ValueError(f"Missing Git LFS SHA-256: {name}")
            sha = etags[-1].lower()
            for attempt in range(4):
                if part.is_file() and digest(part) == sha:
                    break
                result = subprocess.run([*command, "--max-time", "480", "-C", "-", "-o", str(part), url])
                if result.returncode in (0, 33) and part.is_file() and digest(part) != sha:
                    part.unlink()
            if not part.is_file() or digest(part) != sha:
                raise ValueError(f"Incomplete download or Git LFS SHA-256 mismatch: {name}")
            part.replace(path)
            stamp.write_text(sha, encoding="ascii")
        print(f"Verified {name}", flush=True)
        return path, row, url

    adm3_rows = [row for (_, level), row in sorted(rows.items()) if level == "ADM3"]
    with ThreadPoolExecutor(max_workers=12) as pool:
        detailed = [entry for entry in pool.map(get_adm3, adm3_rows) if entry is not None]
    existing = []
    for path in sorted((region_cache / REGION_REVISION).glob("*-ADM2.geojson")):
        iso = path.name.split("-")[1]
        url = f"https://media.githubusercontent.com/media/wmgeolab/geoBoundaries/{REGION_REVISION}/releaseData/gbOpen/{iso}/ADM2/{path.name}"
        existing.append((path, rows[iso, "ADM2"], url))
    missing = sorted({row["boundaryISO"] for row in adm3_rows} - {row["boundaryISO"] for _, row, _ in detailed})
    return existing + detailed, missing


def build_admin(importer, library, datasets):
    writer = importer.Segments("admin")
    for geometry, _ in importer.archive_geometries(library / "original/admin1.zip", (-180, -90, 180, 90)):
        writer.add(geometry)
    provenance = []
    for path, row, url in datasets:
        count = 0
        for feature in json.loads(path.read_bytes())["features"]:
            if feature.get("geometry"):
                writer.add(shapely.make_valid(shape(feature["geometry"])))
                count += 1
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        provenance.append(dict(url=url, sha256=sha, iso=row["boundaryISO"], level=row["boundaryType"],
                               license=row["boundaryLicense"], year=row["boundaryYearRepresented"],
                               source=row["boundarySource"], unitType=row["boundaryCanonical"], units=count))
    return writer.finish(), provenance


def build_history(importer, library):
    channels = []
    for year in importer.base.YEARS:
        writer = importer.Segments(f"history{year}", overview=False)
        source = library / "original" / f"world_{year}.geojson"
        for feature in json.loads(source.read_bytes())["features"]:
            if feature.get("geometry"):
                writer.add(shapely.make_valid(shape(feature["geometry"])))
        channels.append(writer.finish())
    return channels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Validate and use cached archives")
    parser.add_argument("--sources-only", action="store_true", help="Download and validate sources without compiling")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--admin-only", action="store_true", help="Refresh only the administrative channel of an existing global field")
    mode.add_argument("--history-only", action="store_true", help="Compile vector indexes for the existing historical snapshots")
    parser.add_argument("--available-admin", action="store_true", help="Compile only verified ADM3 sources already in the cache")
    args = parser.parse_args()
    importer = load_importer()
    base = importer.base
    library = importer.LIB
    cache = library / "detail/build-cache/global-original"
    cache.mkdir(parents=True, exist_ok=True)
    out = library / "detail/build-cache/global-field"
    region_cache = importer.ROOT / "b-Data/ModernBorders/generated/region-original"
    edge = math.pi * base.R
    base.BOUNDS = [-edge, -edge, edge, edge]
    base.CLIP = box(*base.BOUNDS)
    if args.history_only:
        if args.sources_only:
            parser.error("--history-only uses existing sources")
        metadata = json.loads((out / "dataset.json").read_bytes())
        importer.OUT = base.OUT = out
        metadata["historicalVectorIndexes"] = build_history(importer, library)
        publish_metadata(out, metadata)
        return
    datasets, missing_adm3 = admin_sources(cache, region_cache, args.offline, args.available_admin)
    if args.admin_only:
        if args.sources_only:
            return
        metadata = json.loads((out / "dataset.json").read_bytes())
        with tempfile.TemporaryDirectory(prefix="admin-", dir=out.parent) as work:
            importer.OUT = base.OUT = Path(work)
            channel, metadata["administrativeSources"] = build_admin(importer, library, datasets)
            metadata["channels"][1] = channel
            metadata["administrativeSourceRevision"] = REGION_REVISION
            metadata["missingCatalogADM3"] = missing_adm3
            for name in ("admin.segments", "admin.grid"):
                (Path(work) / name).replace(out / name)
            publish_metadata(out, metadata)
        return
    sources = []
    hydro = {"river": [], "divide": []}

    def record(path, url=None, license=None):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        sources.append(dict(file=path.relative_to(library).as_posix(), sha256=digest, url=url, license=license))
        return path

    for region in ("eu", "af", "as", "na", "sa", "au", "si", "ar"):
        for kind, directory, name in (
            ("river", "hydrorivers", f"HydroRIVERS_v10_{region}_shp.zip"),
            ("divide", "hydrobasins/standard", f"hybas_{region}_lev12_v1c.zip"),
        ):
            url = f"https://f000.backblazeb2.com/file/{directory}/{name}"
            path = hydro_archive(library, cache, name, url, args.offline)
            hydro[kind].append(record(path, url, "HydroSHEDS, Lehner & Grill (2013)"))
            print("Verified", name, flush=True)
    if args.sources_only:
        return

    out.mkdir(parents=True, exist_ok=True)
    importer.OUT = base.OUT = out
    channels = []
    for kind in ("modern", "admin", "river", "divide"):
        if kind == "admin":
            record(library / "original/admin1.zip", license="Natural Earth, public domain")
            channel, admin_provenance = build_admin(importer, library, datasets)
            channels.append(channel)
            continue
        writer = importer.Segments(kind)
        if kind == "modern":
            for geometry, _ in importer.archive_geometries(record(library / "original/modern.zip", license="Natural Earth, public domain"), (-180, -90, 180, 90)):
                writer.add(geometry)
        if kind == "river":
            for path in hydro[kind]:
                for geometry, _ in importer.archive_geometries(path, (-180, -90, 180, 90)):
                    writer.add(geometry)
        if kind == "divide":
            for path in hydro[kind]:
                shared_divides(importer, path, writer, out)
        channels.append(writer.finish())
    for year in base.YEARS:
        channel = base.Channel("history" + str(year), 2049)
        path = record(library / "original" / f"world_{year}.geojson", license="GPL-3.0, André Ourednik")
        for feature in json.loads(path.read_bytes())["features"]:
            if feature.get("geometry"):
                channel.add(shapely.make_valid(shape(feature["geometry"])))
        channels.append(channel.save())
    names = [(name, 0) for name in ("modern", "admin", "river", "divide")]
    names += [(f"history{year}", year) for year in base.YEARS]
    (out / "channels.txt").write_text(f"{len(names)}\n" + "".join(f"{name} {year}\n" for name, year in names), encoding="ascii")
    metadata = dict(schemaVersion=1, bounds=base.BOUNDS, crs="EPSG:3857", historicalYears=base.YEARS,
                    nativeSpacingProjectedMetres=256, geometryCompressionToleranceProjectedMetres=10,
                    channels=channels, sources=sources, calibratedProbability=False,
                    administrativeSourceRevision=REGION_REVISION, administrativeSources=admin_provenance,
                    missingCatalogADM3=missing_adm3,
                    historicalVectorIndexes=build_history(importer, library),
                    missingEvidence=["global dated province and county coverage", "independent global mountain ridge lines"])
    publish_metadata(out, metadata)
    print("Global boundary evidence compiled", flush=True)


def publish_metadata(out, metadata):
    temporary = out / "dataset.tmp"
    temporary.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(out / "dataset.json")


if __name__ == "__main__":
    main()
