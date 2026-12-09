"""Refine the packed historical atlas with dated OpenHistoricalMap territories."""

from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from functools import lru_cache
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
from tempfile import NamedTemporaryFile

import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import LineString, MultiPolygon, Polygon, shape
from shapely.ops import polygonize_full


START_YEAR = 1200
END_YEAR = 1806
EMPIRE = "Holy Roman Empire"
EMPIRE_RANGE_IDS = {EMPIRE, f"({EMPIRE})", f"{EMPIRE} Minor States"}
BOUNDS = (1.0, 45.5, 24.5, 56.0)
SNAPSHOT = "2026-12-04T19:54:11Z"
ARCHIVE = Path("OpenHistoricalMap/2026-12-04/hre-territories.json.gz")
ARCHIVE_SHA256 = "17e245f497be49a6a6b72fd0a9bc320895e397f05cf357eef99c5d9e460089d3"
SOURCE_URL = "https://wiki.openstreetmap.org/wiki/OpenHistoricalMap/Projects/Holy_Roman_Empire"
QUERY = '[out:json][timeout:120];relation["empire"="hre"]["boundary"="administrative"]["admin_level"~"^[3-7]$"];out body geom;way(r);out tags;'
SUPPLEMENT = ("hre-supplement.json.gz", "ba7418e7110b49fc70eca13afca876848fa8d754c849698b5b66f87b4e3c03bf")
OUTLINES = ("hre-outlines.json.gz", "e1455842d979597c68ede1953687a081ee500fe96bb393dca8aa8688faafafa0")
CIRCLES = ("hre-circles.json.gz", "e3910b5ce1a98a153babdb6452d19cb01293f66edf8ebc73a5bf9c5a27588d72")
RHINE_ARCHIVE = Path("RhenishElectorates/2026-12-05/rhine-electorates.geojson")
EMPTY_OUTLINE = Polygon()
SIMPLIFY_M = 80
TERRITORY_TYPES = {
    "county", "duchy", "electorate", "free_city", "grand_duchy", "imperial_abbey",
    "imperial_county", "kingdom", "landgraviate", "lordship", "margraviate",
    "prince_archbishopric", "prince_bishopric", "prince_provostry", "princely_abbey",
    "princely_county", "principality", "republic",
}
UNDESIGNATED_TERRITORIES = {
    "Cambrésis", "County of Clermont-en-Argonne", "Dithmarschen", "Erfurt Territory",
    "Friesland", "Grafschaft Limburg", "Grafschaft Schaumburg hessischen Anteils",
    "Hanau-Lichtenberg", "Hesse-Hanau", "Landen van Overmaas", "Lordship of Rheda",
    "Pyrmont", "Sayn-Wittgenstein-Hohenstein", "Sundgau", "Vest Recklinghausen",
}
NAME_OVERRIDES = {
    2830781: "Free Imperial City of Wissembourg",
    2832824: "Free Imperial City of Weißenburg",
}
# Cliopatria and the post-1800 base use different IDs for these territories.
# Keep foreign and composite powers eligible for clipping to the sourced exclusion area.
LEGACY_GERMAN_IDS = {
    "Brandenburg-Prussia", "Confederation of the Rhine", "County of Brabant",
    "County of Flanders", "County of Holland", "County of Savoy", "Duchy of Anhalt",
    "Duchy of Austria", "Duchy of Bavaria", "Duchy of Brabant", "Duchy of Lorraine",
    "Duchy of Luxembourg", "Duchy of Mecklenburg", "Duchy of Nassau", "Duchy of Oldenburg",
    "Duchy of Prussia", "Duchy of Silesia", "Duchy of Styria", "Duchy of Swabia",
    "Electorate of Baden", "Electorate of Bavaria", "Electorate of Brandenburg",
    "Electorate of Cologne", "Electorate of Hanover", "Electorate of Hesse",
    "Electorate of Mainz", "Electorate of Salzburg", "Electorate of Saxony",
    "Electorate of Trier", "Electorate of Württemberg", "Free City of Bremen", "Free City of Lübeck",
    "Free County of Burgundy",
    "German Territories (Unresolved in 1806)", "Grand Duchy of Baden", "Grand Duchy of Berg",
    "Grand Duchy of Hesse", "Grand Duchy of Saxe-Weimar-Eisenach", "Grand Duchy of Würzburg",
    "Holy Roman Empire", "Holy Roman Empire Minor States", "House of Ascania",
    "House of Habsburg", "House of Hohenstaufen", "House of Luxembourg", "House of Wittelsbach",
    "Kingdom of Arles", "Kingdom of Bavaria", "Kingdom of Bohemia", "Kingdom of Hanover",
    "Kingdom of Prussia", "Kingdom of Saxony", "Kingdom of Württemberg",
    "Liechtenstein", "Margraviate of Baden", "Margraviate of Brandenburg", "Margraviate of Moravia",
    "Palatinate", "Patriarchate of Aquileia", "Principality of Hohenzollern-Sigmaringen",
    "Principality of Liechtenstein", "Principality of Lippe", "Principality of Regensburg",
    "Principality of Regensberg", "Principality of Reuss-Gera", "Principality of Waldeck and Pyrmont",
    "Saxe-Altenburg",
}
ZH_NAMES = {
    "Duchy of Swabia": "施瓦本公国",
    "Duchy of Bavaria": "巴伐利亚公国",
    "Electorate of Bavaria": "巴伐利亚选侯国",
    "Electorate of Brandenburg": "勃兰登堡选侯国",
    "Free Imperial City of Augsburg": "奥格斯堡帝国自由市",
    "Free Imperial City of Cologne": "科隆帝国自由市",
    "Free Imperial City of Nuremberg": "纽伦堡帝国自由市",
    "Free Imperial City of Ulm": "乌尔姆帝国自由市",
    "Free and Hanseatic City of Lübeck": "吕贝克自由汉萨市",
    "Prince-Bishopric of Bamberg": "班贝格采邑主教领",
    "Prince-Bishopric of Passau": "帕绍采邑主教领",
    "Prince-Bishopric of Würzburg": "维尔茨堡采邑主教领",
}


def atlas_base(index_path):
    """Return the unrefined atlas even when the active index already has the overlay."""
    manifest = json.loads(index_path.read_bytes())
    overlay = manifest.get("source", {}).get("holyRomanEmpire")
    if overlay:
        index_path = index_path.with_name(overlay["baseIndex"])
        manifest = json.loads(index_path.read_bytes())
    return index_path, manifest


def annual_date(value, end=False):
    if re.fullmatch(r"\d{4}", value):
        year = int(value)
        return date(year + int(end), 1, 1)
    if re.fullmatch(r"\d{4}-\d{2}", value):
        year, month = map(int, value.split("-"))
        return date(year + (end and month == 12), month % 12 + 1 if end else month, 1)
    return date.fromisoformat(value)


def polygonal(geom):
    if geom is None or geom.is_empty:
        return Polygon()
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    if geom.geom_type == "GeometryCollection":
        return shapely.union_all([polygonal(part) for part in geom.geoms])
    return Polygon()


def dissolve(parts, disjoint=False):
    if len(parts) == 1:
        return parts[0]
    if disjoint and parts:
        try:
            coverage = shapely.coverage_union_all(parts)
            if coverage.is_valid and math.isclose(coverage.area, sum(part.area for part in parts), rel_tol=1e-10):
                return coverage
        except shapely.errors.GEOSException:
            pass
    return shapely.union_all(parts)


def relation_geometry(relation, project):
    lines = {"outer": [], "inner": []}
    seen = set()
    for member in relation["members"]:
        role, ref = member["role"], member["ref"]
        if member["type"] != "way" or role not in lines or (role, ref) in seen:
            continue
        points = member.get("geometry") or []
        if len(points) < 2 or any(point is None for point in points):
            return Polygon()
        seen.add((role, ref))
        coords = np.array([(point["lon"], point["lat"]) for point in points])
        lines[role].append(LineString(project(coords)))
    shells, _, _, _ = polygonize_full(lines["outer"])
    holes, _, _, _ = polygonize_full(lines["inner"])
    shell_list = sorted(shells.geoms, key=lambda poly: poly.area)
    assigned_holes = defaultdict(list)
    for hole in holes.geoms:
        for i, shell in enumerate(shell_list):
            if shell.covers(hole):
                assigned_holes[i].append(hole)
                break
    return polygonal(shapely.union_all([
        shell.difference(shapely.union_all(assigned_holes[i])) if i in assigned_holes else shell
        for i, shell in enumerate(shell_list)
    ]))


def read_snapshot(archive, expected_sha256):
    raw = gzip.decompress(archive.read_bytes())
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"OpenHistoricalMap snapshot SHA-256 differs: {archive}")
    dataset = json.loads(raw)
    relations = [entry for entry in dataset["elements"] if entry["type"] == "relation"]
    ways = {entry["id"]: entry.get("tags", {}) for entry in dataset["elements"] if entry["type"] == "way"}
    metadata = {
        "snapshot": dataset["osm3s"]["timestamp_osm_base"],
        "archive": ARCHIVE.with_name(archive.name).as_posix(),
        "sha256Uncompressed": expected_sha256,
        "relationIds": sorted(entry["id"] for entry in relations),
    }
    return relations, ways, metadata


def relation_credits(relation, ways):
    for m in relation["members"]:
        if m["type"] != "way":
            continue
        way = ways.get(m["ref"], {})
        if way.get("license"):
            yield way["license"], way.get("source", ""), way.get("attribution", "")


def read_territories(snapshots, scope, project, clip_land):
    territories, credits, skipped = [], set(), Counter()
    seen = set()
    for relation, ways, curated in snapshots:
        tags = relation["tags"]
        ref = relation["id"]
        if ref in seen:
            continue
        name = NAME_OVERRIDES.get(ref, tags.get("name:en") or tags.get("name"))
        if not name or (not curated and tags.get("border_type") not in TERRITORY_TYPES
                        and name not in UNDESIGNATED_TERRITORIES
                        and not (tags.get("admin_level") == "4" and not tags.get("border_type"))
                        and name != "Brandenburg"):
            skipped["otherHierarchy"] += 1
            continue
        start = annual_date(tags["start_date"])
        end = annual_date(tags["end_date"], end=True)
        if end <= date(START_YEAR, 12, 31) or start > date(END_YEAR, 12, 31):
            skipped["outsideYears"] += 1
            continue
        source_geom = relation_geometry(relation, project).intersection(scope)
        if source_geom.is_empty:
            skipped["emptyOrOutsideExtent"] += 1
            continue
        geom = polygonal(clip_land(source_geom))
        geom = polygonal(shapely.set_precision(geom.simplify(SIMPLIFY_M, preserve_topology=True), 1))
        if geom.is_empty:
            skipped["outsideLand"] += 1
            continue
        if name == "Brandenburg":
            name = "Electorate of Brandenburg"
        zh_name = tags.get("name:zh-Hans") or tags.get("name:zh") or ZH_NAMES.get(name)
        territories.append((ref, name, zh_name, start, end, geom))
        seen.add(ref)
        credits.update(relation_credits(relation, ways))
    if not territories:
        raise ValueError("OpenHistoricalMap snapshot has no usable HRE territories")
    return territories, sorted(credits), dict(skipped)


def read_exclusion_outlines(outlines, circles, ways, scope, project):
    """Imperial outlines and dated subdivisions remove obsolete outlines from composite powers."""
    credits = set()
    area_by_id = {}

    def area(relation):
        ref = relation["id"]
        if ref not in area_by_id:
            geom = polygonal(relation_geometry(relation, project).intersection(scope))
            area_by_id[ref] = polygonal(shapely.set_precision(geom.simplify(SIMPLIFY_M), 1))
            if not geom.is_empty:
                credits.update(relation_credits(relation, ways))
        return area_by_id[ref]

    def active(relation, stamp):
        tags = relation["tags"]
        return annual_date(tags["start_date"]) <= stamp < annual_date(tags["end_date"], end=True)

    masks = {}
    by_year = {}
    circles_by_id = {relation["id"]: relation for relation in circles}
    for year in range(START_YEAR, END_YEAR + 1):
        stamp = date(END_YEAR, 8, 5) if year == END_YEAR else date(year, 12, 31)
        empire = next((relation for relation in outlines if active(relation, stamp)), None)
        sources = []
        if empire and not area(empire).is_empty:
            sources.append(empire)
        elif empire:
            for member in empire["members"]:
                if member["type"] == "relation" and member["role"] == "subarea":
                    child = circles_by_id.get(member["ref"])
                    if child and active(child, stamp) and not area(child).is_empty:
                        sources.append(child)
        key = tuple(sorted(relation["id"] for relation in sources))
        if key not in masks:
            masks[key] = polygonal(dissolve([area(relation) for relation in sources]))
            shapely.prepare(masks[key])
        by_year[year] = (key, masks[key])
    return by_year, credits


def resolve_territories(rows, merged_cache, resolved_cache):
    """Give small territories priority at overlaps to retain enclaves and city-states."""
    named = defaultdict(list)
    for ref, name, _, _, _, geom in rows:
        named[name].append((ref, geom))
    assembled = []
    for name, parts in named.items():
        key = tuple(ref for ref, _ in parts)
        if key not in merged_cache:
            merged_cache[key] = dissolve([geom for _, geom in parts])
        assembled.append((name, key, merged_cache[key]))
    candidates = sorted(
        assembled, key=lambda item: (item[2].area, item[0]),
    )
    geometries = [geom for _, _, geom in candidates]
    tree = STRtree(geometries)
    resolved = {}
    for i, (name, ids, geom) in enumerate(candidates):
        cut_indices = [j for j in sorted(tree.query(geom, predicate="intersects")) if j < i]
        key = (ids, tuple(candidates[j][1] for j in cut_indices))
        if key not in resolved_cache:
            cuts = [geometries[j] for j in cut_indices]
            # Clip to the smaller target before dissolving overlapping neighbours.
            if len(cuts) > 1:
                cuts = [piece for cut in cuts if not (piece := polygonal(cut.intersection(geom))).is_empty]
            resolved_cache[key] = polygonal(geom.difference(dissolve(cuts))) if cuts else geom
        detail = resolved_cache[key]
        if not detail.is_empty:
            resolved[name] = detail
    return resolved


def read_shape_rings(stream, record):
    stream.seek(record["byteOffset"])
    blob = stream.read(record["byteLength"])
    if len(blob) != record["byteLength"]:
        raise ValueError("Truncated historical atlas shape")
    count = struct.unpack_from("<I", blob, 32)[0]
    part_views = list(struct.iter_unpack("<4f2I", blob[36:36 + count * 24]))
    counts_at = 36 + count * 24
    ring_count, point_count = struct.unpack_from("<2I", blob, counts_at)
    ring_lengths = np.frombuffer(blob, dtype="<u4", count=ring_count, offset=counts_at + 8)
    points = np.frombuffer(blob, dtype="<f4", count=point_count * 2,
                           offset=counts_at + 8 + ring_count * 4).reshape(-1, 2)
    rings = np.split(points, np.cumsum(ring_lengths, dtype=np.int64)[:-1])
    return part_views, rings


def iter_shape_parts(stream, record, bounds=None):
    part_views, rings = read_shape_rings(stream, record)
    for x0, y0, x1, y1, first, n in part_views:
        if bounds is None or (x0 <= bounds[2] and x1 >= bounds[0] and y0 <= bounds[3] and y1 >= bounds[1]):
            yield Polygon(rings[first], rings[first + 1:first + n])


def decode_shape(stream, record):
    parts = list(iter_shape_parts(stream, record))
    multi = MultiPolygon(parts)
    return multi if multi.is_valid else polygonal(dissolve([shapely.make_valid(part) for part in parts]))


def splice_atlas(manifest, base, output, territories, exclusions, bounds, pack_parts, polygon_parts, area_km2,
                 *, year_range=(START_YEAR, END_YEAR), excluded_ids=LEGACY_GERMAN_IDS,
                 preserve_free_cities=False):
    first_year, last_year = year_range
    polities = [dict(polity) for polity in manifest["polities"]]
    indices = {polity["id"]: i for i, polity in enumerate(polities)}
    source_names = {name: zh for _, name, zh, *_ in territories}
    records = manifest["records"]
    ids = [polity["id"] for polity in polities]
    names = [canonical_name(name) for name in ids]
    bx0, by0, bx1, by1 = bounds

    def in_scope(record):
        a, b, c, d = record["bounds"]
        return (record["fromYear"] <= last_year and record["toYear"] >= first_year
                and a <= bx1 and c >= bx0 and b <= by1 and d >= by0)

    scoped = {names[r["polityIndex"]] for r in records if in_scope(r)}
    excluded = excluded_ids if preserve_free_cities else excluded_ids | source_names.keys()
    scoped.update(excluded & set(names))
    scoped.update(source_names.keys() & set(names))
    by_name = defaultdict(list)
    result = []
    for i, record in enumerate(records):
        if names[record["polityIndex"]] not in scoped:
            result.append(record)
            continue
        first, last = record["fromYear"], record["toYear"]
        if first < first_year:
            result.append({**record, "toYear": min(last, first_year - 1)})
        if last > last_year:
            result.append({**record, "fromYear": max(first, last_year + 1)})
        if first <= last_year and last >= first_year and names[record["polityIndex"]] not in excluded:
            by_name[names[record["polityIndex"]]].append(i)

    @lru_cache(maxsize=128)
    def original(offset, size):
        return decode_shape(base, {"byteOffset": offset, "byteLength": size})

    def original_geometry(record):
        return original(record["byteOffset"], record["byteLength"])

    new_shapes = {}

    def packed(geom, idx):
        blob, limits = pack_parts(polygon_parts(geom))
        if not blob:
            return None
        key = hashlib.sha256(blob).digest()
        if key not in new_shapes:
            new_shapes[key] = output.tell()
            output.write(blob)
        return {"polityIndex": idx, "area": round(area_km2(geom), 2), "bounds": limits,
                "byteOffset": new_shapes[key], "byteLength": len(blob)}

    def polity_index(name):
        if name not in indices:
            indices[name] = len(polities)
            polity = {"id": name, "name": name}
            zh = source_names.get(name) or ZH_NAMES.get(name)
            if zh:
                polity["zhName"] = zh
            polities.append(polity)
        return indices[name]

    for seq in by_name.values():
        seq.sort(key=lambda i: record_priority(polities, records[i]))

    detail_signature = previous_snapshot = None
    details = {}
    lengths = {}
    open_records = {}
    merged_details, resolved_details = {}, {}
    revised_base, clipped_base, packed_details = {}, {}, {}
    for year in range(first_year, last_year + 1):
        stamp = date(year, 12, 31)
        active = [row for row in territories if row[3] <= stamp < row[4]]
        base_ids = tuple(
            next((i for i in seq if records[i]["fromYear"] <= year <= records[i]["toYear"]), None)
            for seq in by_name.values()
        )
        # The regional sources do not resolve the self-governing imperial cities
        # already mapped separately at larger scales.
        protected_ids = tuple(
            i for i in base_ids if i is not None and preserve_free_cities
            and names[records[i]["polityIndex"]].startswith("Free Imperial City of ")
            and in_scope(records[i])
        )
        signature = (tuple(row[0] for row in active), protected_ids)
        if signature != detail_signature:
            detail_signature = signature
            for i in protected_ids:
                record = records[i]
                active.append((-1 - i, names[record["polityIndex"]], None, stamp, stamp, original_geometry(record)))
            details = resolve_territories(active, merged_details, resolved_details)
            for i in protected_ids:
                details.pop(names[records[i]["polityIndex"]], None)
            detail_shapes = list(details.values())
            tree = STRtree(detail_shapes)
        lengths[str(year)] = len(details)
        outline_ids, outline = exclusions.get(year, ((), EMPTY_OUTLINE))
        snapshot = (signature, base_ids, outline_ids)
        if snapshot != previous_snapshot:
            previous_snapshot = snapshot
            current = []
            for i in base_ids:
                if i is None:
                    continue
                record = records[i]
                if i in protected_ids:
                    current.append(record)
                    continue
                if preserve_free_cities and names[record["polityIndex"]] in details:
                    continue
                extent = shapely.box(*record["bounds"])
                hit_indices = sorted(tree.query(extent))
                has_outline = outline.intersects(extent)
                if not has_outline and not hit_indices:
                    current.append(record)
                    continue
                outline_key = outline_ids if has_outline else ()
                key = (i, outline_key, tuple(id(detail_shapes[j]) for j in hit_indices))
                if key in revised_base:
                    if revised_base[key]:
                        current.append(revised_base[key])
                    continue
                original_geom = original_geometry(record)
                if has_outline:
                    clip_key = (record["byteOffset"], record["byteLength"], outline_ids)
                    if clip_key not in clipped_base:
                        clipped_base[clip_key] = (polygonal(original_geom.difference(outline))
                                                  if outline.intersects(original_geom) else original_geom)
                    geom = clipped_base[clip_key]
                else:
                    geom = original_geom
                if hit_indices and not geom.is_empty:
                    shapely.prepare(geom)
                    cuts = [
                        piece for j in hit_indices
                        if geom.intersects(detail_shapes[j])
                        and not (piece := polygonal(detail_shapes[j].intersection(geom))).is_empty
                    ]
                    if cuts:
                        geom = polygonal(geom.difference(dissolve(cuts, disjoint=True)))
                new = (record if geom is original_geom else packed(geom, record["polityIndex"])) if not geom.is_empty else None
                revised_base[key] = new
                if new:
                    current.append(new)
            for name, geom in details.items():
                key = (name, id(geom))
                if key not in packed_details:
                    packed_details[key] = packed(geom, polity_index(name))
                new = packed_details[key]
                if new:
                    current.append(new)
        next_open_records = {}
        for record in current:
            key = (record["polityIndex"], record["byteOffset"], record["byteLength"], record["area"])
            interval = open_records.get(key)
            if interval is None:
                interval = {**record, "fromYear": year, "toYear": year}
                result.append(interval)
            else:
                interval["toYear"] = year
            next_open_records[key] = interval
        open_records = next_open_records
        if year in (first_year, last_year) or year % 100 == 0:
            label = "Rhine" if preserve_free_cities else "HRE"
            print(f"  {label} {year}: {len(details)} mapped territories", flush=True)
    return polities, result, lengths


def refine_atlas(index_path, archive, scope, project, clip_land, pack_parts, polygon_parts, area_km2):
    root = index_path.parent
    base_index, manifest = atlas_base(index_path)
    old_binary = root / manifest["binFile"]
    base_bytes = base_index.read_bytes()
    base_digest = hashlib.sha256(base_bytes).hexdigest()
    saved_base = root / f"history-regions-base-{base_digest[:16]}.json"
    primary, primary_ways, _ = read_snapshot(archive, ARCHIVE_SHA256)
    supplement, extra_ways, supplement_source = read_snapshot(archive.with_name(SUPPLEMENT[0]), SUPPLEMENT[1])
    territories, credits, skipped = read_territories(
        [(relation, primary_ways, False) for relation in primary]
        + [(relation, extra_ways, True) for relation in supplement], scope, project, clip_land,
    )
    print(f"Loaded {len(territories)} dated OpenHistoricalMap boundaries", flush=True)
    outlines, outline_ways, outline_source = read_snapshot(archive.with_name(OUTLINES[0]), OUTLINES[1])
    circles, circle_ways, circle_source = read_snapshot(archive.with_name(CIRCLES[0]), CIRCLES[1])
    exclusions, outline_credits = read_exclusion_outlines(
        outlines, circles, outline_ways | circle_ways, scope, project,
    )
    credits = sorted(set(credits) | outline_credits)

    def source(counts):
        return {
            "name": "OpenHistoricalMap contributors",
            "url": SOURCE_URL, "license": "CC0 1.0; specified ways CC BY 4.0",
            "attribution": [{"license": license, "source": source, "credit": credit}
                            for license, source, credit in credits],
            "snapshot": SNAPSHOT, "archive": ARCHIVE.as_posix(), "sha256Uncompressed": ARCHIVE_SHA256,
            "overpassQuery": QUERY, "yearRange": [START_YEAR, END_YEAR], "boundsWgs84": BOUNDS,
            "yearSample": "December 31; precise end dates are exclusive, year-only end dates inclusive",
            "simplifyProjectedMeters": SIMPLIFY_M, "countByYear": counts, "skippedRelations": skipped,
            "legacyInScope": "excluded",
            "supplementSource": supplement_source, "outlineSource": outline_source, "circleSource": circle_source,
            "exclusionRelationsByYear": {str(year): refs for year, (refs, _) in exclusions.items() if refs},
            "baseIndex": saved_base.name, "baseIndexSha256": base_digest,
        }

    if not saved_base.exists():
        saved_base.write_bytes(base_bytes)

    def compile_regions(base, output):
        return splice_atlas(manifest, base, output, territories, exclusions, scope.bounds,
                            pack_parts, polygon_parts, area_km2)

    write_atlas(index_path, manifest, old_binary, compile_regions, "holyRomanEmpire", source, "hre")


def refine_rhine(index_path, archive, project, pack_parts, polygon_parts, area_km2):
    root = index_path.parent
    base_index = index_path.read_bytes()
    manifest = json.loads(base_index)
    if manifest.get("source", {}).get("holyRomanEmpire", {}).get("legacyInScope") != "excluded":
        raise ValueError("Compile the strict Holy Roman Empire atlas before adding the Rhine source")
    raw = archive.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    old_patch = manifest["source"].get("rhineElectorates")
    if old_patch and old_patch["sha256"] == digest:
        return
    if old_patch:
        base_path = root / old_patch["baseIndex"]
        base_index = base_path.read_bytes()
        if hashlib.sha256(base_index).hexdigest() != old_patch["baseIndexSha256"]:
            raise ValueError("The Rhine supplement base index failed its checksum")
        manifest = json.loads(base_index)
    else:
        base_path = root / f"history-regions-rhine-base-{hashlib.sha256(base_index).hexdigest()[:16]}.json"
        if not base_path.exists():
            base_path.write_bytes(base_index)
    data = json.loads(raw)
    territories = []
    for i, feature in enumerate(data["features"]):
        props = feature["properties"]
        first, last = props["fromYear"], props["toYear"]
        if not START_YEAR <= first <= last <= END_YEAR or props["reference"] not in data["references"]:
            raise ValueError(f"Invalid Rhine feature time or reference at index {i}")
        geom = shape(feature["geometry"])
        if geom.is_empty or not geom.is_valid or geom.geom_type not in ("Polygon", "MultiPolygon"):
            raise ValueError(f"Invalid Rhine feature geometry at index {i}")
        geom = polygonal(shapely.transform(geom, project))
        territories.append((f"rhine-{i}", props["name"], props.get("zhName"),
                            date(first, 1, 1), date(last + 1, 1, 1), geom))
    first_year = min(row[3].year for row in territories)
    last_year = max(row[4].year - 1 for row in territories)
    extents = np.asarray([row[-1].bounds for row in territories])
    bounds = (*np.min(extents[:, :2], axis=0), *np.max(extents[:, 2:], axis=0))

    def source(counts):
        return {
            "archive": RHINE_ARCHIVE.as_posix(), "sha256": digest,
            "references": data["references"], "yearRange": [first_year, last_year], "countByYear": counts,
            "sections": [feature["properties"] for feature in data["features"]],
            "baseIndex": base_path.name, "baseIndexSha256": hashlib.sha256(base_index).hexdigest(),
        }

    def compile_regions(base, output):
        return splice_atlas(manifest, base, output, territories, {}, bounds, pack_parts, polygon_parts,
                            area_km2, year_range=(first_year, last_year), excluded_ids=frozenset(),
                            preserve_free_cities=True)

    write_atlas(index_path, manifest, root / manifest["binFile"], compile_regions,
                "rhineElectorates", source, "rhine")


def add_empire_cover(manifest, previous, original, legacy, output, exclusions, outline_refs,
                     scope, clip_land, pack_parts, polygon_parts, area_km2):
    """Append only the imperial land left after subtracting all displayed polities."""
    last_year = END_YEAR - 1
    polities = list(manifest["polities"])
    empire_idx = next((i for i, p in enumerate(polities) if p["id"] == EMPIRE), len(polities))
    if empire_idx == len(polities):
        polities.append({"id": EMPIRE, "name": EMPIRE, "zhName": "神圣罗马帝国"})

    def shape_id(record):
        return record["byteOffset"], record["byteLength"]

    def decode(stream, offset, length):
        return decode_shape(stream, {"byteOffset": offset, "byteLength": length})

    records = list(manifest["records"])
    nearby = set()
    for record in records:
        if (record["fromYear"] <= last_year and record["toYear"] >= START_YEAR
                and scope.intersects(shapely.box(*record["bounds"]))):
            name = polities[record["polityIndex"]]["id"]
            if name in EMPIRE_RANGE_IDS:
                raise ValueError("Imperial cover requires a detailed atlas without an existing cover")
            nearby.add(canonical_name(name))
    candidates = defaultdict(list)
    for record in records:
        if record["fromYear"] <= last_year and record["toYear"] >= START_YEAR:
            name = canonical_name(polities[record["polityIndex"]]["id"])
            if name in nearby:
                candidates[name].append(record)
    for entries in candidates.values():
        entries.sort(key=lambda record: record_priority(polities, record))
    base_ranges = [
        record for record in legacy["records"]
        if legacy["polities"][record["polityIndex"]]["id"] in EMPIRE_RANGE_IDS
        and record["fromYear"] <= last_year and record["toYear"] >= START_YEAR
    ]

    @lru_cache(maxsize=160)
    def detail_shape(offset, length):
        return decode(previous, offset, length)

    @lru_cache(maxsize=None)
    def land_outline(refs):
        return polygonal(clip_land(exclusions_by_ref[refs]))

    @lru_cache(maxsize=None)
    def old_outline(offset, length):
        return polygonal(decode(original, offset, length).intersection(scope))

    @lru_cache(maxsize=None)
    def overview_shape(refs, base_shapes):
        pieces = [land_outline(refs)] if refs else []
        pieces.extend(old_outline(*key) for key in base_shapes)
        return polygonal(dissolve(pieces))

    @lru_cache(maxsize=1600)
    def cut_shape(footprint_key, key):
        footprint = overview_shape(*footprint_key)
        return polygonal(detail_shape(*key).intersection(footprint))

    exclusions_by_ref = {refs: geom for refs, geom in exclusions.values()}
    by_year, packed_shapes = {}, {}
    previous_key = region = None
    for year in range(START_YEAR, END_YEAR):
        refs, _ = exclusions.get(year, ((), EMPTY_OUTLINE))
        has_full_outline = len(refs) == 1 and refs[0] in outline_refs
        base_shapes = tuple(sorted({
            shape_id(record) for record in base_ranges if record["fromYear"] <= year <= record["toYear"]
        })) if not has_full_outline else ()
        footprint_key = (refs, base_shapes)
        footprint = overview_shape(*footprint_key)
        shapely.prepare(footprint)
        if footprint.is_empty:
            raise ValueError(f"No imperial coverage source for AD {year}")
        displayed = (
            next((record for record in entries if record["fromYear"] <= year <= record["toYear"]), None)
            for entries in candidates.values()
        )
        cuts = tuple(sorted({
            shape_id(record) for record in displayed
            if record is not None and footprint.intersects(shapely.box(*record["bounds"]))
        }))
        key = (footprint_key, cuts)
        if key != previous_key:
            previous_key = key
            gaps = polygonal(footprint.difference(dissolve([
                geom for cut in cuts if not (geom := cut_shape(footprint_key, cut)).is_empty
            ])))
            blob, limits = pack_parts(polygon_parts(gaps))
            if blob:
                digest = hashlib.sha256(blob).digest()
                if digest not in packed_shapes:
                    packed_shapes[digest] = output.tell()
                    output.write(blob)
                offset = packed_shapes[digest]
                if region and region["byteOffset"] == offset:
                    region["toYear"] = year
                else:
                    region = {
                        "polityIndex": empire_idx, "fromYear": year, "toYear": year,
                        "area": round(area_km2(gaps), 2), "bounds": limits,
                        "byteOffset": offset, "byteLength": len(blob),
                    }
                    records.append(region)
            else:
                region = None
        elif region:
            region["toYear"] = year
        by_year[str(year)] = {
            "outlineRelations": refs,
            "usesCliopatriaOverview": bool(base_shapes),
        }
        if year % 100 == 0 or year == last_year:
            print(f"  Imperial cover {year}: {region['area'] if region else 0:,.0f} km²", flush=True)
    return polities, records, by_year


def canonical_name(name):
    return name[1:-1] if name.startswith("(") and name.endswith(")") else name


def record_priority(polities, record):
    name = polities[record["polityIndex"]]["id"]
    return (name != canonical_name(name), record["toYear"] - record["fromYear"], -record["area"])


def refine_empire_cover(index_path, archive, scope, project, clip_land, pack_parts, polygon_parts, area_km2):
    base_bytes = index_path.read_bytes()
    manifest = json.loads(base_bytes)
    hre = manifest.get("source", {}).get("holyRomanEmpire")
    if not hre or hre.get("legacyInScope") != "excluded":
        raise ValueError("Compile the detailed Holy Roman Empire atlas before adding its overall cover")
    if manifest["source"].get("holyRomanEmpireCover"):
        return

    root = index_path.parent
    original_index = root / hre["baseIndex"]
    original_bytes = original_index.read_bytes()
    if hashlib.sha256(original_bytes).hexdigest() != hre["baseIndexSha256"]:
        raise ValueError("The original imperial range index failed its checksum")
    legacy = json.loads(original_bytes)
    outlines, outline_ways, outline_source = read_snapshot(archive.with_name(OUTLINES[0]), OUTLINES[1])
    circles, circle_ways, circle_source = read_snapshot(archive.with_name(CIRCLES[0]), CIRCLES[1])
    exclusions, _ = read_exclusion_outlines(outlines, circles, outline_ways | circle_ways, scope, project)
    outline_refs = {relation["id"] for relation in outlines}
    digest = hashlib.sha256(base_bytes).hexdigest()
    saved_base = root / f"history-regions-cover-base-{digest[:16]}.json"
    if not saved_base.exists():
        saved_base.write_bytes(base_bytes)

    def compile_regions(base, output):
        with (root / legacy["binFile"]).open("rb") as original:
            return add_empire_cover(manifest, base, original, legacy, output, exclusions, outline_refs,
                                    scope, clip_land, pack_parts, polygon_parts, area_km2)

    def source(outlines_by_year):
        return {
            "name": EMPIRE, "yearRange": [START_YEAR, END_YEAR - 1], "boundsWgs84": BOUNDS,
            "baseIndex": saved_base.name, "baseIndexSha256": digest,
            "outlineSource": outline_source, "circleSource": circle_source,
            "legacyOutlineIds": sorted(EMPIRE_RANGE_IDS), "outlineByYear": outlines_by_year,
        }

    write_atlas(index_path, manifest, root / manifest["binFile"], compile_regions,
                "holyRomanEmpireCover", source, "hre-cover")


def write_atlas(index_path, manifest, old_binary, compile_regions, source_key, source, suffix):
    root = index_path.parent
    with NamedTemporaryFile(dir=root, prefix="history-hre-", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with old_binary.open("rb") as base, temporary.open("w+b") as output:
            if base.read(16)[:8] != struct.pack("<4sI", b"NMHR", 1):
                raise ValueError(f"Invalid NMHR v1 atlas: {old_binary}")
            output.write(bytes(16))
            shutil.copyfileobj(base, output)
            polities, records, counts = compile_regions(base, output)
            output.seek(0)
            output.write(struct.pack("<4s3I", b"NMHR", 1, len(records), 0))
            output.flush()
            output.seek(0)
            digest = hashlib.file_digest(output, "sha256").hexdigest()
        binary = root / f"history-regions-{suffix}-{digest[:20]}.bin"
        if binary.exists():
            with binary.open("rb") as existing:
                if hashlib.file_digest(existing, "sha256").hexdigest() != digest:
                    raise ValueError(f"Existing historical atlas checksum differs: {binary}")
        else:
            temporary.replace(binary)
        changes = {manifest["minYear"], manifest["maxYear"]}
        for record in records:
            changes.add(record["fromYear"])
            if record["toYear"] < manifest["maxYear"]:
                changes.add(record["toYear"] + 1)
        manifest.update(
            binFile=binary.name, binSha256=digest, builtUTC=datetime.now(timezone.utc).isoformat(),
            polities=polities, polityCount=len(polities), records=records, recordCount=len(records),
            uniqueShapeCount=len({r["byteOffset"] for r in records}), changeYears=sorted(changes),
        )
        manifest["source"][source_key] = source(counts)
        with NamedTemporaryFile(dir=root, prefix="history-hre-index-", suffix=".tmp", delete=False) as stream:
            index_tmp = Path(stream.name)
            stream.write(json.dumps(manifest, ensure_ascii=False, separators=(",", ":")).encode())
        try:
            os.replace(index_tmp, index_path)
        finally:
            index_tmp.unlink(missing_ok=True)
        print(f"Activated {binary.name} with {len(records)} atlas records", flush=True)
    finally:
        temporary.unlink(missing_ok=True)
