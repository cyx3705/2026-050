"""Align the divided-Germany map to the shared boundaries of the modern Länder."""

from collections import defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import shapely
from shapely.geometry import LineString, shape
from shapely.ops import split, transform

from history.historical_hre import canonical_name, decode_shape, dissolve, polygonal, write_atlas
from regions.region_index_io import project_3857


ARCHIVE = Path("b-Data/源数据/OSM-Europe-Modern/german-state-frontier-2026-11-16.osm.json.gz")
PLANET = Path("b-Data/源数据/90g数据暂存/planet-261116.osm.pbf")
SOURCE_KEY = "germanStateFrontier"
EAST = "East Germany"
WEST = "West Germany"
EAST_STATES = {"DE-BB", "DE-BE", "DE-MV", "DE-SN", "DE-ST", "DE-TH"}


def extract_frontier(planet, archive):
    """Archive the ways present in both an eastern and a western state relation."""
    import osmium

    def collect(path):
        relations = {}
        states = defaultdict(set)
        for relation in osmium.FileProcessor(path, osmium.osm.RELATION).with_filter(
            osmium.filter.TagFilter(("admin_level", "4")),
        ):
            code = relation.tags.get("ISO3166-2", "")
            if not code.startswith("DE-") or len(code) != 5:
                continue
            relations[code] = relation.id
            for member in relation.members:
                if member.type == "w" and member.role in ("", "outer", "inner"):
                    states[member.ref].add(code)
            if len(relations) == 16:
                break
        if len(relations) != 16 or not EAST_STATES <= relations.keys():
            raise ValueError("The OSM source must contain all 16 German federal states")

        shared = {wid: sorted(codes) for wid, codes in states.items()
                  if codes & EAST_STATES and codes - EAST_STATES}
        print(f"Read 16 German state relations, {len(shared)} shared ways", flush=True)
        tracker = osmium.IdTracker()
        for wid in shared:
            tracker.add_way(wid)
        ways = {}
        for way in osmium.FileProcessor(path, osmium.osm.WAY).with_filter(tracker.id_filter()):
            ways[way.id] = [node.ref for node in way.nodes]
            if len(ways) == len(shared):
                break
        if not shared or ways.keys() != shared.keys():
            raise ValueError("The OSM source is missing shared state boundary ways")

        needed = {node for refs in ways.values() for node in refs}
        for node in needed:
            tracker.add_node(node)
        print(f"Read shared ways, loading {len(needed)} referenced nodes", flush=True)
        nodes = {}
        for node in osmium.FileProcessor(path, osmium.osm.NODE).with_filter(tracker.id_filter()):
            nodes[node.id] = [node.location.lon, node.location.lat]
            if len(nodes) == len(needed):
                break
        if nodes.keys() != needed:
            raise ValueError("The OSM source is missing shared state boundary nodes")

        return {"type": "FeatureCollection", "source": "OpenStreetMap Planet 2026-11-16",
                "relations": dict(sorted(relations.items())), "features": [
                    {"type": "Feature", "properties": {"way": wid, "states": shared[wid]},
                     "geometry": {"type": "LineString", "coordinates": [nodes[node] for node in ways[wid]]}}
                    for wid in sorted(ways)
                ]}

    # libosmium's Windows reader accepts an ASCII filename. Use a local hard link for the archived path.
    if os.name == "nt" and not str(planet).isascii():
        from storage.field_sources import BUILD
        with TemporaryDirectory(dir=BUILD, prefix="nomos-german-states-") as directory:
            source = Path(directory) / planet.name
            os.link(planet, source)
            feature_collection = collect(source)
    else:
        feature_collection = collect(planet)
    with TemporaryDirectory(dir=archive.parent, prefix="german-state-frontier-") as directory:
        pending = Path(directory) / archive.name
        pending.write_bytes(gzip.compress(json.dumps(feature_collection, separators=(",", ":")).encode(), mtime=0))
        pending.replace(archive)
    print(f"Archived German state frontier to {archive.name}", flush=True)


def state_frontier(data):
    ways = [transform(project_3857, shape(feature["geometry"])) for feature in data["features"]]
    frontier = max(shapely.get_parts(shapely.line_merge(shapely.union_all(ways))), key=lambda line: line.length)
    if frontier.length < 950_000 or not frontier.is_simple:
        raise ValueError("The shared German state ways did not form the continuous Baltic–Czech frontier")
    return frontier


def repartition(east, west, frontier):
    combined = dissolve([east, west])
    start, end = frontier.coords[0], frontier.coords[-1]

    def extend(tip, inner):
        # Extend the end tangent past the atlas outline when the two source coastlines differ.
        dx, dy = tip[0] - inner.x, tip[1] - inner.y
        length = (dx * dx + dy * dy) ** 0.5
        return (tip[0] + 20_000 * dx / length, tip[1] + 20_000 * dy / length)

    separator = LineString([extend(start, frontier.interpolate(1000)), *frontier.coords,
                            extend(end, frontier.interpolate(-1000))])
    local, remote = [], []
    for polygon in shapely.get_parts(combined):
        if polygon.intersects(separator):
            local.extend(split(polygon, separator).geoms)
        else:
            remote.append(polygon)

    east_parts, west_parts = [], []
    for part in local:
        # The old atlas only supplies the side of each new face. It supplies no vertices on the shared line.
        (east_parts if part.intersection(east).area > part.area / 2 else west_parts).append(part)
    for part in remote:
        (east_parts if east.covers(part.representative_point()) else west_parts).append(part)
    new_east, new_west = [polygonal(dissolve(parts)) for parts in (east_parts, west_parts)]
    common = shapely.intersection(new_east.boundary, new_west.boundary)
    if common.intersection(frontier.buffer(0.01, quad_segs=1)).length < 950_000:
        raise ValueError("The modern state line did not partition the historical German mainland")
    if new_east.intersection(new_west).area > 1 or combined.symmetric_difference(dissolve([new_east, new_west])).area > 1:
        raise ValueError("The German frontier generated a territorial overlap or gap")
    return new_east, new_west


def refine(index_path, archive, pack_parts, polygon_parts, area_km2):
    raw_source = archive.read_bytes()
    digest = hashlib.sha256(raw_source).hexdigest()
    manifest = json.loads(index_path.read_bytes())
    if manifest["source"].get(SOURCE_KEY, {}).get("sha256") == digest:
        print("German state frontier is already active", flush=True)
        return
    modern = json.loads(gzip.decompress(raw_source))
    frontier = state_frontier(modern)
    polities, records = manifest["polities"], manifest["records"]
    east_indices, west_indices = [
        [i for i, record in enumerate(records) if canonical_name(polities[record["polityIndex"]]["id"]) == owner]
        for owner in (EAST, WEST)
    ]

    def compile_regions(base, output):
        @lru_cache(maxsize=None)
        def pack(east_offset, east_length, west_offset, west_length):
            shapes = [decode_shape(base, {"byteOffset": offset, "byteLength": length})
                      for offset, length in ((east_offset, east_length), (west_offset, west_length))]
            replacements = []
            for geometry in repartition(*shapes, frontier):
                blob, bounds = pack_parts(polygon_parts(geometry))
                replacements.append({"byteOffset": output.tell(), "byteLength": len(blob), "bounds": bounds,
                                     "area": round(area_km2(geometry), 2)})
                output.write(blob)
            return replacements

        patches = {}
        for ei in east_indices:
            er = records[ei]
            matches = [wi for wi in west_indices if
                       (records[wi]["fromYear"], records[wi]["toYear"]) == (er["fromYear"], er["toYear"])]
            if len(matches) != 1:
                raise ValueError("Expected matching East and West Germany intervals in the historical atlas")
            wi = matches[0]
            wr = records[wi]
            patches[ei], patches[wi] = pack(er["byteOffset"], er["byteLength"], wr["byteOffset"], wr["byteLength"])
        if not patches or len(patches) != len(east_indices) + len(west_indices):
            raise ValueError("The historical atlas does not have complete divided-Germany intervals")
        return polities, [{**record, **patches[i]} if i in patches else record for i, record in enumerate(records)], len(patches)

    def source(count):
        return {"archive": ARCHIVE.as_posix(), "sha256": digest, "reference": modern["source"],
                "license": "ODbL 1.0", "relations": modern["relations"], "updatedIntervals": count,
                "yearRange": [min(records[i]["fromYear"] for i in east_indices),
                              max(records[i]["toYear"] for i in east_indices)]}

    write_atlas(index_path, manifest, index_path.with_name(manifest["binFile"]), compile_regions,
                SOURCE_KEY, source, "german-state-frontier")
