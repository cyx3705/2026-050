"""Apply the project's Serbian administrative hierarchy to a compiled region pack."""

from project_paths import CODE_ROOT
from collections import defaultdict
import io
from zipfile import ZipFile

import numpy as np
from storage.field_sources import read_array, ADMIN_LINES, polity_directory
import shapefile
import shapely as sh
from shapely.geometry import LineString

from regions.region_index_io import bin_segment, current_region_chunks, project_3857_coords, read_json, update_region_field_partial, write_json


KOSOVO_CODES = {"XKK", "XKX"}
PREVIOUS_RULE = "serbia-kosovo-v1"
RULE = "serbia-kosovo-v2"


def source_seam():
    """Locate the survey chunks from the Serbia–Kosovo line in pinned Natural Earth."""
    with ZipFile(ADMIN_LINES) as archive:
        stem = ADMIN_LINES.stem
        source = shapefile.Reader(shp=io.BytesIO(archive.read(stem + ".shp")),
                                  dbf=io.BytesIO(archive.read(stem + ".dbf")))
        lines = []
        for feature in source.iterShapeRecords():
            if {feature.record["ADM0_LEFT"], feature.record["ADM0_RIGHT"]} != {"Republic of Serbia", "Kosovo"}:
                continue
            offsets = [*feature.shape.parts, len(feature.shape.points)]
            for start, end in zip(offsets, offsets[1:]):
                lines.append(LineString(project_3857_coords(np.asarray(feature.shape.points[start:end]))))
    if not lines:
        raise ValueError("Missing Serbia–Kosovo line in the Natural Earth source")
    return sh.union_all(lines)


def read_segments(stream, chunk):
    stream.seek(chunk["offset"])
    return read_array(stream, dtype="<f8", count=chunk["count"] * 4).reshape(-1, 4)


def kosovo_perimeter(directory, index):
    seam = source_seam()
    # The archived line identifies the source survey. Keep the survey's actual vertices.
    corridor = seam.buffer(17000)
    sh.prepare(corridor)
    selected = []
    with (directory / index["segments"]).open("rb") as stream:
        for chunk in index["chunks"]:
            if chunk["iso"] != "SRB" or chunk["level"] != 0 or not chunk["count"]:
                continue
            rows = read_segments(stream, chunk)
            midpoints = sh.points((rows[:, :2] + rows[:, 2:]) * 0.5)
            if np.all(sh.covers(corridor, midpoints)):
                selected.append(chunk)
    if not {0, 1, 2}.issubset(c["lod"] for c in selected):
        raise ValueError("The Serbian perimeter is missing the former Kosovo boundary at an administrative LOD")
    return selected


def restore_northern_ways(bins, tolerances):
    source = read_json((CODE_ROOT / "kosovo-north-ways.geojson"))
    anchors = {}
    lines = []
    for feature in source["features"]:
        coords = project_3857_coords(np.asarray(feature["geometry"]["coordinates"]))
        lines.append(LineString(coords))
        anchors[feature["properties"]["startNode"]] = tuple(coords[0])
        anchors[feature["properties"]["endNode"]] = tuple(coords[-1])

    def edge(row):
        a, b = tuple(row[:2]), tuple(row[2:])
        return (a, b) if a < b else (b, a)

    for lod, tolerance in enumerate(tolerances):
        additions = defaultdict(list)
        unattached = {anchors[node] for node in source["attachmentNodes"]}
        for line in lines:
            # Simplify each OSM way separately so the three-way junction is retained.
            vertices = list(line.simplify(tolerance, preserve_topology=False).coords) if tolerance else list(line.coords)
            for a, b in zip(vertices, vertices[1:]):
                bin_segment(additions, ("SRB", 1, False, lod), a, b)
        for key, rows in additions.items():
            # A newer upstream pack may already contain some of the surveyed ways.
            existing = {edge(row) for part in bins[key] for row in part}
            unattached.difference_update(point for ends in existing for point in ends)
            missing = [row for row in rows if edge(row) not in existing]
            if missing:
                bins[key].append(np.asarray(missing))
        if unattached:
            raise ValueError(f"Northern Kosovo survey does not meet the province lines at LOD {lod}: {unattached}")


def apply_serbia_administration(directory):
    field_path = directory / "region-field.json"
    polity = polity_directory(directory)
    perimeter_path = polity / "region-perimeters.json"
    field = read_json(field_path)
    perimeters = read_json(perimeter_path)
    country = next((c for c in field["countries"] if c["iso"] == "SRB"), None)
    if country is None:
        return False
    field_rule = country["sources"].get("administrativeRule")
    perimeter_rule = perimeters.get("administrativeRule")
    if field_rule == RULE and perimeter_rule == RULE:
        return False
    modern_chunks = list(current_region_chunks(field))
    districts = [c for c in modern_chunks if c["iso"] in KOSOVO_CODES and c["count"]]
    if not districts and field_rule not in (PREVIOUS_RULE, RULE):
        return False
    seam_chunks = [] if perimeter_rule in (PREVIOUS_RULE, RULE) else kosovo_perimeter(polity, perimeters)
    if field_rule != RULE:
        province_tier = 1 if any(c["level"] == 1 for c in districts) else 2
        bins = defaultdict(list)

        def add(chunk, stream, level, early):
            key = ("SRB", level, early, chunk["lod"], *chunk["cell"])
            bins[key].append(read_segments(stream, chunk))

        with (directory / field["segments"]).open("rb") as stream:
            for chunk in modern_chunks:
                if chunk["iso"] == "SRB":
                    add(chunk, stream, chunk["level"], chunk["early"])
            for chunk in districts:
                if chunk["level"] == province_tier:
                    add(chunk, stream, 2, False)
        if districts:
            with (polity / perimeters["segments"]).open("rb") as stream:
                for chunk in seam_chunks:
                    if chunk["lod"] <= 2:
                        add(chunk, stream, 1, False)
        restore_northern_ways(bins, field["simplificationMeters"])
        sources = dict(country["sources"])
        sources["administrativeRule"] = RULE
        if districts:
            sources["kosovoDistricts"] = sorted({c["iso"] for c in districts})
        update_region_field_partial(
            {"SRB", *KOSOVO_CODES}, {key: np.concatenate(parts) for key, parts in bins.items()},
            skip_adm1_map={"SRB": False}, sources_patch={"SRB": sources}, out_dir=directory,
        )
    # The indexed national layer drops these records. The original payload is retained.
    seam_offsets = {c["offset"] for c in seam_chunks}
    perimeters["chunks"] = [c for c in perimeters["chunks"] if c["offset"] not in seam_offsets]
    perimeters["administrativeRule"] = RULE
    write_json(perimeter_path, perimeters)
    return True
