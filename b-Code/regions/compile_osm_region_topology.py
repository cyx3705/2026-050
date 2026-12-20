"""Compile a staged OSM polygon export into an audited, shared edge network."""
import argparse
from storage.field_sources import require_staging
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

import shapefile
from shapely import STRtree, make_valid, union_all
from shapely.geometry import mapping, shape

from regions.osm_region_topology import compile_topology
from regions.region_faces import polygons
from water.water_sources import LAND as WATER_LAND


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("levels", type=Path, help='JSON mapping ISO3 codes to [province OSM level, county OSM level]')
    parser.add_argument("--land", type=Path, default=WATER_LAND,
                        help="WGS84 land polygons, defaulting to the water field source")
    args = parser.parse_args()
    args.stage = require_staging(args.stage)
    source = json.loads((args.stage / "source.json").read_bytes())
    levels = json.loads(args.levels.read_bytes())
    for code, ranks in levels.items():
        if (not re.fullmatch(r"[A-Z]{3}", code) or len(ranks) != 2
                or any(rank is not None and (type(rank) is not int or rank <= 2) for rank in ranks)
                or (ranks[0] is not None and ranks[0] == ranks[1])):
            parser.error(f"Invalid administrative level mapping for {code}")
    if args.land.suffix.lower() == ".zip":
        with shapefile.Reader(str(args.land)) as reader:
            land = union_all([make_valid(shape(record.__geo_interface__)) for record in reader.iterShapes()])
    else:
        land_data = json.loads(args.land.read_bytes())
        land = union_all([make_valid(shape(feature["geometry"])) for feature in land_data["features"]])
    areas = []
    countries = []
    disputed = []
    with (args.stage / "administrative.geojsonseq").open(encoding="utf-8") as stream:
        for record in stream:
            feature = json.loads(record.lstrip("\x1e"))
            tags = feature["properties"]
            if tags.get("@type") != "relation":
                continue
            identifier = tags["@id"]
            if tags.get("boundary") == "disputed" or tags.get("disputed") == "yes":
                disputed.append(identifier)
                continue
            if tags.get("boundary") != "administrative" or not tags.get("admin_level", "").isdigit():
                continue
            rank = int(tags["admin_level"])
            geometry = union_all(list(polygons(make_valid(shape(feature["geometry"])))))
            if geometry.is_empty:
                continue
            code = tags.get("ISO3166-1:alpha3")
            if rank == 2 and code and re.fullmatch(r"[A-Z]{3}", code):
                countries.append((code, 0, identifier, geometry))
            else:
                areas.append((rank, identifier, geometry))
    index = STRtree([country[3] for country in countries])
    units = list(countries)
    coverage = defaultdict(set)
    candidates = defaultdict(list)
    for rank, identifier, geometry in areas:
        for i in index.query(geometry, predicate="intersects"):
            code, _, _, country = countries[i]
            selected = levels.get(code, [])
            if rank not in selected:
                continue
            # A large cross-border region belongs to the country containing its interior.
            if not country.covers(geometry.representative_point()):
                continue
            level = selected.index(rank) + 1
            clipped = union_all(list(polygons(geometry.intersection(country))))
            if not clipped.is_empty:
                candidates[(code, level)].append((identifier, clipped))
    if not countries:
        parser.error("No country polygons with ISO3166-1:alpha3 in the export")
    adjusted_counties = []
    for code in sorted({row[0] for row in countries}):
        provinces = candidates[(code, 1)]
        districts = candidates[(code, 2)]
        if provinces:
            coverage[code].add(1)
            units.extend((code, 1, identifier, geometry) for identifier, geometry in provinces)
        province_index = STRtree([geometry for _, geometry in provinces])
        for identifier, geometry in districts:
            overlaps = []
            for i in province_index.query(geometry, predicate="intersects"):
                parent_id, parent = provinces[i]
                clipped = union_all(list(polygons(geometry.intersection(parent))))
                if not clipped.is_empty:
                    overlaps.append((clipped.area, parent_id, clipped))
            if provinces:
                if not overlaps:
                    adjusted_counties.append({"country": code, "county": identifier, "province": None})
                    continue
                area, parent_id, clipped = max(overlaps, key=lambda match: (match[0], -match[1]))
                if len(overlaps) > 1 or geometry.area - area > 1e-10:
                    adjusted_counties.append({"country": code, "county": identifier, "province": parent_id,
                                              "removedSquareDegrees": max(0, geometry.area - area)})
                geometry = clipped
            coverage[code].add(2)
            units.append((code, 2, identifier, geometry))
    edges, faces, audit, unpaired = compile_topology(units, land)
    county_provinces = defaultdict(set)
    for code, province, county in faces:
        if county is not None:
            county_provinces[(code, county)].add(province)
    write(args.stage / "topology-edges.json", edges)
    write(args.stage / "topology-faces.geojson", {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"country": key[0], "province": key[1], "county": key[2]},
         "geometry": mapping(geometry)} for key, geometry in sorted(faces.items(), key=lambda row: repr(row[0]))
    ]})
    write(args.stage / "topology-audit.json", {
        "source": source, "edges": len(edges), "faces": len(faces), "topology": audit,
        "unpairedLandEdges": unpaired,
        "missingLevels": {code: sorted({1, 2} - coverage[code]) for code, _, _, _ in countries
                          if coverage[code] != {1, 2}},
        "disputedRelationIds": sorted(set(disputed)),
        "adjustedCounties": adjusted_counties,
        "countiesCrossingProvince": sorted([code, county] for (code, county), parents in county_provinces.items()
                                          if len(parents) > 1),
        "levelMapSha256": hashlib.sha256(args.levels.read_bytes()).hexdigest(),
        "landSha256": hashlib.sha256(args.land.read_bytes()).hexdigest(),
    })
    print(f"Staged {len(edges)} shared edges and {len(faces)} faces. See topology-audit.json.")


if __name__ == "__main__":
    main()
