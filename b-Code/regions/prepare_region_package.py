"""Build a self-contained runtime region directory from a completed offline build."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from shutil import copyfileobj
import struct
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
from storage.field_sources import BuildPath, polity_directory, read_array
from storage.field_store import region_path
import shapely as sh
from shapely.ops import substring

from regions.region_index_io import (bin_segment, current_region_chunks, project_3857_coords, read_json,
                             update_perimeters_partial, update_region_field_partial, write_json)
from regions.serbia_administration import apply_serbia_administration


SAHARA_RULE = 'western-sahara-regional-seam-v1'
SAHARA_SEAM = ((-11.78196, 28.20945), (-8.66760, 27.13613))


def segments(directory, index, country, level=None, lod=None):
    with (directory / index['segments']).open('rb') as stream:
        for chunk in current_region_chunks(index):
            if chunk['iso'] != country or (level is not None and chunk['level'] != level) or (lod is not None and chunk['lod'] != lod):
                continue
            stream.seek(chunk['offset'])
            yield chunk, read_array(stream, '<f8', chunk['count'] * 4).reshape(-1, 2, 2)


def source_chain(rows, ends, tolerance=1500):
    targets = project_3857_coords(np.asarray(ends))
    merged = sh.line_merge(sh.multilinestrings(sh.linestrings(np.concatenate(rows))))
    matches = []
    for line in sh.get_parts(merged):
        points = np.asarray(line.coords)
        for oriented in (points, points[::-1]):
            if np.max(np.linalg.norm(oriented[[0, -1]] - targets, axis=1)) <= tolerance:
                matches.append(oriented)
    if len(matches) != 1:
        raise ValueError(f'Expected one surveyed border chain between {ends}; got {len(matches)}')
    return matches[0]


def apply_western_sahara(directory):
    fields = read_json(directory / 'region-field.json')
    polity = polity_directory(directory)
    perimeters = read_json(polity / 'region-perimeters.json')
    if perimeters.get('sources', {}).get('ESH', {}).get('administrativeRule') == SAHARA_RULE:
        return False
    if (not any(row['iso'] == 'MAR' for row in fields['countries']) or
            not any(row['iso'] == 'MRT' for row in perimeters['chunks'])):
        return False

    provinces = list(segments(directory, fields, 'MAR', 1))
    seams = {lod: source_chain([rows for chunk, rows in provinces if chunk['lod'] == lod], SAHARA_SEAM)
             for lod in range(len(fields['simplificationMeters']))}
    seam = seams[0]
    mauritania = [rows for _, rows in segments(polity, perimeters, 'MRT', 0, 0)]
    # The existing survey has three breaks on the exterior path. Join the survey endpoints
    # in geographic order; retain the Algeria junction and the exact northern seam junction.
    ends = [((-8.66812, 27.31494), (-12.00028, 25.34896)),
            ((-12.00029, 25.34828), (-15.09593, 21.33334)),
            ((-15.89100, 21.33333), (-16.88155, 21.33334)),
            ((-16.94776, 21.33349), (-17.04976, 20.77011))]
    chains = [source_chain(mauritania, pair) for pair in ends]
    chain = sh.LineString(chains[0])
    junction = sh.Point(seam[-1])
    if chain.distance(junction) > .01:
        raise ValueError('Western Sahara seam no longer intersects the Mauritania survey')
    split = chain.project(junction)
    north = np.asarray(substring(chain, 0, split).coords).copy()
    south = np.asarray(substring(chain, split, chain.length).coords).copy()
    north[-1] = south[0] = seam[-1]
    # A sea-side closure is used solely for classifying onshore anchors and administrative lines.
    west = project_3857_coords(np.asarray([[-20.0, 0.0]]))[0][0]
    def sahara_area(frontier):
        exterior = np.concatenate([frontier, south[1:], *chains[1:]])
        return sh.Polygon([*exterior, (west, exterior[-1, 1]), (west, exterior[0, 1])])
    area = sahara_area(seam)
    if not area.is_valid:
        raise ValueError('Invalid Western Sahara ownership area')

    admin_bins = defaultdict(list)
    def add_path(bins, iso, tier, early, lod, points):
        for a, b in zip(points, points[1:]):
            bin_segment(bins, (iso, tier, early, lod), tuple(a), tuple(b))

    def edge_key(a, b):
        a, b = tuple(a), tuple(b)
        return (a, b) if a < b else (b, a)

    promoted = {lod: {edge_key(a, b) for a, b in zip(points, points[1:])} for lod, points in seams.items()}
    view_areas = {lod: sahara_area(points) for lod, points in seams.items()}
    for chunk, rows in segments(directory, fields, 'MAR'):
        lod, tier, early = chunk['lod'], chunk['level'], chunk['early']
        shape = view_areas[lod]
        edges = sh.linestrings(rows)
        interior = sh.contains_xy(shape, *rows.mean(axis=1).T)
        crosses = sh.crosses(edges, shape)
        for (a, b), belongs, split_edge in zip(rows, interior, crosses):
            if tier == 1 and edge_key(a, b) in promoted[lod]:
                continue
            if split_edge:
                edge = sh.LineString([a, b])
                for iso, geometry in [('ESH', edge.intersection(shape)), ('MAR', edge.difference(shape))]:
                    for part in sh.get_parts(geometry):
                        if part.geom_type == 'LineString':
                            add_path(admin_bins, iso, tier, early, lod, np.asarray(part.coords))
            else:
                bin_segment(admin_bins, ('ESH' if belongs else 'MAR', tier, early, lod), tuple(a), tuple(b))

    perimeter_bins = defaultdict(list)
    for chunk, rows in segments(polity, perimeters, 'MAR'):
        lod = chunk['lod']
        for a, b in rows:
            x, y = (a + b) / 2
            # The obsolete MAR-labelled pieces inside this corridor traced the berm, not
            # the selected separation. DZA/MRT carry the exterior survey independently.
            if -1950000 < x < -940000 and 2350000 < y < 3210000:
                continue
            bin_segment(perimeter_bins, ('MAR', 0, False, lod), tuple(a), tuple(b))

    mauritania_by_lod = list(segments(polity, perimeters, 'MRT'))
    replaced = {}
    for lod in range(len(perimeters['simplificationMeters'])):
        rows = [rows for chunk, rows in mauritania_by_lod if chunk['lod'] == lod]
        paths = chains if lod == 0 else [source_chain(rows, pair) for pair in ends]
        replaced[lod] = {edge_key(a, b) for points in paths for a, b in zip(points, points[1:])}
    for chunk, rows in mauritania_by_lod:
        for a, b in rows:
            if edge_key(a, b) not in replaced[chunk['lod']]:
                bin_segment(perimeter_bins, ('MRT', 0, False, chunk['lod']), tuple(a), tuple(b))
    exterior = [north, south, *chains[1:]]
    for lod, tolerance in enumerate(perimeters['simplificationMeters']):
        shape = seams.get(lod)
        if shape is None:
            shape = np.asarray(sh.LineString(seam).simplify(tolerance).coords)
        add_path(perimeter_bins, 'ESH', 0, False, lod, shape)
        for points in exterior:
            line = sh.LineString(points)
            add_path(perimeter_bins, 'MRT', 0, False, lod, np.asarray(line.simplify(tolerance).coords) if tolerance else points)
        for a, b in zip(exterior[1:], exterior[2:]):
            bin_segment(perimeter_bins, ('MRT', 0, False, lod), tuple(a[-1]), tuple(b[0]))

    # Reassign source interior anchors on the south side so both native atlas paths agree.
    owners_path = polity / 'coast-owners.bin'
    owners = bytearray(owners_path.read_bytes())
    magic, version, rings, anchors = struct.unpack_from('<4sIII', owners)
    if (magic, version, len(owners)) != (b'NMSO', 1, 16 + 4*rings + 20*anchors):
        raise ValueError('Invalid coastline owner table')
    reassigned = 0
    for off in range(16 + 4*rings, len(owners), 20):
        x, y, iso = struct.unpack_from('<dd4s', owners, off)
        if iso == b'MAR\0' and sh.contains_xy(area, x, y):
            owners[off + 16:off + 20] = b'ESH\0'
            reassigned += 1
    if not reassigned:
        raise ValueError('Western Sahara contains no source anchors to reassign')

    provenance = dict(source='OpenStreetMap Planet 2026-11-16', administrativeRule=SAHARA_RULE)
    if not any(row['iso'] == 'ESH' for row in fields['countries']):
        fields['countries'].append(dict(iso='ESH', sources=provenance, missing=[], pending=[], failures={}, skipAdm1=False, segments={}))
        fields['countries'].sort(key=lambda row: row['iso'])
        write_json(directory / 'region-field.json', fields)
    update_region_field_partial({'MAR', 'ESH'}, admin_bins, sources_patch={'ESH': provenance}, out_dir=directory)
    update_perimeters_partial({'MAR', 'MRT', 'ESH'}, perimeter_bins, sources_patch={'ESH': provenance}, out_dir=polity)
    with NamedTemporaryFile(dir=polity, prefix='coast-owners-', delete=False) as stream:
        staged = Path(stream.name)
        stream.write(owners)
    try:
        staged.replace(owners_path)
    finally:
        staged.unlink(missing_ok=True)
    print(f'Western Sahara survey applied: {len(seam)} seam vertices, {reassigned} reassigned anchors', flush=True)
    return True


def copyfile(source, target):
    with source.open('rb') as reader, target.open('wb') as writer:
        copyfileobj(reader,writer,1024*1024)


def prepare(source, destination):
    source=BuildPath(source)
    if destination.exists():
        raise FileExistsError(f'Choose a new output directory: {destination}')
    if (source / '区域场' / 'region-field.json').is_file():
        source = source / '区域场'
    fields = source / 'fields' if (source / 'fields').is_dir() else source
    with TemporaryDirectory(dir=destination.parent) as temporary:
        package = Path(temporary) / 'package'
        package.mkdir(parents=True)
        for catalog, name in [('region-field.json', 'region-segments.bin'),
                              ('region-perimeters.json', 'region-perimeters.bin')]:
            folder = fields if catalog == 'region-field.json' else polity_directory(fields)
            index = json.loads((folder / catalog).read_bytes())
            digest = index['segmentSha256']
            if index['segments'] not in (name, f'{Path(name).stem}-{digest[:24]}.bin'):
                raise ValueError(f'Invalid segment filename in {catalog}')
            payload = package / name
            copyfile(folder / index['segments'], payload)
            with payload.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                    raise ValueError(f'Geometry checksum mismatch in {catalog}')
            size = payload.stat().st_size
            for chunk in index['chunks']:
                start, count = chunk['offset'], chunk['count']
                if start < 0 or start % 32 or count < 0 or start + 32 * count > size:
                    raise ValueError(f'Invalid segment range in {catalog}')
            index['segments'] = name
            (package / catalog).write_text(json.dumps(index, ensure_ascii=False, separators=(',', ':')) + '\n',
                                          encoding='utf8', newline='\n')
        polity = polity_directory(fields)
        copyfile(polity / 'coast-owners.bin', package / 'coast-owners.bin')
        if (polity / 'overseas.tsv').is_file():
            copyfile(polity / 'overseas.tsv', package / 'overseas.tsv')
        history = polity / 'history-regions.json'
        if history.is_file():
            index = read_json(history)
            name = index['binFile']
            if Path(name).name != name:
                raise ValueError('Invalid history region payload filename')
            payload = package / name
            copyfile(polity / name, payload)
            with payload.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != index['binSha256']:
                    raise ValueError('Geometry checksum mismatch in history-regions.json')
            copyfile(history, package / history.name)
        serbia = apply_serbia_administration(package)
        sahara = apply_western_sahara(package)
        if serbia or sahara:
            for filename, stable in [('region-field.json', 'region-segments.bin'), ('region-perimeters.json', 'region-perimeters.bin')]:
                catalog = package / filename
                index = read_json(catalog)
                if index['segments'] != stable:
                    (package / index['segments']).replace(package / stable)
                    index['segments'] = stable
                    write_json(catalog, index)
        # Apply the offline topology rules first, then emit the same two
        # field directories used by the catalog and the native readers.
        result = Path(temporary) / 'fields'
        for folder in ('区域场','政权场'):
            (result / folder).mkdir(parents=True)
        for path in package.iterdir():
            path.rename(result / region_path('区域场/' + path.name))
        for folder,name in [('区域场','province-history.json'),('政权场','polity-subdivision.json')]:
            path = (fields if folder == '区域场' else polity) / name
            if path.is_file():
                copyfile(path, result / folder / name)
        result.rename(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path, nargs='?', help='New directory on the destination volume')
    parser.add_argument('--apply-administration', action='store_true', help='Update a stopped runtime region pack in place')
    args = parser.parse_args()
    if args.apply_administration:
        if args.destination is not None:
            parser.error('--apply-administration takes one region directory')
        directory = BuildPath(args.source.resolve())
        if (directory / 'fields' / 'region-field.json').is_file():
            directory /= 'fields'
        changed = apply_serbia_administration(directory)
        changed |= apply_western_sahara(directory)
        print('Regional administration rules applied' if changed else 'No administrative changes required')
    else:
        if args.destination is None:
            parser.error('destination is required when preparing a new package')
        prepare(args.source.resolve(), args.destination.resolve())
