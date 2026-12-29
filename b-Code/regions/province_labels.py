"""Build the compact bilingual label index. Requires pyshp, numpy and shapely >= 2.1."""
from collections import defaultdict
from base64 import b64encode
from pathlib import Path
from storage.field_sources import DATA, read_array
import argparse
import json

import numpy as np
import shapefile
import shapely as sh
from shapely.geometry import shape

REGIONS = DATA / '内点政权场'
SOURCE = DATA / '源数据/NaturalEarth/5.1.1/ne_10m_admin_1_states_provinces.zip'

# Where Natural Earth subdivides a map province, dissolve its smaller units.
# Keys are the region or geonunit field in the pinned archive.
GROUPS = json.loads(Path(__file__).with_name('province-groups.json').read_bytes())


def current_borders():
    index = json.loads((REGIONS / 'region-field.json').read_bytes())
    chunks = defaultdict(list)
    for chunk in index['chunks']:
        if chunk['level'] == 1 and chunk.get('toYear', 2000) == 2000 and chunk['count']:
            chunks[chunk['iso']].append(chunk)
    with (REGIONS / index['segments']).open('rb') as stream:
        for iso, parts in sorted(chunks.items()):
            lod = max(p['lod'] for p in parts)
            edges = []
            for p in parts:
                if p['lod'] == lod:
                    stream.seek(p['offset'])
                    edges.append(read_array(stream, '<f8', 4*p['count']).reshape(-1, 2, 2))
            yield iso, sh.STRtree(sh.linestrings(np.concatenate(edges)))


def project(coords):
    lon, lat = np.radians(coords.T)
    return 6378137 * np.column_stack([lon, np.arcsinh(np.tan(np.clip(lat, -1.48442, 1.48442)))])


def provinces(archive):
    groups = defaultdict(lambda: defaultdict(list))
    with shapefile.Reader(str(archive)) as source:
        for obj in source.iterShapeRecords():
            row = obj.record
            iso = row.adm0_a3
            if iso in GROUPS:
                key = row.geonunit if iso == 'GBR' else row.region
                en, zh = GROUPS[iso][key]
            else:
                if iso == 'HUN' and row.type_en == 'Urban county':
                    continue
                en, zh = row.name_en or row.name, row.name_zh
            if not en:
                continue
            ident = en if iso in GROUPS else row.adm1_code
            poly = sh.transform(shape(obj.shape.__geo_interface__), project)
            groups[iso][ident, en, zh].append(poly if poly.is_valid else sh.make_valid(poly))
    return groups


def outline(geometry, borders):
    # Keep a compact footprint for the same rotated text fit used by countries.
    parts = [p for p in sh.get_parts(geometry) if p.geom_type == 'Polygon' and p.area > 0]
    if not parts:
        return None
    land = max(parts, key=lambda p: p.area)
    w, s, e, n = land.bounds
    step = max(e-w, n-s)/100
    # Split at newer administrative lines that cross the interior. Ignore
    # minor disagreements along the perimeter between the two datasets.
    inner = land.buffer(-2*step)
    cuts = borders.geometries[borders.query(inner, predicate='intersects')]
    if len(cuts):
        band = sh.union_all(sh.buffer(cuts, step, quad_segs=1))
        pieces = [g for g in sh.get_parts(land.difference(band)) if g.area > 0]
        if pieces:
            land = max(pieces, key=lambda p: p.area)
    w, s, e, n = land.bounds
    center = np.array([(w+e)/2, (s+n)/2])
    span = max(e-w, n-s)
    rings = []
    for ring in sh.get_rings(land.simplify(span/140)):
        # Each ring is a sequence of unsigned byte pairs in a local square.
        local = (sh.get_coordinates(ring)[:-1] - center)/span + .5
        points = np.clip(np.rint(local*255), 0, 255).astype('u1')
        if len(np.unique(points, axis=0)) >= 3:
            rings.append(b64encode(points.tobytes()).decode('ascii'))
    if rings:
        return round(center[0]), round(center[1]), round(span), '.'.join(rings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', default=SOURCE, help='Natural Earth Admin 1 5.1.1 source ZIP')
    groups = provinces(parser.parse_args().archive)
    labels = []
    for iso, borders in current_borders():
        for (_, en, zh), pieces in groups[iso].items():
            region = pieces[0] if len(pieces) == 1 else sh.union_all(pieces, grid_size=1)
            footprint = outline(region, borders)
            if footprint:
                x, y, span, rings = footprint
                labels.append((x, y, span, en, zh, rings))
    labels.sort(key=lambda row: -row[2])
    # Consume with 050 preparePointLabels. Never generate browser source.
    polity = json.loads((DATA/'政权归属场/points.json').read_bytes())
    print(json.dumps(dict(provinces=labels, territoryNames=polity['territoryNames'],
                          historicalNames=polity['historicalNames']),separators=(',', ':')))


if __name__ == '__main__':
    main()
