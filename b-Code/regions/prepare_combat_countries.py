"""Build the global country selection geometry and land adjacency from Natural Earth."""
from project_paths import CODE_ROOT, PROJECT_ROOT
from storage.field_sources import BUILD
import hashlib
import argparse
import io
import json
import math
import subprocess
import sys
import zipfile
import shapefile
from shapely.geometry import shape
from shapely.ops import transform, unary_union
from regions.region_faces import country_face

ROOT = PROJECT_ROOT
WORLD_EDGE = math.pi * 6378137


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admin', nargs='*', metavar='ISO3',
                        help='Build administrative footprints for the given codes, or all cached codes when omitted')
    args = parser.parse_args()
    source = ROOT/'b-Data/BoundaryExperiment/original/countries.zip'
    out = BUILD / 'ModernBorders/generated'
    border_path = out/'global-border-field.json'
    if not border_path.is_file():
        subprocess.run([sys.executable, "-B", str(CODE_ROOT), "regions.import_borders", '--global-field'], check=True)
    borders = json.loads(border_path.read_text(encoding='utf-8'))
    bounds = [-WORLD_EDGE, -WORLD_EDGE, WORLD_EDGE, WORLD_EDGE]
    countries, aliases = [], {}
    def project(x, y, z=None):
        return 6378137*math.radians(x), 6378137*math.log(math.tan(math.pi/4+math.radians(max(-85.05112878, min(85.05112878,y)))/2))
    merged_geoms, country_meta, country_codes = {}, {}, {}
    with zipfile.ZipFile(source) as archive:
        stem = next(n[:-4] for n in archive.namelist() if n.endswith('.shp'))
        reader = shapefile.Reader(shp=io.BytesIO(archive.read(stem+'.shp')), dbf=io.BytesIO(archive.read(stem+'.dbf')), encoding='utf-8')
        for record in reader.iterShapeRecords():
            props = record.record.as_dict()
            geometry = transform(project, shape(record.shape.__geo_interface__))
            if geometry.is_empty or geometry.area < 100:
                continue
            raw_name = props['ADMIN']
            name = 'Republic of Serbia' if raw_name == 'Kosovo' else raw_name
            merged_geoms[name] = geometry if name not in merged_geoms else unary_union([merged_geoms[name], geometry])
            if raw_name != 'Kosovo' or name not in country_meta:
                country_meta[name] = props.get('NAME_ZH') or props['NAME']
            for key in ['ISO_A3', 'ISO_A3_EH']:
                code = props.get(key)
                if code and len(code) == 3 and code.isalpha():
                    country_codes.setdefault(code, name)
            for key in ['ADMIN', 'NAME', 'NAME_LONG']:
                if props.get(key):
                    aliases.setdefault(props[key], name)
    country_codes['XKX'] = 'Republic of Serbia'
    aliases['Kosovo'] = 'Republic of Serbia'
    if args.admin is not None:
        from regions.region_faces import CACHE
        codes = args.admin or sorted({path.name.split('-')[1] for path in CACHE.glob('geoBoundaries-*-ADM*.geojson')})
        folder = out/'administrative-footprints'
        folder.mkdir(parents=True, exist_ok=True)
        for code in codes:
            geometry, inputs = country_face([code])
            if geometry is None:
                continue
            rings, components = geometry_rows(geometry.geoms)
            result = dict(rings=rings, components=components, bounds=list(geometry.bounds),
                          sources=[dict(file=p.name, commit=CACHE.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in inputs])
            temporary = folder/f'{code}.tmp'
            temporary.write_text(json.dumps(result, separators=(',', ':'))+'\n', encoding='utf-8')
            temporary.replace(folder/f'{code}.json')
            print(code, flush=True)
        return
    for name, geometry in merged_geoms.items():
        parts = [geometry] if geometry.geom_type == 'Polygon' else [p for p in geometry.geoms if p.geom_type == 'Polygon']
        if not parts:
            continue
        rings, components = geometry_rows(parts)
        countries.append(dict(id=name, name=country_meta[name], bounds=list(geometry.bounds),
                              rings=rings, components=components, neighbors=[]))
    for old, current in {'Macedonia': 'North Macedonia', 'Guinea Bissau': 'Guinea-Bissau',
                         'Swaziland': 'eSwatini', 'Eswatini': 'eSwatini', 'Macau': 'Macao S.A.R'}.items():
        if current in merged_geoms:
            aliases.setdefault(old, current)
    by_id = {c['id']:c for c in countries}
    shared = []
    for line in borders['lines']:
        a, b = aliases.get(line['left']), aliases.get(line['right'])
        if a not in by_id or b not in by_id or a == b:
            continue
        shared.append(dict(left=a, right=b, points=line['points'], bounds=line['bounds'],
                           classification=line['classification']))
        for first, second in [(a,b),(b,a)]:
            if second not in by_id[first]['neighbors']:
                by_id[first]['neighbors'].append(second)
    out.mkdir(exist_ok=True)
    result = dict(schemaVersion=2, crs='EPSG:3857', bounds=bounds, countries=countries, borders=shared,
                  source='Natural Earth 1:10m admin-0 countries and land boundaries; public domain; source classifications retained, not a sovereignty claim.',
                  aliases=aliases, countryCodes=country_codes, sourceSha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  borderVersion=borders['version'], borderSourceSha256=borders['sourceSha256'])
    temporary = out/'countries.tmp'
    temporary.write_text(json.dumps(result, ensure_ascii=False, separators=(',',':'))+'\n', encoding='utf-8')
    temporary.replace(out/'countries.json')
    print(f'Prepared {len(countries)} countries, {len(shared)} land border features')


def geometry_rows(parts):
    rings, components = [], []
    for part in parts:
        first = len(rings)
        rings.extend([[round(x, 3), round(y, 3)] for x, y in ring.coords]
                     for ring in [part.exterior, *part.interiors])
        components.append(dict(bounds=list(part.bounds), first=first, count=len(rings)-first))
    return rings, components


if __name__ == '__main__':
    main()
