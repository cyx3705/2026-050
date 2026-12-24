"""Generate the major city layers from Natural Earth populated places."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from storage.field_sources import CITY_PLACES, BUILD
from storage.shapefile_zip import read_shapefile_zip
from terrain.europe_grid import EDGES, LONGITUDE, LATITUDE

EU_LON0, EU_LON1 = LONGITUDE
EU_LAT0, EU_LAT1 = LATITUDE
R = 6378137.


def project(lon, lat):
    return R*np.radians(lon), R*np.log(np.tan(np.pi/4+np.radians(lat)/2))


def european_cities(archive, bounds):
    import shapefile
    with zipfile.ZipFile(archive) as z:
        stem = 'ne_10m_populated_places_simple'
        reader = shapefile.Reader(shp=io.BytesIO(z.read(stem+'.shp')), dbf=io.BytesIO(z.read(stem+'.dbf')), encoding='utf-8')
        result = []
        for row in reader.iterShapeRecords():
            p = {k.lower(): v for k, v in row.record.as_dict().items()}
            lon, lat = row.shape.points[0]
            x, y = project(lon, lat)
            name = p['name']
            # Include the scenario's smaller targets explicitly, not only capitals.
            capital = str(p.get('adm0cap', 0)) in ('1', '1.0')
            provincial = name == 'Pristina'
            if provincial:
                capital = False
            if bounds[0] < x < bounds[2] and bounds[1] < y < bounds[3] and (p.get('pop_max', 0) >= 150000 or capital or name in ('Sopron', 'Gyor', 'Győr', 'Vienna', 'Budapest')):
                ident = 'Gyor' if name in ('Győr', 'Gyor') else name
                result.append(dict(id=ident, name=name, x=float(x), y=float(y), population=p.get('pop_max', 0), capital=capital, **(dict(provincial=True) if provincial else {})))
        return result


def inside_europe_core(lon: float, lat: float, margin: float = 0.8) -> bool:
    return (EU_LON0 + margin <= lon <= EU_LON1 - margin) and (EU_LAT0 + margin <= lat <= EU_LAT1 - margin)


def build_global_cities(archive):
    print('Extracting global major cities from ne_10m_populated_places_simple.zip...')
    feats = read_shapefile_zip(archive)
    global_only = []
    for rec, _stype, parts in feats:
        if not parts:
            continue
        lon = float(parts[0][0, 0])
        lat = float(parts[0][0, 1])
        name = str(rec.get('name', '') or rec.get('nameascii', '')).strip()
        if not name:
            continue
        adm0_a3 = str(rec.get('adm0_a3', '') or '').strip().upper()
        featurecla = str(rec.get('featurecla', '') or '').strip()
        cap = int(round(float(rec.get('adm0cap', 0)))) == 1
        # Standard Chinese cartography: Taipei is a provincial capital, not a national capital.
        if adm0_a3 == 'TWN' or name == 'Taipei':
            cap = False
        provincial = (name == 'Taipei') or (
            adm0_a3 == 'CHN'
            and featurecla == 'Admin-1 capital'
            and name not in ('Zhaotang', 'Fushun')
        )
        mega = int(round(float(rec.get('megacity', 0)))) == 1
        pop = int(round(float(rec.get('pop_max', 0))))
        entry = {'name': name, 'lon': round(lon, 4), 'lat': round(lat, 4), 'capital': cap, 'pop': pop}
        if provincial:
            entry['provincial'] = True
        # Keep world capitals & major global cities outside Europe high-res city coverage
        if (cap or mega or pop >= 550000) and not inside_europe_core(lon, lat, 0.2):
            global_only.append(entry)
    global_only.sort(key=lambda c: (1 if c['capital'] else 0, c['pop']), reverse=True)
    print(f'  Global cities outside Europe: {len(global_only)}')
    return global_only


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cities-archive', type=Path, default=CITY_PLACES)
    archive = parser.parse_args().cities_archive
    with archive.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    rows = european_cities(archive, EDGES)
    europe = dict(schemaVersion=1, crs='EPSG:3857', bounds=EDGES,
        cities=sorted(rows, key=lambda c: (-c['capital'], -c['population'], c['id'])),
        selection='Population >=150000 or national capital; retained Austria-Hungary scenario targets',
        source=dict(url='https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_populated_places_simple.zip',
                    license='Natural Earth public domain', sha256=digest))
    world = build_global_cities(archive)
    from storage.polity_capitals import separate_modern,stage_appointments
    seats=separate_modern(europe,0)+separate_modern({'cities':world},len(rows))
    stage_appointments('modern',seats)
    output = BUILD / '城市场'
    output.mkdir(exist_ok=True)
    for name, raw in (
        ('europe-cities.json', json.dumps(europe, ensure_ascii=False, indent=2) + '\n'),
        ('global-cities.json', json.dumps(dict(crs='EPSG:4326', count=len(world), cities=world), ensure_ascii=False)),
    ):
        temp = output / (name + '.tmp')
        temp.write_text(raw, encoding='utf8')
        temp.replace(output / name)


if __name__ == '__main__':
    main()
