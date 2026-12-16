"""Generate DATA-001/002 global source fields from native z7 and GIS observations."""
from project_paths import PROJECT_ROOT
import hashlib
import json
import tempfile
from pathlib import Path
from storage.field_sources import BuildPath, TERRARIUM, RASTER_FIELDS, EUROPE_INPUTS
from storage.shapefile_zip import read_shapefile_zip
from storage.field_store import GRID

import numpy as np
from PIL import Image, ImageDraw
from storage.raster_tiles import pack_writer
from water.water_sources import LAND
from storage.height_field_install import install

DATA = BuildPath(PROJECT_ROOT) / 'b-Data'
W, H, TILE = GRID['width'], GRID['height'], GRID['tile']
Z7_LAT = 85.0511287798066


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n',
                    encoding='utf8', newline='\n')
    temp.replace(path)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def height_rows(manifest):
    if manifest['zoom'] != 7 or len(manifest['tiles']) != 128**2:
        raise ValueError('Incomplete Terrarium z7 inventory')
    lat = 90 - (np.arange(H) + .5) * 180 / H
    source_y = np.clip((1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) * W / 2 - .5, 0, W-1)
    cached = {}
    for y in range(0, H, TILE):
        result = np.full((TILE,W), np.nan, dtype='<f4')
        for i, v in enumerate(source_y[y:y+TILE]):
            if abs(lat[y+i]) > Z7_LAT:
                continue
            a, b = int(v), min(int(v)+1, W-1)
            needed = {a//TILE, b//TILE}
            for series in list(cached):
                if series not in needed:
                    del cached[series]
            for series in needed - cached.keys():
                wide = np.empty((TILE,W), np.float32)
                for col, record in enumerate(manifest['tiles'][series*128:(series+1)*128]):
                    path = DATA / record['file']
                    if path.name != f'terrarium-7-{col}-{series}.png' or digest(path) != record['sha256']:
                        raise ValueError(f'Unexpected z7 source: {path}')
                    with Image.open(path) as image:
                        rgb = np.asarray(image.convert('RGB'), dtype=np.float32)
                    wide[:,col*TILE:(col+1)*TILE] = rgb[:,:,0]*256 + rgb[:,:,1] + rgb[:,:,2]/256 - 32768
                cached[series] = wide
            f = np.float32(v-a)
            result[i] = cached[a//TILE][a%TILE]*(1-f) + cached[b//TILE][b%TILE]*f
        yield result


def write_field(staging, field, bands, channels, units, sources, resolution, coverage, method):
    folder = staging / field
    folder.mkdir(parents=True, exist_ok=True)
    hashes = {}
    with pack_writer(folder / 'tiles.bin') as out:
        for row, band in enumerate(bands):
            for col in range(W//TILE):
                name = f'{row}-{col}.bin'
                block = band[:,col*TILE:(col+1)*TILE].astype('<f4', copy=False)
                if block.shape != (TILE,TILE)+(() if len(channels)==1 else (len(channels),)):
                    raise ValueError(f'Invalid block shape for {field}/{name}')
                raw = block.tobytes()
                hashes[name] = hashlib.sha256(raw).hexdigest()
                out.write(raw)
        if len(hashes) != W*H//TILE**2:
            raise ValueError(f'Incomplete {field}')
    write_json(folder / 'field.json', dict(id=field, channels=channels, units=units,
               encoding='f32-le', noData='0x7fc00000', sources=sources,
               sourceResolution=resolution, sampleSpacing=360/W, coverage=coverage,
               generation=method, sha256=hashes))
    print(f'{field}: {len(hashes)} blocks', flush=True)


def bands(array):
    for y in range(0,H,TILE):
        yield array[y:y+TILE]


def coast_bands(sdf, rivers):
    for y in range(0,H,TILE):
        coverage = np.asarray(rivers.crop((0,y,W,y+TILE)), dtype=np.float32)/255
        yield np.stack((sdf[y:y+TILE],coverage), axis=-1)


def build(staging):
    from terrain.global_rasters import build_global_coast_sdf, build_global_landscape, build_global_economy

    source_manifest = TERRARIUM / 'terrarium-z7.json'
    native = json.loads(source_manifest.read_text(encoding='utf8'))
    for record in native['tiles']:
        record['file'] = (TERRARIUM / Path(record['file']).name).relative_to(DATA).as_posix()
    all_earth = [-180,-90,180,90]
    height_source = dict(file=source_manifest.relative_to(DATA).as_posix(), sha256=digest(source_manifest),
                         product='Mapzen Terrarium z7', url=native['sourceURL'], attribution=native['attribution'])
    write_field(staging,'height',height_rows(native),['height'],['m'],[height_source],
                '1222.99245256 projected m at z7, observation resolution varies',
                [-180,-Z7_LAT,180,Z7_LAT], 'Native z7 decode; latitude reprojection only')
    land, sdf = build_global_coast_sdf()
    river_path = DATA / 'BoundaryLibrary' / 'original' / 'rivers.zip'
    rivers = Image.new('L',(W,H))
    draw = ImageDraw.Draw(rivers)
    for record, _, parts in read_shapefile_zip(river_path):
        rank = float(record.get('scalerank',9))
        if rank > 7 or 'lake' in str(record.get('featurecla','')).lower():
            continue
        weight = round(255 * max(.15,.8-rank*.09))
        for points in parts:
            for a,b in zip(points[:-1],points[1:]):
                if abs(a[0]-b[0]) <= 180:
                    draw.line([((p[0]+180)*W/360-.5,(90-p[1])*H/180-.5) for p in (a,b)],fill=weight)
    coast_sources = [dict(file=p.relative_to(DATA).as_posix(), sha256=digest(p),
                         attribution='Natural Earth, public domain') for p in
                     (LAND,river_path)]
    write_field(staging,'coast',coast_bands(sdf,rivers),['coast-sdf','river-coverage'],['km','1'],
                coast_sources,'Natural Earth 1:10m',all_earth,
                'Independent signed land distance (clamped at 64 grid steps); rank-weighted river raster')
    del sdf, rivers, draw
    landscape,sources = build_global_landscape(land)
    for source in sources:
        source['attribution'] = 'Impact Observatory, Microsoft, Esri; CC BY 4.0'
    european_landscape = EUROPE_INPUTS / 'europe-landscape.grid'
    sources.append(dict(file=european_landscape.relative_to(DATA).as_posix(),
                        sha256=digest(european_landscape),
                        attribution='Impact Observatory, Microsoft, Esri; CC BY 4.0'))
    write_field(staging,'landscape',bands(landscape),['landscape'],['1'],sources,'Sentinel-2 native 10 m, exported at grid spacing',
                all_earth,'European category axis, shared Gaussian reconstruction and European overlap blend')
    del landscape
    economic,sources = build_global_economy(land, staging)
    european_economy = EUROPE_INPUTS/'europe-economy.grid'
    sources.append({'file': european_economy.relative_to(DATA).as_posix(),
                    'sha256': digest(european_economy),
                    'role': 'European regional input fused into the global field'})
    write_field(staging,'economy',bands(economic),['economy'],['1'],sources,'GHSL 30 arc seconds; national/NUTS3 GDP',
                all_earth,'Built surface weighted by GDP and multi-scale density; European overlap blend')
    del economic
    products = []
    for field, folder in RASTER_FIELDS.items():
        (staging/field).rename(staging/folder)
        (DATA/folder).mkdir(exist_ok=True)
        products.extend([Path(folder)/'tiles.bin', Path(folder)/'field.json'])
    install(staging, DATA, products)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(dir=DATA) as work:
        build(Path(work))
