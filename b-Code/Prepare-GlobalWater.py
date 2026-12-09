"""Prepare global water line segments and lake fill triangles."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import shapefile
from shapely import constrained_delaunay_triangles, make_valid
from shapely.geometry import LineString, Polygon, box, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree
from water_sources import LAKES, LAND, ensure_archive, source_url

ROOT = Path(__file__).resolve().parents[1] / 'b-Data'
COAST = ROOT / 'Coastline'
RADIUS = 6378137
STEP = 10


def shape_records(path):
    with shapefile.Reader(str(path)) as reader:
        yield from reader.iterShapeRecords()


def parts(shape):
    starts = [*shape.parts, len(shape.points)]
    return [shape.points[a:b] for a, b in zip(starts, starts[1:]) if b-a >= 2]


def lines(geometry):
    if geometry.geom_type == 'LineString' and not geometry.is_empty:
        yield list(geometry.coords)
    elif hasattr(geometry, 'geoms'):
        for part in geometry.geoms:
            yield from lines(part)


def polygons(geometry):
    if geometry.geom_type == 'Polygon' and not geometry.is_empty:
        yield geometry
    elif hasattr(geometry, 'geoms'):
        for part in geometry.geoms:
            yield from polygons(part)


def project_ring(ring):
    coords = np.asarray(ring)
    lat = np.clip(coords[:, 1], -89.999, 89.999)
    return np.column_stack((RADIUS*np.radians(coords[:, 0]), RADIUS*np.arcsinh(np.tan(np.radians(lat)))))


def write_tiles(out, name, buckets, x_columns, y_columns):
    tiles = []
    payload = out / (name + '.tmp')
    with payload.open('wb') as stream:
        for (row, col), values in sorted(buckets.items()):
            geometry = np.asarray(values, dtype=float)
            west, south = col*STEP-180, row*STEP-90
            origin = [RADIUS*math.radians(west+STEP/2), RADIUS*math.asinh(math.tan(math.radians(south+STEP/2)))]
            bounds = [float(geometry[:, x_columns].min()), float(geometry[:, y_columns].min()),
                      float(geometry[:, x_columns].max()), float(geometry[:, y_columns].max())]
            geometry[:, x_columns] -= origin[0]
            geometry[:, y_columns] -= origin[1]
            tiles.append(dict(origin=origin, bounds=[west,south,west+STEP,south+STEP],
                              mercatorBounds=bounds, offset=stream.tell()//24, count=len(values)))
            stream.write(geometry.astype('<f4').tobytes())
    return payload, tiles


def main():
    lakes = ensure_archive(LAKES)
    land = LAND
    rivers = ROOT / 'BoundaryLibrary' / 'original' / 'rivers.zip'
    europe = json.loads((ROOT/'EuropeMediterranean'/'dataset.json').read_text(encoding='utf8'))
    west, east = europe['longitudeRange']
    south, north = europe['latitudeRange']
    europe_box = box(west, south, east, north)
    buckets = {}
    lake_buckets = {}
    counts = dict(coast=0, river=0, lake=0)

    def add(points, kind, width=0):
        coordinates = np.asarray(points, dtype=float)
        lon = coordinates[:,0]
        lat = np.clip(coordinates[:,1], -89.999, 89.999)
        x = RADIUS * np.radians(lon)
        y = RADIUS * np.arcsinh(np.tan(np.radians(lat)))
        radius = width / (2 * np.cos(np.radians(lat)))
        for i in range(1, len(x)):
            if abs(lon[i]-lon[i-1]) > 180:
                continue
            col = min(35, max(0, int(((lon[i]+lon[i-1])*.5+180)//STEP)))
            row = min(17, max(0, int(((lat[i]+lat[i-1])*.5+90)//STEP)))
            if kind != 'coast':
                buckets.setdefault((row,col), []).append((x[i-1],y[i-1],x[i],y[i],radius[i-1],radius[i]))
            counts[kind] += 1

    coast_rings = [ring for item in shape_records(land) for ring in parts(item.shape)]
    rings = [LineString(ring[i:i+33]) for ring in coast_rings for i in range(0,len(ring)-1,32)]
    index = STRtree(rings)
    for ring in coast_rings:
        # Natural Earth polygons close across the map edge. Keep physical edges.
        for i in range(1, len(ring)):
            a, b = ring[i-1:i+1]
            if abs(a[0]) >= 179.99999 and abs(b[0]) >= 179.99999 or max(a[1],b[1]) <= -89.99999:
                continue
            add([a,b], 'coast')

    skipped = []
    for item in shape_records(lakes):
        for polygon in polygons(make_valid(shape(item.shape.__geo_interface__))):
            west, south, east, north = polygon.bounds
            for row in range(max(0, int((south+90)//STEP)), min(17, int((north+90)//STEP))+1):
                for col in range(max(0, int((west+180)//STEP)), min(35, int((east+180)//STEP))+1):
                    x0, y0 = col*STEP-180, row*STEP-90
                    clipped = polygon.intersection(box(x0, y0, x0+STEP, y0+STEP))
                    for part in polygons(clipped):
                        # Triangulate in the same projected coordinates as the rendered shoreline.
                        projected = Polygon(project_ring(part.exterior.coords), [project_ring(hole.coords) for hole in part.interiors])
                        for triangle in constrained_delaunay_triangles(projected).geoms:
                            lake_buckets.setdefault((row,col), []).append(np.asarray(triangle.exterior.coords)[:3].ravel())
        record = {k.lower(): v for k,v in item.record.as_dict().items()}
        name = record.get('name') or record.get('name_en') or ''
        for ring in parts(item.shape):
            shore = LineString(ring)
            nearby = index.query(shore, predicate='dwithin', distance=.005)
            if len(nearby):
                overlap = unary_union([rings[i].buffer(.005) for i in nearby])
                if shore.intersection(overlap).length >= shore.length * .85:
                    skipped.append(name)
                    continue
                remaining = shore.difference(overlap)
            else:
                remaining = shore
            for path in lines(remaining):
                add(path, 'lake')

    for item in shape_records(rivers):
        record = {k.lower(): v for k,v in item.record.as_dict().items()}
        if 'lake' in str(record.get('featurecla','')).lower():
            continue
        width = max(10, 120 - 12 * float(record.get('scalerank') or 0))
        for part in parts(item.shape):
            for path in lines(LineString(part).difference(europe_box)):
                add(path, 'river', width)

    out = COAST / 'generated'
    out.mkdir(parents=True, exist_ok=True)
    # Keep closed rings for sea/land membership, including map-edge closures.
    # Coastline ink is evaluated from these same rings by the terrain shader.
    coast_payload = out / 'water-coast.tmp'
    with coast_payload.open('wb') as stream:
        stream.write(np.asarray([len(coast_rings)], dtype='<u4').tobytes())
        for ring in coast_rings:
            projected = project_ring(ring)
            stream.write(np.asarray([len(projected)], dtype='<u4').tobytes())
            stream.write(projected.astype('<f8').tobytes())
    payload, tiles = write_tiles(out, 'water-lines', buckets, [0,2], [1,3])
    lake_payload, lake_tiles = write_tiles(out, 'water-lakes', lake_buckets, [0,2,4], [1,3,5])
    source = lambda p: dict(file=p.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    meta = dict(version=3, crs='EPSG:3857', tiles=tiles, counts=counts,
                coastSha256=hashlib.sha256(coast_payload.read_bytes()).hexdigest(),
                sources=[source(p) for p in (land,rivers,lakes)], lakeSource=source_url(lakes),
                lakeTiles=lake_tiles, lakeSha256=hashlib.sha256(lake_payload.read_bytes()).hexdigest(),
                attribution='Natural Earth 1:10m, public domain; regional HydroRIVERS loaded through LineFields',
                lakeOverlapToleranceDegrees=.005, suppressedLakeRings=skipped,
                sha256=hashlib.sha256(payload.read_bytes()).hexdigest())
    payload.replace(out/'water-lines.bin')
    lake_payload.replace(out/'water-lakes.bin')
    coast_payload.replace(out/'water-coast.bin')
    temp = out/'water-lines-meta.tmp'
    temp.write_text(json.dumps(meta,ensure_ascii=False,separators=(',',':'))+'\n',encoding='utf8',newline='\n')
    temp.replace(out/'water-lines.json')
    print(counts, 'overlapping lake rings:', len(skipped))


if __name__ == '__main__':
    main()
