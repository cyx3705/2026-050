"""Retain independent Natural Earth land polygons; elevation never defines sea membership."""
import io
import json
import struct
import zipfile
import numpy as np
import shapefile
from PIL import Image, ImageDraw
from Frontline import ROOT, project, sha
from water_sources import LAND, ensure_archive, source_url

DATA = ROOT/'b-Data/Coastline'


def land_mask(rings, bounds, size):
    """North-first raster for source-guidance preparation only (not map truth)."""
    w, h = size
    image = Image.new('L', size)
    draw = ImageDraw.Draw(image)
    areas = [sum(a[0]*b[1]-b[0]*a[1] for a, b in zip(r, r[1:])) for r in rings]
    for i in sorted(range(len(rings)), key=lambda i: -abs(areas[i])):
        points = [((x-bounds[0])/(bounds[2]-bounds[0])*(w-1),
                   (bounds[3]-y)/(bounds[3]-bounds[1])*(h-1)) for x, y in rings[i]]
        draw.polygon(points, fill=255 if areas[i] < 0 else 0)
    return np.asarray(image)


def main():
    archive = ensure_archive(LAND)
    bounds = json.loads((ROOT/'b-Data/EuropeMediterranean/dataset.json').read_text(encoding='utf-8'))['extentEdges']
    rings = []
    with zipfile.ZipFile(archive) as z:
        stem = next(n[:-4] for n in z.namelist() if n.endswith('.shp'))
        reader = shapefile.Reader(shp=io.BytesIO(z.read(stem+'.shp')), dbf=io.BytesIO(z.read(stem+'.dbf')))
        for shape in reader.iterShapes():
            for a, b in zip(shape.parts, [*shape.parts[1:], len(shape.points)]):
                p = np.asarray(shape.points[a:b], dtype=float)
                x, y = project(p[:, 0], np.clip(p[:, 1], -85.051128, 85.051128))
                if x.max() < bounds[0] or x.min() > bounds[2] or y.max() < bounds[1] or y.min() > bounds[3]:
                    continue
                # Preserve original vertices and ring closures, including inland holes.
                rings.append(np.column_stack((x, y)).tolist())
    result = dict(schemaVersion=1, crs='EPSG:3857', bounds=bounds, rings=rings,
                  source=dict(file=archive.relative_to(ROOT/'b-Data').as_posix(), url=source_url(archive), sha256=sha(archive)),
                  attribution='Natural Earth 1:10m land, public domain; generalized geographic land, not tidal or survey data.',
                  membership='even-odd polygon rings; independent of elevation; inland waters follow source holes',
                  generatorSha256=sha(__file__))
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA/'coastline.json').open('w', encoding='utf-8', newline='\n') as out:
        json.dump(result, out, ensure_ascii=False, separators=(',', ':'))
        out.write('\n')
    with (DATA/'coastline.bin').open('wb') as out:
        out.write(struct.pack('<I', len(rings)))
        for ring in rings:
            out.write(struct.pack('<I', len(ring)))
            out.write(np.asarray(ring, dtype='<f8').tobytes())
    print('Prepared coastline', len(rings), 'rings;', sum(map(len, rings)), 'vertices')


if __name__ == '__main__':
    main()
