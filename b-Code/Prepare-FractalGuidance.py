"""Prepare small, fixed-world display guidance from retained geographic sources.

This never loads the heavy boundary-evidence library or changes combat inputs.
"""
import hashlib
import io
import json
import math
from pathlib import Path
from field_sources import CITY_PLACES
import zipfile
import importlib.util
import numpy as np
from scipy.ndimage import gaussian_filter
import shapefile
from Frontline import ROOT, project, read_grid, sample_grid, cities, sha


def save_json(path, data):
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def coast_morphology(grid, bounds, atlas_bounds, n, height, spacing):
    """Aggregate independent geographic sea/land normals in bounded-memory row strips.

    Straight coasts have aligned normals (coherence near 1). Bays/islands
    cancel directions and add shoreline length (coherence near 0).
    """
    gh, gw = grid.shape
    length = np.zeros(n*height); nx = np.zeros_like(length); ny = np.zeros_like(length)
    xs = np.linspace(bounds[0], bounds[2], gw)
    ix = np.clip(((xs-atlas_bounds[0])/spacing).astype(int), 0, n-1)
    for start in range(0, gh, 128):
        end = min(gh, start+128); lo = max(0, start-4); hi = min(gh, end+4)
        land = gaussian_filter((np.asarray(grid[lo:hi])>=1).astype(np.float32), .65)
        gy, gx = np.gradient(land)
        gx = gx[start-lo:end-lo]; gy = gy[start-lo:end-lo]
        ys = bounds[3]-np.arange(start, end)*(bounds[3]-bounds[1])/(gh-1)
        iy = np.clip(((ys-atlas_bounds[1])/spacing).astype(int), 0, height-1)
        keys = (iy[:, None]*n+ix).ravel()
        for target, values in [(length, np.hypot(gx, gy)), (nx, gx), (ny, gy)]:
            target += np.bincount(keys, weights=values.ravel(), minlength=n*height)
    length, nx, ny = [gaussian_filter(v.reshape(height, n), .45) for v in (length, nx, ny)]
    roughness = np.clip(1-np.hypot(nx, ny)/np.maximum(length, 1e-9), 0, 1)
    coastal_gain = .06+.94*np.clip((roughness-.06)/.65, 0, 1)**.9
    influence = np.clip(length/3, 0, 1)
    gain = gaussian_filter(1-influence*(1-coastal_gain), .65)
    return gain, roughness, influence


def main():
    dem = ROOT/'b-Data/EuropeMediterranean/higher-resolution/europe.grid'
    borders = ROOT/'b-Data/ModernBorders/borders.json'
    rivers = ROOT/'b-Data/BoundaryLibrary/original/rivers.zip'
    city_archive = CITY_PLACES
    bounds = json.loads((ROOT/'b-Data/EuropeMediterranean/dataset.json').read_text(encoding='utf-8'))['extentEdges']
    n = 256
    spacing = (bounds[2]-bounds[0])/n
    height = math.ceil((bounds[3]-bounds[1])/spacing)
    xs = bounds[0]+(np.arange(n)+.5)*spacing
    ys = bounds[1]+(np.arange(height)+.5)*spacing
    xx, yy = np.meshgrid(xs, ys)
    grid, gb = read_grid(dem)
    z = sample_grid(grid, gb, xx, yy)
    zy, zx = np.gradient(z, spacing)
    relief = np.sqrt(np.maximum(0, gaussian_filter(z*z, 1)-gaussian_filter(z, 1)**2))
    terrain = np.tanh(relief/600)*np.sin(np.arctan2(zy, zx))
    coast = np.exp(-np.abs(z)/500)*np.tanh(np.hypot(zx, zy)*40)

    def lines_field(lines):
        weight = np.zeros((height, n)); direction = np.zeros_like(weight)
        for points in lines:
            a = np.asarray(points, dtype=float)
            for p, q in zip(a, a[1:]):
                length = np.linalg.norm(q-p)
                count = max(1, math.ceil(length/(spacing*.4)))
                t = (np.arange(count)+.5)/count
                samples = p+(q-p)*t[:, None]
                ix = np.floor((samples[:, 0]-bounds[0])/spacing).astype(int)
                iy = np.floor((samples[:, 1]-bounds[1])/spacing).astype(int)
                valid = (ix>=0)&(ix<n)&(iy>=0)&(iy<height)
                angle = math.atan2(q[1]-p[1], q[0]-p[0])
                # Axial orientation is independent of feature digitization direction.
                amount = length/count/spacing
                np.add.at(weight, (iy[valid], ix[valid]), amount)
                np.add.at(direction, (iy[valid], ix[valid]), amount*math.sin(2*angle+.6))
        weight = gaussian_filter(weight, .85)
        direction = gaussian_filter(direction, .85)
        return np.tanh(weight)*direction/np.maximum(weight, 1e-9)

    border_field = lines_field(l['points'] for l in json.loads(borders.read_text(encoding='utf-8'))['lines'])
    with zipfile.ZipFile(rivers) as archive:
        stem = next(name[:-4] for name in archive.namelist() if name.endswith('.shp'))
        reader = shapefile.Reader(shp=io.BytesIO(archive.read(stem+'.shp')), dbf=io.BytesIO(archive.read(stem+'.dbf')))
        def river_lines():
            for shape in reader.iterShapes():
                xy = np.column_stack(project(*np.asarray(shape.points).T))
                for start, end in zip(shape.parts, [*shape.parts[1:], len(xy)]):
                    yield xy[start:end]
        river_field = lines_field(river_lines())
    city_field = np.zeros_like(z)
    rows = cities(city_archive, bounds, include_capitals=True)
    for c in rows:
        ix = int((c['x']-bounds[0])/spacing); iy = int((c['y']-bounds[1])/spacing)
        city_field[iy, ix] += np.log1p(c['population']/150000)+(1 if c['capital'] else 0)
    city_field = np.tanh(gaussian_filter(city_field, .85))
    coast_path = ROOT/'b-Data/Coastline/coastline.json'
    spec = importlib.util.spec_from_file_location('prepare_coast', Path(__file__).with_name('Prepare-Coastline.py'))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    coast_source = json.loads(coast_path.read_text(encoding='utf-8'))
    mask = module.land_mask(coast_source['rings'], bounds, (8192, 8192))
    gain, roughness, coastal_presence = coast_morphology(mask, bounds, bounds, n, height, spacing)
    angle = .9*np.tanh(.6*terrain+.65*river_field+.45*border_field+.25*city_field+.3*coast)
    out = ROOT/'b-Data/ContourRefinement/source-guidance.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    sources = [dem, coast_path, borders, rivers, city_archive, Path(__file__).resolve()]
    save_json(out, dict(schemaVersion=2, revision='coast-morphology-gain-v2', crs='EPSG:3857',
        bounds=bounds, width=n, height=height, spacing=spacing,
        identity=hashlib.sha256(angle.astype('<f4').tobytes()+gain.astype('<f4').tobytes()).hexdigest(),
        angles=angle.astype(np.float32).ravel().tolist(),
        gains=gain.astype(np.float32).ravel().tolist(),
        maxGainSlope=1.5*max(float(np.abs(np.diff(gain, axis=0)).max()), float(np.abs(np.diff(gain, axis=1)).max()))/spacing,
        morphology=dict(method='independent Natural Earth land polygon normal coherence, bounded-memory strips, smoothed fixed-world gain',
                        nativeSpacing=(bounds[2]-bounds[0])/8191,
                        minGain=float(gain.min()), maxGain=float(gain.max()),
                        coastalRoughnessQuantiles=np.quantile(roughness[coastal_presence>.8], [.1,.5,.9]).tolist()),
        sources=[dict(file=p.relative_to(ROOT).as_posix(), sha256=sha(p)) for p in sources],
        channels=['DEM relief/slope/coastal contrast and native shoreline normal coherence', 'Natural Earth river orientation/density',
                  'Natural Earth border orientation/density', 'Natural Earth important cities'],
        definition='C2 radial twists in disjoint fixed-world cell disks; angle=a*(1-r^2/R^2)^3; G F_gain G^-1; smooth spatial gain multiplies each monotone shear, inverse by bounded contraction',
        attribution='Retained source licenses apply: Mapzen Terrarium and Natural Earth public-domain vectors. No new geographic evidence.',
        statistics=dict(min=float(angle.min()), max=float(angle.max()), meanAbsolute=float(np.abs(angle).mean()))))
    print('Prepared source guidance:', n, 'x', height, out.name)


if __name__ == '__main__':
    main()
