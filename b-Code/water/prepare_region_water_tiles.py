"""Pack an overview cell of static region lines using the hydrology v3 writer and WFT1 index."""
from project_paths import CODE_ROOT, PROJECT_ROOT
import argparse
import hashlib
import json
from pathlib import Path
from storage.field_sources import BuildPath, read_array
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from regions.region_index_io import current_region_chunks
from water.water_vector_tiles import midpoint_cells, write_tiled_binaries

ROOT = PROJECT_ROOT
DATA = BuildPath(ROOT) / 'b-Data'
TRIAL = ROOT / 'b-code-工作流宿主/runtime/region-water-tiles'
LAYERS = ('national', 'perimeter', 'province', 'county')


def add_segments(buckets, xy, step, extent):
    """A line crossing a tile edge belongs to the cell containing its projected midpoint."""
    rows, cols = midpoint_cells(xy[:, :2], xy[:, 2:], step)
    west, south, east, north = extent
    mask = ((cols >= (west+180)//step) & (cols < (east+180)//step) &
            (rows >= (south+90)//step) & (rows < (north+90)//step))
    cells = rows[mask] * (360//step) + cols[mask]
    xy = xy[mask]
    for cell in np.unique(cells):
        key = divmod(int(cell), 360//step)
        buckets.setdefault(key, []).append(xy[cells == cell])


def source_lines(extent, steps):
    groups = {layer: [{}, {}] for layer in LAYERS}
    polity = DATA / '政权场'
    national = json.loads((polity/'global-border-field.json').read_bytes())
    for line in national['lines']:
        points = np.asarray(line['points'], dtype='<f8')
        xy = np.column_stack((points[:-1], points[1:]))
        for buckets, step in zip(groups['national'], steps):
            add_segments(buckets, xy, step, extent)
    for name in ('region-perimeters.json', 'region-field.json'):
        region = DATA / '区域场' if name == 'region-field.json' else polity
        idx = json.loads((region/name).read_bytes())
        overview_lod = idx['simplificationMeters'].index(320)
        with (region/idx['segments']).open('rb') as src:
            for chunk in current_region_chunks(idx):
                if chunk['lod'] not in (0, overview_lod):
                    continue
                w,s,e,n = chunk['bounds']
                if e < extent[0] or n < extent[1] or w > extent[2] or s > extent[3]:
                    continue
                src.seek(chunk['offset'])
                values = read_array(src, dtype='<f8', count=chunk['count']*4)
                if len(values) != chunk['count']*4:
                    raise ValueError(f'Truncated payload for {name}')
                tier = ('perimeter','province','county')[chunk['level']]
                level = int(chunk['lod'] != 0)
                add_segments(groups[tier][level], values.reshape(-1,4), steps[level], extent)
    return groups


def pack(layer, groups, steps, output):
    geometry = []
    for step, buckets in zip(steps,groups):
        records = {}
        for key in buckets:
            xy = np.concatenate(buckets[key])
            buckets[key] = xy
            # Standard water line record: two local XY endpoints and two half-widths.
            # Plain boundaries use zero half-width and are styled by the consumer.
            records[key] = np.pad(xy, ((0,0),(0,2)))
        geometry.append((step,records))
    path = output / 'lines.bin'
    detail, overview = write_tiled_binaries(path, geometry, [0,2], [1,3])
    with path.open('rb') as f:
        digest = hashlib.file_digest(f,'sha256').hexdigest()
    index = dict(version=3, crs='EPSG:3857', tiles=detail, overviewTiles=overview,
                 lakeTiles=[], overviewLakeTiles=[], sha256=digest)
    (output/'lines.json').write_text(json.dumps(index,separators=(',', ':'))+'\n', encoding='utf8')
    worst = 0.0
    with path.open('rb') as f:
        for tiles, buckets in zip((detail,overview),groups):
            assert len(tiles) == len(buckets)
            for tile, key in zip(tiles,sorted(buckets)):
                xy = buckets[key]
                assert f.tell() == tile['offset']*24 and tile['count'] == len(xy)
                raw = read_array(f,dtype='<f4',count=6*len(xy)).reshape(-1,6)
                assert np.all(raw[:,4:] == 0)
                local = xy - tile['origin']*2
                assert np.array_equal(raw[:,:4], local.astype('<f4'))
                delta = (raw[:,:4].astype('<f8') - local).reshape(-1,2)
                worst = max(worst,float(np.hypot(delta[:,0],delta[:,1]).max()))
        assert f.read(1) == b''
    print(f"{layer}: {sum(t['count'] for t in detail):,} detail, "
          f"{sum(t['count'] for t in overview):,} overview; max projected endpoint error {worst:.6f} m")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cell', nargs=2, type=int, metavar=('COL','ROW'), default=(19,13),
                        help='Water overview column and south-to-north row (default covers eastern Austria)')
    parser.add_argument('--output', type=Path, help='Destination for the four display layers')
    args = parser.parse_args()
    water_path = DATA/'水系场/water-lines.json'
    water = json.loads(water_path.read_bytes())
    spans = []
    for group in ('tiles','overviewTiles'):
        sizes = {t['bounds'][2]-t['bounds'][0] for t in water[group]}
        if len(sizes)!=1:
            raise ValueError(f'Inconsistent water tile size in {group}')
        spans.append(sizes.pop())
    detail, overview = spans
    col,row = args.cell
    if not (0<=col<360//overview and 0<=row<180//overview and overview%detail==0):
        parser.error('Cell outside the water grid or misaligned detail/overview')
    west,south = overview*col-180,overview*row-90
    extent = west,south,west+overview,south+overview
    destination = (args.output or TRIAL/f'{col}-{row}').resolve()
    if destination.is_relative_to(DATA.resolve()):
        parser.error('Choose a trial output directory outside active and archived data')
    destination.parent.mkdir(parents=True,exist_ok=True)
    groups = source_lines(extent,spans)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)
        for layer in LAYERS:
            (stage/layer).mkdir()
            pack(layer,groups.pop(layer),spans,stage/layer)
        subprocess.run(['node',str((CODE_ROOT / 'Test-RegionWaterTiles.mjs')),
                        str(stage),str(water_path),str(col),str(row)],check=True)
        # Only publish a verified package. Repeating the build is a no-op.
        if destination.exists():
            for layer in LAYERS:
                for file in (stage/layer).iterdir():
                    with file.open('rb') as a, (destination/layer/file.name).open('rb') as b:
                        if hashlib.file_digest(a,'sha256').digest()!=hashlib.file_digest(b,'sha256').digest():
                            raise FileExistsError(f'Different package at {destination}; select --output')
        else:
            stage.rename(destination)
    print(destination)


if __name__ == '__main__':
    main()
