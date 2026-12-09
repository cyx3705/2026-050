"""Pack the installed raster layers without resampling. Keep loose inputs for rollback."""
import argparse
import hashlib
import json
from pathlib import Path

from field_sources import SHARED_DISPLAY
from raster_tiles import pack_writer


def pack_layer(folder, columns, stride, river=False, archive=None, pack_name='tiles.bin', native=True):
    rows = columns // 2
    suffix = '-river' if river else ''
    target = folder / ('rivers.bin' if river else pack_name)
    manifest = folder / 'field.json'
    hashes = json.loads(manifest.read_bytes())['sha256'] if native and manifest.exists() else None
    if hashes is not None and len(hashes) != rows * columns:
        raise ValueError(f'Incomplete raster descriptor: {folder}')
    expected_size = rows * columns * stride
    def source(row, col):
        name = f'{row}-{col}{suffix}.bin'
        path = folder / name
        if archive is not None and not path.exists():
            path = archive / name
        data = path.read_bytes()
        if len(data) != stride or (hashes is not None and hashlib.sha256(data).hexdigest() != hashes[name]):
            raise ValueError(f'Invalid tile {folder / name}')
        return data

    if not target.exists():
        with pack_writer(target) as out:
            for row in range(rows):
                for col in range(columns):
                    out.write(source(row, col))
    if target.stat().st_size != expected_size:
        raise ValueError(f'Unexpected pack length: {target}')
    if archive is None and not any(p.stem.endswith('-river') == river for p in folder.glob('[0-9]*-[0-9]*.bin')):
        if hashes is None:
            print(f'{target}: already packed, length verified ({expected_size} bytes)', flush=True)
            return
        with target.open('rb') as stream:
            for row in range(rows):
                for col in range(columns):
                    name = f'{row}-{col}.bin'
                    if hashlib.sha256(stream.read(stride)).hexdigest() != hashes[name]:
                        raise ValueError(f'Pack checksum mismatch at {target} [{row},{col}]')
        print(f'{target}: already packed, {len(hashes)} tile hashes verified', flush=True)
        return
    with target.open('rb') as stream:
        for row in range(rows):
            for col in range(columns):
                if stream.read(stride) != source(row, col):
                    raise ValueError(f'Pack differs at {target} [{row},{col}]')
    if archive is not None:
        archive.mkdir(parents=True, exist_ok=True)
        for row in range(rows):
            for col in range(columns):
                name = f'{row}-{col}{suffix}.bin'
                loose = folder / name
                if loose.exists():
                    destination = archive / name
                    if destination.exists():
                        raise FileExistsError(destination)
                    loose.rename(destination)
    print(f'{folder.parent.name}/{folder.name}/{target.name}: {rows * columns} tiles, {expected_size} bytes verified', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[1] / 'b-Data')
    parser.add_argument('--retire-to', type=Path, help='After verifying, move loose tiles to this rollback directory on the same volume')
    args = parser.parse_args()
    if args.retire_to and args.retire_to.resolve().is_relative_to(args.data.resolve()):
        parser.error('Keep the rollback directory outside the active data root')
    def archive(folder):
        return args.retire_to / folder.relative_to(args.data) if args.retire_to else None
    height = args.data / '高度场'
    shared = args.data / SHARED_DISPLAY
    split = (shared / 'display.json').exists()
    flat = split or (height / 'display.json').exists()
    display = shared if split else height if flat else height / 'tiles'
    river = args.data / '水系场' if split else display
    index = json.loads((display / ('display.json' if flat else 'index.json')).read_bytes())
    core = index['tileSize']
    columns = index['gridSize'][0] // core
    edge = core + 2 * index['halo']
    for field in ('高度场', '景观场', '经济场', '水系场'):
        root = args.data / field
        folder = root if (root / 'field.json').exists() else root / 'fields'
        channels = json.loads((folder / 'field.json').read_bytes())['channels']
        pack_layer(folder, columns, core * core * len(channels) * 4, archive=archive(root / 'fields'))
    pack_layer(display, columns, edge * edge * len(index['channels']) * 4, archive=archive(height / 'tiles'), native=False, pack_name='display.bin' if flat else 'tiles.bin')
    pack_layer(river, columns, edge * edge * 4, river=True, archive=archive(height / 'tiles'), native=False)
