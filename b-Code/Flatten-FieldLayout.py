"""Migrate a packed Nomos installation during offline maintenance (DATA-016)."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from field_sources import DATA, GHSL, EUROSTAT_GDP, CITY_PLACES, SHARED_DISPLAY
from raster_tiles import pack_writer


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def migrate():
    moves = {}
    for field in ('高度场', '景观场', '经济场', '水系场'):
        folder = DATA / field
        for name in ('field.json', 'tiles.bin'):
            moves[folder/'fields'/name] = folder/name
    height = DATA / '高度场'
    for old, new in [('tiles.bin', 'display.bin'), ('index.json', 'display.json'),
                     ('overview.bin', 'overview.bin'), ('overview-river.bin', 'overview-river.bin'),
                     ('rivers.bin', 'rivers.bin')]:
        grouped = height/'tiles'/old
        flat = height/new
        if grouped.exists() and flat.exists():
            raise FileExistsError(f'Both previous layouts present: {grouped}, {flat}')
        owner = '水系场' if new in ('rivers.bin', 'overview-river.bin') else SHARED_DISPLAY
        moves[flat if flat.exists() else grouped] = DATA/owner/new
    region = DATA / '区域场'
    for name in ('region-field.json', 'region-segments.bin', 'region-perimeters.json',
                 'region-perimeters.bin', 'coast-owners.bin', 'global-border-field.json', 'borders.json'):
        group = 'borders' if name in ('global-border-field.json', 'borders.json') else 'fields'
        moves[region/group/name] = region/name

    economy = DATA / '经济场'
    catalog = economy/'field.json'
    if not catalog.exists():
        catalog = economy/'fields/field.json'
    meta = json.loads(catalog.read_bytes())
    sources = {Path(s['file']).name: s for s in meta['sources']}
    city = DATA / '城市场'
    expected = {CITY_PLACES: json.loads((city/'europe-cities.json').read_bytes())['source']['sha256']}
    for path in (GHSL, EUROSTAT_GDP):
        expected[path] = sources[path.name]['sha256']
        sources[path.name]['file'] = path.relative_to(DATA).as_posix()
        moves[economy/'original'/path.name] = path
    city_zip = city/'original'/CITY_PLACES.name
    with ZipFile(city_zip if city_zip.exists() else CITY_PLACES) as zipped:
        for suffix in ('.README.html', '.VERSION.txt'):
            sidecar = CITY_PLACES.with_suffix(suffix)
            expected[sidecar] = hashlib.sha256(zipped.read(sidecar.name)).hexdigest()
            moves[city/'original'/sidecar.name] = sidecar
    moves[city_zip] = CITY_PLACES

    # Validate the complete migration before the first rename. A partially moved installation
    # can be resumed. Only named, byte-identical duplicates may be retired.
    folders = {src.parent for src in moves if src.parent != height}
    for folder in folders:
        if folder.is_dir() and set(folder.iterdir()) - moves.keys():
            raise ValueError(f'Unexpected files in {folder}')
    for src, dst in moves.items():
        if not src.is_file() and not dst.is_file():
            raise FileNotFoundError(src)
        if dst in expected:
            for path in (src, dst):
                if path.exists() and digest(path) != expected[dst]:
                    raise ValueError(f'Archive checksum mismatch: {path}')
        elif src.exists() and dst.exists() and not src.samefile(dst) and digest(src) != digest(dst):
            raise FileExistsError(dst)
    for src, dst in moves.items():
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                src.unlink()
            else:
                src.rename(dst)
    for folder in folders:
        if folder.exists():
            folder.rmdir()
    for path, checksum in expected.items():
        if digest(path) != checksum:
            raise ValueError(f'Archived file failed verification: {path}')
    catalog = economy/'field.json'
    updated = (json.dumps(meta, ensure_ascii=False, separators=(',', ':'))+'\n').encode()
    if catalog.read_bytes() != updated:
        with pack_writer(catalog) as out:
            out.write(updated)
    print(f'{len(moves)} paths checked, {len(expected)} source files verified')


if __name__ == '__main__':
    migrate()
