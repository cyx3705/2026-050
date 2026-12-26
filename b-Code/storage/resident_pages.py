"""Prepare immutable RAM pages for one or more exports in a child host (Windows)."""
import argparse
from contextlib import closing, ExitStack
import ctypes
import gzip
from hashlib import sha256
import json
import math
import mmap
import os
import secrets
import struct
import subprocess
from time import perf_counter

from storage.compile_display import ROOT, POLITY, check_manifest, display_revision
from storage.field_store import reader, stored, chunks


kernel = ctypes.WinDLL('kernel32', use_last_error=True)
open_section = kernel.OpenFileMappingW
open_section.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p]
open_section.restype = ctypes.c_void_p
close_section = kernel.CloseHandle
close_section.argtypes = [ctypes.c_void_p]


def tile_range(bounds, span):
    west, south, east, north = bounds
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError('Expected west south east north in degrees')
    return (range(math.floor((west+180)/span), math.ceil((east+180)/span)),
            range(math.floor((90-north)/span), math.ceil((90-south)/span)))


class Pages:
    def __init__(self, stack, limit):
        self.stack, self.limit = stack, limit
        self.session = secrets.token_hex(32)
        self.size = self.count = 0

    def put(self, revision, token, data, size):
        if not 0 < size <= 64*1024**2 or len(data) != size:
            raise ValueError('Invalid resident page length')
        self.size += (size+36+4095)//4096*4096
        if self.size > self.limit:
            raise MemoryError('Resident budget exceeded. Narrow the requested bounds.')
        key = sha256(f'{self.session}:{revision}:{token}'.encode('ascii')).hexdigest()
        name = 'Local\\NomosPageV1_'+key
        with mmap.mmap(-1, size+36, tagname=name) as page:
            if page[:4] != bytes(4):
                raise ValueError('Duplicate resident page')
            page.write(struct.pack('<I', size)+sha256(data).digest())
            page.write(data)
            # Retain just the section handle. Release our writable view so
            # cold pages do not crowd the renderer's working set.
            handle = open_section(4, False, name)
            if not handle:
                raise ctypes.WinError(ctypes.get_last_error())
            self.stack.callback(close_section, handle)
        self.count += 1


def product(db, name):
    inputs, revision, directory = display_revision(db, name)
    checks = check_manifest(directory, inputs)['files']

    def load(file):
        data = (directory/file).read_bytes()
        if sha256(data).hexdigest() != checks[file]:
            raise ValueError('Corrupt display index '+file)
        return json.loads(data)
    return revision, directory, load


def meshes(db, pages):
    revision, root, load = product(db, POLITY)
    index = load('index.json')
    if index['revision'] != revision:
        raise ValueError('Stale polity mesh')
    from storage.field_sources import cache
    with ExitStack() as stack:
        files={}
        for i, p in enumerate(index['pages']):
            key=p.get('source',revision)
            if key not in files:
                folder=root if key==revision else cache.asset('display.tiles',POLITY,key)
                files[key]=stack.enter_context((folder/'pages.bin').open('rb'))
            src=files[key]
            src.seek(p['offset'])
            data = src.read(p['size'])
            if sha256(data).hexdigest() != p['hash']:
                raise ValueError('Invalid polity page')
            pages.put(revision, i, gzip.decompress(data), p['bytes'])


def buildings(db, pages, bounds, fine):
    revision, root, load = product(db, 'building-fine')
    index, ranges = load('index.json'), load('ranges.json')
    if (index['west'], index['fineWest'], index['north']) != (-180, -180, 90):
        raise ValueError('Unexpected building origin')
    seen = set()
    with (root/'fine.bin').open('rb') as src:
        for rank, level in enumerate(index['levels']):
            side, seconds = level['tile'], level['seconds']
            area = fine if rank == 0 else bounds if rank == 1 else (-180, -90, 180, 90)
            cols, rows = tile_range(area, seconds*side/3600)
            for y in rows:
                for x in cols:
                    token = index['tiles'].get(f'{seconds}-{x}-{y}')
                    if not token or token == 'empty' or token in seen:
                        continue
                    seen.add(token)
                    if rank == 0:
                        offset, size = ranges[token]
                        src.seek(offset)
                        data = src.read(size)
                    else:
                        obj = stored(db, f'建筑场/detail/{token}.r8.gz')
                        data = b''.join(chunks(db, ROOT, obj, layer='建筑场'))
                    if not sha256(data).hexdigest().startswith(token):
                        raise ValueError('Invalid building tile')
                    pages.put(revision, token, gzip.decompress(data), side*side)


def grids(db, pages):
    # The level-zero elevation plane is lossless only if its entire digest
    # matches. Other display channels can have different NaN conventions.
    inputs, key, folder = display_revision(db, 'global')
    checks = check_manifest(folder, inputs)['files']
    size = 256*256*4
    for layer in ('高度场', '经济场', '建筑场'):
        revision = stored(db, layer+'/tiles.bin')
        if layer == '高度场' and checks['0-0.bin'] == revision:
            # The consumer also checks each accessed block against the catalog.
            payload = json.dumps(dict(heightPlane=key)).encode('ascii')
        else:
            # Intern byte-identical tiles, including repeated ocean blocks.
            first, slots = {}, []
            for pos, digest in db.execute('SELECT pos,block FROM pieces WHERE object=? ORDER BY pos', (revision,)):
                if pos != len(slots)*size:
                    raise ValueError('Unexpected grid block layout')
                if digest not in first:
                    first[digest] = len(slots)
                    raw, = chunks(db, ROOT, revision, pos, pos+size, layer=layer)
                    pages.put(revision, len(slots), raw, size)
                slots.append(first[digest])
            if len(slots) != 8192:
                raise ValueError('Incomplete grid')
            payload = json.dumps(dict(slots=slots)).encode('ascii')
        pages.put(revision, 'directory', payload, len(payload))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bounds', required=True, type=float, nargs=4)
    parser.add_argument('--fine-bounds', type=float, nargs=4)
    parser.add_argument('--limit-mib', type=int, default=5120)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command[:1] != ['--'] or len(args.command) < 2:
        parser.error('Expected -- followed by a host command')
    start = perf_counter()
    with ExitStack() as stack:
        pages = Pages(stack, args.limit_mib*1024**2)
        with closing(reader(ROOT)) as db:
            db.execute('BEGIN')
            for fn, params in [(grids, ()), (buildings, (args.bounds, args.fine_bounds or args.bounds)), (meshes, ())]:
                fn(db, pages, *params)
                print(fn.__name__, pages.count, pages.size, round(perf_counter()-start, 3), flush=True)
        env = dict(os.environ, NOMOS_RESIDENT_SESSION=pages.session)
        raise SystemExit(subprocess.call(args.command[1:], env=env))


if __name__ == '__main__':
    main()
