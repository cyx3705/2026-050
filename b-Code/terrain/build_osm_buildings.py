"""DATA-065. Offline Planet building coverage on a 100 m grid and its aligned Nomos overview."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import zlib
import subprocess

import osmium

from project_paths import PROJECT_ROOT
from regions.fetch_osm_planet import NAME, SIZE, MD5

SOURCE = PROJECT_ROOT / 'b-Backup' / '90g数据暂存' / NAME


def boundaries(source):
    """Locate the sorted way/relation sections without decoding all nodes twice."""
    offsets = []
    size = source.stat().st_size
    with source.open('rb') as f:
        while f.tell() < size:
            offsets.append(f.tell())
            n = int.from_bytes(f.read(4), 'big')
            if not 1 <= n <= 65536:
                raise ValueError('Invalid PBF frame')
            header = f.read(n)
            prefix = b'\x0a\x07OSMData\x18' if len(offsets) > 1 else b'\x0a\x09OSMHeader\x18'
            if not header.startswith(prefix):
                raise ValueError('Expected Planet PBF without indexdata')
            length = 0
            for i, b in enumerate(header[len(prefix):]):
                length |= (b & 127) << (7*i)
                if b < 128:
                    break
            if not 0 < length <= 32*1024**2:
                raise ValueError('Invalid PBF length')
            f.seek(length, 1)
        if f.tell() != size:
            raise ValueError('Truncated PBF')
        offsets.append(size)
        f.seek(0)
        header = f.read(offsets[1])

        def first(kind):
            lo, hi = 1, len(offsets)-1
            while lo < hi:
                mid = (lo+hi)//2
                f.seek(offsets[mid])
                frame = header + f.read(offsets[mid+1]-offsets[mid])
                actual = next(iter(osmium.FileProcessor(osmium.io.FileBuffer(frame, 'pbf')))).type_str()
                if 'nwr'.index(actual) < 'nwr'.index(kind):
                    lo = mid+1
                else:
                    hi = mid
            return offsets[lo]
        way = first('w')
        relation = first('r')
        if not len(header) < way < relation < size:
            raise ValueError('Expected a sorted extract with distinct node, way and relation sections')
        return header, way, relation, offsets[offsets.index(way)+1]


def stream_range(source, start, end, header, command):
    with source.open('rb') as f, subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        f.seek(start)
        try:
            with proc.stdin as stream:
                stream.write(header)
                while f.tell() < end:
                    data = f.read(min(4*1024**2, end-f.tell()))
                    if not data:
                        raise ValueError('Short source')
                    stream.write(data)
        except BrokenPipeError:
            if proc.wait():
                raise
            raise ValueError('Unexpected end of input')
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, command)


def extract(source, scratch, sections):
    header, ways, relations, _ = sections
    shell = ['wsl.exe', '--cd', scratch, '-e', 'sh', '-ec']
    stream_range(source, relations, source.stat().st_size, header, shell+[
        'cat >relations.partial && mv relations.partial relations.osm.pbf'])
    stream_range(source, ways, relations, header, shell+[
        'export OSMIUM_POOL_THREADS=5 OMP_NUM_THREADS=10; '
        'nice -n 8 ./footprints nodes relations.osm.pbf >stats.tmp && mv stats.tmp stats.json'])


def wsl(scratch, *args, **options):
    return subprocess.run(['wsl.exe', '--cd', scratch, '-e', *args], check=True, **options)


def compile_tools(scratch):
    prefix = os.environ.get('NOMOS_BUILDING_PREFIX')
    archive = PROJECT_ROOT/'b-Backup/DATA-065/deps'
    if not prefix and archive.exists():
        # Offline Ubuntu 22.04 amd64 headers and Clipper, no system installation.
        packages = [p.read_bytes() for p in sorted(archive.glob('*.deb'))]
        digest = hashlib.sha256(b''.join(hashlib.sha256(p).digest() for p in packages))
        if digest.hexdigest()!='11001ce68ac98efd8b2b88e8ae0aeac7cc2641de5376f55c799f9c759ce83bed':
            raise ValueError('Unexpected offline building dependencies')
        for package in packages:
            wsl(scratch,'dpkg-deb','-x','-','deps',input=package)
        prefix = scratch+'/deps/usr'
    prefix = prefix or '/usr'
    libs = prefix+'/lib/x86_64-linux-gnu'
    for target, module in [('index','nodes'), ('footprints','footprints'), ('raster','coverage')]:
        source = Path(__file__).with_name('building_'+module+'.cpp')
        flags = ['-L'+libs, '-Wl,-rpath,'+libs, '-lpolyclipping', libs+'/libz.a'] if target=='raster' else [libs+'/libz.a']
        print('Compiling', module, flush=True)
        wsl(scratch, 'env', 'TMPDIR='+scratch, 'g++', '-std=c++17', '-DNDEBUG', '-O3', '-fopenmp', '-isystem', prefix+'/include',
            '-x', 'c++', '-', '-x', 'none', *flags, '-o', target, input=source.read_bytes())


def rasterize(scratch):
    wsl(scratch, 'sh', '-ec', 'test -s stats.json && OMP_NUM_THREADS=8 nice -n 8 ./raster')


REFINEMENT = 12  # 101.8 m north/south on the field sphere
WIDTH = 32768 * REFINEMENT


def detail_pages(stream, tile_id):
    """Read the fixed length table and the compressed nonempty pages of a spool."""
    import numpy as np
    n = REFINEMENT
    sizes = np.frombuffer(stream.read(n*n*4), '<u4').reshape(n*n)
    for k, size in enumerate(sizes):
        if not size:
            continue
        if size > 263000:
            raise ValueError(f'Invalid detail size {tile_id}/{k}')
        payload = stream.read(int(size))
        raw = zlib.decompress(payload)
        values = np.frombuffer(raw, '<f4').reshape(256, 256)
        if len(payload)!=size or not (values.min()>=0 and 0<values.max()<=1):
            raise ValueError(f'Invalid detail {tile_id}/{k}')
        yield tile_id%128*n+k%n, tile_id//128*n+k//n, payload, values


def package_detail(scratch, dest):
    # Missing spool means no polygons. A present spool must have a complete page table.
    script = """
from pathlib import Path
import sys
for i in range(8192):
    path=Path('tiles',str(i))
    sys.stdout.buffer.write(Path('detail',str(i)).read_bytes() if path.exists() else bytes(144*4))
"""
    with subprocess.Popen(['wsl.exe','--cd',scratch,'-e','python3','-c',script], stdout=subprocess.PIPE) as proc:
        stats = write_detail(dest, (detail_pages(proc.stdout,i) for i in range(8192)))
        if proc.stdout.read(1) or proc.wait():
            raise ValueError('Incomplete building detail')
    return stats


def write_detail(dest, groups):
    """Same detail catalog, content hashes and native/display levels as population."""
    from storage.field_store import save_detail_tile
    import numpy as np
    from terrain.build_economy import RADIUS
    from terrain.build_global_fields import write_json
    folder = dest/'detail'
    folder.mkdir(exist_ok=True)
    seconds = 360*3600/WIDTH
    levels = [dict(seconds=seconds*factor,tile=size) for factor,size in [(1,1024),(4,768),(12,1024),(24,512)]]
    step = 2*np.pi/WIDTH
    areas = RADIUS**2 * step * 2*np.sin(step/2) * np.sin((np.arange(WIDTH//2)+.5)*step)
    total, count, maximum = 0., 0, 0.
    tiles = {}
    for level in levels:
        cols = round(360*3600/level['seconds']/level['tile'])
        tiles.update({f"{level['seconds']}-{x}-{y}":'empty' for y in range(cols//2) for x in range(cols)})

    def save(i,x,y,data):
        if not data.any():
            return
        if i:
            data = (1+np.rint(254*np.sqrt(data))).astype('u1')
        save_detail_tile(folder,tiles,levels[i]['seconds'],x,y,data,compression=1)

    # Reuse one 12 x 12 page buffer. Retain only a four-row band of the public grid.
    native = np.zeros((3072,3072),'<f4')
    band = np.zeros((1024,32768),'<f4')
    def reduce(data,weights,factor):
        h,w = data.shape
        weights = weights.reshape(-1,factor)
        weights = weights/(factor*weights.sum(axis=1,keepdims=True))
        return np.einsum('ijkl,ij->ik',data.reshape(h//factor,factor,w//factor,factor),weights)
    for i,pages in enumerate(groups):
        col,row = i%128,i//128
        used = False
        for x,y,_,values in pages:
            if not used:
                native.fill(0)
                used = True
            if (x//12,y//12)!=(col,row):
                raise ValueError('Misaligned detail spool')
            a,b = x%12*256,y%12*256
            native[b:b+256,a:a+256] = values
            total += float(values.sum(axis=1,dtype=np.float64) @ areas[y*256:(y+1)*256])
            count += int(np.count_nonzero(values))
            maximum = max(maximum, float(values.max()))
        if used:
            for y in range(3):
                for x in range(3):
                    save(0,col*3+x,row*3+y,native[y*1024:(y+1)*1024,x*1024:(x+1)*1024])
            weights = areas[row*3072:(row+1)*3072]
            save(1,col,row,reduce(native,weights,4))
            a,b = col*256,row%4*256
            band[b:b+256,a:a+256] = reduce(native,weights,12)
        if i%512==511:
            y = row//4
            weights = areas[y*12288:(y+1)*12288].reshape(-1,12).sum(axis=1)
            for x in range(32):
                cells = band[:,x*1024:(x+1)*1024]
                save(2,x,y,cells)
                save(3,x,y,reduce(cells,weights,2))
            band.fill(0)
            print('Building detail band',y+1,'/ 16',flush=True)
    if i!=8191 or not count:
        raise ValueError('Incomplete building detail')
    grid = dict(width=WIDTH,height=WIDTH//2,tile=1024,pixelsPerDegree=WIDTH/360,
                west=-180,north=90,crs='EPSG:4326',encoding='f32-le',units='1')
    write_json(folder/'index.json',dict(version=1,year=2026,west=-180,fineWest=-180,north=90,
                                       grid=grid,levels=levels,tiles=tiles))
    return dict(areaKm2=total,nonzeroCells=count,maximum=maximum,pages=sum(t!='empty' for t in tiles.values()))


def package(scratch, staging):
    import json
    import numpy as np
    from terrain.build_economy import pixel_areas
    from terrain.build_global_fields import digest, write_field, write_json
    stats = json.loads(wsl(scratch, 'cat', 'stats.json', capture_output=True).stdout)
    if (stats['missingNodes'] or stats['footprints'] < 100000000 or
            stats['assembled'] < .95*stats['multipolygons']):
        raise ValueError(f'Incomplete Planet extraction {stats}')
    # Stream in block order, checking that every nonempty spool has been rasterized.
    script = """
import sys
from pathlib import Path
empty=bytes(262144)
for i in range(8192):
    name=str(i)
    tile=Path('coverage',name)
    data=tile.read_bytes() if Path('tiles',name).exists() else empty
    if len(data)!=len(empty): raise ValueError(name)
    sys.stdout.buffer.write(data)
"""
    areas = pixel_areas()
    stats.update(areaKm2=0., nonzeroCells=0, maximum=0.)

    def bands():
        with subprocess.Popen(['wsl.exe','--cd',scratch,'-e','python3','-c',script], stdout=subprocess.PIPE) as proc:
            for row in range(64):
                data = proc.stdout.read(128*262144)
                band = np.frombuffer(data,'<f4').reshape(128,256,256).transpose(1,0,2).reshape(256,32768)
                if not (band.min() >= 0 and band.max() <= 1):
                    raise ValueError(f'Invalid coverage in strip {row}')
                stats['areaKm2'] += float(band.sum(axis=1,dtype=np.float64) @ areas[row*256:(row+1)*256])
                stats['nonzeroCells'] += int(np.count_nonzero(band))
                stats['maximum'] = max(stats['maximum'],float(band.max()))
                yield band
            if proc.wait() or stats['nonzeroCells']==0:
                raise ValueError('Incomplete raster output')

    source = dict(file=NAME, md5=MD5, timestamp='2026-11-16T01:00:05Z',
                  attribution='© OpenStreetMap contributors, ODbL 1.0', url='https://www.openstreetmap.org/copyright')
    write_field(staging, 'building', bands(), ['building'], ['1'], [source], 'OSM building footprints',
                [-180,-90,180,90], 'Union of mapped building footprints divided by full spherical cell area. '
                'Zero means no mapped footprint area. Source completeness varies.')
    path = staging/'building/field.json'
    meta = json.loads(path.read_bytes())
    detail = package_detail(scratch,path.parent)
    if abs(detail['areaKm2']/stats['areaKm2']-1)>1e-7:
        raise ValueError(f'Building overview area differs from detail {detail} {stats}')
    meta.update(year=2026, statistics=stats, detailStatistics=detail,
                detail={'detail/index.json':digest(path.parent/'detail/index.json')},
                sourceResolution=f'OSM footprints, {WIDTH} x {WIDTH//2} (~100 m)',
                generation=meta['generation']+' Overview cells are area-weighted means of 12 x 12 native cells.')
    print('Building detail', detail, flush=True)
    write_json(path, meta)
    print('Building coverage', stats, flush=True)


def prepare_scratch(mount, backing):
    # df in WSL reports the virtual size of a dynamic disk, which can exceed
    # available space on its Windows volume. Check both before writing.
    if not mount or not backing or not backing.is_file() or backing.suffix.lower() != '.vhdx':
        raise ValueError('Specify the dedicated WSL mount and its backing VHDX')
    wsl(mount, 'mountpoint', '-q', '.')
    if wsl(mount,'mountpoint','-d','.',capture_output=True).stdout == wsl('/','mountpoint','-d','.',capture_output=True).stdout:
        raise ValueError('Use a dedicated scratch volume outside the WSL system disk')
    free, block = map(int,wsl(mount,'stat','-f','-c','%a %S','.',capture_output=True).stdout.split())
    if free*block < 190*1024**3 or shutil.disk_usage(backing.resolve().parent).free < 210*1024**3:
        raise ValueError('Need 190 GiB in WSL and 210 GiB free on its backing drive')
    return wsl(mount,'mktemp','-d',mount.rstrip('/')+'/nomos-building.XXXXXXXX',
               capture_output=True,text=True).stdout.strip()


def build(staging, source, mount, backing):
    # An idle WSL instance can release a manually mounted disk while Windows
    # hashes the Planet file or scans the PBF offsets. Hold it for the job.
    with subprocess.Popen(['wsl.exe','-e','cat'], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL) as lease:
        with lease.stdin:
            compile_snapshot(staging, source, mount, backing)


def compile_snapshot(staging, source, mount, backing):
    scratch = prepare_scratch(mount, backing)
    if source.stat().st_size != SIZE:
        raise ValueError('Expected '+NAME)
    with source.open('rb') as f:
        if hashlib.file_digest(f,'md5').hexdigest()!=MD5:
            raise ValueError('Planet checksum mismatch')
    print('WSL scratch', scratch, flush=True)
    compile_tools(scratch)
    sections = boundaries(source)
    # Include the first way block to allow the indexer to check the section boundary.
    stream_range(source, 0, sections[3], b'', ['wsl.exe','--cd',scratch,'-e','nice','-n','8','./index','-','nodes'])
    extract(source, scratch, sections)
    rasterize(scratch)
    package(scratch, staging)
    # Remove only this run's disposable working set after successful packaging.
    wsl(scratch,'python3','-c',"""from pathlib import Path
import shutil
import zlib
root=Path.cwd()
assert root.name.startswith('nomos-building.') and (root/'stats.json').is_file()
shutil.rmtree(root)
""")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('staging', type=Path)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--mount', help='dedicated Linux mount in WSL')
    parser.add_argument('--backing', type=Path, help='Windows path of the scratch VHDX')
    parser.add_argument('--activate', action='store_true')
    args = parser.parse_args()
    from storage.field_sources import require_staging
    args.staging = require_staging(args.staging)
    if args.activate:
        from storage.field_store import sync, DATA
        sync(DATA, building=args.staging/'building')
    else:
        build(args.staging, args.source, args.mount, args.backing)
