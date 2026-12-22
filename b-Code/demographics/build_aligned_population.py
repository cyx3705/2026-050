"""DATA-026. Produce optional density tiles with the same CUDA sampler as the grid service."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import zlib
import sys

import numpy as np
from storage.field_sources import DATA, cache


def mapped_key(revision):
    return hashlib.sha256(('aligned-grid-v1:'+revision).encode('ascii')).hexdigest()


def build_mapped(revision, meta):
    key = mapped_key(revision)
    destination = cache.asset('population.aligned',key)
    if (destination/'index.json').is_file():
        print('Already built', destination)
        return
    sides = [256,128,64,32]
    size = 9*sum(s*s for s in sides)
    cache.require_space(size*2048+256*1024, fresh=True)
    program = Path(__file__).with_name('aligned_density.mjs')
    # Keep the complete output in RAM until the single admission for the
    # finished file. Shards own disjoint rows and independent CUDA sessions.
    from concurrent.futures import ThreadPoolExecutor
    import time
    data = bytearray(size*2048)

    def rows(shard):
        with (subprocess.Popen(['node',program,DATA,revision,'--mapped',str(shard*8),str(shard*8+8)],
                               stdout=subprocess.PIPE) as proc, proc.stdout as stream):
            for group in range(shard*512, (shard+1)*512):
                block = stream.read(size)
                if len(block)!=size:
                    raise ValueError('Truncated aligned group')
                data[group*size:(group+1)*size] = block
            part = json.loads(stream.read())
            if proc.wait() or len(part)!=4 or not all(map(math.isfinite,part)):
                raise ValueError('Invalid population shard')
            return part

    with ThreadPoolExecutor(max_workers=4) as pool:
        totals = [math.fsum(parts) for parts in zip(*pool.map(rows,range(4)))]
    print('Integrated population:',totals,flush=True)
    if any(abs(v-meta['nativeTotal'])>1 for v in totals):
        raise ValueError(f'Invalid population totals {totals}')
    view = memoryview(data)
    hashes = [hashlib.sha256(view[i:i+size]).hexdigest() for i in range(0,len(data),size)]
    index = dict(version=1,units=meta['grid']['units'],revision=revision,year=meta['year'],
                 sides=sides,totals=totals,hashes=hashes)
    manifest = json.dumps(index,separators=(',',':')).encode('utf8')
    for attempt in range(4):
        try:
            with cache.publication('population.aligned',key) as folder:
                if hashlib.sha256((DATA/'人口密度场/detail/index.json').read_bytes()).hexdigest()!=revision:
                    raise ValueError('Population source changed during build')
                with cache.write_space(len(data)+len(manifest)):
                    (folder/'grid.bin').write_bytes(view)
                    (folder/'index.json').write_bytes(manifest)
            break
        except OSError as error:
            if attempt==3 or 'Cannot open cache metadata: 2' not in str(error):
                raise
            time.sleep(1+attempt)
    print(destination, size*2048, 'bytes, people:', totals)


def build_display(revision, meta, region=None):
    """Preserve the existing display codes exactly. No re-encoding or resampling."""
    import gzip
    from storage.field_store import detail_bytes
    prefix = 'aligned-display-v1:'
    if region is not None:
        col,row = region
        if not 0<=col<12 or not 0<=row<6:
            raise ValueError('Expected 30-degree source region in [0,12) x [0,6)')
        prefix = f'aligned-display-12-v1:{col}:{row}:'
    key = hashlib.sha256((prefix+revision).encode('ascii')).hexdigest()
    destination = cache.asset('population.aligned',key)
    if (destination/'index.json').is_file():
        print('Already built', destination)
        return
    source = DATA/'人口密度场/detail'
    tiles = {}
    for name,token in meta['tiles'].items():
        seconds,x,y = map(int,name.split('-'))
        if token=='empty':
            continue
        if region is None and seconds in (30,60):
            tiles[token] = 1200 if seconds==30 else 600
        elif seconds==12 and region==(x//15,y//15):
            tiles[token] = 600
    ranges = {}
    with cache.publication('population.aligned',key) as folder:
        with cache.binary_writer(folder/'display.bin') as out:
            for token,side in sorted(tiles.items()):
                raw = gzip.decompress(detail_bytes(source,token+'.r8.gz'))
                if len(raw)!=side*side:
                    raise ValueError('Unexpected density display size')
                ranges[token] = [out.tell(),len(raw),hashlib.sha256(raw).hexdigest()]
                out.write(raw)
            size = out.tell()
        index = dict(version=1,revision=revision,ranges=ranges,size=size)
        data = json.dumps(index,separators=(',',':')).encode('utf8')
        with cache.write_space(len(data)):
            (folder/'index.json').write_bytes(data)
    print(destination, len(ranges), 'tiles,',size,'bytes')


def main():
    source = DATA/'人口密度场/detail/index.json'
    raw = source.read_bytes()
    meta = json.loads(raw)
    revision = hashlib.sha256(raw).hexdigest()
    if sys.argv[1:2]==['--display-region']:
        return build_display(revision,meta,tuple(map(int,sys.argv[2:])))
    if sys.argv[1:]==['--display']:
        return build_display(revision,meta)
    if sys.argv[1:]==['--mapped']:
        return build_mapped(revision,meta)
    destination = cache.asset('population.aligned',revision)
    if (destination/'index.json').is_file():
        print('Already built',destination)
        return
    units = meta['grid']['units']
    if units!='people/km^2':
        raise ValueError('Expected density data')
    tiles, total = {}, 0.
    program = Path(__file__).with_name('aligned_density.mjs')
    with cache.publication('population.aligned',revision) as folder:
        with (subprocess.Popen(['node',program,DATA,revision],stdout=subprocess.PIPE) as proc,
              proc.stdout as stream, cache.binary_writer(folder/'tiles.bin') as out):
            for y in range(64):
                for x in range(128):
                    raw = stream.read(256*256*9)
                    if len(raw)!=256*256*9:
                        raise ValueError('Incomplete density grid')
                    flags = np.frombuffer(raw,'u1',offset=256*256*8)
                    if not (flags&1).any():
                        continue
                    payload = zlib.compress(raw,1)
                    tiles[f'{x}-{y}'] = [out.tell(),len(payload),hashlib.sha256(payload).hexdigest()]
                    out.write(payload)
            total = float(stream.read())
            if proc.wait() or not math.isfinite(total) or abs(total-meta['nativeTotal'])>1:
                raise ValueError('Invalid density integral')
        index = dict(version=2,units=units,revision=revision,year=meta['year'],width=32768,height=16384,
                     tile=256,total=total,tiles=tiles)
        (folder/'index.json').write_text(json.dumps(index,separators=(',',':')),encoding='utf8')
    print(destination, len(tiles), 'tiles, people:', total)


if __name__=='__main__':
    main()
