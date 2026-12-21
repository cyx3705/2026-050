"""DATA-026. Produce optional density tiles with the same CUDA sampler as the grid service."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import zlib

import numpy as np
from storage.field_sources import DATA, cache


def main():
    source = DATA/'人口密度场/detail/index.json'
    raw = source.read_bytes()
    meta = json.loads(raw)
    revision = hashlib.sha256(raw).hexdigest()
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
