"""DATA-055. Byte comparisons against the pre-migration products. No disk cache."""
import argparse
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import subprocess
from storage.field_sources import DATA


def verify(exe, root=DATA):
    with subprocess.Popen([exe,root], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          env=dict(os.environ,NOMOS_GRID_CACHE='',NOMOS_CPP_THREADS='8')) as proc:
        def query(op, **params):
            raw = json.dumps(dict(version=1, id=1, operation=op, params=params, payloadBytes=0),
                             separators=(',',':')).encode()
            proc.stdin.write(struct.pack('<I',len(raw))+raw)
            proc.stdin.flush()
            n, = struct.unpack('<I',proc.stdout.read(4))
            header = json.loads(proc.stdout.read(n))
            buf = proc.stdout.read(header['payloadBytes'])
            if header['outcome'] or len(buf)!=header['payloadBytes']:
                raise RuntimeError((op,header,buf[:120]))
            return buf
        water = root/'内水场'
        checks = {}
        for op,path in [('field.populationDensity',root/'人口密度场/density.r8.gz'),
                        ('field.riverOverview',water/'overview-river.bin')]:
            buf = query(op)
            h = sha256(buf).hexdigest()
            print(op,len(buf),h,flush=True)
            if path.exists():
                expect = path.read_bytes()
                if path.suffix=='.gz':
                    expect = gzip.decompress(expect)
                if buf!=expect:
                    raise ValueError((op,len(expect),sum(a!=b for a,b in zip(buf,expect))))
            checks[path.name] = h
        h = sha256()
        for row in range(64):
            for col in range(128):
                block = query('field.riverTile',row=str(row),col=str(col))
                if len(block)!=260*260*4:
                    raise ValueError((row,col))
                h.update(block)
            if row%16==15:
                print(row+1,'/64',flush=True)
        path = water/'rivers.bin'
        print(path.name,h.hexdigest(),flush=True)
        if path.exists():
            from storage.field_store import filehash
            if h.hexdigest()!=filehash(path):
                raise ValueError('River tiles mismatch')
        checks[path.name] = h.hexdigest()
        expected = {
            '内水场': ('31a85f3b786e6bd32d4aa496de049aec7bc68f037a1170c00c4f1b8b248afd6b', {
                'overview-river.bin': '7841ea1f5713816ffc082703a156f796f39d1041825dd0ffaaf4c46c76637442',
                'rivers.bin': '5aebe30ed237b4d3f6853e43821bde1acc7feae348b7a0ae9018ac169183c40d'}),
            '人口密度场': ('983fb7a5c8a3a6bd0fb4ef0b557a3fee73a9d79455791ea625ff8b64349f698a', {
                'density.r8.gz': '4ec80dace81367bb03ab0c5539f89199c53efaa512ba10b0f3598f559fdd2a64'})}
        for field,(identity,baseline) in expected.items():
            if sha256((root/field/'field.json').read_bytes()).hexdigest()!=identity:
                print('No archived baseline for new revision of',field)
                continue
            for name,value in baseline.items():
                if checks[name]!=value:
                    raise ValueError('Generator regression: '+name)
        return checks


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('compute',type=Path)
    verify(parser.parse_args().compute.resolve())
