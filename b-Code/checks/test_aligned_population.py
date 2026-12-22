"""DATA-026. Verify the cache actually written to disk, including masks and longitude wrap."""
import gzip
import hashlib
import json
import zlib
import sys

import numpy as np
from storage.field_sources import DATA, cache as products
from storage.field_store import detail_bytes


def check_mapped(revision,detail):
    from demographics.build_aligned_population import mapped_key
    folder = products.asset('population.aligned',mapped_key(revision))
    meta = json.loads((folder/'index.json').read_text(encoding='utf8'))
    assert meta['revision']==revision and meta['version']==1
    assert meta['units']==detail['grid']['units']=='people/km^2' and meta['year']==detail['year']
    assert meta['sides']==[256,128,64,32] and len(meta['hashes'])==64*32
    totals = np.zeros(4)
    size = 9*sum(s*s for s in meta['sides'])
    with (folder/'grid.bin').open('rb') as stream:
        for group, digest in enumerate(meta['hashes']):
            record = stream.read(size)
            assert len(record)==size and hashlib.sha256(record).hexdigest()==digest
            offset = 0
            for i, side in enumerate(meta['sides']):
                n = side*side
                a = np.frombuffer(record,'<f8',n,offset).reshape(side,side)
                mask = np.frombuffer(record,'u1',n,offset+n*8).reshape(side,side)
                assert np.isin(mask,[0,1,3]).all() and np.array_equal(np.isnan(a),mask==0)
                assert not (a<0).any()
                step = 360/(side*64)
                row = group//64*side
                edge = np.deg2rad(90-(row+np.arange(side+1))*step)
                area = -np.diff(np.sin(edge))*6371.0088**2*np.deg2rad(step)
                totals[i] += np.nansum(a,axis=1) @ area
                offset += 9*n
        assert not stream.read(1)
    assert np.max(np.abs(totals-detail['nativeTotal']))<=1
    assert np.max(np.abs(totals-meta['totals']))<.01
    print('DATA-026 mapped groups:',len(meta['hashes']),'levels:',totals.tolist())


def check_display(revision, detail, region=None):
    prefix = 'aligned-display-v1:' if region is None else 'aligned-display-12-v1:%d:%d:'%region
    key = hashlib.sha256((prefix+revision).encode('ascii')).hexdigest()
    folder = products.asset('population.aligned',key)
    meta = json.loads((folder/'index.json').read_text(encoding='utf8'))
    assert meta['revision']==revision and meta['version']==1
    expected = {token for name,token in detail['tiles'].items()
                if name.split('-')[0] in ('30','60') and token!='empty'}
    if region is not None:
        expected = {token for name,token in detail['tiles'].items() if token!='empty'
                    and name.startswith('12-') and tuple(int(v)//15 for v in name.split('-')[1:])==region}
    assert set(meta['ranges'])==expected
    with (folder/'display.bin').open('rb') as stream:
        for token, (pos, size, digest) in meta['ranges'].items():
            assert pos==stream.tell() and size in (600**2,1200**2)
            raw = stream.read(size)
            assert hashlib.sha256(raw).hexdigest()==digest
            assert raw==gzip.decompress(detail_bytes(DATA/'人口密度场/detail',token+'.r8.gz'))
        assert stream.tell()==meta['size'] and not stream.read(1)
    print('DATA-026 raw display:',len(expected),'tiles checked')


def main():
    source = DATA / '人口密度场' / 'detail'
    raw = (source / 'index.json').read_bytes()
    detail = json.loads(raw)
    revision = hashlib.sha256(raw).hexdigest()
    if sys.argv[1:2]==['--display-region']:
        return check_display(revision,detail,tuple(map(int,sys.argv[2:])))
    if sys.argv[1:]==['--display']:
        return check_display(revision,detail)
    if sys.argv[1:]==['--mapped']:
        return check_mapped(revision, detail)
    folder = products.asset('population.aligned',revision)
    meta = json.loads((folder / 'index.json').read_text(encoding='utf8'))
    assert (meta['revision'], meta['year'], meta['width'], meta['height'], meta['tile'], meta['version']) == (
        revision, detail['year'], 32768, 16384, 256, 2)
    assert meta['units']==detail['grid']['units']=='people/km^2'
    total = 0.
    samples = [(13.405,52.52), (121.47,31.23), (2.35,48.86), (179.999,-16.61), (-179.999,-16.61)]
    step = 360 / 32768
    pending = {(int((lon+180)/step), int((90-lat)/step)) for lon,lat in samples}
    with (folder / 'tiles.bin').open('rb') as stream:
        for key, (offset, size, digest) in meta['tiles'].items():
            assert offset == stream.tell()
            raw = stream.read(size)
            assert hashlib.sha256(raw).hexdigest()==digest
            values = zlib.decompress(raw)
            assert len(values) == 9*256*256
            a = np.frombuffer(values, '<f8', 256*256).reshape(256,256)
            flags = np.frombuffer(values, 'u1', offset=8*256*256).reshape(256,256)
            assert np.isin(flags,[0,1,3]).all()
            assert np.array_equal(np.isnan(a),flags==0) and np.nanmin(a)>=0
            row = int(key.split('-')[1])*256
            edge = np.deg2rad(90-(row+np.arange(257))*step)
            area = -np.diff(np.sin(edge))*6371.0088**2*np.deg2rad(step)
            total += np.nansum(a,axis=1) @ area
            for x,y in list(pending):
                if key != f'{x//256}-{y//256}':
                    continue
                # Independent direct integration of a single footprint, without prefix sums.
                west = (x*step - 180 - detail['fineWest'])*1200
                top = (y*step - 90 + detail['north'])*1200
                east, bottom = west + step*1200, top + step*1200
                expected = 0.
                samples_by_key = {}
                for j in range(int(np.floor(top)), int(np.ceil(bottom))):
                    def sine(r):
                        return np.sin(np.deg2rad(detail['north'] - r/1200))
                    dy = (sine(min(j+1,bottom))-sine(max(j,top))) / (sine(bottom)-sine(top))
                    for i in range(int(np.floor(west)), int(np.ceil(east))):
                        name = detail['tiles'][f'3-{(i//1200)%360}-{j//1200}']
                        if name == 'empty':
                            continue
                        if name not in samples_by_key:
                            data = gzip.decompress(detail_bytes(source, name+'.f32.gz'))
                            samples_by_key[name] = np.frombuffer(data, '<f4').reshape(1200,1200)
                        dx = min(i+1,east)-max(i,west)
                        expected += float(samples_by_key[name][j%1200,i%1200])*dx*dy/(step*1200)
                assert abs(a[y%256,x%256]-expected) < 1e-5 and flags[y%256,x%256] == 1
                pending.remove((x,y))
        assert not stream.read(1)
    assert not pending and abs(total - detail['nativeTotal']) <= 1 and abs(total-meta['total']) < .01
    print('DATA-026:', len(meta['tiles']), 'tiles,', len(samples), 'sample cells, population:', total)


if __name__ == '__main__':
    main()
