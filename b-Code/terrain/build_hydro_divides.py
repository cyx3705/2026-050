"""DATA-010. Compile HydroBASINS v1c shared sub-basin boundaries for the frontline field."""
from project_paths import PROJECT_ROOT
import hashlib
import json
import shutil
import struct
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from storage.field_sources import BuildPath, HYDROBASINS

import numpy as np
import shapefile
import shapely

from storage.height_field_install import install

ROOT = BuildPath(PROJECT_ROOT) / 'b-Data' / '分水岭场'
ARCHIVE_SHA256 = {
    "af": "257f583e943cd3d7f64c40154db86465ebb6952bc9e2afa4ac17ffd019eb6453",
    "ar": "6a3f0dc2eca705e44589025649b6b85953c811f67e7c65d984d8866115a81233",
    "as": "05e98a001fc526cd5fcdbbc8144fe0aa3ce6712c35624f72e4728b219193fdb9",
    "au": "285baf0894794f5a58ee2bfff859888cf7526af0e5f2eb0f6819ebbdf9fdbdc1",
    "eu": "21797d53e0792cae047d25f0c3cfb570c7ef43700ec962b35b2ac92467e29f03",
    "gr": "9c4d1c06e6ad39da6462f7a610de569e5112018c9a3b7fbb3598bfabeb87abd7",
    "na": "687c3e54f59b5d8d4548af6d8f72f762bf86e3c4ceadf6cb56302d8142ed3911",
    "sa": "50afa9deb75d9fd5d61b5f43fa92586f0bdfe5242018a1f2fbe5a1837871d37c",
    "si": "67ea00df7d14a397f8f78e5b1dc31dcca036018ccbcb36e007ce6854b91d71bd",
}
BASE_URL = 'https://data.hydrosheds.org/file/hydrobasins/standard/'
SCALE = 1_000_000
STRIDE = 180 * SCALE + 1
RADIUS = 6378137.


def archive(region):
    path = HYDROBASINS / f'hybas_{region}_lev12_v1c.zip'
    url = BASE_URL + path.name
    def verify(file):
        with file.open('rb') as src:
            if hashlib.file_digest(src, 'sha256').hexdigest() != ARCHIVE_SHA256[region]:
                raise ValueError(f'Unexpected HydroBASINS archive: {file.name}')

    if path.exists():
        verify(path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            partial = Path(directory) / path.name
            with urllib.request.urlopen(url, timeout=120) as src, partial.open('wb') as dst:
                shutil.copyfileobj(src, dst)
            verify(partial)
            partial.replace(path)
    return path, url


def partition(work, vertices, ends, owners, groups):
    points = np.rint(np.concatenate(vertices) * SCALE).astype(np.int64)
    lengths = np.diff([0, *ends])
    valid = np.ones(len(points), bool)
    valid[np.array(ends)-1] = False  # never connect rings or features
    start = points[valid]
    stop = points[1:][valid[:-1]]
    owner = np.repeat(owners, lengths-1)
    group = np.repeat(groups, lengths-1)
    keep = (np.any(start != stop, axis=1) &
            (np.abs(start[:,0]-stop[:,0]) < 180*SCALE))
    start, stop = start[keep], stop[keep]
    mid = (start + stop)//2
    tile = ((mid[:,1]+90*SCALE)//(5*SCALE))*72 + np.minimum(71,(mid[:,0]+180*SCALE)//(5*SCALE))
    def key(p):
        return (p[:,0]+180*SCALE)*STRIDE + p[:,1]+90*SCALE
    a, b = key(start), key(stop)
    edges = np.column_stack((np.minimum(a,b),np.maximum(a,b),owner[keep],group[keep]))
    order = np.argsort(tile)
    tiles, offsets = np.unique(tile[order],return_index=True)
    for tid, rows in zip(tiles,np.split(order,offsets[1:])):
        with (work/f'{tid}.edges').open('ab') as out:
            edges[rows].tofile(out)


def read_region(path, work):
    vertices, ends, owners, groups = [], [], [], []
    count = total = 0
    with zipfile.ZipFile(path) as z, z.open(path.stem+'.shp') as shp, z.open(path.stem+'.dbf') as dbf:
        reader = shapefile.Reader(dbf=dbf)
        shp.read(100)
        for record in reader.iterRecords(fields=['HYBAS_ID','PFAF_ID']):
            _, words = struct.unpack('>ii',shp.read(8))
            raw = shp.read(words*2)
            kind, = struct.unpack_from('<i',raw)
            if kind != 5:
                raise ValueError(f'Expected polygon in {path.name}')
            n_parts, n_points = struct.unpack_from('<ii',raw,36)
            parts = np.frombuffer(raw,'<i4',n_parts,44)
            xy = np.frombuffer(raw,'<f8',n_points*2,44+4*n_parts).reshape(-1,2)
            vertices.append(xy)
            ends.extend((parts[1:]+total).tolist())
            total += n_points
            ends.append(total)
            owners.extend([int(record[0])]*n_parts)
            groups.extend([int(record[1])//10**9]*n_parts)  # level-3 prefix
            count += 1
            if total >= 250_000:
                partition(work,vertices,ends,owners,groups)
                vertices, ends, owners, groups = [], [], [], []
                total = 0
        if total:
            partition(work,vertices,ends,owners,groups)
        if shp.read(1):
            raise ValueError('SHP/DBF counts disagree')
    return count


def shared_edges(path):
    records = np.fromfile(path,np.int64).reshape(-1,4)
    rows = records[np.lexsort((records[:,2],records[:,1],records[:,0]))]
    match = (rows[:-1,0]==rows[1:,0]) & (rows[:-1,1]==rows[1:,1]) & (rows[:-1,2]!=rows[1:,2])
    keys = rows[:-1,:2][match]
    major = (rows[:-1,3] != rows[1:,3])[match]
    xy = np.stack((keys//STRIDE/SCALE-180,keys%STRIDE/SCALE-90),axis=2)
    return xy, major


def simplified(xy):
    merged = shapely.line_merge(shapely.multilinestrings(shapely.linestrings(xy)))
    parts = shapely.simplify(shapely.get_parts(merged),.02,preserve_topology=False)
    points, ids = shapely.get_coordinates(parts,return_index=True)
    return np.stack((points[:-1],points[1:]),axis=1)[ids[:-1]==ids[1:]]


def write_tile(dst, xy):
    west,south = xy.min(axis=(0,1)).tolist()
    east,north = xy.max(axis=(0,1)).tolist()
    merc = np.radians(xy)*RADIUS
    merc[:,:,1] = RADIUS*np.arcsinh(np.tan(np.radians(np.clip(xy[:,:,1],-85.05112878,85.05112878))))
    low, high = merc.min(axis=(0,1)), merc.max(axis=(0,1))
    origin = (low+high)/2
    rows = np.zeros((len(xy),6),'<f4')
    rows[:,:4] = (merc-origin).reshape(-1,4)
    tile = dict(origin=origin.tolist(),bounds=[west,south,east,north],mercatorBounds=[*low,*high],
                offset=dst.tell()//24,count=len(rows))
    rows.tofile(dst)
    return tile


def build():
    Path(ROOT).mkdir(parents=True,exist_ok=True)
    sources = []
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        work = Path(directory)
        for region, digest in ARCHIVE_SHA256.items():
            path,url = archive(region)
            count = read_region(path,work)
            sources.append(dict(region=region,url=url,file=path.relative_to(ROOT.parent).as_posix(),sha256=digest,basins=count))
            print(region,count,flush=True)
        binary = work/'global-divides.bin'
        detail, overview = [], []
        with binary.open('wb') as dst:
            for path in sorted(work.glob('*.edges')):
                xy,major = shared_edges(path)
                if len(xy):
                    detail.append(write_tile(dst,xy))
                if major.any():
                    overview.append(write_tile(dst,simplified(xy[major])))
        if not detail or not overview or sum(t['count'] for t in detail+overview)*24 != binary.stat().st_size:
            raise ValueError('Incomplete divide geometry')
        with binary.open('rb') as src:
            digest = hashlib.file_digest(src,'sha256').hexdigest()
        index = dict(version=1,crs='EPSG:3857',source='HydroBASINS v1c standard level 12',
                     attribution='HydroSHEDS, Lehner & Grill (2013), doi:10.1002/hyp.9740',
                     license='https://www.hydrosheds.org/products/hydrobasins',sources=sources,
                     parameters=dict(sourceArcSeconds=15,overviewLevel=3,overviewToleranceDegrees=.02),
                     tiles=detail,overviewTiles=overview,sha256=digest)
        meta = work/'global-divides.json'
        meta.write_text(json.dumps(index,separators=(',',':'))+'\n',encoding='utf8')
        install(work, ROOT, [binary.name, meta.name])
        print('detail/overview segments:',*[sum(t['count'] for t in level) for level in (detail,overview)])


if __name__ == '__main__':
    build()
