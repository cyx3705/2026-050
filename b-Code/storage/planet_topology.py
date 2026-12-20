"""DATA-080. Extract shared source nodes from the pinned Planet snapshot."""
import ctypes as ct
import math
import zlib
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import time
import hashlib
import os
import shutil
import subprocess

import numpy as np
import osmium as o
from regions.fetch_osm_planet import SIZE, NAME, MD5
from regions.region_index_io import MAX_LAT, RADIUS, project_3857_coords
from pathlib import Path

WAYS=64350740733
RELATIONS=95031949287

HALF_WORLD = math.pi * RADIUS
POLAR_Y = RADIUS * math.asinh(math.tan(math.radians(89.999)))

def project_coast_ring(ring: np.ndarray) -> np.ndarray:
    """Project WGS84 coastline ring to EPSG:3857, extending Antarctica's south seam to -89.999 deg."""
    lon_rad = np.radians(ring[:, 0])
    x = RADIUS * lon_rad
    lat_deg = ring[:, 1]
    is_antarctica_closure = lat_deg.min() <= -85.0 and (ring[:, 0].max() - ring[:, 0].min()) > 350.0
    if is_antarctica_closure:
        lat_clip = np.clip(lat_deg, -89.999, MAX_LAT)
        y = np.where(lat_deg <= -85.0, -POLAR_Y, RADIUS * np.asinh(np.tan(np.radians(lat_clip))))
        x = np.where((lat_deg <= -85.0) & (np.abs(ring[:, 0]) > 179.99), np.sign(ring[:, 0]) * HALF_WORLD, x)
    else:
        lat_clip = np.clip(lat_deg, -MAX_LAT, MAX_LAT)
        y = RADIUS * np.asinh(np.tan(np.radians(lat_clip)))
    return np.column_stack((x, y))


def readhead(f):
    n=int.from_bytes(f.read(4),'big')
    if not 1<n<128:
        raise ValueError('Bad PBF header size')
    h=f.read(n)
    if len(h)!=n or h[:1]!=b'\x0a':
        raise ValueError('Bad PBF header')
    size,_=var(h,h.index(b'\x18',2+h[1])+1)
    return f.tell()+size


def admin_ids(p,work):
    if p.name!=NAME or p.stat().st_size!=SIZE:
        raise ValueError('Expected the pinned Planet 261116 PBF')
    with p.open('rb') as fp:
        # These block offsets apply to exactly one sorted planet file.
        if hashlib.file_digest(fp,'md5').hexdigest()!=MD5:
            raise ValueError('Planet snapshot checksum mismatch')
        fp.seek(0)
        end_header=readhead(fp)
        fp.seek(0)
        header=fp.read(end_header)
        start=RELATIONS
        ids=set()
        while start<SIZE:
            fp.seek(start)
            buf=bytearray(header)
            while len(buf)<64*1024*1024 and fp.tell()<SIZE:
                pos=fp.tell()
                end=readhead(fp)
                fp.seek(pos)
                buf.extend(fp.read(end-pos))
            start=fp.tell()
            selected=o.filter.TagFilter(('boundary','administrative'),('boundary','disputed'))
            raw=bytes(buf)
            with o.io.Reader(o.io.FileBuffer(raw,'pbf'),o.osm.RELATION) as reader:
                for obj in o.OsmFileIterator(reader,selected):
                    level=obj.tags.get('admin_level','')
                    if level.isdigit() and 2<=int(level)<=8:
                        ids.update(m.ref for m in obj.members if m.type=='w' and m.role in ('outer','inner',''))
        print('Admin way ids',len(ids),flush=True)
        np.array(sorted(ids),dtype='<u8').tofile(work/'admin.ids')


def compile_tool(work):
    source=Path(__file__).with_name('planet_topology.cpp').resolve()
    exe=(work/'planet.dll').resolve()
    if os.name!='nt':
        subprocess.run(['c++','-shared','-fPIC','-std=c++17','-O3','-o',exe,source],check=True)
        return exe
    args=['cl','/nologo','/O2','/std:c++17','/EHsc','/LD','/utf-8','/Fe:planet.dll',str(source)]
    if not shutil.which('cl'):
        finder=Path(os.environ['ProgramFiles(x86)'])/'Microsoft Visual Studio/Installer/vswhere.exe'
        vs=subprocess.check_output([finder,'-latest','-products','*','-requires',
              'Microsoft.VisualStudio.Component.VC.Tools.x86.x64','-property','installationPath','-utf8'],encoding='utf8').strip()
        vc=Path(vs)/'VC/Auxiliary/Build/vcvars64.bat'
        args=['cmd','/d','/c','call',str(vc),'&&',*args]
    subprocess.run(args,cwd=work,check=True)
    return exe

def library(work):
    lib=ct.CDLL(str(compile_tool(work)))
    lib.extract.argtypes=[ct.c_char_p,ct.c_size_t,ct.POINTER(ct.c_void_p),ct.c_int]
    lib.extract.restype=ct.c_int64
    lib.mark.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_int]
    return lib


def decode(data):
    if data[0]==10:
        return data[var(data,1)[1]:]
    if data[0]!=16:raise ValueError('Missing PBF length')
    size,i=var(data,1)
    if data[i]!=26 or size>32*1024*1024:raise ValueError('Unsupported PBF compression')
    n,i=var(data,i+1)
    raw=zlib.decompress(data[i:i+n])
    if len(raw)!=size:raise ValueError('PBF size')
    return raw


def var(data,i):
    x=0
    for shift in range(0,64,7):
        c=data[i];i+=1
        x|=(c&127)<<shift
        if c<128:return x,i
    raise ValueError('Bad varint')


def scan(p,work,lib,nodes=False,workers=10):
    ids=np.memmap(work/('nodes.ids' if nodes else 'admin.ids'),mode='r',dtype='<u8')
    if lib.mark(ids.ctypes.data,len(ids),int(nodes)):
        raise ValueError('Invalid id index')
    del ids
    def frames(f):
        while f.tell()<stop:
            end=readhead(f)
            if not f.tell()<end<=stop:raise ValueError('Invalid Planet block')
            yield f.read(end-f.tell())
    def selected(data):
        raw=decode(data)
        ptr=ct.c_void_p()
        n=lib.extract(raw,len(raw),ct.byref(ptr),int(nodes))
        if n<0:raise ValueError('Invalid primitive block')
        return ct.string_at(ptr,n) if n else b''
    name='nodes' if nodes else 'ways'
    start=time.monotonic()
    with p.open('rb',buffering=8<<20) as f,(work/(name+'.tmp')).open('wb') as dst,ThreadPoolExecutor(workers) as pool:
        first,stop=(readhead(f),WAYS) if nodes else (WAYS,RELATIONS)
        f.seek(first)
        it=frames(f)
        last=-1
        while batch:=list(islice(it,workers*6)):
            dst.writelines(pool.map(selected,batch))
            progress=(f.tell()-first)//1000000000
            if last!=progress:
                print(name,progress,'GB',dst.tell(),round(time.monotonic()-start,1),flush=True)
                last=progress
    (work/(name+'.tmp')).replace(work/(name+'.bin'))

def way_index(work):
    words=np.memmap(work/'ways.bin',mode='r',dtype='<u8')
    pos=0
    offsets=[]
    while pos<len(words):
        offsets.append(pos)
        pos+=2+(int(words[pos+1])>>1)
    if pos!=len(words):
        raise ValueError('Truncated ways')
    at=np.asarray(offsets,dtype=np.int64)
    del offsets
    flags=words[at+1]
    info=np.column_stack((at,words[at],flags>>1,flags&1)).astype('<i8')
    np.save(work/'ways.npy',info)
    # Keep original junction identity, including internal nodes of a way.
    with (work/'nodes.ids').open('wb') as f:
        for group in np.array_split(info,32):
            i=int(group[0,0])
            raw=words[i:int(group[-1,0]+2+group[-1,2])]
            mask=np.ones(len(raw),bool)
            mask[group[:,0]-i]=False
            mask[group[:,0]-i+1]=False
            raw[mask].tofile(f)
    print('Ways, coastline ways, node refs',len(at),int(info[:,3].sum()),int(info[:,2].sum()),flush=True)


def extract_planet(p,work):
    work.mkdir(parents=True,exist_ok=False)
    admin_ids(p,work)
    lib=library(work)
    try:
        scan(p,work,lib)
        way_index(work)
        scan(p,work,lib,True)
    finally:
        if os.name=='nt':
            from _ctypes import FreeLibrary
            FreeLibrary(lib._handle)


def shore_network(work):
    """Assemble directed ocean-side half-edges. Keep every exterior component."""
    info=np.load(work/'ways.npy')
    raw=np.memmap(work/'ways.bin',dtype='<u8',mode='r')
    # The same PBF node is the junction, regardless of the direction or
    # membership count of its participating ways.
    admin_mask=np.ones(len(raw),bool)
    for block in np.array_split(info,40):
        first=block[0,0]
        last=block[-1,0]+block[-1,2]+2
        m=np.repeat(block[:,3]==0,block[:,2]+2)
        m[block[:,0]-first]=False
        m[block[:,0]+1-first]=False
        admin_mask[first:last]=m
    admin=np.unique(raw[admin_mask])
    del admin_mask
    np.save(work/'junction-candidates.npy',admin)
    shore=info[info[:,3]==1]
    start=raw[shore[:,0]+2]
    end=raw[shore[:,0]+1+shore[:,2]]
    closed=np.flatnonzero(start==end)
    opened=np.flatnonzero(start!=end)
    chains={}
    for i in opened:
        chains.setdefault(start[i],[]).append(i)
    # A ring is not necessarily a continent. Islands have the same ocean
    # on their right, even when disconnected from the largest landmass.
    visited=np.zeros(len(shore),bool)
    order=[]
    totals=[]
    for i in opened:
        if visited[i]:continue
        cur=i
        count=0
        while not visited[cur]:
            visited[cur]=True
            order.append(cur)
            count+=shore[cur,2]-1
            if end[cur]==start[i]:break
            candidates=chains.get(end[cur],[])
            cur=next((j for j in candidates if not visited[j]),-1)
            if cur<0:raise ValueError('Open Planet coastline at node '+str(end[order[-1]]))
        totals.append(count)
    totals=np.r_[np.asarray(totals,'i8'),shore[closed,2]-1]
    sequence=shore[np.r_[np.array(order,'i8'),closed]]
    output=np.memmap(work/'rings.ids',dtype='<u8',mode='w+',shape=int(totals.sum()))
    cursor=0
    for group in np.array_split(sequence,80):
        counts=group[:,2]-1
        ix=np.arange(counts.sum())+np.repeat(group[:,0]+2-(np.cumsum(counts)-counts),counts)
        output[cursor:cursor+len(ix)]=raw[ix]
        cursor+=len(ix)
    output.flush()
    np.save(work/'sizes.npy',totals)
    print('Exterior rings',len(totals),'points',cursor,'largest',totals.max(),flush=True)


def coordinates(work):
    nodes=np.memmap(work/'nodes.bin',mode='r',dtype=[('id','<u8'),('lonlat','<i4',2)])
    if np.any(nodes['id'][1:]<=nodes['id'][:-1]):
        raise ValueError('Expected sorted nodes')
    ids=np.memmap(work/'rings.ids',mode='r',dtype='<u8')
    # Work on sorted batches so the lookups remain cache-friendly.
    admin=np.load(work/'junction-candidates.npy',mmap_mode='r')
    keys=np.ascontiguousarray(nodes['id'])
    coords=np.memmap(work/'lonlat.bin',mode='w+',dtype='<i4',shape=(len(ids),2))
    anchors=np.memmap(work/'pins.bin',mode='w+',dtype='?',shape=len(ids))
    for begin in range(0,len(ids),4000000):
        sl=slice(begin,begin+4000000)
        source=ids[sl]
        order=np.argsort(source,kind='stable')
        query=source[order]
        loc=np.searchsorted(keys,query)
        if not np.array_equal(keys[loc],query):raise ValueError('Missing coastline nodes')
        coords[sl][order]=nodes['lonlat'][loc]
        j=np.searchsorted(admin,query)
        anchors[sl][order]=admin[np.minimum(j,len(admin)-1)]==query
    coords.flush()
    anchors.flush()
    print('Located',len(ids),'common nodes',int(anchors.sum()),flush=True)


def outer_edges(work):
    """Project every source vertex. Each directed segment retains its OSM successor."""
    sizes=np.load(work/'sizes.npy')
    raw=np.memmap(work/'lonlat.bin',mode='r',dtype='<i4').reshape(-1,2)
    pins=np.memmap(work/'pins.bin',mode='r',dtype='?')
    if sizes.sum()!=len(raw) or len(pins)!=len(raw) or sizes.min()<3:
        raise ValueError('Incomplete outer cycles')
    stops=np.cumsum(sizes)
    starts=stops-sizes
    coast=np.memmap(work/'coast.xy',mode='w+',dtype='<f8',shape=(len(raw),4))
    for i in range(0,len(raw),1000000):
        sl=slice(i,i+1000000)
        coast[sl,:2]=project_3857_coords(raw[sl].astype(float)/1e7)
    south=np.flatnonzero(raw[:,1]<=-850000000)
    for i in np.unique(np.searchsorted(stops,south,side='right')):
        sl=slice(starts[i],stops[i])
        coast[sl,:2]=project_coast_ring(raw[sl].astype(float)/1e7)
    coast[:-1,2:]=coast[1:,:2]
    coast[stops-1,2:]=coast[starts,:2]
    coast.flush()
    stats=dict(components=len(sizes),segments=len(coast),protected=int(pins.sum()),
               tolerance=0,minSpan=0,starts=starts)
    print('Full exterior',len(coast),len(sizes),stats['protected'],flush=True)
    return coast,stats

class Network:
    def __init__(self,coast,work):
        self.coast=coast
        lib=self.lib=library(work)
        ptr=ct.c_void_p
        lib.network.argtypes=[ptr,ct.c_size_t]
        lib.network.restype=ptr
        lib.release_network.argtypes=[ptr]
        lib.release_network.restype=None
        lib.classify.argtypes=[ptr,ptr,ct.c_size_t,ptr]
        lib.classify.restype=None
        lib.select_shores.argtypes=[ptr,ptr,ct.c_size_t,ct.c_double,ptr]
        lib.select_shores.restype=None
        self.ptr=lib.network(coast.ctypes.data,len(coast))
        if not self.ptr:raise MemoryError('Planet edge index')

    def classify(self,xy):
        xy=np.ascontiguousarray(xy,dtype='<f8')
        out=np.empty(len(xy),np.uint8)
        self.lib.classify(self.ptr,xy.ctypes.data,len(xy),out.ctypes.data)
        return out

    def near(self,xy,reach):
        xy=np.ascontiguousarray(xy,dtype='<f8')
        flags=np.zeros(len(self.coast),np.uint8)
        self.lib.select_shores(self.ptr,xy.ctypes.data,len(xy),reach,flags.ctypes.data)
        return np.flatnonzero(flags)

    def historic_parts(self,xy,band):
        lines=np.ascontiguousarray(xy,dtype='<f8')
        run=self.lib.historic_parts
        run.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.c_double,ct.c_void_p,ct.c_size_t]
        run.restype=ct.c_size_t
        out=np.empty((len(lines)+1024,8),'<f8')
        while True:
            count=run(self.ptr,lines.ctypes.data,len(lines),band,out.ctypes.data,len(out))
            if count<=len(out):
                return out[:count]
            out=np.empty((count,8),'<f8')

    def shore_targets(self,approaches,reach):
        lines=np.ascontiguousarray(approaches,dtype='<f8')
        out=np.empty((len(lines),4),'<f8')
        run=self.lib.shore_targets
        run.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.c_double,ct.c_void_p]
        run.restype=None
        run(self.ptr,lines.ctypes.data,len(lines),reach,out.ctypes.data)
        return out

    def visible_paths(self,rows):
        lines=np.ascontiguousarray(rows,dtype='<f8')
        out=np.empty(len(lines),'u1')
        run=self.lib.visible_paths
        run.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.c_void_p]
        run.restype=None
        run(self.ptr,lines.ctypes.data,len(lines),out.ctypes.data)
        return out.astype(bool)

    def crossings(self):
        pairs=np.empty((64,2),np.uint32)
        find=self.lib.crossing_pairs
        find.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_size_t]
        find.restype=ct.c_size_t
        while True:
            count=find(self.ptr,pairs.ctypes.data,len(pairs))
            if count<=len(pairs):
                return np.unique(pairs[:count],axis=0)
            pairs=np.empty((count,2),np.uint32)

    def close(self):
        self.lib.release_network(self.ptr)
        if os.name=='nt':
            from _ctypes import FreeLibrary
            FreeLibrary(self.lib._handle)
