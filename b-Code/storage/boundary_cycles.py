"""DATA-078. Offline dated cycle extraction over boundary and coast linework."""
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import shapely as sh


def compile_tool(work):
    source=Path(__file__).with_name('boundary_cycles.cpp').resolve()
    exe=(work/'cycles.exe').resolve()
    if os.name!='nt':
        subprocess.run(['c++','-std=c++17','-O3','-o',exe,source],check=True)
        return exe
    args=['cl','/nologo','/O2','/std:c++17','/EHsc','/utf-8','/Fe:cycles.exe',str(source)]
    if not shutil.which('cl'):
        finder=Path(os.environ['ProgramFiles(x86)'])/'Microsoft Visual Studio/Installer/vswhere.exe'
        vs=subprocess.check_output([finder,'-latest','-products','*','-requires',
              'Microsoft.VisualStudio.Component.VC.Tools.x86.x64','-property','installationPath','-utf8'],encoding='utf8').strip()
        vc=Path(vs)/'VC/Auxiliary/Build/vcvars64.bat'
        args=['cmd','/d','/c','call',str(vc),'&&',*args]
    subprocess.run(args,cwd=work,check=True)
    return exe


def intersection_cuts(work,workers=4,*,arrangement=False):
    """Robust point, T and overlap intersections, including non-vertex shore contacts."""
    xy=np.memmap(work/'xy.bin',dtype='<f8',mode='r').reshape(-1,4)
    coast=np.fromfile(work/'coast.bin','<f8').reshape(-1,4)
    dtype=np.dtype([('line','<u8'),('point','<f8',2)])
    def rows(ids):
        values=np.empty((len(ids),4))
        land=ids<len(xy)
        values[land]=xy[ids[land]]
        values[~land]=coast[ids[~land]-len(xy)]
        return values.reshape(-1,2,2)
    def cut(pair):
        a,b=map(rows,pair.T)
        hits=sh.intersection(sh.linestrings(a),sh.linestrings(b))
        pts,k=sh.get_coordinates(hits,return_index=True)
        # A computed shore intersection rounded to a double can reappear
        # just off the unchanged coast. Reuse that exact tip in the virtual
        # shore graph within numerical roundoff. Never edit the shore asset.
        coastal=np.flatnonzero(pair[:,1]>=len(xy))
        if not arrangement and len(coastal):
            shore=sh.linestrings(b[coastal])
            for end in (0,1):
                tip=a[coastal,end]
                near=coastal[sh.dwithin(sh.points(tip),shore,1e-8)]
                if len(near):
                    same=np.isin(k,near)&(np.abs(pts-a[k,end]).max(axis=1)<=1e-8)
                    pts[same]=a[k[same],end]
                    k=np.r_[k,near]
                    pts=np.vstack((pts,a[near,end]))
        if arrangement:
            # At binary64 precision an intersection on two almost coincident
            # segments may wander along them. Node at the existing tips instead.
            matched=np.zeros(len(pair),bool)
            tips=[]
            for source,target in ((a,b),(b,a)):
                lines=sh.linestrings(target)
                for end in (0,1):
                    tip=source[:,end]
                    take=sh.dwithin(sh.points(tip),lines,1e-7)
                    matched|=take
                    tips.append((np.flatnonzero(take),tip[take]))
            keep=~matched[k]
            k=np.concatenate([k[keep]]+[i for i,_ in tips])
            pts=np.vstack([pts[keep]]+[p for _,p in tips])
        pieces=[]
        for i,raw in enumerate([a,b]):
            new=(pts!=raw[k,0]).any(1)&(pts!=raw[k,1]).any(1)
            result=np.empty(int(new.sum()),dtype)
            result['line']=pair[k[new],i]
            result['point']=pts[new]
            pieces.append(result)
        return np.concatenate(pieces)
    with (work/'pairs.bin').open('rb') as fp,(work/'cuts.bin').open('wb') as out,ThreadPoolExecutor(workers) as pool:
        def chunks():
            while True:
                data=np.fromfile(fp,'<u4',2*32768)
                if not len(data):return
                yield data.reshape(-1,2)
        it=chunks()
        while batch:=list(islice(it,workers*2)):
            for result in pool.map(cut,batch):
                result.tofile(out)
        print('Interior vertices',out.tell()//dtype.itemsize,flush=True)


def unpack(source,coast_blob,work,workers=5):
    from storage import boundary_field as b
    from hashlib import sha256
    meta=json.loads((source/'field.json').read_bytes())
    if b.hash_bytes(coast_blob)!=meta['exterior']['sha256']:
        raise ValueError('Expected original pages and matching coast')
    # DATA-081 rings explicitly repeat the first point. Stream the directed
    # segments instead of materializing three copies of the global exterior.
    import struct
    pos=4
    with (work/'coast.bin').open('wb') as coast:
        for _ in range(struct.unpack_from('<I',coast_blob)[0]):
            size,=struct.unpack_from('<I',coast_blob,pos)
            xy=np.frombuffer(coast_blob,'<f8',size*2,pos+4).reshape(-1,2)
            if size<4 or not np.array_equal(xy[0],xy[-1]):
                raise ValueError('Invalid exterior ring')
            for offset in range(0,size-1,262144):
                points=xy[offset:offset+262145]
                coast.write(np.column_stack((points[:-1],points[1:])).tobytes())
            pos+=4+16*size
        if pos!=len(coast_blob) or coast.tell()!=32*meta['exterior']['segments']:
            raise ValueError('Exterior count mismatch')
    cursor=np.cumsum([0]+[i['count'] for i in meta['pages']])
    periods=np.cumsum([0]+[i['periods'] for i in meta['pages']])
    if (meta['count'],meta['periods'])!=(cursor[-1],periods[-1]):
        raise ValueError('Invalid boundary counts')
    xy=np.memmap(work/'xy.bin',mode='w+',dtype='<f8',shape=(cursor[-1],4))
    t=np.memmap(work/'t.bin',mode='w+',dtype='<i4',shape=(periods[-1],2))
    ends=np.memmap(work/'ends.bin',mode='w+',dtype='<u4',shape=cursor[-1])
    digest=sha256()
    def write(args):
        i,p,blob=args
        x,e,y=b.verify_page(blob,p)
        section=slice(periods[i],periods[i+1])
        xy[cursor[i]:cursor[i+1]]=x
        t[section]=y
        ends[cursor[i]:cursor[i+1]]=e+periods[i]
    def pages(fp):
        for i,p in enumerate(meta['pages']):
            if fp.tell()!=p['offset']:
                raise ValueError('Invalid page offset')
            blob=fp.read(p['size'])
            digest.update(blob)
            yield i,p,blob
        if fp.read(1) or digest.hexdigest()!=meta['sha256']:
            raise ValueError('Boundary checksum')
    with (source/'edges.bin').open('rb') as fp,ThreadPoolExecutor(workers) as pool:
        it=pages(fp)
        while batch:=list(islice(it,workers*2)):
            list(pool.map(write,batch))
    for m in (xy,t,ends):
        m.flush()
    return meta


def repack(work,meta,folder,workers=5):
    from storage import boundary_field as b
    from storage.field_store import filehash
    counts=np.fromfile(work/'counts.bin','<u4')
    if len(counts)!=meta['count'] or not counts[-1]:
        raise ValueError('No valid boundary output')
    raw=np.memmap(work/'kept.raw',dtype=b.RAW,mode='r')
    if len(raw)!=counts[-1]:
        raise ValueError('Invalid output size')
    limits=counts[np.cumsum([p['count'] for p in meta['pages']])-1]
    def page(pair):
        start,stop=pair
        if start==stop:
            return []
        rows=raw[start:stop]
        same=np.all(rows['xy'][1:]==rows['xy'][:-1],axis=1)
        begin=np.flatnonzero(np.r_[True,~same])
        xy=rows['xy'][begin]
        ends=np.r_[begin[1:],len(rows)].astype('<u4')
        times=np.column_stack((rows['start'],rows['end']))
        # Only a split record can coincide with a neighbouring source row.
        if np.any(same & (rows['end'][:-1]>=rows['start'][1:])):
            (xy,ends,times),_=b.compact(rows)
        result=[]
        for i in range(0,len(xy),65536):
            last=min(i+65536,len(xy))
            offset=int(ends[i-1]) if i else 0
            result.append(b.packed_page(xy[i:last],ends[i:last]-offset,times[offset:ends[last-1]]))
        return result
    index=[]
    folder.mkdir(parents=True,exist_ok=False)
    with (folder/'edges.bin').open('xb') as out,ThreadPoolExecutor(workers) as pool:
        it=zip(np.r_[0,limits[:-1]],limits)
        while batch:=list(islice(it,workers*2)):
            for pages in pool.map(page,batch):
                for blob,p in pages:
                    index.append(dict(p,offset=out.tell()))
                    out.write(blob)
    removed,trimmed=map(int,np.fromfile(work/'stats.bin','<u8'))
    summary=dict(sourceSegments=meta['count'],sourceSha256=meta['sha256'],removed=removed,
                 trimmed=trimmed,excludedIntervals=(work/'gaps.bin').stat().st_size//12)
    if 'cycleCleanup' in meta:
        original=meta['cycleCleanup']
        summary=dict(original,followups=[*original.get('followups',[]),summary])
    updated=dict(meta,cycleCleanup=summary,count=sum(p['count'] for p in index),
                 periods=sum(p['periods'] for p in index),pages=index,sha256=filehash(folder/'edges.bin'))
    (folder/'field.json').write_bytes(json.dumps(updated,ensure_ascii=False,separators=(',',':')).encode())
    print('Cycle cleanup',summary,flush=True)


def clean_cycles(source,folder):
    """Re-read the packed result until the whole dated graph is bridge-free.

    Cutting a rounded junction, or dropping a coincident shore segment, can
    leave another edge disconnected after serialization. Never publish an
    unchecked intermediate. All scratch files live outside the field store.
    """
    from tempfile import TemporaryDirectory
    coast_blob=(source/'exterior.bin').read_bytes()
    folder.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        work=Path(tmp)
        exe=compile_tool(work)
        current=source
        seen=set()
        while True:
            meta=unpack(current,coast_blob,work)
            subprocess.run([exe,'pairs'],cwd=work,check=True)
            intersection_cuts(work)
            for action in ('node','solve'):
                subprocess.run([exe,action],cwd=work,check=True)
            if current!=source and not (work/'gaps.bin').stat().st_size:
                (current/'exterior.bin').write_bytes(coast_blob)
                current.rename(folder)
                return
            if meta['sha256'] in seen:
                raise ValueError('Open boundary survived cycle cleanup')
            seen.add(meta['sha256'])
            subprocess.run([exe,'emit'],cwd=work,check=True)
            candidate=work/f'pass-{len(seen)}'
            repack(work,meta,candidate)
            current=candidate
