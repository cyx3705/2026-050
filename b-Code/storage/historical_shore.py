"""DATA-083. North American historical land boundaries at the OSM ocean face."""
import json
import struct
import numpy as np
import shapely as sh
from storage import boundary_field as b
from storage.field_store import filehash
from storage.modern_boundary import pages
from storage.planet_topology import Network

# Projected metres. A wider band covers the migrating Gulf deltas.
BAND = 7000.
GULF_BAND = 10000.


def footprint(xy):
    # Scope the edit by both endpoints. Stay off the Siberian, European
    # and South American mainland even for long archived survey chords.
    ring=np.radians([(-180,50),(-180,58),(-173,63),(-168.95,65.8),(-168,70),(-165,85),
                     (-10,85),(-10,74),(-27,67),(-31,62),(-44,58),(-44,20),(-59,11.5),
                     (-72,12.9),(-77.6,9.3),(-78.3,8.5),(-78.5,7),(-110,5),
                     (-138,30),(-161,48),(-180,50)])
    ring[:,1]=np.arcsinh(np.tan(ring[:,1]))
    poly=sh.Polygon(ring*6378137)
    sh.prepare(poly)
    return sh.contains_xy(poly,xy[:,0],xy[:,1]) & sh.contains_xy(poly,xy[:,2],xy[:,3])


def network(source,meta,work):
    raw=b.read_exterior(source,meta)
    face=meta['exterior']
    edges=np.memmap(work/'outer.xy',dtype='<f8',mode='w+',shape=(face['segments'],4))
    off=4
    k=0
    starts=np.empty(face['components'],np.int64)
    for i in range(face['components']):
        starts[i]=k
        count,=struct.unpack_from('<I',raw,off)
        ring=np.frombuffer(raw,'<f8',count*2,off+4).reshape(-1,2)
        edges[k:k+count-1,:2]=ring[:-1]
        edges[k:k+count-1,2:]=ring[1:]
        k+=count-1
        off+=4+count*16
    if off!=len(raw) or k!=len(edges):
        raise ValueError('Incomplete OSM exterior')
    net=Network(edges,work)
    net.ringStarts=starts
    return net


def land_rows(page,net):
    xy,ends,times=page
    # Gulf and Florida, based on the midpoint in Web Mercator.
    x,y=((xy[:,:2]+xy[:,2:])*.5).T
    south=(x>-11021000)&(x<-8682000)&(y>1900000)&(y<3750000)
    chunks=[]
    for mask,band in ((south,GULF_BAND),(~south,BAND)):
        ids=np.flatnonzero(mask)
        for start in range(0,len(ids),32768):
            group=ids[start:start+32768]
            parts=net.historic_parts(xy[group],band)
            parts[:,4]=group[parts[:,4].astype(int)]
            chunks.append(parts)
    pieces=np.concatenate(chunks)
    parent=pieces[:,4].astype(int)
    first=np.r_[0,ends[:-1]]
    deep=pieces[:,7]>0
    # Only let a near-coast run survive when it continues a land boundary
    # towards the sea on the SAME date. March in order of decreasing distance.
    # A crossing on its own never protects a parallel run.
    remaining={}
    for i in np.flatnonzero(deep):
        p=pieces[i]
        for side in (0,1):
            if 1e-6<p[5+side]<=GULF_BAND:
                point=tuple(p[side*2:side*2+2])
                j=parent[i]
                remaining.setdefault(point,[]).extend(map(tuple,times[first[j]:ends[j]]))
    n=(ends[parent[deep]]-first[parent[deep]]).astype(np.int64)
    idx=np.repeat(first[parent[deep]],n)+np.arange(n.sum())-np.repeat(np.cumsum(n)-n,n)
    rows=np.empty(len(idx),b.RAW)
    rows['xy']=np.repeat(pieces[deep,:4],n,axis=0)
    rows['start'],rows['end']=times[idx].T
    dist=pieces[:,5:7]
    length=np.linalg.norm(pieces[:,:2]-pieces[:,2:4],axis=1)
    eligible=np.flatnonzero(~deep & (np.abs(dist[:,0]-dist[:,1])>=.40*length))
    extra=[]
    for i in eligible[np.argsort(-dist[eligible].max(axis=1))]:
        p=pieces[i]
        a,c=tuple(p[:2]),tuple(p[2:4])
        if p[5]<p[6]:
            a,c=c,a
        if a not in remaining:
            continue
        j=parent[i]
        for lo,hi in b.merged(remaining[a]):
            for start,stop in times[first[j]:ends[j]]:
                left,right=max(lo,start),min(hi,stop)
                if left<right:
                    extra.append((tuple(p[:4]),left,right))
                    if min(p[5],p[6])>1.e-6:
                        remaining.setdefault(c,[]).append((left,right))
    return np.concatenate((rows,np.array(extra,dtype=b.RAW)))


def retain_north_america(source,folder):
    """DATA-086. Keep existing DATA-085 pages without re-running any geometry."""
    meta=json.loads((source/'field.json').read_bytes())
    count=meta['northAmericanTopology']['outputEdges']
    if not 0<count<=meta['count']:
        raise ValueError('Missing North American page range')
    first=meta['count']-count
    cursor=0
    index=[]
    folder.mkdir(parents=True)
    with (folder/'edges.bin').open('xb') as stream:
        for item,blob in pages(source,meta):
            start=cursor
            cursor+=item['count']
            if start>=first:
                if item['end']>b.HISTORICAL_END:
                    raise ValueError('Unexpected modern record in historical section')
            elif cursor>first:
                raise ValueError('Unaligned North American page range')
            elif item['end']<=b.HISTORICAL_END:
                continue
            elif item['start']<b.HISTORICAL_END:
                raise ValueError('Split cross-era pages using the full build')
            index.append(dict(item,offset=stream.tell()))
            stream.write(blob)
    if cursor!=meta['count']:
        raise ValueError('Incorrect boundary page count')
    (folder/'exterior.bin').write_bytes(b.read_exterior(source,meta))
    removed=cursor-sum(p['count'] for p in index)
    meta.update(historicalRegion='north-america',historicalCount=count,
                pages=index,count=cursor-removed,periods=sum(p['periods'] for p in index),
                sha256=filehash(folder/'edges.bin'))
    (folder/'field.json').write_bytes(json.dumps(meta,ensure_ascii=False,separators=(',',':')).encode())
    print('Retired historical edges',removed,'retained',count,'pages',len(index),flush=True)


def clean(source,folder,work,*,resume=False):
    from storage.historical_topology import normalize
    meta=json.loads((source/'field.json').read_bytes())
    previous=meta.get('northAmericanTopology')
    if bool(meta.get('northAmericanShore'))!=resume or (previous and 'danglingBeforeRepair' in previous):
        raise ValueError('Expected the original historical source or its coastal cleanup')
    folder.mkdir(parents=True)
    work.mkdir(parents=True,exist_ok=True)
    historical=[]
    # The completed regional pass appends its own pages. Reuse that exact
    # membership on incremental runs: a shore link can straddle the scope
    # polygon and would otherwise be separated from its land endpoint.
    regional_start=meta['count']-previous['outputEdges'] if previous else None
    cursor=0
    index=[]
    def emit(stream,blob,item):
        index.append(dict(item,offset=stream.tell()))
        stream.write(blob)
    def pack(stream,rows):
        if len(rows):
            page,_=b.compact(rows)
            if page is not None:
                xy,ends,times=page
                for i in range(0,len(xy),65536):
                    last=min(i+65536,len(xy))
                    a=ends[i-1] if i else 0
                    emit(stream,*b.packed_page(xy[i:last],ends[i:last]-a,times[a:ends[last-1]]))
    with (folder/'edges.bin').open('xb') as stream:
        for item,blob in pages(source,meta):
            if previous:
                cursor+=item['count']
                if cursor<=regional_start:
                    if item['start']>=b.HISTORICAL_END:
                        emit(stream,blob,item)
                    elif item['end']>b.HISTORICAL_END:
                        raise ValueError('Mixed page before the historical section')
                    continue
                if cursor-item['count']<regional_start or item['end']>b.HISTORICAL_END:
                    raise ValueError('Unexpected regional page boundary')
                historical.append(b.expand_periods(b.verify_page(blob,item)))
                continue
            if item['start']>=b.HISTORICAL_END:
                emit(stream,blob,item)
                continue
            page=b.verify_page(blob,item)
            scope=footprint(page[0])
            if not scope.any() and item['end']<=b.HISTORICAL_END:
                continue
            rows=b.expand_periods(page)
            match=np.repeat(scope,np.diff(np.r_[0,page[1]]))
            early=rows[match & (rows['start']<b.HISTORICAL_END)]
            if len(early):
                early['end']=np.minimum(early['end'],b.HISTORICAL_END)
                historical.append(early)
            # DATA-086. A page can mix dates and continents. Retain only
            # the modern part outside the historical North American scope.
            keep=rows[rows['end']>b.HISTORICAL_END]
            keep['start']=np.maximum(keep['start'],b.HISTORICAL_END)
            pack(stream,keep)
        selected,_=b.compact(np.concatenate(historical))
        print('North America before 1900',len(selected[0]),flush=True)
        net=network(source,meta,work)
        try:
            if resume:
                cleaned=selected
            else:
                cleaned,_=b.compact(land_rows(selected,net))
            result,topology=normalize(cleaned,net,work,previous=previous)
        finally:
            net.close()
        previous=len(index)
        if len(result):
            for group in b.batches(result,limit=8192):
                pack(stream,group)
    (folder/'exterior.bin').write_bytes(b.read_exterior(source,meta))
    stats=dict(before='1900-01-01',band=BAND,gulfBand=GULF_BAND,units='EPSG:3857 m',
               source=meta['sha256'],inputEdges=len(selected[0]),
               outputEdges=len(cleaned[0]))
    if not resume:
        meta['northAmericanShore']=stats
    topology['outputEdges']=sum(p['count'] for p in index[previous:])
    meta.update(northAmericanTopology=topology,pages=index,count=sum(p['count'] for p in index),
                periods=sum(p['periods'] for p in index),sha256=filehash(folder/'edges.bin'))
    meta.update(historicalRegion='north-america',historicalBefore='1900-01-01',
                historicalCount=topology['outputEdges'])
    (folder/'field.json').write_bytes(json.dumps(meta,ensure_ascii=False,separators=(',',':')).encode())
    print(topology,flush=True)
