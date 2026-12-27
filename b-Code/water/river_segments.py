"""Read the global river field in EPSG:3857 for geometry consumers."""
from functools import lru_cache
import json
from storage.field_sources import DATA, read_array
from nomos_fields import SEGMENT_SOURCES, SOURCE_FOLDERS

import numpy as np


def project(x, y):
    radius = 6378137.0
    return radius*np.radians(x), radius*np.arcsinh(np.tan(np.radians(np.clip(y, -85.05113, 85.05113))))


@lru_cache(maxsize=2)
def line_index(path):
    return json.loads(path.read_text('utf-8-sig'))['tiles']


def river_segments(bounds):
    """Yield batches of segment endpoints intersecting the query box."""
    x0,y0,x1,y1 = bounds
    data = DATA
    layout = SEGMENT_SOURCES['river']
    root = data / SOURCE_FOLDERS[layout['source']]
    index, binary = (root/(layout['stem']+suffix) for suffix in ('.json', '.bin'))
    if index.exists() and binary.exists():
        with binary.open('rb') as stream:
            for t in line_index(index):
                west,south,east,north = t['mercatorBounds'] if 'mercatorBounds' in t else (
                    *project(t['bounds'][0],t['bounds'][1]), *project(t['bounds'][2],t['bounds'][3]))
                if east<x0 or west>x1 or north<y0 or south>y1: continue
                stream.seek(t['offset']*24)
                data = read_array(stream,dtype='<f4',count=t['count']*6).reshape(-1,6)
                ends = data[:,:4].reshape(-1,2,2)+np.array(t['origin'])
                keep = ((ends[:,:,0].min(1)<=x1)&(ends[:,:,0].max(1)>=x0)&
                        (ends[:,:,1].min(1)<=y1)&(ends[:,:,1].max(1)>=y0))
                if keep.any(): yield ends[keep]
