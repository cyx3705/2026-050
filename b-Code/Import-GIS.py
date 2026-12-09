"""Reproducible Europe/Mediterranean overview import; Python + numpy + Pillow."""
from pathlib import Path
import concurrent.futures, urllib.request, urllib.parse, json, math, hashlib, io, struct, time
import datetime
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]/'b-Data'/'EuropeMediterranean'
ROOT.mkdir(parents=True,exist_ok=True)
RAW=ROOT/'original'; RAW.mkdir(exist_ok=True)
def fetch(name,url):
 p=RAW/name
 if p.exists(): return p.read_bytes()
 for attempt in range(5):
  try:
   with urllib.request.urlopen(url,timeout=90) as response: data=response.read()
   if data.startswith(b'{'): raise RuntimeError(data[:500])
   Image.open(io.BytesIO(data)).load()
   p.write_bytes(data); return data
  except Exception:
   if attempt==4: raise
   time.sleep(1+attempt)
records=[]
def tile(t):
 x,y=t; name=f'terrarium-5-{x}-{y}.png';url=f'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/5/{x}/{y}.png'
 data=fetch(name,url); a=np.asarray(Image.open(io.BytesIO(data)).convert('RGB'),dtype=np.float32)
 return x,y,a[:,:,0]*256+a[:,:,1]+a[:,:,2]/256-32768,dict(file='original/'+name,url=url,sha256=hashlib.sha256(data).hexdigest())
h=np.empty((2048,2048),np.float32)
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
 for x,y,a,rec in pool.map(tile,[(x,y) for y in range(6,14) for x in range(13,21)]):
  h[(y-6)*256:(y-5)*256,(x-13)*256:(x-12)*256]=a;records.append(rec)
print('Elevation downloaded',float(h.min()),float(h.max()),flush=True)
# Identical Mercator square extent, preserving the source tile grid.
R=20037508.342789244; step=2*R/32
xmin=-R+13*step;xmax=-R+21*step;ymax=R-6*step;ymin=R-14*step
base='https://ic.imagery1.arcgis.com/arcgis/rest/services/Sentinel2_10m_LandCover/ImageServer'
params=dict(bbox=','.join(map(str,[xmin,ymin,xmax,ymax])),bboxSR=3857,imageSR=3857,size='2048,2048',format='tiff',pixelType='U8',renderingRule=json.dumps({'rasterFunction':'None'}),mosaicRule=json.dumps({'mosaicMethod':'esriMosaicAttribute','where':'Year = 2024'}),interpolation='RSP_NearestNeighbor',f='image',adjustAspectRatio='false')
url=base+'/exportImage?'+urllib.parse.urlencode(params)
data=fetch('sentinel2-2024-overview.tif',url)
im=Image.open(io.BytesIO(data))
# ArcGIS emits sparse uncompressed TIFF tiles. Pillow reads absent offsets as header bytes;
# decode the declared strips/tiles explicitly, with absent tiles equal to NoData=0.
if im.tag_v2.get(259)==1 and 324 in im.tag_v2:
 tw,th=im.tag_v2[322],im.tag_v2[323];classes=np.zeros((im.height,im.width),np.uint8)
 for i,(offset,count) in enumerate(zip(im.tag_v2[324],im.tag_v2[325])):
  if not offset or not count:continue
  tile=np.frombuffer(data[offset:offset+count],dtype=np.uint8).reshape(th,tw)
  yy=(i//(im.width//tw))*th;xx=(i%(im.width//tw))*tw
  classes[yy:yy+th,xx:xx+tw]=tile
else: classes=np.asarray(im)

if classes.ndim!=2 or classes.shape!=(2048,2048) or not set(np.unique(classes)).issubset({0,1,2,4,5,7,8,9,10,11,255}): raise RuntimeError('Unexpected class data')
print('Land cover classes',np.unique(classes,return_counts=True),flush=True)
records.append(dict(file='original/sentinel2-2024-overview.tif',url=url,sha256=hashlib.sha256(data).hexdigest()))
# One-hot class fields can be queried individually; L is an explicitly chosen display projection.
axis={0:.5,1:.5,2:1.,4:.85,5:.6,7:.25,8:0.,9:.15,10:.5,11:.4,255:.5}
l=np.vectorize(axis.__getitem__,otypes=[np.float32])(classes)
# binary: uint32 width,height; float64 xmin,ymin,xmax,ymax (sample-center bounds); float32 north-first values
spacing=(xmax-xmin)/2048
for name,a in [('height',h),('landscape',l),('classes',classes.astype(np.float32))]:
 with (ROOT/(name+'.grid')).open('wb') as out:
  out.write(struct.pack('<II4d',2048,2048,xmin+spacing/2,ymin+spacing/2,xmax-spacing/2,ymax-spacing/2));out.write(a.astype('<f4').tobytes())
meta=dict(id='europe-mediterranean',crs='EPSG:3857',xyUnit='projected metre',heightUnit='metre',size=[2048,2048],extentEdges=[xmin,ymin,xmax,ymax],sampleSpacing=spacing,latitudeRange=[21.9430455,74.0195433],longitudeRange=[-33.75,56.25],landcoverYear=2024,landcoverAxis=axis,landcoverNoData=[0,255],cloudClass=10,interpolation='bilinear at pixel centers; no extrapolation',integral='exact piecewise bilinear in projected XY; not geodesic ground area',sources=records,attribution=['Mapzen/Terrarium terrain tiles: https://github.com/tilezen/joerd/blob/master/docs/attribution.md','Land cover: Impact Observatory, Microsoft, Esri; CC BY 4.0 https://livingatlas.arcgis.com/landcover/'],note='Regional overview resampled by remote service; native land-cover product 10m, downloaded grid is much coarser. 0/255 remain unknown; 10 clouds. L is display composition, not measured humidity.')
for name,source in [('terrain-attribution.txt','https://raw.githubusercontent.com/tilezen/joerd/master/docs/attribution.md'),('landcover-service.json',base+'?f=pjson')]:
 p=RAW/name
 if not p.exists():p.write_bytes(urllib.request.urlopen(source,timeout=60).read())
 meta['sources'].append(dict(file='original/'+name,url=source,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
meta['downloadedUTC']=datetime.datetime.now(datetime.timezone.utc).isoformat()
meta['generatedHashes']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.grid')}
(ROOT/'dataset.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8')
print('Import complete',ROOT,flush=True)
