"""Download actual higher-zoom DEM observations; never upscale the old raster."""
from pathlib import Path
import concurrent.futures,urllib.request,io,time,math,json,struct,hashlib,datetime
import numpy as np
from PIL import Image
root=Path(__file__).resolve().parents[1]/'b-Data'/'EuropeMediterranean'
raw=root/'original';out=root/'higher-resolution';out.mkdir(exist_ok=True)
R=20037508.342789244
specs=[dict(id='europe',z=7,x0=52,y0=24,nx=32,ny=32)]
for name,lon,lat in [('alps',10.5,46.5),('corsica',9.2,41.4)]:
 z=11;cx=int((lon+180)/360*2**z);cy=int((1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2*2**z)
 specs.append(dict(id=name,z=z,x0=cx-4,y0=cy-4,nx=8,ny=8))
def download(task):
 z,x,y=task;name=f'terrarium-{z}-{x}-{y}.png';p=raw/name;url=f'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png'
 for attempt in range(5):
  try:
   data=p.read_bytes() if p.exists() else urllib.request.urlopen(url,timeout=45).read()
   im=Image.open(io.BytesIO(data)).convert('RGB');im.load()
   if im.size!=(256,256):raise RuntimeError('Unexpected tile size')
   if not p.exists():p.write_bytes(data)
   a=np.asarray(im,dtype=np.float32);h=a[:,:,0]*256+a[:,:,1]+a[:,:,2]/256-32768
   return x,y,h,dict(file='original/'+name,url=url,sha256=hashlib.sha256(data).hexdigest())
  except Exception:
   if attempt==4:raise
   time.sleep(attempt+1)
for s in specs:
 w,h=s['nx']*256,s['ny']*256
 a=np.empty((h,w),np.float32);records=[];total=s['nx']*s['ny'];done=0
 tasks=[(s['z'],x,y) for y in range(s['y0'],s['y0']+s['ny']) for x in range(s['x0'],s['x0']+s['nx'])]
 with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
  for x,y,tile,rec in pool.map(download,tasks):
   a[(y-s['y0'])*256:(y-s['y0']+1)*256,(x-s['x0'])*256:(x-s['x0']+1)*256]=tile;records.append(rec);done+=1
   if done%64==0 or done==total:print(s['id'],done,'/',total,flush=True)
 tileStep=2*R/2**s['z'];spacing=tileStep/256
 xmin=-R+s['x0']*tileStep;xmax=xmin+s['nx']*tileStep;ymax=R-s['y0']*tileStep;ymin=ymax-s['ny']*tileStep
 grid=out/(s['id']+'.grid');temp=grid.with_suffix('.tmp')
 with temp.open('wb') as f:
  f.write(struct.pack('<II4d',w,h,xmin+spacing/2,ymin+spacing/2,xmax-spacing/2,ymax-spacing/2));a.tofile(f)
 temp.replace(grid)
 meta=dict(**s,size=[w,h],sampleSpacing=spacing,crs='EPSG:3857',bounds=[xmin+spacing/2,ymin+spacing/2,xmax-spacing/2,ymax-spacing/2],heightUnit='metre',downloadedUTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),sha256=hashlib.sha256(grid.read_bytes()).hexdigest(),minHeight=float(a.min()),maxHeight=float(a.max()),sources=records,note='Tile spacing is not a claim of uniform measured ground resolution. Source DEMs vary; includes bathymetry. See original/terrain-attribution.txt.')
 (out/(s['id']+'.json')).write_text(json.dumps(meta,indent=2),encoding='utf8')
 print(s['id'],'complete',w,h,spacing,flush=True)
