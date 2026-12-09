"""Validate higher-resolution sources, GPU transfer windows and spline field integrals."""
from pathlib import Path
import json,struct,urllib.request,urllib.parse,urllib.error,math
import numpy as np
from PIL import Image
root=Path(__file__).resolve().parents[1]/'b-Data'/'EuropeMediterranean'
checks=0
def check(ok,message):
 global checks
 checks+=1
 if not ok:raise AssertionError(message)
def get(path,**args):
 return urllib.request.urlopen('http://127.0.0.1:8047/'+path+'?'+urllib.parse.urlencode(args),timeout=30).read()
def api(path,**args):return json.loads(get(path,dataset='europe',**args))
def weights(t):return np.array([(1-t)**3,3*t**3-6*t*t+4,-3*t**3+3*t*t+3*t+1,t**3])/6
def spline(a,col,row):
 x=int(math.floor(col));y=int(math.floor(row));wx=weights(col-x);wy=weights(row-y)
 return sum(float(a[np.clip(y+j-1,0,a.shape[0]-1),np.clip(x+i-1,0,a.shape[1]-1)])*wx[i]*wy[j] for j in range(4) for i in range(4))
for name in ['europe','alps','corsica']:
 meta=json.loads((root/'higher-resolution'/(name+'.json')).read_text());p=root/'higher-resolution'/(name+'.grid')
 with p.open('rb') as f:w,h,x0,y0,x1,y1=struct.unpack('<II4d',f.read(40))
 a=np.memmap(p,dtype='<f4',offset=40,shape=(h,w),mode='r');dx=(x1-x0)/(w-1);dy=(y1-y0)/(h-1)
 check(w==meta['size'][0] and math.isclose(dx,meta['sampleSpacing'],rel_tol=1e-12),'high resolution metadata spacing')
 for col,row in [(w//2,h//2),(w//2+13.37,h//2+17.63),(w//2-111.17,h//2-99.23)]:
  x=x0+col*dx;y=y1-row*dy;v=api('sample',x=x,y=y,region=name)
  check(abs(v['heightMetres']-spline(a,col,row))<1e-6,'C++ spline matches independent source evaluation')
  for pixel in [.1,10000]:
   q=api('sample',x=x,y=y,region=name,pixel=pixel,seed=777)
   check(v['heightMetres']==q['heightMetres'],'physical query invariant under scale and seed')
 col,row=w//2,h//2;tilex=meta['x0']+col//256;tiley=meta['y0']+row//256
 rgb=Image.open(root/'original'/f'terrarium-{meta["z"]}-{tilex}-{tiley}.png').getpixel((col%256,row%256));e=rgb[0]*256+rgb[1]+rgb[2]/256-32768
 check(float(a[row,col])==e,'higher-resolution grid matches original PNG')
 # GPU transfer remains numerical data, not a CPU-rendered image.
 b=get('gpu-height',region=name,cx=(x0+x1)/2,cy=(y0+y1)/2,sx=dx*80,sy=dy*80)
 gw,gh,gx0,gy0,gx1,gy1=struct.unpack('<II4d',b[:40]);g=np.frombuffer(b[40:],dtype='<f4').reshape(gh,gw)
 check(abs((gx1-gx0)/(gw-1)-dx)<1e-7,'GPU source window transfers native resolution')
 for i,j in [(4,5),(gw//2,gh//2)]:
  col=round((gx0+i*dx-x0)/dx);row=round((y1-(gy0+j*dy))/dy)
  check(g[j,i]==a[row,col],'GPU float texture matches downloaded source')
 r=dict(x0=x0+(w//2)*dx+dx*.17,y0=y0+(h//2)*dy+dy*.23,x1=x0+(w//2+3)*dx+dx*.37,y1=y0+(h//2+4)*dy+dy*.61)
 parent=api('integral',region=name,**r)
 for n in [2,4]:
  sums=0
  for yy in range(n):
   for xx in range(n):
    q=api('integral',region=name,x0=r['x0']+(r['x1']-r['x0'])*xx/n,x1=r['x0']+(r['x1']-r['x0'])*(xx+1)/n,y0=r['y0']+(r['y1']-r['y0'])*yy/n,y1=r['y0']+(r['y1']-r['y0'])*(yy+1)/n)
    sums+=q['heightIntegral']
  check(math.isclose(sums,parent['heightIntegral'],rel_tol=1e-10,abs_tol=1e-3),'cubic spline arbitrary partition integral conservation')
 check(parent['heightResolvedIntegral']==parent['heightIntegral'],'no spurious procedural residual')
for name in ['alps','corsica']:
 meta=json.loads((root/'higher-resolution'/(name+'-landscape.json')).read_text())
 w,h=meta['size'];x0,y0,x1,y1=meta['bounds'];dx=(x1-x0)/(w-1);dy=(y1-y0)/(h-1)
 a=np.memmap(root/'higher-resolution'/(name+'-landscape.grid'),dtype='<f4',offset=40,shape=(h,w),mode='r')
 col,row=w//2+.37,h//2+.63;x=x0+col*dx;y=y1-row*dy
 v=api('sample',region=name,x=x,y=y,layer='landscape')
 check(abs(v['landscape']-spline(a,col,row))<1e-10,'independent landscape spline agreement')
 check(abs(sum(t[1] for t in v['landcoverWeights'])-1)<1e-12,'regional class memberships normalized')
 b=get('gpu-landscape',region=name,cx=x,cy=y,sx=dx*100,sy=dy*100)
 gw,gh,gx0,gy0,gx1,gy1=struct.unpack('<II4d',b[:40]);g=np.frombuffer(b[40:],dtype='<f4').reshape(gh,gw)
 check(abs((gx1-gx0)/(gw-1)-dx)<1e-7,'GPU landscape at native source resolution')
 i,j=gw//2,gh//2;cc=round((gx0+i*dx-x0)/dx);rr=round((y1-gy0-j*dy)/dy)
 check(g[j,i]==a[rr,cc],'GPU landscape window contains source values')
 r=dict(x0=x0+(w//2)*dx+.17*dx,y0=y0+(h//2)*dy+.23*dy,x1=x0+(w//2+4)*dx+.37*dx,y1=y0+(h//2+4)*dy+.61*dy)
 parent=api('integral',region=name,**r);sumL=0
 for yy in range(2):
  for xx in range(2):
   q=api('integral',region=name,x0=r['x0']+(r['x1']-r['x0'])*xx/2,x1=r['x0']+(r['x1']-r['x0'])*(xx+1)/2,y0=r['y0']+(r['y1']-r['y0'])*yy/2,y1=r['y0']+(r['y1']-r['y0'])*(yy+1)/2)
   sumL+=q['landscapeIntegral']
 check(math.isclose(sumL,parent['landscapeIntegral'],rel_tol=1e-10),'regional landscape integral partition conservation')
 # Detail quality only changes sampling budget, never the field.
 regular=get('gpu-landscape',region=name,cx=x,cy=y,sx=1500*dx,sy=1500*dy,resolution=1000)
 detailed=get('gpu-landscape',region=name,cx=x,cy=y,sx=1500*dx,sy=1500*dy,resolution=2048)
 def spacing(raw):
  w,h,x0,y0,x1,y1=struct.unpack('<II4d',raw[:40]);return (x1-x0)/(w-1)
 check(spacing(detailed)<spacing(regular),'detail display reduces source decimation')
 q=api('sample',region=name,x=x,y=y,pixel=.001,detail=2)
 check(q['height']==v['height'] and q['landscape']==v['landscape'],'higher display resolution leaves both fields unchanged')
print(f'PASS {checks} GIS checks: upgraded sources, GPU transfer, display quality and exact integrals')
