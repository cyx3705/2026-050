// Send final aligned grids to the registered 050 publisher. No intermediate files.
import {createHash} from 'node:crypto';
import {once} from 'node:events';
import {join} from 'node:path';
import {gunzip} from 'node:zlib';
import {promisify} from 'node:util';
import {readFile, detailTile} from '../../../2026-052-NomosCore/b-code-图引擎/server/field-store.ts';
import {resampleGrid} from '../../../2026-052-NomosCore/b-算子库/11-多尺度算子/resample.ts';
import {detailCellArea} from '../../../2026-052-NomosCore/b-code-图引擎/dist/base/client.js';

const decompress=promisify(gunzip);
const [, ,root,revision,mode]=process.argv;
const raw=await readFile(join(root,'人口密度场/detail/index.json'));
if(createHash('sha256').update(raw).digest('hex')!==revision)throw Error('Detail revision changed');
const {grid,fineWest,north,tiles}=JSON.parse(raw);
if(grid.units!=='people/km^2'||grid.tile!==1200||grid.pixelsPerDegree!==1200||grid.crs!=='EPSG:4326'||grid.encoding!=='f32-le')throw Error('Expected native density');
const recent=new Map();
const src={west:fineWest,north,degrees:1/1200,tile:1200,readAhead:3,async read(x,y){
  const token=tiles['3-'+x+'-'+y];
  if(!token||token==='empty')return token;
  if(recent.has(token))return recent.get(token);
  const bytes=await decompress(await detailTile(root,'population',token+'.f32.gz'),{maxOutputLength:1200**2*4,chunkSize:1200**2*4+1});
  if(bytes.length!==1200**2*4)throw Error('Bad density tile');
  const result={values:new Float32Array(bytes.buffer,bytes.byteOffset,1200**2)};
  recent.set(token,result);
  if(recent.size>96)recent.delete(recent.keys().next().value);
  return result;
}};
// Each group has the same geographic footprint at all four levels. Keep
// the source pages resident, but integrate each level directly from the source.
const mapped=mode==='--mapped', scales=mapped?[2,4,8,16]:[1];
const groups=mapped?64:128, totals=scales.map(()=>0);
const signal=new AbortController().signal;
const first=Number(process.argv[5]??0),last=Number(process.argv[6]??groups/2);
for(let gy=first;gy<last;gy++){
 for(let gx=0;gx<groups;gx++)for(const [i,scale] of scales.entries()){
  const step=360/32768*scale,side=32768/scale/groups,n=side*side;
  const data=new ArrayBuffer(n*9),x=gx*side,y=gy*side;
  const values=new Float64Array(data,0,n),coverage=new Uint8Array(data,n*8);
  await resampleGrid(src,{x,y,width:side,height:side},step,{id:'populationDensity',method:'areaMean',values,coverage},signal);
  if(!process.stdout.write(new Uint8Array(data)))await once(process.stdout,'drain');
  // Independent validation of the final product, never used for rendering.
  for(let j=0;j<side;j++){
    let sum=0;
    for(let k=j*side;k<(j+1)*side;k++)if(coverage[k]&1)sum+=values[k];
    totals[i]+=sum*detailCellArea(90,y+j,step*3600);
  }
 }
 if(mapped)console.error('DATA-026 rows',gy+1,'/',groups/2);
}
process.stdout.write(mapped?JSON.stringify(totals):String(totals[0]));
