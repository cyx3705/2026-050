// Send final aligned grids to the registered 050 publisher. No intermediate files.
import {createHash} from 'node:crypto';
import {once} from 'node:events';
import {join} from 'node:path';
import {gunzipSync} from 'node:zlib';
import {readFile, detailTile} from '../../../2026-052-NomosCore/b-code-图引擎/server/field-store.ts';
import {resampleGrid} from '../../../2026-052-NomosCore/b-算子库/11-多尺度算子/resample.ts';
import {detailCellArea} from '../../../2026-052-NomosCore/b-code-图引擎/dist/base/client.js';

const [, ,root,revision]=process.argv;
const raw=await readFile(join(root,'人口密度场/detail/index.json'));
if(createHash('sha256').update(raw).digest('hex')!==revision)throw Error('Detail revision changed');
const {grid,fineWest,north,tiles}=JSON.parse(raw);
if(grid.units!=='people/km^2'||grid.tile!==1200||grid.pixelsPerDegree!==1200)throw Error('Expected native density');
const recent=new Map();
const src={west:fineWest,north,degrees:1/1200,tile:1200,async read(x,y){
  const token=tiles['3-'+x+'-'+y];
  if(!token||token==='empty')return token;
  if(recent.has(token))return recent.get(token);
  const bytes=gunzipSync(await detailTile(root,'population',token+'.f32.gz'),{maxOutputLength:1200**2*4});
  if(bytes.length!==1200**2*4)throw Error('Bad density tile');
  const result={values:new Float32Array(bytes.buffer,bytes.byteOffset,1200**2)};
  recent.set(token,result);
  if(recent.size>32)recent.delete(recent.keys().next().value);
  return result;
}};
const step=360/32768, signal=new AbortController().signal;
let total=0;
for(let y=0;y<16384;y+=256)for(let x=0;x<32768;x+=256){
  const data=new ArrayBuffer(256*256*9);
  const values=new Float64Array(data,0,256*256),coverage=new Uint8Array(data,256*256*8);
  await resampleGrid(src,{x,y,width:256,height:256},step,{id:'populationDensity',method:'areaMean',values,coverage},signal);
  if(!process.stdout.write(new Uint8Array(data)))await once(process.stdout,'drain');
  // Independent conservation check on the final output.
  for(let j=0;j<256;j++){
    let sum=0;
    for(let i=j*256;i<(j+1)*256;i++)if(coverage[i]&1)sum+=values[i];
    total+=sum*detailCellArea(90,y+j,step*3600);
  }
}
process.stdout.write(String(total));
