// Read verified catalog blocks from compile_display, including uncommitted candidates.
import {createRequire} from 'node:module';
import {resolve,join} from 'node:path';
import {readSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {gzipSync} from 'node:zlib';

const [core,revision,stage]=process.argv.slice(2);
const {build}=createRequire(resolve(core,'package.json'))('esbuild');
const engine=resolve(core,'b-code-图引擎');
const {outputFiles}=await build({stdin:{resolveDir:engine,loader:'ts',contents:`
 export {resolveRelations} from '../b-算子库/06-拓扑算子/relations.ts';
 export {decodeCountryShape} from './contracts/country-directory.ts';
 export {packCountryBatches,displayMesh} from './src/country-geometry.ts';
 export {polityGrids} from './src/field-precision.ts';`},
 tsconfig:join(engine,'tsconfig.json'),platform:'node',format:'esm',bundle:true,write:false});
const {resolveRelations,decodeCountryShape,displayMesh,packCountryBatches,polityGrids}=
 await import('data:text/javascript;base64,'+Buffer.from(outputFiles[0].contents).toString('base64'));
function read(size){
 const out=Buffer.allocUnsafeSlow(size);
 for(let offset=0;offset<size;){
  const n=readSync(0,out,offset,size-offset,null);
  if(!n)throw Error('Incomplete polity input');
  offset+=n;
 }
 return out;
}
const {composition,points,inputs}=JSON.parse(read(read(4).readUInt32LE()));
const {names,select}=resolveRelations(composition,()=>points,path=>inputs[path]);
const active=select('2000-01-01').filter(({rec})=>rec.byteLength>0);
process.stdout.write(JSON.stringify(active.map(({rec})=>[rec.byteOffset,rec.byteLength]))+'\n');
const pages=[],countries=[],steps=[0,...polityGrids];
let offset=0;
const {compiledWriter}=createRequire(resolve(core,'package.json'))('@nomos/core/cache');
const writer=compiledWriter('display.tiles',join(stage,'pages.bin'));
async function page(owner,step,bounds,bytes){
 const data=gzipSync(bytes,{level:1});
 await writer.append(data);
 pages.push({owner,step,bounds,offset,size:data.length,bytes:bytes.length,hash:createHash('sha256').update(data).digest('hex')});
 offset+=data.length;
}
{
 for(const {rec} of active){
  const bytes=read(rec.byteLength),bounds=Array.from(new Float64Array(bytes.buffer,0,4));
  const {geometry,end}=decodeCountryShape(bytes.buffer,32);
  if(end!==bytes.length)throw Error('Invalid polity record');
  const {id,name,zhName}=names.polities[rec.polityIndex];
  const owner=countries.length,levels=[];
  countries.push({id,name:rec.name||name||id,alias:names.aliases?.[id]??zhName,bounds,levels});
  // Text layout needs the original components, including interiors and holes.
  await page(owner,-1,bounds,bytes);
  for(const step of steps){
   const source={id,bounds,...geometry};
   const {vertices,batches:[batch]}=packCountryBatches([step?displayMesh(source,step):source],undefined,true);
   const {cx,cy,ringMeta,ringFirst,ringCount,quadFirst,nRings}=batch;
   levels.push({bounds:batch.bounds,cx,cy,quad:Array.from(vertices.subarray(quadFirst*2)),nRings});
   // Preserve each original parity range and its culling bounds. Split at
   // range boundaries so no interior diagonal or shared endpoint is lost.
   for(let i=0;i<nRings;){
    const first=i,start=ringFirst[i];
    let stop=start,w=Infinity,s=Infinity,e=-Infinity,n=-Infinity;
    do{
     const j=i*5;
     w=Math.min(w,ringMeta[j]);s=Math.min(s,ringMeta[j+1]);
     e=Math.max(e,ringMeta[j+2]);n=Math.max(n,ringMeta[j+3]);
     stop=ringFirst[i]+ringCount[i++];
    }while(i<nRings&&stop-start<32768&&i-first<256);
    const header=new Uint32Array([i-first,stop-start]);
    const raw=Buffer.concat([header,ringCount.subarray(first,i),ringMeta.subarray(first*5,i*5),vertices.subarray(start*2,stop*2)]
      .map(a=>Buffer.from(a.buffer,a.byteOffset,a.byteLength)));
    await page(owner,step,[w,s,e,n],raw);
   }
  }
 }
 await writer.flush();
}
const index=compiledWriter('display.tiles',join(stage,'index.json'));
await index.append(Buffer.from(JSON.stringify({revision,steps,countries,pages})));
await index.flush();
