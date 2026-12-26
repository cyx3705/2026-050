// Read verified catalog blocks from compile_display, including uncommitted candidates.
import {createRequire} from 'node:module';
import {resolve,join} from 'node:path';
import {readSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {gzipSync,inflateSync} from 'node:zlib';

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
const {composition,points,inputs,world,levels:grades,previous,dirty}=JSON.parse(read(read(4).readUInt32LE()));
const {names,select}=resolveRelations(composition,()=>points,path=>inputs[path]);
const active=select('2000-01-01').filter(({rec})=>rec.byteLength>0);
const update=new Set(dirty);
const inherited=new Map(),knownPages=new Map();
if(previous)for(const [i,page] of previous.pages.entries()){
 if(!inherited.has(page.owner))inherited.set(page.owner,[]);
 const ref={source:previous.revision,ordinal:i,...page};
 inherited.get(page.owner).push(ref);
 knownPages.set(JSON.stringify([page.owner,page.step,page.grade,page.palette,page.hash]),ref);
}
process.stdout.write(JSON.stringify(active.filter(({rec})=>!previous||update.has(names.polities[rec.polityIndex].id)).map(({rec})=>[rec.byteOffset,rec.byteLength,names.polities[rec.polityIndex].id]))+'\n');
const pages=[],countries=[],steps=[0,...polityGrids];
let offset=0;
const {compiledWriter}=createRequire(resolve(core,'package.json'))('@nomos/core/cache');
const writer=compiledWriter('display.tiles',join(stage,'pages.bin'));
async function page(owner,step,bounds,bytes,grade,palette){
 const data=gzipSync(bytes,{level:1});
 const hash=createHash('sha256').update(data).digest('hex');
 const prior=knownPages.get(JSON.stringify([owner,step,grade,palette,hash]));
 if(prior){pages.push(prior);return;}
 await writer.append(data);
 pages.push({owner,step,bounds,grade,palette,offset,size:data.length,bytes:bytes.length,hash});
 offset+=data.length;
}
{
 for(const {rec} of active){
  if(previous){
   const index=countries.length;
   const item=previous.countries[index];
   if(item.id!==names.polities[rec.polityIndex].id)throw Error('Country order changed');
   if(!update.has(item.id)){
    countries.push(item);
    pages.push(...inherited.get(index));
    continue;
   }
  }
  const bytes=read(rec.byteLength),bounds=Array.from(new Float64Array(bytes.buffer,0,4));
  const {geometry,end}=decodeCountryShape(bytes.buffer,32);
  if(end!==bytes.length)throw Error('Invalid polity record');
  const {id,name,zhName}=names.polities[rec.polityIndex];
  const owner=countries.length,levels=[];
  countries.push({id,name:rec.name||name||id,alias:names.aliases?.[id]??zhName,bounds,levels});
  // Text layout needs the original components, including interiors and holes.
  if(previous)pages.push(inherited.get(owner).find(p=>p.step===-1));
  else await page(owner,-1,bounds,bytes);
  const groups=new Map();
  const record=world[id];
  if(record){
   const block=read(record.size);
   if(createHash('sha256').update(block).digest('hex')!==record.hash)throw Error('Invalid ownership block');
   const raw=inflateSync(block);
   const rings=raw.readUInt32LE(0),m=raw.readUInt32LE(4),k=raw.readUInt32LE(8);
   const extra=12+8*rings,delta=extra+8*k,base=geometry._binPts,n=base.length/2;
   if(raw.length!==delta+4*m)throw Error('Invalid ownership index');
   let at=0,j=0;
   for(let i=0;i<rings;i++){
    const grade=grades[raw.readUInt32LE(12+4*i)],size=raw.readUInt32LE(12+4*(rings+i));
    if(!grade||size<3)throw Error('Missing ring grade');
    if(!groups.has(grade))groups.set(grade,{counts:[],pieces:[],floats:0});
    const group=groups.get(grade),pts=new Float32Array(size*2);
    for(let p=0;p<size;p++){
     j+=raw.readInt32LE(delta+4*at++);
     if(j<0||j>=n+k)throw Error('Invalid shared edge endpoint');
     pts[p*2]=j<n?base[j*2]:raw.readFloatLE(extra+8*(j-n));
     pts[p*2+1]=j<n?base[j*2+1]:raw.readFloatLE(extra+8*(j-n)+4);
    }
    group.counts.push(size);group.pieces.push(pts);group.floats+=2*size;
   }
   if(at!==m)throw Error('Unbound ownership rings');
  }
  const sources=[];
  for(const [grade,group] of groups){
   const pts=new Float32Array(group.floats);
   let offset=0;
   for(const piece of group.pieces){pts.set(piece,offset);offset+=piece.length;}
   sources.push({grade,source:{id,bounds,_binPts:pts,_binRingCounts:Uint32Array.from(group.counts)}});
  }
  groups.clear();
  if(!record)sources.push({source:{id,bounds,...geometry}});
  if(!sources.length)throw Error('Empty owner '+id);
  for(const step of steps){
   let entry;
   for(const {source,grade} of sources){
   const {vertices,batches:[batch]}=packCountryBatches([step?displayMesh(source,step):source],undefined,true);
   const {cx,cy,ringMeta,ringFirst,ringCount,quadFirst,nRings}=batch;
   entry??={bounds:batch.bounds,cx,cy,quad:Array.from(vertices.subarray(quadFirst*2)),nRings:0};
   if(entry.cx!==cx||entry.cy!==cy)throw Error('Inconsistent owner origin');
   entry.nRings+=nRings;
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
    await page(owner,step,[w,s,e,n],raw,grade,record?.palette);
   }
   }
   levels.push(entry);
  }
 }
 await writer.flush();
}
const index=compiledWriter('display.tiles',join(stage,'index.json'));
await index.append(Buffer.from(JSON.stringify({revision,steps,countries,pages})));
await index.flush();
