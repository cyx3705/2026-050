// Offline only. The pack reader sends verified blocks in their original order.
// Keep the existing geometry builder and binary contract shared with 052.
import {readSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {pathToFileURL} from 'node:url';
import {join} from 'node:path';

const [core,source,key,output]=process.argv.slice(2);
const engine=join(core,'b-code-图引擎');
const {buildExteriorIndex}=await import(pathToFileURL(join(engine,'shared/coast-index.ts')));
const {coastHeaderBytes,readCoastHeader}=await import(pathToFileURL(join(engine,'contracts/coast-index.ts')));
const length=Number(source);
if(!Number.isSafeInteger(length)||length<4||!/^[a-f0-9]{64}$/.test(key))throw Error('Invalid exterior identity');
const bytes=Buffer.allocUnsafe(length);
for(let pos=0;pos<length;){
 const n=readSync(0,bytes,pos,length-pos,null);
 if(!n)throw Error('Truncated exterior');
 pos+=n;
}
if(createHash('sha256').update(bytes).digest('hex')!==key)throw Error('Exterior digest mismatch');
const {nodes,segments,...meta}=buildExteriorIndex(new DataView(bytes.buffer,bytes.byteOffset,length));
const header=Buffer.alloc(coastHeaderBytes);
const json=Buffer.from(JSON.stringify({format:1,key,...meta}));
if(json.length>=header.length)throw Error('Coast index header overflow');
header.set(json);
readCoastHeader(header,header.length+nodes.byteLength+segments.byteLength);
const {compiledWriter}=await import(pathToFileURL(join(core,'b-缓存库/index.mjs')));
const writer=compiledWriter('display.tiles',output);
for(const part of [header,nodes,segments])await writer.append(part);
await writer.flush();
