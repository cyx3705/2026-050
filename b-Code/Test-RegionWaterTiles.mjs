// Use the real water directory codec and the frontend's plain-line geometry reader.
import assert from 'node:assert/strict';
import {open,readFile,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {encodeWaterTiles,decodeWaterTiles} from '../b-code-工作流宿主/contracts/water-field.ts';
import {packWaterTile} from '../b-code-TS前端/src/water-geometry.ts';

const [folder,waterFile,col,row]=process.argv.slice(2);
const water=JSON.parse(await readFile(waterFile,'utf8'));
const overviewStep=water.overviewTiles[0].bounds[2]-water.overviewTiles[0].bounds[0];
const west=Number(col)*overviewStep-180,south=Number(row)*overviewStep-90;
let ranges=0,shared=0;
for(const layer of ['national','perimeter','province','county']){
  const dir=join(folder,layer),index=JSON.parse(await readFile(join(dir,'lines.json'),'utf8'));
  assert.equal(index.version,3);
  const file=join(dir,'tiles.bin');
  await writeFile(file,encodeWaterTiles(structuredClone(index)));
  const bytes=await readFile(file);
  const decoded=decodeWaterTiles(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength));
  assert.deepEqual(decoded.lakeTiles,[]);
  assert.deepEqual(decoded.overviewLakeTiles,[]);
  const fd=await open(join(dir,'lines.bin'),'r');
  let offset=0;
  try{
    for(const name of ['tiles','overviewTiles']){
      const waterByBounds=new Map(water[name].map(t=>[t.bounds.join(','),t]));
      const step=water[name][0].bounds[2]-water[name][0].bounds[0];
      const seen=new Set();
      assert.equal(decoded[name].length,index[name].length);
      for(const [i,t] of decoded[name].entries()){
        const original=index[name][i],key=t.bounds.join(',');
        for(const field of ['count','offset','bounds','origin','mercatorBounds'])assert.deepEqual(t[field],original[field]);
        const [w,s,e,n]=t.bounds;
        assert.ok(!seen.has(key));seen.add(key);
        assert.deepEqual([e-w,n-s,(w+180)%step,(s+90)%step],[step,step,0,0]);
        assert.ok(w>=west && e<=west+overviewStep && s>=south && n<=south+overviewStep);
        const waterTile=waterByBounds.get(key);
        if(waterTile){assert.deepEqual(t.origin,waterTile.origin);shared++;}
        assert.equal(t.offset,offset);
        const data=Buffer.alloc(t.count*24);
        let read=0;
        while(read<data.length){
          const r=await fd.read(data,read,data.length-read,offset*24+read);
          assert.ok(r.bytesRead>0);read+=r.bytesRead;
        }
        const values=new Float32Array(data.buffer,data.byteOffset,t.count*6);
        const packed=packWaterTile(values,null,t.count,false,t.origin,t.bounds);
        assert.equal(packed.rows.length,t.count*8);
        for(let j=0;j<t.count;j++){
          for(let k=0;k<4;k++)assert.equal(packed.rows[j*8+k],values[j*6+k]);
        }
        offset+=t.count;ranges++;
      }
    }
    assert.equal((await fd.stat()).size,offset*24);
  }finally{await fd.close();}
}
console.log(`Verified ${ranges} ranges with the water reader; ${shared} bounds and origins matched live water tiles.`);
