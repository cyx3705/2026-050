import test from 'node:test';
import assert from 'node:assert/strict';
import {buildExteriorIndex} from '../storage/coast-index.ts';

test('DATA-080 keeps consecutive vertices and separates small island chains',async()=>{
  const points=[[10000,30000],[10001,30000],[10002,30000],[10002,30002],[10000,30000]];
  const bytes=new DataView(new ArrayBuffer(4+2*(4+points.length*16)));
  bytes.setUint32(0,2,true);
  let cursor=4;
  for(const dx of [0,10]){
    bytes.setUint32(cursor,points.length,true);cursor+=4;
    for(const [x,y] of points){
      bytes.setFloat64(cursor,x+dx,true);bytes.setFloat64(cursor+8,y,true);cursor+=16;
    }
  }
  const {nodes,segments,metrics}=buildExteriorIndex(bytes);
  assert.equal(metrics.sourceEdges,8);
  assert.equal(metrics.indexedEdges,8);
  const slot=(512*1024+512)*4;
  assert.equal(nodes[slot+1]&0x7fffffff,11);
  const start=nodes[slot]*2;
  assert.ok(segments[start]<segments[start+2]&&segments[start+2]<segments[start+4]);
  assert.ok(segments[start+10]<-1e25);
});
