/* Fast focused checks: actual grid motion/history, render isolation, replay. */
import fs from 'node:fs';import vm from 'node:vm';import assert from 'node:assert/strict';
import {NomosFrontModel,NomosDecorateFront} from '../b-code-TS前端/dist/frontline-model.js';
import {NomosFrontline} from '../b-code-TS前端/dist/frontline.js';

const data=JSON.parse(fs.readFileSync('b-Data/Frontline/generated/grid-model.json'));
const model=new NomosFrontModel(data),start=performance.now();
model.advance(33);const phi=model.phi.slice(),ages=model.changed.slice(),affected=model.affected.slice(),rings=model.contours();
assert(model.active.some(i=>model.affected[i]),'front must actually transfer territory');
assert(model.active.some(i=>model.affected[i]&&model.time-model.changed[i]>=data.dynamics.stableSeconds),'stable acquired territory');
assert(model.active.some(i=>model.affected[i]&&model.time-model.changed[i]<data.dynamics.stableSeconds),'temporary territory');
assert(rings.length&&rings.every(r=>r.length>3&&r[0][0]===r.at(-1)[0]),'connected contour rings');
const frozen=JSON.stringify(rings),b=data.bounds,cx=(b[0]+b[2])/2,cy=(b[1]+b[3])/2;
const view=p=>({worldPerPixel:p,devicePixelRatio:1,bounds:[cx-400*p,cy-300*p,cx+400*p,cy+300*p]});
const coarse=NomosDecorateFront(rings,data,true,view(1000)),fine=NomosDecorateFront(rings,data,true,view(100));
assert(fine.stats.levels>coarse.stats.levels,'zoom reveals additional octaves');
assert(fine.stats.tailError<=100*.125,'composed shear truncation bound');
assert.deepStrictEqual(NomosDecorateFront(rings,data,true,view(1000)),coarse,'zoom round trip is deterministic');
assert.deepStrictEqual(NomosDecorateFront(rings,data,false,view(100)),rings);
for(const result of [coarse,fine])for(const ring of result){assert.deepStrictEqual(ring[0],ring.at(-1));assert(ring.every(p=>p.every(Number.isFinite)));}
assert.equal(JSON.stringify(rings),frozen,'render must preserve input contours');
assert.strictEqual(NomosDecorateFront(rings,data,true,{...view(1000),strength:0}),rings,'zero strength preserves raw boundaries');
const strong=NomosDecorateFront(rings,data,true,{...view(1000),strength:2});
assert.notDeepStrictEqual(strong,coarse,'amplitude control changes rendering');
const historyMask=Float32Array.from(model.affected,v=>v?-.5:.5),historyCopy=historyMask.slice(),historyRings=model.contours(historyMask);
assert(historyRings.length,'affected territory has vector boundary');
NomosDecorateFront(historyRings,data,true,view(1000));
assert.deepStrictEqual(historyMask,historyCopy,'layer contour extraction is read only');
console.log('PASS adaptive levels, tail bound, closure, deterministic zoom and read-only contours');
assert.deepStrictEqual(model.phi,phi);assert.deepStrictEqual(model.changed,ages);assert.deepStrictEqual(model.affected,affected);
model.advance(31);model.advance(33);assert.deepStrictEqual(model.phi,phi);assert.deepStrictEqual(model.changed,ages);
console.log('PASS motion, configured stabilization classes, closed rings, render isolation, deterministic seek; 33s + replay: '+((performance.now()-start)/1000).toFixed(2)+'s');
model.advance(300);
if(data.campaign.enabled!==false){
 const loser=model.active.filter(i=>data.campaign.winner==='austria'?model.phi[i]>=0:model.phi[i]<0);assert.equal(loser.length,0,'enabled campaign finishes occupation');
}else{
 assert(model.active.some(i=>model.phi[i]<0)&&model.active.some(i=>model.phi[i]>=0),'local campaign retains both factions');
}
console.log('PASS scenario ending; '+((performance.now()-start)/1000).toFixed(2)+'s CPU wall time (not browser FPS)');

// Rendering queue must coalesce obsolete requests without starving playback.
const ui=new NomosFrontline(()=>{}),sent=[],accepted=[];
ui.renderer={postMessage:v=>sent.push(v)};ui.acceptGeometry=v=>accepted.push(v);ui.colorRevision=0;
const colors=n=>({revision:0,time:33+n*.05,versions:{owner:n,affected:1,temporary:n},rings,layers:{affected:historyRings,temporary:historyRings}});
const camera={x:cx,y:cy,scale:1000},state={width:800,height:600};
ui.colors=colors(1);ui.requestRender(camera,state,1);ui.colors=colors(2);ui.requestRender(camera,state,1);ui.colors=colors(3);ui.requestRender(camera,state,1);
assert.equal(sent.length,1,'only one in-flight render');ui.finishRender(sent[0]);assert.equal(sent.length,2);assert.equal(sent[1].versions.owner,3,'only newest pending source dispatched');
ui.colorRevision=1;ui.finishRender(sent[1]);assert.equal(accepted.length,1,'old seek revision discarded');
ui.colors={...colors(4),revision:1};ui.requestRender(camera,state,1);ui.renderViewKey='new-view';ui.finishRender(sent[2]);assert.equal(accepted.length,1,'old view discarded');
console.log('PASS latest-only render queue and stale seek/view rejection');

// Exercise the actual rendering Worker protocol and exact Float64 transport.
const messages=[],wc={console,performance,setTimeout,Float32Array,Float64Array,Uint32Array,Uint8Array,Map,Math,Promise};wc.self=wc;wc.postMessage=v=>messages.push(v);vm.createContext(wc);vm.runInContext(fs.readFileSync('b-code-TS前端/dist/frontline-worker.js','utf8'),wc);
(async()=>{
 await wc.onmessage({data:{type:'init-render',model:data}});
 const request={type:'render',id:1,revision:0,viewKey:'test',time:33,versions:{owner:1,affected:1,temporary:1},groups:{owner:rings,affected:historyRings,temporary:historyRings},enabled:true,view:{...view(1000),strength:2}};
 await wc.onmessage({data:request});const result=messages.at(-1);assert.equal(result.id,1);
 const reference=NomosDecorateFront(rings,data,true,request.view),packed=result.groups.owner;
 let n=0;for(let i=0;i<reference.length;i++){assert.equal(packed.offsets[i],n);for(const point of reference[i]){assert.equal(packed.points[n*2],point[0]);assert.equal(packed.points[n*2+1],point[1]);n++;}}assert.equal(packed.offsets.at(-1),n);
 await wc.onmessage({data:{...request,id:2}});assert.deepStrictEqual(messages.at(-1).groups.owner.points,packed.points,'cached transport still owns usable coordinates');
 console.log('PASS rendering Worker Float64 geometry, closure and cache repeat');
})().catch(e=>{console.error(e);process.exitCode=1;});
for(const file of ['frontline.html','index.html'])for(const block of fs.readFileSync('b-code-TS前端/public/'+file,'utf8').matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/g))if(block[1].trim())new vm.Script(block[1]);
