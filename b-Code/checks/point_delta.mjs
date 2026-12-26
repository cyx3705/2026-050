// NOMOS-POINT-003. Called by test_point_units.py on its private miniature release.
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {join} from 'node:path';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {compilePaint} from '../storage/publish-points.ts';
import {compilePointEdit} from '../storage/point-delta.ts';

const [core,release]=process.argv.slice(2);
const {build}=createRequire(join(core,'package.json'))('esbuild');
const {outputFiles:[js]}=await build({entryPoints:[join(core,'b-code-图引擎/contracts/point-units.ts')],
 bundle:true,write:false,platform:'node',format:'esm'});
const {selectionIndex}=await import('data:text/javascript;base64,'+Buffer.from(js.contents).toString('base64'));
const index=selectionIndex({openField(key){
 assert.doesNotMatch(key,/units\.bin|边界场|shapes\.bin/);
 const raw=readFileSync(join(release,key));
 return {object:createHash('sha256').update(raw).digest('hex'),size:raw.length,read:()=>raw,close(){}};
}});
const page=index.pointPage(0),anchor=[50,50],other=[150,50];
const before=page.view(0,[]);
const edit={day:0,level:2,point:anchor,from:'A',to:'B'};
const delta=compilePointEdit(page,[],edit);
const view=page.view(0,[delta]);
assert.deepEqual(view.resolve(anchor,1).offsets,before.resolve(anchor,2).offsets);
assert.deepEqual(view.resolve(other,1).offsets,before.resolve(other,2).offsets);
assert.equal(view.polity(anchor),2);
assert.equal(view.polity(other),1);
assert.equal(view.province(anchor),null);
assert.equal(view.province(other),1);
assert.equal(before.polity(anchor),1);
const whole=compilePointEdit(page,[],{...edit,level:1});
assert.deepEqual(page.view(0,[whole]).resolve(other,1).offsets,before.resolve(anchor,1).offsets);

// Local boundary edits can split the county inside an unchanged political period.
const split={...page,directory:Object.create(page.directory)};
const start=delta.start,mid=start+1,end=start+3;
const transfer={...delta,end};
const offset=page.row(anchor);
Object.defineProperty(split.directory,'length',{value:2});
split.directory.offset=i=>i?offset:offset+72;
split.directory.point=()=>anchor;
split.directory.level=()=>2;
split.directory.span=i=>i===offset?{start,end:mid}:{start:mid,end};
assert.deepEqual(compilePaint(split,[],transfer),[{offset,owner:'B'},{offset:offset+72,owner:'B'}]);
split.directory.span=i=>i===offset?{start,end:mid}:{start:mid+1,end};
assert.throws(()=>compilePaint(split,[],transfer),/分期|缺少/);
