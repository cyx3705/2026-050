// NOMOS-POINT-004. Explicit 050 offline publication. Never called from a
// rendering, picking or draft-save path. Only the installed catalog can be targeted.
import {spawn} from 'node:child_process';
import {resolve} from 'node:path';
import type {PointPage,PointDelta,PointPaint,PointRelease} from '../../../2026-052-NomosCore/b-code-图引擎/contracts/point-units.js';

export function compilePaint(page:PointPage,prior:readonly PointDelta[],edit:PointDelta){
 const before=page.view(edit.start,prior);
 const paint:PointPaint[]=[];
 for(const group of edit.groups){
  const owner=page.name(group.owner);
  if(!owner)throw Error('接收政权不存在');
  for(const point of group.members){
   if(before.group(point)?.owner===group.owner)continue;
   const offset=page.row(point);
   if(offset!==undefined)paint.push({offset,owner});
  }
 }
 return paint;
}

export function pointCandidate(page:PointPage,base:string,previous:{object:string;data:PointRelease}|undefined,
                               revision:string,edits:PointDelta[]){
 const prior:PointDelta[]=[...previous?.data.periods.find(p=>p.start===page.start)?.edits??[]];
 if(!edits.length)throw Error('没有待发布的归属修改');
 const changes=edits.map(edit=>{
  const paint=compilePaint(page,prior,edit);
  prior.push(edit);
  return {...edit,paint};
 });
 // Check every affected time slice, including the return to a later edit.
 const cuts=new Set(prior.flatMap(d=>[d.start,d.end]));
 for(const day of cuts)if(day<page.end&&edits.some(e=>e.start<=day&&day<e.end))page.view(day,prior);
 return {base,previous:previous?.object??null,start:page.start,revision,edits:changes};
}

export function publishPoints(project:string,data:string,request:ReturnType<typeof pointCandidate>){
 return new Promise<string>((ok,fail)=>{
  const child=spawn('python',['-B','-X','utf8','b-Code','storage.publish_point_delta','--activate'],{
   cwd:resolve(project),windowsHide:true,env:{...process.env,NOMOS_DATA_DIR:data},stdio:'pipe'});
  let result='',error='';
  child.stdout.setEncoding('utf8').on('data',s=>result+=s);
  child.stderr.setEncoding('utf8').on('data',s=>error+=s);
  child.on('error',fail);
  child.stdin.on('error',fail);
  child.on('close',code=>{
   if(code!==0)return fail(Error('050 增量发布失败 · '+error.trim().split('\n').at(-1)));
   try{
    const report=JSON.parse(result.trim().split('\n').at(-1)!);
    if(!report.activated||!/^[0-9a-f]{64}$/.test(report.object))throw Error('缺少发布凭据');
    ok(report.object);
   }catch(e){fail(e);}
  });
  child.stdin.end(JSON.stringify(request));
 });
}
