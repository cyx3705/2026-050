// NOMOS-POINT-004. Explicit 050 offline publication. Never called from a
// rendering, picking or draft-save path. Only the installed catalog can be targeted.
import {spawn} from 'node:child_process';
import {resolve} from 'node:path';
import type {PointPage,PointDelta,PointPaint,PointRelease} from '../../../2026-052-NomosCore/b-code-图引擎/contracts/point-units.js';

export function compilePaint(page:PointPage,prior:readonly PointDelta[],edit:PointDelta){
 const before=page.view(edit.start,prior);
 const paint:PointPaint[]=[];
 const spans=new Map<string,string>();
 for(const group of edit.groups){
  const owner=page.name(group.owner);
  if(!owner)throw Error('接收政权不存在');
  for(const point of group.members){
   if(before.group(point)?.owner===group.owner)continue;
   const offset=page.row(point);
   if(offset===undefined)continue;
   const {start,end}=page.directory.span(offset);
   if(start<=edit.start&&edit.end<=end)paint.push({offset,owner});
   else spans.set(String(point),owner);
  }
 }
 // A local boundary change can split one witness into several dated rows.
 if(spans.size){
  const directory=page.directory;
  const rows=new Map<string,{start:number;end:number;offset:number}[]>();
  for(let i=0;i<directory.length;i++){
   const offset=directory.offset(i);
   if(directory.level(offset)!==2)continue;
   const {start,end}=directory.span(offset);
   if(start>=edit.end||end<=edit.start)continue;
   const key=String(directory.point(offset));
   if(!spans.has(key))continue;
   if(!rows.has(key))rows.set(key,[]);
   rows.get(key)!.push({start,end,offset});
  }
  for(const [key,owner] of spans){
   let day=edit.start;
   for(const {start,end,offset} of (rows.get(key)??[]).sort((a,b)=>a.start-b.start)){
    if(Math.max(edit.start,start)!==day)throw Error('县轮廓分期冲突');
    paint.push({offset,owner});day=Math.min(end,edit.end);
   }
   if(day!==edit.end)throw Error('修改期间缺少县轮廓');
  }
 }
 return paint;
}

export function pointCandidate(pageAt:(day:number)=>PointPage,day:number,base:string,previous:{object:string;data:PointRelease}|undefined,
                               revision:string,edits:PointDelta[]){
 const page=pageAt(day);
 const prior:PointDelta[]=[...previous?.data.periods.find(p=>p.start===page.start)?.edits??[]];
 if(!edits.length)throw Error('没有待发布的归属修改');
 const changes=edits.map(edit=>{
  const source=pageAt(edit.start);
  if(source.start!==page.start||edit.end>page.end)throw Error('归属草稿跨越政权分期');
  const paint=compilePaint(source,prior,edit);
  prior.push(edit);
  return {...edit,paint};
 });
 // Check every affected time slice, including the return to a later edit.
 const cuts=new Set(prior.flatMap(d=>[d.start,d.end]));
 for(const day of cuts)if(day<page.end&&edits.some(e=>e.start<=day&&day<e.end))pageAt(day).view(day,prior);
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
