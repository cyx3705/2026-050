// NOMOS-POINT-003. Pure candidate compiler, bundled into the local editor.
// No field writes, geometry generation, Python runtime or cache dependency.
import type {PointPage,PointGroup,PointDelta,PointChange} from '../../../2026-052-NomosCore/b-code-图引擎/contracts/point-units.js';

type Point=[number,number];
export type PointEdit={
 day:number;until?:number;level:1|2;point:Point;from:string;to:string;
 // Optional destination county witness for an explicit province reassignment.
 into?:Point;
};
const same=(a:Point,b:Point)=>a[0]===b[0]&&a[1]===b[1];
function witness(p:Point){
 if(!Array.isArray(p)||p.length!==2||!p.every(Number.isFinite))throw Error('需要正式地块内点');
 return p;
}

export function compilePointEdit(page:PointPage,prior:readonly PointDelta[],edit:PointEdit):PointDelta{
 const {day,level,point,into}=edit;
 const view=page.view(day,prior);
 const source=view.group(witness(point)),owner=page.id(edit.to);
 if(!source||page.row(point)===undefined||page.name(source.owner)!==edit.from)
  throw Error('地块或来源政权已变化，请重新选取');
 if(!owner||level!==1&&level!==2)throw Error('目标政权或地块层级无效');
 if(into===undefined&&owner===source.owner)throw Error('该地块已属于接收政权');
 const old=[source],groups:PointGroup[]=[];
 if(into!==undefined){
  const target=view.group(witness(into));
  if(level!==2||!target||target===source||target.group===null||page.row(into)===undefined||target.owner!==owner)
   throw Error('需要接收政权下另一现有省份的县点');
  old.push(target);
  groups.push({...target,members:[...target.members,point]});
 }else if(level===1||source.members.length===1){
  groups.push({...source,owner});
 }else{
  // An isolated county uses its own polity point. Never invent a province ID.
  groups.push({parent:point,group:null,owner,members:[point]});
 }
 if(level===2&&(into!==undefined||source.members.length>1)){
  const members=source.members.filter(p=>!same(p,point));
  if(members.length){
   // Prefer another visible witness when the old anchor is being ceded.
   const parent=same(point,source.parent)?members.find(p=>page.row(p)!==undefined)??members[0]:source.parent;
   groups.push({...source,parent,members});
  }
 }
 const affected=new Set(old.flatMap(g=>g.members.map(String)));
 // A pre-existing, later edit to this family takes priority. An unrelated
 // edit elsewhere on the map must not truncate this one.
 let limit=Math.min(...old.map(group=>page.until(group)));
 for(const d of prior){
  if(d.end<=day||!d.remove.some(p=>affected.has(String(p)))&&
     !d.groups.some(g=>g.members.some(p=>affected.has(String(p)))))continue;
  limit=Math.min(limit,d.start>day?d.start:d.end);
 }
 const end=edit.until??limit;
 if(!Number.isInteger(end)||end<=day||end>limit)throw Error('截止日跨越地块变更或当前分期');
 const province:PointChange[]=[],polity:PointChange[]=[];
 for(const row of groups){
  for(const p of row.members){
   const group=view.province(p),before=view.polity(p),after=same(p,row.parent)?row.owner:null;
   if(group===undefined)throw Error('省份归属点缺失');
   if(group!==row.group)province.push({point:p,before:group,after:row.group});
   if(before!==after)polity.push({point:p,before,after});
  }
 }
 if(!province.length&&!polity.length)throw Error('归属点没有变化');
 return {start:day,end,province,polity,remove:old.map(g=>g.parent),groups};
}
