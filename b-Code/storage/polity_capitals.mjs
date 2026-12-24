// Resolve source appointments against the same dated territorial composition as map ink.
import {openSync,closeSync,readFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
import {resolve} from 'node:path';
import {unpack} from './polity_shapes.mjs';

const {composition,core,polity,rows,shapes,objects}=JSON.parse(readFileSync(0,'utf8'));
const load=path=>import(pathToFileURL(resolve(core,path)).href);
const {resolveRelations}=await load('b-算子库/06-拓扑算子/relations.ts');
const {parentOf}=await load('../2026-051-NomosModules/b-code-共享组件/map/label-geometry.ts');
const {select}=resolveRelations(composition,()=>JSON.stringify(polity),key=>objects[key]);
const date=day=>new Date(day*86400000).toISOString().slice(0,10);
// Some pins sit offshore, or in a different state during an occupation.
// Keep these explicit corrections with the import, never in the renderer.
const codes=new Map(Object.entries({'Abu Dhabi':'ARE',Nassau:'BHS',Moroni:'COM',Kingstown:'VCT',
 "Saint John's":'ATG',Tarawa:'KIR',Majuro:'MHL',Funafuti:'TUV',Durres:'ALB',Riyadh:'SAU'}));
const fd=openSync(shapes,'r'),seen=new Map(),records=[],last=new Map();
try{
 for(const period of composition.periods){
  const a=date(period.start),b=date(period.end);
  const active=rows.filter(r=>r.start<b&&r.until>a);
  if(!active.length)continue;
  const countries=select(a).reverse();
  for(const r of active){
   let owner=r.owner??polity.codes[codes.get(r.name)];
   if(r.name==='Monaco')owner='Monaco';
   if(r.name==='Paris'&&a>='1915'&&a<'1919')owner='French Third Republic';
   if(r.name==='Belgrade'&&a>='1900'&&a<'1916')owner='Serbia';
   if(!owner)for(const {rec} of countries){
    const [w,s,e,n]=rec.bounds;
    if(r.x<w||r.y<s||r.x>e||r.y>n)continue;
    let shape=seen.get(rec.byteOffset);
    if(!shape)seen.set(rec.byteOffset,shape=[unpack(fd,rec,'inside')]);
    if(parentOf(shape,r)){owner=polity.polities[rec.polityIndex].id;break;}
   }
   // A missing historical extent is not evidence of affiliation to a
   // present-day state. Preserve the original seat and its time interval.
   owner??=null;
   const start=r.start>a?r.start:a,until=r.until<b?r.until:b;
   const prior=last.get(r.city);
   if(prior&&prior.owner===owner&&prior.until===start){prior.until=until;continue;}
   const row={city:r.city,name:r.name,start,until,owner};
   records.push(row);
   last.set(r.city,row);
  }
 }
}finally{closeSync(fd);}
process.stdout.write(JSON.stringify(records));
