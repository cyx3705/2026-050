// NOMOS-MAP-LABEL-004. Fit complete source shapes once, independently of the viewport.
import {openSync,readSync,closeSync,readFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
import {resolve} from 'node:path';

const input=JSON.parse(readFileSync(0,'utf8'));
const {composition,objects,province,polity,histories,metrics}=input;
const load=path=>import(pathToFileURL(resolve(input.core,path)).href);
const {resolveRelations,provinceTimeline}=await load('b-算子库/06-拓扑算子/relations.ts');
const {polityName,polityBox,provinceShape,footprintArea,parentOf}=
  await load('../2026-051-NomosModules/b-code-共享组件/map/label-geometry.ts');
const {select}=resolveRelations(composition,()=>JSON.stringify(polity),key=>objects[key]);
const date=day=>new Date(day*86400000).toISOString().slice(0,10);
const provinces=new Map();
function add(label){
  const [,,,en,zh]=label;
  const key=JSON.stringify(label);
  provinces.set(key,{key,label,names:['en'+en,'zh'+(zh||en)]});
}
province.labels.forEach(add);
for(const [file,source] of Object.entries(histories)){
  const timeline=provinceTimeline(source,province.history[file]);
  for(const row of [...timeline.records,...timeline.administrations??[]])add(row.label);
}
const countries=new Map(),periods=[];
for(const period of composition.periods){
  const day=date(period.start),ids=[];
  for(const {rec} of select(day)){
    const meta=polity.polities[rec.polityIndex],id=meta.id;
    const name=rec.name||meta.name||id;
    const names=['en','zh'].map(lang=>{
      const s=polityName({id,name},{[id]:meta.zhName},lang,polity);
      return s?lang+s:null;
    });
    const key=JSON.stringify([id,rec.byteOffset,names]);
    if(!countries.has(key))countries.set(key,{index:countries.size,id,rec,names});
    ids.push(countries.get(key).index);
  }
  periods.push([day,ids]);
}
if(process.argv[2]==='names'){
  const keys=new Set([...provinces.values(),...countries.values()].flatMap(v=>v.names).filter(Boolean));
  process.stdout.write(JSON.stringify([...keys]));
}else{
  const fd=openSync(input.shapes,'r');
  function unpack({byteOffset,byteLength,bounds},id){
    const buf=Buffer.allocUnsafeSlow(byteLength);
    if(readSync(fd,buf,0,byteLength,byteOffset)!==byteLength)throw Error('Truncated geometry');
    const parts=buf.readUInt32LE(32),head=36+parts*24;
    const components=Array.from({length:parts},(_,i)=>{
      const p=36+i*24;
      return {bounds:[0,4,8,12].map(j=>buf.readFloatLE(p+j)),first:buf.readUInt32LE(p+16),count:buf.readUInt32LE(p+20)};
    });
    const n=buf.readUInt32LE(head),counts=new Uint32Array(buf.buffer,buf.byteOffset+head+8,n);
    let total=0;
    const starts=counts.map(count=>{const k=total;total+=count;return k;});
    if(head+8+4*n+total*8!==byteLength)throw Error('Invalid shape '+id);
    const pts=new Float32Array(buf.buffer,buf.byteOffset+head+8+4*n,total*2);
    return {id,name:id,bounds,components,_binRingStarts:starts,_binRingCounts:counts,_binPts:pts};
  }
  function table(){
    const keys=[],index=new Map(),rows=[];
    function fit(shape,names){
      return names.map(key=>{
        if(!key)return null;
        const [w,h]=metrics[key];
        const box=polityBox(shape,w/h);
        if(!box)throw Error('No placement for '+key+' '+JSON.stringify(shape.bounds));
        if(!index.has(key)){index.set(key,keys.length);keys.push(key);}
        return [index.get(key),box];
      });
    }
    return {keys,rows,fit};
  }
  const local=table(),national=table();
  for(const {key,label,names} of provinces.values()){
    const shape=provinceShape(label);
    local.rows.push([key,footprintArea(shape),...local.fit(shape,names)]);
  }
  // Compute anchor membership once per unique shape. Periods are in paint order.
  const shapes=new Map(),children=[];
  for(const {id,rec,names} of countries.values()){
    let entry=shapes.get(rec.byteOffset);
    if(!entry){
      const shape=unpack(rec,id),owner=[shape],owned=[[],[]];
      const [w,s,e,n]=shape.bounds;
      for(let i=0;i<local.rows.length;i++)for(let lang=0;lang<2;lang++){
        const box=local.rows[i][lang+2][1];
        if(box.x>=w&&box.y>=s&&box.x<=e&&box.y<=n&&parentOf(owner,box))owned[lang].push(i);
      }
      entry={shape,owned};
      shapes.set(rec.byteOffset,entry);
    }
    national.rows.push([id,rec.area,...national.fit(entry.shape,names)]);
    children.push(entry.owned);
  }
  closeSync(fd);
  process.stdout.write(JSON.stringify([local,{...national,periods,children}]));
}
