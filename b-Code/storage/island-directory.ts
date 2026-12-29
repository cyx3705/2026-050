type Bounds = [number,number,number,number];
type Index = new (boxes: Bounds[]) => {query(box: Bounds): Iterable<number>};


interface Ring {
 start:number;
 end:number;
 bounds:Bounds;
 mainland:boolean;
 bands?:Map<number,number[]>;
}

// The coastline stream includes inland water and has mixed winding. Determine
// nesting from the actual shoreline, independently of the date or painted owner.
export function islandDirectory(buffer:ArrayBuffer, EARTH_R:number, BoundsIndex:Index){
 const data=new DataView(buffer);
 const coord=(offset:number)=>data.getFloat64(offset,true);
 const rings:Ring[]=[];
 const band=(y:number)=>Math.floor(y/32000);
 let offset=4;
 const count=data.getUint32(0,true);
 for(let r=0;r<count;r++){
  const n=data.getUint32(offset,true),start=offset+4,end=start+n*16;
  offset=end;
  if(n<4||coord(start)!==coord(end-16)||coord(start+8)!==coord(end-8))continue;
  let w=Infinity,s=Infinity,e=-Infinity,h=-Infinity;
  let area=0,prevX=coord(start),prevSin=Math.tanh(coord(start+8)/EARTH_R);
  const bands=n>1024?new Map<number,number[]>():undefined;
  for(let i=start;i<end;i+=16){
   const x=coord(i),y=coord(i+8);
   w=Math.min(w,x);e=Math.max(e,x);s=Math.min(s,y);h=Math.max(h,y);
   const sin=Math.tanh(y/EARTH_R);
   area+=(x-prevX)*(sin+prevSin);
   prevX=x;prevSin=sin;
   if(bands&&i>start){
    const a=band(coord(i-8)),b=band(y);
    for(let k=Math.min(a,b);k<=Math.max(a,b);k++){
     const edges=bands.get(k);
     if(edges)edges.push(i);
     else bands.set(k,[i]);
    }
   }
  }
  // Spherical area separates Greenland from Australia even on a polar view.
  rings.push({start,end,bounds:[w,s,e,h],bands,mainland:Math.abs(area)*EARTH_R/2>3e12});
 }
 const index=new BoundsIndex(rings.map(r=>r.bounds));
 function contains(r:Ring,x:number,y:number){
  let inside=false;
  const cross=(i:number)=>{
   const a=coord(i-8),b=coord(i+8);
   if((a>y)!==(b>y)&&x<coord(i-16)+(y-a)*(coord(i)-coord(i-16))/(b-a))inside=!inside;
  };
  if(r.bands)r.bands.get(band(y))?.forEach(cross);
  else for(let i=r.start+16;i<r.end;i+=16)cross(i);
  return inside;
 }
 const selected=new Map<Ring,[number,number][]>();
 const holes:[Ring,Ring][]=[];
  for(const ring of rings){
   if(ring.mainland||ring.bounds[1]<-20100000||ring.bounds[3]>20100000)continue;
   const x=coord(ring.start),y=coord(ring.start+8);
   let depth=0,parent:Ring|undefined,span=Infinity;
   for(const j of index.query([x,y,x,y])){
    const outer=rings[j];
    if(outer===ring||!contains(outer,x,y))continue;
    depth++;
    const [w,s,e,n]=outer.bounds;
    if((e-w)*(n-s)<span){parent=outer;span=(e-w)*(n-s);}
   }
   if(depth%2===0)selected.set(ring,[[ring.start,ring.end-ring.start]]);
   else if(parent)holes.push([parent,ring]);
  }
  for(const [outer,hole] of holes)selected.get(outer)?.push([hole.start,hole.end-hole.start]);
 return [...selected].map(([{bounds},rings])=>{
  // Exact outer-ring vertices are cheap rejection tests on a tilted globe.
  // Never infer visibility from a bounding-box corner outside the island.
  const [start,len]=rings[0],sample:number[]=[];
  const count=len>65536?8:1;
  for(let j=0;j<count;j++){
   const pos=start+16*Math.floor(j*(len/16-1)/count);
   sample.push(coord(pos),coord(pos+8));
  }
  return {bounds,rings,sample};
 });
}
