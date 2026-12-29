// DATA-080. A spatial index over every original directed edge. Byte offsets
// into the ring stream survive subdivision. Only consecutive endpoints in
// the same leaf share a texel. No tolerance or island-size threshold.
export function buildExteriorIndex(data:DataView) {
  const n=1024, world=Math.PI*6378137, polar=6378137*Math.asinh(Math.tan(89.999*Math.PI/180));
  const bounds=[-world,-polar,world,polar], step=[2*world/n,2*polar/n], anchor=[.371,.613];
  const [sx,sy]=step, halo=1/16, ringCount=data.getUint32(0,true);
  const edgeCount=(data.byteLength-4-20*ringCount)/16;
  if(!Number.isSafeInteger(edgeCount)||edgeCount<1)throw Error('Invalid exterior length');
  const heads=new Uint32Array(n*n), rows=Array.from({length:n},()=>[] as number[]);
  let refs=new Uint32Array(2*Math.ceil(edgeCount*1.5)),cursor=2, offset=4;
  const read=(at:number)=>data.getFloat64(at,true);
  for(let r=0;r<ringCount;r++) {
    const length=data.getUint32(offset,true);offset+=4;
    if(length<4||offset+length*16>data.byteLength)throw Error('Invalid outer ring');
    let x=read(offset),y=read(offset+8);
    for(let i=1;i<length;i++){
      const u=read(offset+16),v=read(offset+24);
      const x0=(Math.min(x,u)+world)/sx,x1=(Math.max(x,u)+world)/sx;
      const y0=(Math.min(y,v)+polar)/sy,y1=(Math.max(y,v)+polar)/sy;
      if(y!==v)for(let k=Math.max(0,Math.ceil(y0-anchor[1]));k<=Math.min(n-1,Math.floor(y1-anchor[1]));k++){
        const py=(k+anchor[1])*sy-polar;
        if((y>py)!==(v>py))rows[k].push(x+(py-y)*(u-x)/(v-y));
      }
      const right=Math.min(n-1,Math.floor(x1+halo)), top=Math.min(n-1,Math.floor(y1+halo));
      for(let k=Math.max(0,Math.floor(y0-halo));k<=top;k++)for(let j=Math.max(0,Math.floor(x0-halo));j<=right;j++){
        if(cursor===refs.length){
          const more=new Uint32Array(cursor+Math.max(4096,cursor>>1)*2);
          more.set(refs);refs=more;
        }
        const cell=k*n+j;
        refs[cursor]=offset;refs[cursor+1]=heads[cell];heads[cell]=cursor;cursor+=2;
      }
      x=u;y=v;offset+=16;
    }
    offset+=16;
  }
  if(offset!==data.byteLength)throw Error('Invalid outer ring stream');
  // XY pairs in local leaf coordinates preserve float precision. A finite
  // out-of-range marker separates non-contiguous chains (no artificial links).
  const width=8192, size=1024;
  let nodes=new Uint32Array(n*n*4),segments=new Float32Array(Math.ceil(edgeCount*3.4/4)*4);
  let next=n*n,used=0,maxCellEdges=0,maxLeafEdges=0,maxDepth=0,indexedEdges=0;
  function build(index:number,ids:number[],x:number,y:number,w:number,h:number,inside:boolean,depth:number){
    const ax=x+anchor[0]*w,ay=y+anchor[1]*h;
    const addr=index*4;
    if(ids.length>64&&depth<12){
      const child=next;next+=4;
      if(next*4>nodes.length){
        const more=new Uint32Array(nodes.length*2);
        more.set(nodes);nodes=more;
      }
      nodes[addr+2]=child;
      for(let q=0;q<4;q++){
        const xx=x+(q%2)*w*.5,yy=y+Math.floor(q/2)*h*.5;
        const px=xx+anchor[0]*w*.5-ax,py=yy+anchor[1]*h*.5-ay;
        let side=inside;
        const selected:number[]=[];
        for(const id of ids){
          const a=read(id),b=read(id+8),c=read(id+16),d=read(id+24);
          const l=px*(b-ay)-py*(a-ax),r=px*(d-ay)-py*(c-ax);
          if((l>0)!==(r>0)){
            const t=((a-ax)*(d-ay)-(b-ay)*(c-ax))/(r-l);
            if(t>0&&t<=1)side=!side;
          }
          if(Math.max(a,c)>=xx-w*halo*.5&&Math.min(a,c)<=xx+w*(1+halo)*.5&&
             Math.max(b,d)>=yy-h*halo*.5&&Math.min(b,d)<=yy+h*(1+halo)*.5)selected.push(id);
        }
        build(child+q,selected,xx,yy,w*.5,h*.5,side,depth+1);
      }
      return;
    }
    maxDepth=Math.max(maxDepth,depth);maxLeafEdges=Math.max(maxLeafEdges,ids.length);
    indexedEdges+=ids.length;
    const start=used;
    if(used+6*ids.length>segments.length){
      const more=new Float32Array(Math.max(used+6*ids.length,Math.ceil(segments.length*1.2)));
      more.set(segments);segments=more;
    }
    let last=-1;
    for(const id of ids){
      if(last!==id){
        if(last>=0){segments[used++]=-1e30;segments[used++]=0;}
        segments[used++]=(read(id)-ax)/w;segments[used++]=(read(id+8)-ay)/h;
      }
      segments[used++]=(read(id+16)-ax)/w;segments[used++]=(read(id+24)-ay)/h;
      last=id+16;
    }
    nodes[addr]=start/2;
    nodes[addr+1]=((used-start)/2)|(inside?0x80000000:0);
    nodes[addr+3]=0x80000000;
  }
  for(let y=0;y<n;y++){
    const row=rows[y].sort((a,b)=>a-b);
    let k=0;
    for(let x=0;x<n;x++){
      while(k<row.length&&row[k]<(x+anchor[0])*sx-world)k++;
      const id=y*n+x,ids:number[]=[];
      for(let i=heads[id];i;i=refs[i+1])ids.push(refs[i]);
      maxCellEdges=Math.max(maxCellEdges,ids.length);
      build(id,ids.reverse(),x*sx-world,y*sy-polar,sx,sy,!!(k&1),0);
    }
  }
  const nodeHeight=Math.ceil(next/size),height=Math.ceil(used/(width*4));
  const packed=new Float32Array(width*height*4);
  packed.set(segments.subarray(0,used));
  nodes=nodes.slice(0,size*nodeHeight*4);
  return {bounds,step,anchor,size,width,height,nodeHeight,segments:packed,nodes,
    metrics:{sourceEdges:edgeCount,indexedEdges,maxCellEdges,maxLeafEdges,maxDepth,bytes:packed.byteLength+nodes.byteLength}};
}
