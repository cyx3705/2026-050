import {readSync} from 'node:fs';

export function unpack(fd,{byteOffset,byteLength,bounds},id){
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
