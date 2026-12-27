"""DATA-ATLANTIC-001. Refine the pre-war Atlantic frontier on its own calendar."""
from storage.boundary_refinement import (bf, bp, ed, index, lineage, bits, edge, DATA,
                                         np, sh, Counter, defaultdict, MIN)
from pyproj import Transformer

fw=Transformer.from_crs(4326,3857,always_xy=True).transform
rv=Transformer.from_crs(3857,4326,always_xy=True).transform
SPAN=bf.day('1580-01-01'),bf.day('1775-01-01')
BOUNDS=(*fw(-106,8),*fw(-51,67))
EMPIRES={'English Colonial Empire','British Colonial Empire','(British Empire)',
         'British Occupation of Guadeloupe','British Occupation of Martinique',
         'British military occupation in Canada'}


def gps(xy):
    return np.array(rv(*xy.reshape(-1,2).T)).T.reshape(xy.shape)


def inventory(d):
    owners=ed.mg.read('政权归属场/points.json')['polities']
    levels=ed.mg.read(bp.LEVEL)
    hits=index(ed.mg.read(bp.PLAN),levels,owners,SPAN,BOUNDS)
    ls=lineage(ed.mg.read(bp.ADMIN),SPAN,BOUNDS)
    rows=d.query(*SPAN,BOUNDS)
    return rows,hits,ls,levels


class Relief:
    """Only use nearby divide samples, bounded within the atlas' plotting uncertainty."""
    def __init__(self):
        self.tiles=ed.mg.read('分水岭场/global-divides.json')['tiles']
        self.indices={}

    def fit(self,ends):
        from scipy.ndimage import gaussian_filter1d
        a,b=ends
        length=np.linalg.norm(b-a)
        if length<4200:return ends
        xy=np.linspace(a,b,int(np.ceil(length/1250))+1)
        normal=np.array([a[1]-b[1],b[0]-a[0]])/length
        pts=sh.points(xy)
        distances=np.full(len(pts),np.inf)
        shifts=np.zeros(len(pts))
        w,s=xy.min(0)-4200
        e,n=xy.max(0)+4200
        for i,c in enumerate(self.tiles):
            x,y,u,v=c['mercatorBounds']
            if x>e or u<w or y>n or v<s:continue
            if i not in self.indices:
                with (DATA/'分水岭场/global-divides.bin').open('rb') as f:
                    f.seek(c['offset']*24)
                    rows=np.frombuffer(f.read(c['count']*24),'<f4').reshape(-1,6)
                geom=ed.lines((rows[:,:4].reshape(-1,2)+c['origin']).reshape(-1,4))
                if len(self.indices)>5:self.indices.pop(next(iter(self.indices)))
                self.indices[i]=sh.STRtree(geom)
            tree=self.indices[i]
            ids=tree.nearest(pts)
            q=sh.get_coordinates(sh.get_point(sh.shortest_line(pts,tree.geometries[ids]),-1))
            dist=np.linalg.norm(q-xy,axis=1)
            use=dist<distances
            distances[use]=dist[use]
            shifts[use]=(q[use]-xy[use])@normal
        shifts[distances>4200]=0
        shift=gaussian_filter1d(shifts,1.3)*np.minimum(1,np.minimum(np.arange(len(pts)),np.arange(len(pts))[::-1])/3)
        xy+=np.clip(shift,-2300,2300)[:,None]*normal
        xy[1:-1]=xy[1:-1].astype('<f4')
        return sh.get_coordinates(sh.simplify(sh.LineString(xy),65))


# Turn back the two spurs of the 1757 atlas at their unbranched tips.
# The original Raystown approach and Cumberland contacts remain distinct.
BENDS={
    (-78.9358,39.8376):(-78.841,39.804),
    (-78.3336,39.9023):(-78.267,39.881),
    (-78.5003,40.0964):(-78.566,40.125),
}


def route(relief,xy,a,k):
    ends=xy.reshape(2,2).copy()
    if k==1 and a==bf.day('1757-01-01'):
        for j,pt in enumerate(gps(ends)):
            turn=BENDS.get(tuple(pt.round(4)))
            if turn:ends[j]=np.asarray(fw(*turn),'f4')
    return relief.fit(ends)


def coupled(rows,hits,admin,levels):
    """Accept only complete dated matches. Preserve all existing county and island rings."""
    windows=defaultdict(list)
    for w in levels['windows']:windows[w['owner']].append((w['start'],w['end']))
    xy=rows['xy']
    for i in np.flatnonzero(np.linalg.norm(xy[:,:2]-xy[:,2:],axis=1)>=MIN):
        a,b,k=map(int,rows[i].tolist()[1:])
        if a<SPAN[0] or b>SPAN[1] or k not in (1,2):continue
        key=edge(*bits(xy[i]).tolist())
        partners=hits.get(key,[])
        if not partners or any(t<a or u>b or owner not in EMPIRES or n!=k
                               for t,u,owner,kind,ref,n in partners):continue
        def periods(which):
            return bf.merged((t,u) for t,u,_,kind,_,_ in partners if kind==which)
        if k==1:
            if periods('shape')!=[(a,b)] or bf.merged((t,u) for t,u,_,_ in admin.get(key,[]))!=[(a,b)]:continue
            expected=bf.merged((max(t,x),min(u,y)) for t,u,name,kind,_,_ in partners if kind=='shape'
                               for x,y in windows[name] if t<y and x<u)
            if periods('grade')!=expected:continue
        elif periods('grade')!=[(a,b)] or periods('shape') or admin.get(key):continue
        x,y,u,v=gps(xy[i])
        # Preserve surveyed parallels, meridians and the Florida/Georgia limits.
        if abs(x-u)<.002 or (abs(y-v)<.025 and (max(x,u)<-82 or abs(y-42)<.025)):continue
        if min(y,v)<31.15 and max(y,v)>30.55 and min(x,u)<-81.6:continue
        if max(abs(x-u),abs(y-v))>1.6:continue
        yield i,key


def protected(rows,d):
    from storage.point_migration import POINT_V2
    pts=[]
    for layer in ('政权归属场','省份归属场'):
        r=np.frombuffer((DATA/layer/'points.bin').read_bytes(),POINT_V2)
        pts.append(r[(r['start']<SPAN[1])&(r['end']>SPAN[0])])
    pts=np.concatenate(pts)
    _,perimeters=ed.context(*SPAN,BOUNDS,d.point_layers)
    return sh.STRtree(ed.lines(rows['xy'])),pts,sh.STRtree(sh.points(pts['xy'])),sh.STRtree(ed.lines(perimeters))


def permitted(rows,trees,i,path,ignore):
    network,pts,witnesses,locks=trees
    row=rows[i]
    a,b=row['start'],row['end']
    old=sh.LineString(row['xy'].reshape(2,2))
    line=sh.LineString(path)
    if not line.is_simple or line.equals(old):return False
    if len(locks.query(old,predicate='intersects')) or len(locks.query(line,predicate='intersects')):return False
    zone=sh.Polygon(np.vstack((path,old.coords[::-1]))).buffer(0)
    zone=zone.union(sh.Polygon(np.vstack((path[::-1],old.coords))).buffer(0)).union(line)
    ids=witnesses.query(zone,predicate='intersects')
    if ((pts['start'][ids]<b)&(pts['end'][ids]>a)).any():return False
    ids=network.query(zone.union(old),predicate='intersects')
    for j in ids:
        if j in ignore or rows[j]['start']>=b or rows[j]['end']<=a:continue
        other=network.geometries[j]
        if not line.intersection(other).equals(old.intersection(other)):return False
        if row['flags']==2 and not line.relate_pattern(other,'FF*F*****'):return False
        if zone.contains(other):return False
    return True


def pennsylvania(rows,admin,relief):
    """The long horizontal chord subsumes older admin vertices. Keep fixed crossings."""
    lat=fw(-78,39.83763627)[1]
    parts=[]
    for key,entries in admin.items():
        xy=np.array(key,'<u8').view('<f4').reshape(2,2)[::-1].astype('f8')
        if abs(xy[0,1]-lat)<1 and xy[1,1]==xy[0,1] and -78.31<gps(xy)[0,0]<-77.12:
            parts.append((xy[0,0],key,xy))
    if len(parts)!=4:raise ValueError('Pennsylvania source changed')
    pieces=[]
    for _,key,xy in sorted(parts):
        x,y=gps(xy)[:,0]
        # Work only on the free end of each arm, outside the dated control contacts.
        lo,hi=xy[:,0]
        if x<-78.2:lo=fw(-78.165,39)[0]
        elif x<-77.9:lo,hi=fw(-77.91,39)[0],fw(-77.68,39)[0]
        elif x<-77.5:lo=fw(-77.44,39)[0]
        ends=np.array([[lo,xy[0,1]],[hi,xy[0,1]]],'<f4').astype('f8')
        path=relief.fit(ends)
        if lo>xy[0,0]:path=np.vstack([xy[0],path])
        if hi<xy[1,0]:path=np.vstack([path,xy[1]])
        pieces.append((key,path))
    for i,r in enumerate(rows):
        x,y,u,v=r['xy']
        if y==v and abs(y-lat)<1 and u==pieces[-1][1][-1,0] and r['flags']==1:
            selected=[(p,q) for p,q in pieces if q[0,0]>=x]
            if selected and x==selected[0][1][0,0]:
                yield i,np.vstack([*(q[:-1] for _,q in selected),selected[-1][1][-1]]),selected


def coast_conflicts(paths,rows):
    import struct
    # Only test shore segments against the area swept by moving edges.
    zones=[]
    for i,(path,_) in paths.items():
        old=rows[i]['xy'].reshape(2,2)
        zones.append(sh.convex_hull(sh.MultiPoint(np.vstack((old,path)))))
    ids=list(paths)
    tree=sh.STRtree(zones)
    rejected=set()
    raw=bf.read_exterior(DATA/'边界场',ed.active().meta)
    pos=4
    for _ in range(struct.unpack_from('<I',raw)[0]):
        n,=struct.unpack_from('<I',raw,pos)
        pts=np.frombuffer(raw,'<f8',2*n,pos+4).reshape(-1,2)
        pos+=4+n*16
        for j in range(0,n-1,2048):
            part=pts[j:j+2049]
            if not len(tree.query(sh.box(*part.min(0),*part.max(0)))):continue
            rejected.update(ids[k] for k in tree.query(sh.LineString(part),predicate='intersects'))
    return rejected


def propose(d):
    rows,hits,admin,levels=inventory(d)
    trees=protected(rows,d)
    relief=Relief()
    selected={}
    tips=defaultdict(set)
    jobs=list(coupled(rows,hits,admin,levels))
    # The southwest arm continues through an existing control junction.
    # Retain the full second half and its original projection vertices.
    arm,=[i for i,r in enumerate(rows) if r['start']==bf.day('1757-01-01') and
          tuple(gps(r['xy']).round(4))==(-78.9358,39.8376,-78.6911,39.6436)]
    sub,=[p for p in admin if tuple(gps(np.array(p,'<u8').view('f4')).round(4))==
          (-78.791,39.7229,-78.9358,39.8376)]
    jobs.append((arm,sub))
    for i,key in jobs:
        r=rows[i]
        if r['start']==bf.day('1757-01-01') and r['flags']==1:
            for pt in gps(r['xy'].reshape(2,2)):
                tag=tuple(pt.round(4))
                if tag in BENDS:tips[tag].add(i)
    for i,key in sorted(jobs,key=lambda t:tuple(np.floor(gps(rows[t[0]]['xy'])[:2]/5))):
        r=rows[i]
        path=route(relief,r['xy'],int(r['start']),int(r['flags']))
        group=next((g for g in tips.values() if i in g),{i})
        component=path
        if i==arm:
            split=r['xy'].reshape(2,2).mean(axis=0)
            shoulder=relief.fit(np.array([path[0],split]))
            path=np.vstack([shoulder,path[-1]])
            component=np.vstack([shoulder,np.array(key,'<u8').view('f4')[:2]])
        if permitted(rows,trees,i,path,group):
            selected[i]=path,[(key,component)]
    for i,path,pieces in pennsylvania(rows,admin,relief):
        if not permitted(rows,trees,i,path,{i}):
            raise ValueError(('Blocked contact in Pennsylvania',i))
        selected[i]=path,pieces
    for i in coast_conflicts(selected,rows):selected.pop(i)
    ids=list(selected)
    network=sh.STRtree([sh.LineString(selected[i][0]) for i in ids])
    for j,i in enumerate(ids):
        for k in network.query(network.geometries[j],predicate='intersects'):
            m=ids[k]
            if k<=j or rows[i]['end']<=rows[m]['start'] or rows[m]['end']<=rows[i]['start']:continue
            if not sh.relate_pattern(network.geometries[j],network.geometries[k],'FF*F*****'):
                selected.pop(i,None)
                selected.pop(m,None)
    for key in BENDS:
        if len(tips[key])!=2 or not tips[key].issubset(selected):raise ValueError(('Unpaired tip',key,tips[key],tips[key]&selected.keys()))
    node_contacts(rows,trees[0],selected)
    print('Accepted',Counter(int(rows[i]['flags']) for i in selected),flush=True)
    return rows,hits,admin,selected


def node_contacts(rows,tree,selected):
    # Subdivide the untouched straight portions at existing grade contacts.
    # A junction can be sub-metre in the double precision source. Never move
    # the corresponding historical contact or promote it to a political border.
    splits=defaultdict(set)
    for i,(path,_) in selected.items():
        if rows[i]['flags']!=1:continue
        line=sh.LineString(path)
        for j in tree.query(line,predicate='intersects'):
            if j in selected or rows[j]['start']>=rows[i]['end'] or rows[i]['start']>=rows[j]['end']:continue
            other=tree.geometries[j]
            point=line.intersection(other)
            if point.geom_type!='Point':raise ValueError('Non-unique control contact')
            # A near-coincident contact at the western Pennsylvania grade
            # endpoint is 23 cm off the atlas chord. Keep the original point.
            xy=min(other.coords,key=lambda p:point.distance(sh.Point(p)))
            if point.distance(sh.Point(xy))>0.25:raise ValueError('Unbound crossing')
            if xy not in line.coords[:]:splits[i].add(xy)
    for i,points in splits.items():
        path,pieces=selected.get(i,(rows[i]['xy'].reshape(2,2),[]))
        line=sh.LineString(path)
        seq=sorted([*map(tuple,path),*points],key=lambda xy:line.project(sh.Point(xy)))
        selected[i]=np.array(seq),pieces
    additions=[]
    dates=[]
    for i,(q,_) in selected.items():
        additions.extend(ed.segments(q))
        dates.extend([i]*(len(q)-1))
    ids=np.array(dates)
    geom=ed.lines(np.array(additions))
    for net,existing in [(tree,True),(sh.STRtree(geom),False)]:
        i,j=net.query(geom,predicate='intersects')
        m=ids[i]
        n=j if existing else ids[j]
        use=(~np.isin(n,list(selected)) if existing else i<j)
        use&=(rows[m]['start']<rows[n]['end'])&(rows[n]['start']<rows[m]['end'])
        if not sh.relate_pattern(geom[i[use]],net.geometries[j[use]],'FF*F*****').all():
            mask=~sh.relate_pattern(geom[i[use]],net.geometries[j[use]],'FF*F*****')
            raise ValueError(('Noding failed',existing,geom[i[use][mask]][:4],net.geometries[j[use][mask]][:4]))


def main():
    import argparse
    from storage import boundary_publish, boundary_refinement
    parser=argparse.ArgumentParser()
    parser.add_argument('--activate',action='store_true')
    args=parser.parse_args()
    d=ed.active()
    rows,hits,admin,selected=propose(d)
    jobs,binding=boundary_refinement.batch(d,rows,hits,admin,selected)
    print('Linked shapes, grade indices, admin chunks',list(map(len,binding)),flush=True)
    print('Calendar',len(jobs),min(item['start'] for _,item in d.undo_stack),
          max(item['until'] for _,item in d.undo_stack),sum(len(job[3]) for job in jobs),flush=True)
    if not selected:raise ValueError('No dated refinements')
    report=ed.stage(d)
    print('Checked source',report['folder'],report['source'],flush=True)
    from pathlib import Path
    staged=ed.Draft.staged(Path(report['folder'])/'边界场',d)
    if staged.meta['exterior']!=d.meta['exterior']:raise ValueError('Shoreline changed')
    for layer in ('省份归属场','政权归属场'):
        import json
        original=ed.mg.read(layer+'/points.json')
        original['boundary']['edges']=report['source']
        if original!=json.loads((Path(report['folder'])/layer/'points.json').read_bytes()):
            raise ValueError('Changed point ownership')
    result=boundary_publish.publish(Path(report['folder']),args.activate,refinement=(jobs,binding))
    print({k:v for k,v in result.items() if k!='windows'})


if __name__=='__main__':main()
