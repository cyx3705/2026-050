"""NOMOS-BOUNDARY-HOT-004. Dated administrative partitions and point-source extents."""
from collections import defaultdict
from contextlib import closing
from copy import deepcopy

import numpy as np
import shapely as sh
from shapely.ops import split
from storage import boundary_projection as bp
from storage.field_sources import logical_files

PROVINCE, POLITY = bp.pu.LAYERS


def point(value):
    x,y=map(float,value)
    if not np.isfinite([x,y]).all():raise ValueError('Invalid interior point')
    return x,y


def cut_pair(left,right,line,keep,other):
    """Operate at unit-ring precision. Require identical exterior and exact shared line."""
    if not line.is_simple or line.length==0:raise ValueError('Invalid seam')
    if right is None:
        pieces=[p for part in sh.get_parts(left) for p in split(part,line).geoms]
        if len(pieces)!=len(sh.get_parts(left))+1:raise ValueError('Expected one divided component')
        selected=[p for p in pieces if sh.contains_xy(p,*other)]
        if len(selected)!=1:raise ValueError('Missing new interior point')
        second=selected[0]
        first=sh.union_all([p for p in pieces if p is not second])
        total=left
    else:
        first,second=left,right
        total=sh.union(first,second)
    if not sh.contains_xy(first,*keep) or not sh.contains_xy(second,*other):
        raise ValueError('Points must lie strictly on opposite sides')
    if (not all(g.is_valid and not g.is_empty for g in (first,second,total))
            or not sh.relate_pattern(first,second,'F********')
            or not sh.equals(sh.union(first,second),total)):
        raise ValueError('Partition gap or overlap')
    shared=sh.intersection(first.boundary,second.boundary)
    if not sh.equals(sh.line_merge(shared),line):
        raise ValueError('Expected complete shared seam')
    return (first,second) if right is None else (total,None)


def audit_contacts(checks,old,new,before,after):
    """Every neighbour outside the partition must keep its shared segments."""
    addresses=set().union(*(left|right for _,_,left,right,_ in checks))
    def contacts(raw):
        return [(x,y,n) for x,y,_,n in raw if x in addresses or y in addresses]
    prior,current=contacts(old),contacts(new)
    for a,b,left,right,count in checks:
        events=defaultdict(int)
        for group,arcs,calendar,sign in ((left,prior,before,-1),(right,current,after,1)):
            internal=sum(n for x,y,n in arcs if x in group and y in group)
            if internal!=(count if len(group)==2 else 0):
                raise ValueError('Incomplete shared half-edge chain')
            for x,y,n in arcs:
                if (x in group)==(y in group):continue
                neighbour=y if x in group else x
                for start,end in calendar[neighbour]:
                    if start<b and a<end:
                        events[neighbour,max(start,a)]+=sign*n
                        events[neighbour,min(end,b)]-=sign*n
        if any(events.values()):raise ValueError('Changed external administrative contacts')


class Points:
    """Address only replaced records. The control witnesses remain an inherited suffix."""
    def __init__(self,name,layers):
        self.name=name
        self.rows=layers[name,'base']
        self.meta=layers[name]
        self.cuts=defaultdict(list)
        self.extra=defaultdict(list)

    def matching(self,xy,a,b):
        r=self.rows
        return np.flatnonzero((r['start']<b)&(r['end']>a)&(r['xy'][:,0]==xy[0])&(r['xy'][:,1]==xy[1]))

    def get(self,xy,a,b):
        indices=self.matching(xy,a,b)
        if not len(indices):return None
        ids={int(self.rows[i]['id']) for i in indices}
        if len(ids)!=1 or sum(min(b,int(self.rows[i]['end']))-max(a,int(self.rows[i]['start']))
                              for i in indices)!=b-a:raise ValueError('Ambiguous point interval')
        return ids.pop()

    def set(self,xy,a,b,value):
        if self.get(xy,a,b)==value:return
        for i in self.matching(xy,a,b):
            self.cuts[i].append((a,b))
        if value is not None:self.extra[xy,value].append((a,b))

    def group_members(self,group,a,b):
        r=self.rows
        return r[(r['id']==group)&(r['start']<b)&(a<r['end'])]

    def publish(self,root,files,edges,write):
        if not self.cuts and not self.extra:return
        meta=deepcopy(self.meta)
        key=self.name+'/points.bin'
        if files[key]!=meta['sha256']:raise ValueError('Stale point revision')
        r=self.rows
        size=r.dtype.itemsize
        base=bp.br.original(key,files[key],meta['count']*size)
        delta=bytearray()
        refs=[]
        def emit(record):
            refs.append((False,len(delta),size))
            delta.extend(record.tobytes())
        cursor=0
        for i,gaps in sorted(self.cuts.items()):
            i=int(i)
            if i>cursor:refs.append((True,cursor*size,(i-cursor)*size))
            item=r[i].copy()
            for a,b in bp.bf.subtract((int(item['start']),int(item['end'])),gaps):
                item['start'],item['end']=a,b
                emit(item)
            cursor=i+1
        if cursor<len(r):refs.append((True,cursor*size,(len(r)-cursor)*size))
        for (xy,value),spans in sorted(self.extra.items()):
            item=np.zeros(1,dtype=r.dtype)[0]
            item['xy'],item['id']=xy,value
            if self.name==POLITY:item['flags']=1
            for a,b in bp.bf.merged(spans):
                item['start'],item['end']=a,b
                emit(item)
        suffix=meta['count']-len(r)
        if suffix:refs.append((True,len(r)*size,suffix*size))
        digest=bp.fs.hash_bytes(delta)
        parts=bp.br.splice(base,refs,digest)
        bp.br.bind(files,key,parts,digest)
        meta['sha256']=files[key]
        meta['boundary']['edges']=edges
        meta['count']=sum(p[3] for p in parts)//size
        if self.name==POLITY:
            meta['baseCount']=meta['count']-suffix
            for group in meta['levelMeta']['groups']:
                group['pointFirst']+=meta['baseCount']-len(r)
        if write:
            if delta:(root/key).write_bytes(delta)
            (root/self.name/'points.json').write_bytes(bp.encode(meta))
        elif delta and bp.fs.filehash(root/key)!=digest:raise ValueError('Changed point extent')
        return meta


class Partition:
    def __init__(self,world,layers):
        self.world=None
        self.province=Points(PROVINCE,layers)
        self.polity=Points(POLITY,layers)
        self.next_id=int(self.province.rows['id'].max(initial=0))+1
        self.claims=defaultdict(list)
        self.bind(world)

    def bind(self,world):
        if self.world is world:return
        self.world=world
        self.lookup=defaultdict(list)
        self.children=defaultdict(list)
        for i,r in enumerate(world.rows):
            self.lookup[r[2]&3,r[4:6]].append(i)
            if r[2]&3==2:self.children[r[6:8]].append(i)

    def sources(self,root,files,edges,write):
        return {p.name:header for p in (self.province,self.polity)
                if (header:=p.publish(root,files,edges,write))}

    def active(self,ids,t):
        rows=self.world.rows
        return [i for i in ids if rows[i][0]<=t<rows[i][1]]

    def apply(self,job,intent):
        a,b,old,new=job[:4]
        if intent['action']=='dissolve':
            from storage.boundary_dissolve import dissolve
            return dissolve(self,job,intent)
        keep,other=map(point,(intent['point'],intent['other']))
        dividing=intent['action']=='split'
        level=intent['level']
        seam=sh.line_merge(sh.multilinestrings(bp.ed.lines((new if dividing else old).astype('<f4'))))
        if seam.geom_type!='LineString':raise ValueError('Expected one connected chain')
        rows=self.world.rows
        ids={i for xy in (keep,other) for i in self.lookup[2,xy] if rows[i][0]<b and rows[i][1]>a}
        parents={rows[i][6:8] for i in ids}
        for xy in parents:
            ids.update(self.lookup[1,xy])
            ids.update(self.children[xy])
        for xy in parents|{keep,other}:
            if any(x<b and a<y for x,y in self.claims[xy]):raise ValueError('Concurrent partition')
            self.claims[xy].append((a,b))
        dates={a,b}|{d for i in ids for d in rows[i][:2] if a<d<b}
        for xy in parents|{keep,other}:
            for source in (self.polity,self.province):
                for i in source.matching(xy,a,b):
                    dates.update(int(source.rows[i][f]) for f in ('start','end') if a<source.rows[i][f]<b)
        if not dividing:
            # Subpixel members can start or expire without an outline record.
            groups={int(self.province.rows[i]['id']) for xy in parents for i in self.province.matching(xy,a,b)}
            for group in groups:
                members=self.province.group_members(group,a,b)
                dates.update(int(d) for d in np.r_[members['start'],members['end']] if a<d<b)
        owners=set()
        for t,u in bp.spans(dates):
            owners.add(self.change(t,u,level,keep,other,dividing,seam))
        if len(owners)!=1:raise ValueError('Partition spans a transfer of sovereignty')
        # Historical jurisdictions come from dated lines, not current country codes.
        iso=None
        if a>=bp.pu.WORLD:
            meta=self.polity.meta
            name,=[p['id'] for p in meta['polities'] if p['pointId'] in owners]
            iso=next((iso for iso,n in meta['codes'].items() if n==name),None)
            if not iso:raise ValueError('Missing administrative country code')
        self.next_id+=1
        return iso,level

    def change(self,t,u,level,keep,other,dividing,seam):
        w=self.world
        def find(tier,p):
            ids=self.active(self.lookup[tier,p],t)
            if len(ids)!=1:raise ValueError(('Expected one active unit',tier,p,t))
            return w.rows[ids[0]]

        left=find(2,keep)
        owner=left[3]
        parent=left[6:8]
        province=find(1,parent)
        def cancel(r):
            i,=self.active(self.lookup[r[2]&3,r[4:6]],t)
            if any(a<u and t<b for a,b in w.cuts[i]):raise ValueError('Overlapping unit edits')
            w.cuts[i].append((t,u))

        # GEOS boolean operations can reverse the winding. Half-edge contacts
        # need opposite directions on the inherited neighbours of both pieces.
        clockwise=not sh.is_ccw(bp.gl.polygons(w.read(left))[0].exterior)
        def emit(tier,p,group,g):
            if not sh.contains_xy(g,*p) or not g.is_valid:raise ValueError('Lost interior point')
            raw=bp.payload(sh.orient_polygons(g,exterior_cw=clockwise))
            if not sh.equals(bp.geometry(raw),g):raise ValueError('Unrepresentable partition')
            addr=w.data.append(raw)
            w.insert[(tier,owner,*p,*group,*g.bounds,addr,len(raw))].append((t,u))
            return addr

        def group_id(xy):
            if self.polity.get(xy,t,u)!=owner or find(1,xy)[3]!=owner:raise ValueError('Wrong sovereign')
            return self.province.get(xy,t,u)

        group=group_id(parent)
        if self.province.get(keep,t,u)!=group:raise ValueError('Inconsistent parent')
        if dividing:
            if (self.active(self.lookup[2,other],t) or self.polity.get(other,t,u) is not None
                    or self.province.get(other,t,u) is not None):raise ValueError('Occupied new point')
            right=None
        else:
            right=find(2,other)
            retired=right[6:8]
            # An ungrouped county carries its own sovereign witness and parent ring.
            # Merging two such counties also retires one of these singleton parents.
            if level==2 and retired!=parent and group is None and group_id(retired) is None:
                level=1
            if right[3]!=owner or (retired==parent)!=(level==2) or other==parent:
                raise ValueError('Merge must retain the parent and respect the tier and owner')
            former_group=group_id(retired)
            if former_group!=self.province.get(other,t,u):raise ValueError('Inconsistent retiring group')
        old=bp.geometry(w.read(left))
        consumed=bp.geometry(w.read(right)) if right else None
        first,second=cut_pair(old,consumed,seam,keep,other)
        cancel(left)
        from storage.boundary_arcs import face
        old_faces={face(r[-2],bool(r[2]&8)) for r in (left,right) if r}
        new_faces={face(emit(2,keep,parent,first))}
        if right:cancel(right)
        if dividing:new_faces.add(face(emit(2,other,parent if level==2 else other,second)))
        w.partition_checks.append((t,u,old_faces,new_faces,len(seam.coords)-1))
        if level==2:
            if dividing:
                if group is None:
                    group=self.next_id
                    self.province.set(parent,t,u,group)
                self.province.set(other,t,u,group)
            else:
                self.province.set(other,t,u,None)
                if len(self.province.group_members(group,t,u))==2:self.province.set(parent,t,u,None)
        else:
            outer=bp.geometry(w.read(province))
            cancel(province)
            if dividing:
                if not outer.covers(second):raise ValueError('Split crosses a parent boundary')
                emit(1,parent,parent,outer.difference(second))
                emit(1,other,other,second)
                self.polity.set(other,t,u,owner)
            else:
                former=find(1,retired)
                cancel(former)
                area=bp.geometry(w.read(former))
                if not sh.relate_pattern(area,outer,'F********') or not area.covers(consumed):
                    raise ValueError('Overlapping parents or invalid child')
                emit(1,parent,parent,outer.union(area))
                self.polity.set(retired,t,u,None)
                self.province.set(other,t,u,None)
                members={tuple(r['xy']) for r in self.province.group_members(former_group,t,u)} if former_group else {other}
                members.remove(other)
                if members and group is None:
                    group=self.next_id
                    self.province.set(parent,t,u,group)
                for xy in members:self.province.set(xy,t,u,group)
                for i in self.active(self.children[retired],t):
                    r=w.rows[i]
                    if r[4:6]==other:continue
                    if r[3]!=owner or r[4:6] not in members:raise ValueError('Foreign child')
                    cancel(r)
                    w.insert[(r[2],owner,*r[4:6],*parent,*r[8:])].append((t,u))
        return owner


def releases(layers):
    from storage.publish_point_delta import KEY
    if KEY not in layers:
        with closing(bp.fs.reader(bp.DATA)) as db:
            files=logical_files(db)
        data=bp.mg.read(KEY) if KEY in files else dict(version=1,periods=[])
        if data['version']!=1 or data.get('base')!=files.get(bp.PLAN) and KEY in files:
            raise ValueError('Stale point edits')
        layers[KEY]=data
    return layers[KEY]


def overrides(layers,a,b):
    data=releases(layers)
    for period in data['periods']:
        for entry in period['edits']:
            t,u=max(a,entry['start']),min(b,entry['end'])
            if t>=u:continue
            block=data['blocks'][entry['block']] if 'block' in entry else entry
            for name,key in ((POLITY,'polity'),(PROVINCE,'province')):
                for r in block[key]:
                    yield t,u,name,tuple(r['point']),r['before'],r['after']


def protected(rows,points,layers,a,b):
    """Classify shared edges using dated witnesses, including the published edits."""
    ed=bp.ed
    if not len(rows):return np.empty((0,4))
    dates={a,b}
    for r in (rows,*points):
        dates.update(int(d) for d in np.unique(np.r_[r['start'],r['end']]) if a<d<b)
    local={tuple(xy) for r in points for xy in r['xy']}
    changes=[r for r in overrides(layers,a,b) if r[3] in local]
    for t,u,*_ in changes:dates.update((t,u))
    guard=set()
    for t,u in bp.spans(dates):
        xy=rows['xy'][ed.dated(rows,t,u,1)]
        if not len(xy):continue
        cells=ed.faces(xy)
        if not len(cells):continue
        table={name:{tuple(v['xy']):int(v['id']) for v in r[(r['start']<=t)&(t<r['end'])]}
               for name,r in zip((POLITY,PROVINCE),points)}
        for lo,hi,name,p,prior,new in changes:
            if lo<=t<hi:
                if table[name].get(p)!=prior:raise ValueError('Stale point predecessor')
                if new is None:table[name].pop(p)
                else:table[name][p]=new
        owners,groups=table[POLITY],table[PROVINCE]
        parents={groups[p]:v for p,v in owners.items() if p in groups}
        positions=list(owners.keys()|groups.keys())
        if not positions:continue
        i,j=sh.STRtree(cells).query(sh.points(positions),predicate='within')
        labels=defaultdict(set)
        for k,f in zip(i,j):
            p=positions[k]
            owner=parents.get(groups.get(p),owners.get(p))
            if owner:labels[f].add(owner)
        edges=defaultdict(set)
        for f,ids in labels.items():
            for ring in sh.get_rings(cells[f]):
                for seg in ed.segments(sh.get_coordinates(ring)):
                    edges[tuple(seg)].update(ids)
        guard.update(seg for seg,ids in edges.items() if len(ids)>1)
    return np.asarray(sorted(guard),dtype='<f8').reshape(-1,4)


def check_overrides(layers,parts):
    # Never change the predecessor of an installed increment behind its back.
    changed=defaultdict(list)
    for p in parts:
        for i,spans in p.cuts.items():changed[tuple(p.rows[i]['xy'])].extend(spans)
        for (xy,_),spans in p.extra.items():changed[xy].extend(spans)
    if not changed:return
    spans=[s for values in changed.values() for s in values]
    for a,b,_,xy,*_ in overrides(layers,min(s[0] for s in spans),max(s[1] for s in spans)):
        if any(lo<b and a<hi for lo,hi in changed.get(xy,())):
            raise ValueError('Point overlaps an installed increment')


def reassign(root,files,report,*,write,layers=None):
    """Change a dated base witness without rebuilding outlines or repainting old meshes."""
    if layers is None:layers={}
    bp.ed.load_points(layers)
    p=Points(POLITY,layers)
    provinces=Points(PROVINCE,layers)
    owners={r['pointId'] for r in p.meta['polities']}
    if not report['points']:raise ValueError('Empty reassignment')
    for edit in report['points']:
        xy=point(edit['point'])
        a,b=map(bp.bf.day,(edit['start'],edit['until']))
        old,new=edit['before'],edit['after']
        dest=point(edit.get('move',xy))
        if (not bp.bf.MIN_DAY<=a<b<=bp.bf.POLITICAL_END or (old==new)!=(dest!=xy)
                or any(type(v)!=int or v not in owners for v in (old,new))
                or p.get(xy,a,b)!=old):
            raise ValueError('Invalid point assignment or predecessor')
        if any(lo<b and a<hi for i in p.matching(xy,a,b) for lo,hi in p.cuts[i]):
            raise ValueError('Overlapping point assignment')
        if dest!=xy:
            # A location correction cannot change an administrative parent or its owner.
            if (len(provinces.matching(xy,a,b)) or len(provinces.matching(dest,a,b))
                    or len(p.matching(dest,a,b)) or any(lo<b and a<hi
                       for (q,_),runs in p.extra.items() if q==dest for lo,hi in runs)):
                raise ValueError('Occupied or grouped witness location')
            p.set(xy,a,b,None)
        p.set(dest,a,b,new)
    check_overrides(layers,[p])
    key=POLITY+'/points.json'
    if write:(root/POLITY).mkdir(parents=True)
    expected=p.publish(root,files,report['source'],write)
    raw=(root/key).read_bytes()
    if raw!=bp.encode(expected):raise ValueError('Unexpected point header')
    files[key]=bp.fs.hash_bytes(raw)


def stage_reassignment(draft,op):
    from uuid import uuid4
    if (draft.undo_stack or op['source']!=draft.meta['sha256'] or op['parent']!=draft.parent):
        raise ValueError('Expected current sources and an empty boundary draft')
    report=dict(parent=draft.parent,source=op['source'],base=op['source'],points=op['points'])
    with closing(bp.fs.reader(bp.DATA)) as db:files=logical_files(db)
    cache=bp.cache
    root=cache.require_staging(cache.workspace(bp.Path(bp.DATA).resolve())/('boundary-edit-'+uuid4().hex))
    with cache.job_lease('boundary-edit'),cache.write_space(32<<20):
        reassign(root,files,report,write=True,layers=draft.point_layers)
        if bp.mg.parent()!=draft.parent:raise ValueError('Source moved')
        (root/'verified-source.json').write_bytes(bp.encode(report))
    return dict(folder=str(root),**report)


def partitions(jobs,report,layers):
    """Validate changed cells directly on the two line windows, and edit only their points."""
    parts=None
    for job,entry in zip(jobs,report['edits'],strict=True):
        intent=entry.get('partition')
        if not intent:continue
        if not parts:parts=Partition(None,layers)
        a,b,old,new,periods,before,after,_,_=job
        groups=([list(map(point,g)) for g in intent['groups']] if intent['action']=='dissolve'
                else [[point(intent['point']),point(intent['other'])]])
        retained={point(r['point']) for r in intent.get('retain',[])}
        if not retained.issubset({p for g in groups for p in g[1:]}):raise ValueError('Unknown retained witness')
        split=intent['action']=='split'
        if intent['action']!='dissolve':
            seam=sh.line_merge(sh.multilinestrings(bp.ed.lines(new if split else old)))
            if seam.geom_type!='LineString':raise ValueError('Expected one connected seam')
        for group in groups:
            if len(group)<2:raise ValueError('Missing adjacent witness')
            for p in group:
                if any(lo<b and a<hi for lo,hi in parts.claims[p]):raise ValueError('Concurrent partition')
                parts.claims[p].append((a,b))
        def cell(cells,p):
            found=np.flatnonzero(sh.contains_xy(cells,*p))
            if len(found)!=1:raise ValueError('Expand the window to contain the closed source cells')
            return cells[found[0]]
        for period in periods:
            t,u=map(bp.bf.day,(period['start'],period['until']))
            left,right=[bp.ed.faces(r['xy'][bp.ed.dated(r,t,u,1)]) for r in (before,after)]
            for group in groups:
                keep,*others=group
                first=cell(left,keep)
                last=cell(right,keep)
                if intent['action']!='dissolve':
                    other,=others
                    whole,piece=cut_pair(first,None if split else cell(left,other),seam,keep,other)
                    if not whole.equals(last) or (split and not piece.equals(cell(right,other))):
                        raise ValueError('Changed unrelated boundary')
                else:
                    was=sh.union_all([first,*(cell(left,p) for p in others)])
                    now=sh.union_all([last,*(cell(right,p) for p in others if p in retained)])
                    if not was.equals(now) or any(not sh.contains_xy(last,*p) for p in others if p not in retained):
                        raise ValueError('Dissolve must preserve the complete exterior')
                change_points(parts,t,u,keep,[p for p in others if p not in retained],split,intent['level'])
        parts.next_id+=1
    if parts:check_overrides(layers,[parts.polity,parts.province])
    return parts


def change_points(parts,a,b,keep,others,split,level):
    province,polity=parts.province,parts.polity
    def parent(p):
        group=province.get(p,a,b)
        if group is None:
            members={p}
        else:
            members={tuple(r['xy']) for r in province.group_members(group,a,b)}
        parents=[(xy,v) for xy in members if (v:=polity.get(xy,a,b)) is not None]
        if len(parents)!=1:raise ValueError('Expected one dated parent')
        xy,owner=parents[0]
        return group,xy,owner,members
    group,anchor,owner,members=parent(keep)
    if split:
        other,=others
        if any(len(p.matching(other,a,b)) for p in (province,polity)):raise ValueError('Occupied new point')
        if level==1:polity.set(other,a,b,owner)
        else:
            if group is None:
                group=parts.next_id
                province.set(anchor,a,b,group)
            province.set(other,a,b,group)
        return
    for other in others:
        retired,xy,old,children=parent(other)
        if old!=owner or other==anchor:raise ValueError('Cannot retire parent or cross sovereignty')
        if group is not None and group==retired:
            if level!=2:raise ValueError('Expected a county merge')
            province.set(other,a,b,None)
            members.remove(other)
        else:
            if level==2 and retired is not None:raise ValueError('Different province')
            polity.set(xy,a,b,None)
            province.set(other,a,b,None)
            children.remove(other)
            if children and group is None:
                group=parts.next_id
                province.set(anchor,a,b,group)
            for p in children:province.set(p,a,b,group)
            members.update(children)
    if group is not None and len(members)==1:province.set(anchor,a,b,None)


def stage_points(root,draft,report,layers):
    with closing(bp.fs.reader(bp.DATA)) as db:files=logical_files(db)
    changes=partitions(bp.windows(bp.ed.active(),draft,report,layers),report,layers)
    changes.sources(root,files,report['source'],write=True)
