"""NOMOS-BOUNDARY-HOT-001. Stage and atomically append an incremental boundary revision."""
from contextlib import closing
from pathlib import Path
from uuid import uuid4
from hashlib import sha256
import argparse,io,json,os,sqlite3

from storage import boundary_projection as bp, field_store as fs,pack_gc
from storage.field_sources import DATA,cache,logical_files
from storage.publish_point_delta import head
from storage.point_names import HISTORY_INDEX, encode, history_index, polity_projection

LIVE=Path(DATA).resolve()


class Tail(io.BytesIO):
    def __init__(self,layer):
        super().__init__()
        self.name=fs.pack_path(LIVE,layer)
        self.start=self.name.stat().st_size

    def tell(self):
        return self.start+super().tell()


class Inserts:
    """Record the block writer's ordered inserts once, outside the live write lock."""
    def __init__(self,db,base):
        self.db,self.base=db,base
        self.steps=[]
        self.tails={}

    def execute(self,sql,args):
        if sql.startswith('INSERT'):self.steps.append((sql,args))
        if sql.startswith('SELECT') and self.base.execute(sql,args).fetchone():
            return self.base.execute(sql,args)
        return self.db.execute(sql,args)

    def executemany(self,sql,args):
        args=list(args)
        self.steps.append((sql,args))
        return self.db.executemany(sql,args)

    def collect(self,root,changes):
        from nomos_fields import extent_key,layout_id
        layouts={}
        for path,h in changes.items():
            layer,leaf=path.split('/',1)
            if leaf.startswith('extent-'):
                _,digest,pos,start,n=leaf.split('-')
                layouts.setdefault(digest,[]).append((int(pos),h,int(start),int(n)))
        for key,obj in sorted(changes.items()):
            if self.db.execute('SELECT 1 FROM objects WHERE hash=?',(obj,)).fetchone():continue
            if self.base.execute('SELECT 1 FROM objects WHERE hash=?',(obj,)).fetchone():
                self.db.execute('INSERT INTO objects SELECT ?,?',(obj,self.base.execute(
                    'SELECT size FROM objects WHERE hash=?',(obj,)).fetchone()[0]))
                self.db.executemany('INSERT INTO pieces VALUES(?,?,?)',self.base.execute(
                    'SELECT * FROM pieces WHERE object=?',(obj,)))
                continue
            if obj in layouts:
                parts=sorted(layouts[obj])
                if layout_id(parts)!=obj:raise ValueError('Range identity mismatch')
                self.execute('INSERT OR IGNORE INTO objects VALUES(?,?)',(obj,sum(p[3] for p in parts)))
                continue
            if key.startswith(bp.P):
                source=cache.point_object(obj)
                total=sha256()
                pieces=[]
                with source.open('rb') as f:
                    while block:=f.read(fs.CHUNK):
                        total.update(block)
                        pieces.append((obj,f.tell()-len(block),fs.hash_bytes(block)))
                if total.hexdigest()!=obj:raise ValueError('Bad point product '+key)
                if self.execute('INSERT OR IGNORE INTO objects VALUES(?,?)',(obj,source.stat().st_size)).rowcount:
                    self.executemany('INSERT INTO pieces VALUES(?,?,?)',pieces)
            else:
                layer=key.split('/')[0]
                tail=self.tails.setdefault(layer,Tail(layer))
                path=key
                if '/extent-' in key:
                    identity=key.split('/extent-',1)[1].split('-',1)[0]
                    path,=[name for name,h in changes.items() if h==identity and name.startswith(layer+'/')]
                with (root/path).open('rb') as f:
                    if fs.intern(self,tail,f)!=obj:raise ValueError('Bad source '+key)

    def spatial(self,root,changes,files):
        """The spatial table is keyed by directory object, including moved offsets."""
        import math
        def geo(x,y):
            return math.degrees(x/6378137),math.degrees(math.atan(math.sinh(y/6378137)))
        def entries():
            src='边界场/field.json'
            if src in changes:
                meta=json.loads((root/src).read_bytes())
                for i,p in enumerate(meta['pages']):
                    x,y,u,v=p['bounds']
                    yield (files[src],'boundary',str(i),'边界场/edges.bin',p['offset'],p['size'],*geo(x,y),*geo(u,v))
                yield (files[src],'exterior','0','边界场/exterior.bin',0,meta['exterior']['size'],-180,-90,180,90)
            if bp.ADMIN in changes:
                info=json.loads(cache.point_object(files[bp.ADMIN]).read_bytes())
                for i,p in enumerate(info['chunks']):
                    yield (files[bp.ADMIN],'chunks',str(i),bp.SEG,p['offset'],p['count']*32,*p['bounds'])
            if bp.PLAN in changes:
                plan=json.loads(cache.point_object(files[bp.PLAN]).read_bytes())
                for i,p in enumerate(plan['history']['records']):
                    x,y,u,v=p['bounds']
                    yield (files[bp.PLAN],'history',str(i),bp.SHAPES,p['byteOffset'],p['byteLength'],*geo(x,y),*geo(u,v))
        self.executemany('INSERT OR IGNORE INTO spatial VALUES(?,?,?,?,?,?,?,?,?,?)',entries())

    def install(self,db):
        for tail in self.tails.values():
            with tail.name.open('ab') as f:
                if f.tell()!=tail.start:raise ValueError('Package moved')
                f.write(tail.getbuffer())
                f.flush()
                os.fsync(f.fileno())
            with tail.name.open('rb') as f:
                f.seek(tail.start)
                if f.read()!=tail.getbuffer():raise ValueError('Package verification failed')
        for sql,args in self.steps:
            (db.executemany if isinstance(args,list) else db.execute)(sql,args)


def revision(files):
    return fs.hash_bytes(json.dumps([fs.GRID,sorted(files.items())],separators=(',',':')).encode())


def switch(db,parent,files):
    rev=revision(files)
    db.execute('INSERT INTO revisions VALUES(?,?,1,?)',(rev,parent,json.dumps(fs.GRID)))
    db.executemany('INSERT INTO files VALUES(?,?,?)',[(rev,k,v) for k,v in sorted(files.items())])
    if db.execute('UPDATE active SET rev=? WHERE id=1 AND rev=?',(rev,parent)).rowcount!=1:
        raise ValueError('Stale boundary revision')
    if logical_files(db)!=files:raise ValueError('Unexpected catalog entries')
    return rev


def bind_history_index(db,root,files,changes):
    """Compile the directory pointer together with each incremental history revision."""
    key=HISTORY_INDEX
    raw=b''.join(fs.chunks(db,LIVE,files[key],layer=key.split('/')[0]))
    payload=cache.point_object(files[bp.PLAN]).read_bytes()
    if fs.hash_bytes(raw)!=files[key] or fs.hash_bytes(payload)!=files[bp.PLAN]:
        raise ValueError('Corrupt polity history input')
    plan=polity_projection(json.loads(payload))
    pins=fs.logical_keys(plan['inputs'])
    if key in pins or any(files.get(k)!=v for k,v in pins.items()):
        raise ValueError('Stale polity history inputs')
    previous=json.loads(raw)
    index=history_index(previous,plan)
    if index!=previous:
        data=encode(index)
        target=root/key
        with cache.write_space(len(data)):
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                if target.read_bytes()!=data:raise ValueError('Conflicting staged history index')
            else:
                with target.open('xb') as stream:stream.write(data)
        changes[key]=files[key]=fs.hash_bytes(data)


def candidate(root,projection,stage,*,reindex=False):
    parent=projection['parent']
    source=pack_gc.state(LIVE)
    with closing(fs.reader(LIVE)) as db:
        db.execute('BEGIN')
        if head(db)!=parent or db.execute('PRAGMA journal_mode').fetchone()!=('delete',):
            raise ValueError('Stale source or unexpected journal mode')
        files=logical_files(db)
        for key in projection['removed']:del files[key]
        changes=projection['changes'].copy()
        if HISTORY_INDEX in changes:
            raise ValueError('The polity history index is generated from the projection')
        files.update(changes)
        if bp.PLAN in changes or reindex:
            bind_history_index(db,root,files,changes)
        if reindex and set(changes)!={HISTORY_INDEX}:
            raise ValueError('Expected a single polity history index change')
        with cache.write_space(160<<20):
            stage.mkdir()
            with closing(sqlite3.connect(fs.catalog(stage))) as out:
                out.executescript(fs.SCHEMA)
                edits=Inserts(out,db)
                with out:
                    # A candidate carries only pinned metadata and newly written pieces.
                    out.execute('INSERT INTO active VALUES(1,?)',(parent,))
                    out.execute('INSERT INTO revisions VALUES(?,NULL,1,?)',(parent,json.dumps(fs.GRID)))
                    out.executemany('INSERT INTO objects VALUES(?,?)',db.execute(
                        'SELECT hash,size FROM objects WHERE hash IN (SELECT object FROM files WHERE rev=?)',(parent,)))
                    # Resolve ordinary and ranged backing objects identically on
                    # every generation, including a second edit of a split file.
                    out.executemany('INSERT OR IGNORE INTO pieces VALUES(?,?,?)',db.execute(
                        'SELECT p.* FROM pieces p JOIN files f ON f.object=p.object '
                        'WHERE f.rev=? AND f.path GLOB ?',(parent,bp.P+'*')))
                    edits.collect(root,changes)
                    edits.spatial(root,changes,files)
                    rev=switch(out,parent,files)
                if out.execute('PRAGMA quick_check').fetchone()!=('ok',):raise ValueError('Invalid catalog')
    print('Candidate',stage,rev,{k:len(v.getbuffer()) for k,v in edits.tails.items()},flush=True)
    return source,files,edits


def activate(stage,files,edits):
    from storage.boundary_products import dependencies,verify,smoke
    report=cache.finished_job(LIVE,stage)
    parent,rev=report['parent'],report['rev']
    # A receipt can predate the gate, or a referenced page can disappear
    # between sealing and activation. Check before appending any pack bytes.
    required=tuple(dependencies(files))
    with closing(fs.reader(stage)) as candidate:
        if head(candidate)!=rev or logical_files(candidate)!=files:raise ValueError('Incorrect candidate')
        for product in required:verify(candidate,product)
    with closing(sqlite3.connect(fs.catalog(LIVE).as_uri()+'?mode=rw',uri=True,timeout=30)) as db:
        with db:
            db.execute('BEGIN IMMEDIATE')
            if pack_gc.state(LIVE)!=report['source'] or pack_gc.state(stage)!=report['candidate'] or head(db)!=parent:
                raise ValueError('Candidate expired')
            if set(dependencies(logical_files(db)))-set(required):
                raise ValueError('Removed boundary dependencies')
            edits.install(db)
            if switch(db,parent,files)!=rev:raise ValueError('Incorrect head')
        try:
            db.execute('BEGIN IMMEDIATE')
            if head(db)!=rev:raise ValueError('Active revision moved')
            smoke(LIVE,required)
            cache.promote_bindings(LIVE,stage,report)
        except BaseException:
            with db:
                if db.execute('UPDATE active SET rev=? WHERE id=1 AND rev=?',(parent,rev)).rowcount:
                    db.execute('DELETE FROM files WHERE rev=?',(rev,))
                    db.execute('DELETE FROM revisions WHERE id=?',(rev,))
            raise
        finally:
            db.rollback()


def seal(stage,parent,source,files,incidence=None,*,sources_only=False):
    rev=revision(files)
    with closing(fs.reader(stage)) as db:
        if head(db)!=rev or logical_files(db)!=files or db.execute('PRAGMA quick_check').fetchone()!=('ok',):
            raise ValueError('Catalog verification failed')
    from storage.boundary_products import products
    products(LIVE,stage,incidence,sources_only=sources_only)
    if pack_gc.state(LIVE)!=source:raise ValueError('Source moved during verification')
    cache.finish_job(LIVE,stage,source=source,candidate=pack_gc.state(stage),parent=parent,rev=rev)


def bind_name_headers(root,base,files,append_names=None):
    """Point headers carry both text and geometry bindings. Reuse unchanged text only."""
    from storage import admin_imprint as ai
    if not bp.pu.IMPRINTS.intersection(base):return
    prior=bp.mg.read(ai.PROVINCE+'/points.json')
    old=ai.sources(base,prior)
    fields=('labels',) if append_names else ('labels','history')
    for layer,fields in ((ai.PROVINCE,fields),(ai.POLITY,('polities','territoryNames','historicalNames'))):
        key=layer+'/points.json'
        if base[key]==files[key]:continue
        before=bp.mg.read(key)
        after=json.loads((root/key).read_bytes())
        if any(before.get(k)!=after.get(k) for k in fields):raise ValueError('Changed name source '+key)
    current=ai.sources(files,json.loads((root/ai.PROVINCE/'points.json').read_bytes()) if append_names else prior)
    for key in sorted(bp.pu.IMPRINTS):
        layer=key.split('/')[0]
        meta=bp.mg.read(key)
        if meta['sources']!=old or meta['sha256']!=files[layer+'/'+ai.INK]:
            raise ValueError('Stale name source '+key)
        if append_names:append_names(root,files,meta,bp.mg.read(ai.POLITY+'/points.json')['polities'])
        raw=encode(dict(meta,sources=current))
        with cache.write_space(len(raw)):
            (root/key).parent.mkdir(exist_ok=True)
            (root/key).write_bytes(raw)
        files[key]=fs.hash_bytes(raw)


def publish(root,install=False,*,refinement=None,administration=None):
    root=cache.require_staging(root.resolve(strict=True))
    if root.parent!=cache.workspace(LIVE):raise ValueError('Foreign source job')
    stage=cache.require_staging(cache.workspace(LIVE)/('boundary-publish-'+uuid4().hex))
    with cache.job_lease('boundary-local'):
        with closing(fs.reader(LIVE)) as db:
            db.execute('BEGIN')
            parent=head(db)
            base=logical_files(db)
        files=base.copy()
        stats,incidence=bp.bind_sources(root,parent,files,refinement=refinement,administration=administration)
        if administration:administration.verify(root,base,files)
        bind_name_headers(root,base,files,getattr(administration,'append_names',None))
        changes={k:v for k,v in files.items() if base.get(k)!=v}
        removed=base.keys()-files.keys()
        if not changes or any(k.split('/')[0] not in ('边界场',*bp.pu.LAYERS) for k in (*changes,*removed)):
            raise ValueError('Expected only boundary and point sources')
        source,files,edits=candidate(root,dict(parent=parent,changes=changes,removed=removed),stage)
        seal(stage,parent,source,files,incidence,sources_only=True)
        if install:activate(stage,files,edits)
        return dict(parent=parent,revision=revision(files),activated=install,stage=str(stage),windows=stats)


def audit_periods():
    """Check every dated source span against the installed page associations."""
    from storage import boundary_links as bl, compile_display as cd
    with closing(fs.reader(LIVE)) as db:
        db.execute('BEGIN')
        parent=head(db)
        files=logical_files(db)
        inputs,_,target=cd.display_revision(db,cd.LINKS)
        cd.check_manifest(target,inputs)
    totals=bl.audit(DATA,target,files)
    with closing(fs.reader(LIVE)) as db:
        if head(db)!=parent:raise ValueError('Active source changed during audit')
    print('Audited',parent,flush=True)
    return totals


def repair_index(approved=None):
    """Prepare a count-only correction, preserving all source and projection objects."""
    with cache.job_lease('boundary-local'):
        with closing(fs.reader(LIVE)) as db:
            db.execute('BEGIN')
            parent,before=head(db),logical_files(db)
        work=cache.workspace(LIVE)
        root=cache.require_staging(work/('boundary-edit-'+uuid4().hex))
        stage=cache.require_staging(work/('boundary-publish-'+uuid4().hex))
        source,after,edits=candidate(root,dict(parent=parent,changes={},removed=[]),stage,reindex=True)
        if after!={**before,HISTORY_INDEX:after[HISTORY_INDEX]}:
            raise ValueError('Unexpected catalog delta')
        seal(stage,parent,source,after,sources_only=True)
        rev=revision(after)
        if approved is not None:
            if approved!=rev:raise ValueError('Candidate changed after audit')
            activate(stage,after,edits)
        return dict(parent=parent,revision=rev,stage=str(stage),source=str(root),activated=approved is not None,
                    previous=before[HISTORY_INDEX],index=after[HISTORY_INDEX])


def retire_perimeters(approved=None):
    """One-way catalog migration. Keep the complete parent revision for rollback."""
    from storage import boundary_links as bl, compile_display as cd, admin_imprint as ai
    from storage.publish_point_delta import KEY
    with cache.job_lease('boundary-local'):
        with closing(fs.reader(LIVE)) as db:
            db.execute('BEGIN')
            parent,files=head(db),logical_files(db)
        plan=json.loads(cache.point_object(files[bp.PLAN]).read_bytes())
        if any(files[k]!=v for k,v in plan['inputs'].items()):raise ValueError('Stale projection')
        removed=[bp.P+'region-perimeters.'+suffix for suffix in ('bin','json')]
        for k in removed:
            if plan['inputs'].pop(k)!=files[k]:raise ValueError(k)
        plan['boundaryUpdate']=dict(previous=files[bp.PLAN],source=files['边界场/edges.bin'],
            priorEdges=files['边界场/edges.bin'],windows=[],grades=[])
        changes={}
        bp.cache_json(bp.PLAN,plan,changes)
        release=bp.mg.read(KEY)
        bp.cache_json(KEY,bp.rebase_edits(release,files[bp.PLAN],changes[bp.PLAN],{}),changes)
        work=cache.workspace(LIVE)
        root=cache.require_staging(work/('boundary-edit-'+uuid4().hex))
        stage=cache.require_staging(work/('boundary-publish-'+uuid4().hex))
        sources=ai.sources(files,bp.mg.read(ai.PROVINCE+'/points.json'))
        for key in sorted(bp.pu.IMPRINTS):
            meta=bp.mg.read(key)
            if meta['sources']!=sources or meta['sha256']!=files[key.split('/')[0]+'/'+ai.INK]:
                raise ValueError('Stale name index '+key)
            meta['sources'][bp.PLAN]=changes[bp.PLAN]
            raw=bp.encode(meta)
            changes[key]=fs.hash_bytes(raw)
            with cache.write_space(len(raw)):
                (root/key).parent.mkdir(parents=True,exist_ok=True)
                (root/key).write_bytes(raw)
        source,after,edits=candidate(root,dict(parent=parent,changes=changes,removed=removed),stage)
        if after!={k:changes.get(k,v) for k,v in files.items() if k not in removed}:
            raise ValueError('Unexpected catalog delta')
        bp.pu.validate_mapping(plan,after)
        seal(stage,parent,source,after,None)
        rev=revision(after)
        with closing(fs.reader(stage)) as db:
            _,token,target=cd.display_revision(db,cd.LINKS)
            cd.build(db=db,product=cd.LINKS,check=True,root=stage)
        if approved is None:
            bl.audit(DATA,target,after)
        else:
            if approved!=rev:raise ValueError('Candidate changed after audit')
            activate(stage,after,edits)
        print('Activated' if approved else 'Audited',rev,token,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('source',type=Path,nargs='?')
    mode.add_argument('--retire-perimeters',action='store_true')
    mode.add_argument('--repair-index',action='store_true')
    mode.add_argument('--audit-periods',action='store_true')
    p.add_argument('--verified-revision')
    p.add_argument('--activate',action='store_true')
    args=p.parse_args()
    if args.audit_periods:
        if args.activate or args.verified_revision:p.error('Audit is read only')
        audit_periods()
    elif args.repair_index:
        if args.activate!=bool(args.verified_revision):p.error('Activation requires the audited revision')
        print(json.dumps(repair_index(args.verified_revision)))
    elif args.retire_perimeters:
        if args.activate!=bool(args.verified_revision):p.error('Activation requires the audited revision')
        retire_perimeters(args.verified_revision)
    else:
        print(json.dumps(publish(args.source,args.activate)))
