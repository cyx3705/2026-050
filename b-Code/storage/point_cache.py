"""NOMOS-CACHE-001. External immutable point geometry, addressed by object hash."""
from contextlib import closing
from hashlib import sha256
import os
import sqlite3

from storage.field_store import CHUNK, catalog, chunks, filehash, hash_bytes, pack_path, reader
from nomos_fields import LEGACY_POINT_PREFIX, POINT_PREFIX, cache, decode_block

PROVINCE = '省份归属场'


def store_cache(db, source, expected=None):
    obj = expected or filehash(source)
    size = source.stat().st_size
    with source.open('rb') as f:
        cache.publish_point(iter(lambda: f.read(8 << 20), b''), obj)
    if cache.point_object(obj).stat().st_size != size or filehash(source) != obj:
        raise ValueError('Source changed during point cache installation')
    if db.execute('INSERT OR IGNORE INTO objects VALUES(?,?)', (obj,size)).rowcount:
        with cache.point_object(obj).open('rb') as f:
            db.executemany('INSERT INTO pieces VALUES(?,?,?)',
                           ((obj,pos,hash_bytes(f.read(CHUNK))) for pos in range(0,size,CHUNK)))
    return obj


def check_external(db):
    from nomos_fields import physical_ranges
    rows=list(db.execute("SELECT rev,path,object,size FROM files JOIN objects ON object=hash WHERE path GLOB ? OR path GLOB ?",
                         (POINT_PREFIX+'*', LEGACY_POINT_PREFIX+'*')))
    seen=set()
    for rev,path,obj,size in rows:
        if physical_ranges(db,path.split('/')[0],obj,size,rev) or obj in seen:continue
        seen.add(obj)
        if cache.point_object(obj).stat().st_size != size:
            raise ValueError('Incorrect point cache size '+obj)
    # Allow only source blocks in the province pack, including historical sources.
    query = """SELECT hash FROM blocks WHERE layer=? EXCEPT
               SELECT block FROM pieces WHERE object IN
                 (SELECT object FROM files WHERE path GLOB ? AND path NOT GLOB ?)"""
    if db.execute(query,(PROVINCE,PROVINCE+'/*',LEGACY_POINT_PREFIX+'*')).fetchone():
        raise ValueError('Unexpected cached blocks in province source pack')
    return len(seen)


def split(root, output):
    """Migrate every revision to an isolated catalog. Never modify the input."""
    output.mkdir(parents=True, exist_ok=False)
    with closing(reader(root)) as db, closing(sqlite3.connect(catalog(output))) as dst:
        db.execute('BEGIN')
        db.backup(dst)
        paths = db.execute("SELECT DISTINCT path,object FROM files WHERE path GLOB ?",(PROVINCE+'/*',)).fetchall()
        caches = {obj for name,obj in paths if name.startswith(LEGACY_POINT_PREFIX)}
        sources = {obj for name,obj in paths if not name.startswith(LEGACY_POINT_PREFIX)}
        if not caches or not sources:
            raise ValueError('Missing point data')
        for obj in sorted(caches):
            cache.publish_point(chunks(db,root,obj,layer=PROVINCE),obj)
        needed = dict(row for obj in sources for row in db.execute(
            'SELECT block,min(?,size-pos) FROM pieces JOIN objects ON object=hash WHERE object=?',
            (CHUNK,obj)))
        with dst, pack_path(root,PROVINCE).open('rb') as old, pack_path(output,PROVINCE).open('xb') as new:
            dst.execute('DELETE FROM blocks WHERE layer=?',(PROVINCE,))
            for block,pos,size in db.execute('SELECT hash,pos,size FROM blocks WHERE layer=? ORDER BY pos',(PROVINCE,)):
                if block not in needed:
                    continue
                old.seek(pos)
                data=old.read(size)
                if len(data)!=size:
                    raise ValueError('Invalid province block '+block)
                decode_block(data,needed.pop(block),block)
                dst.execute('INSERT INTO blocks VALUES(?,?,?,?)',(PROVINCE,block,size,new.tell()))
                new.write(data)
            if needed:
                raise ValueError('Incomplete source pack')
            new.flush()
            os.fsync(new.fileno())
        check_external(dst)
        for name,obj in paths:
            check=sha256()
            layer=cache.POINT_LAYER if name.startswith(LEGACY_POINT_PREFIX) else PROVINCE
            for block in chunks(dst,output,obj,layer=layer):
                check.update(block)
            if check.hexdigest()!=obj:
                raise ValueError('Incorrect migrated object '+name)
        print(len(caches),'cached objects,',len(sources),'source objects,',pack_path(output,PROVINCE).stat().st_size,'source bytes')
