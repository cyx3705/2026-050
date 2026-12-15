"""OSM way and relation names. Keep original spellings and explicit provenance."""
import json
import sqlite3
import osmium

SCHEMA = """
CREATE TABLE relations (
    id INTEGER PRIMARY KEY, kind TEXT, name TEXT, wikidata TEXT, aliases TEXT
);
CREATE TABLE members (
    relation_id INTEGER NOT NULL, position INTEGER NOT NULL, way_id INTEGER NOT NULL, role TEXT NOT NULL,
    PRIMARY KEY(relation_id, position)
) WITHOUT ROWID;
CREATE TABLE ways (
    id INTEGER PRIMARY KEY, kind TEXT NOT NULL, name TEXT, name_source TEXT, name_relation INTEGER,
    wikidata TEXT, aliases TEXT, first_node INTEGER NOT NULL, last_node INTEGER NOT NULL
);
"""

# Preserve source tags. Never combine rivers just because their names match.
OTHER_NAMES = ('official_name', 'loc_name', 'int_name', 'name:en', 'alt_name')


def read_names(tags):
    name = (tags.get('name') or '').strip()
    aliases = {t.k: t.v for t in tags if t.k in OTHER_NAMES or t.k.startswith('name:')}
    return (name or None, tags.get('wikidata'),
            json.dumps(aliases, ensure_ascii=False, separators=(',', ':')) if aliases else None)


def compile_names(source, dest):
    db = sqlite3.connect(dest)
    try:
        db.executescript('PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA cache_size=-131072;' + SCHEMA)
        for rel in osmium.FileProcessor(source, osmium.osm.RELATION):
            kind = rel.tags.get('waterway')
            if rel.tags.get('type') != 'waterway' or kind not in (None, 'river', 'canal'):
                continue
            db.execute('INSERT INTO relations VALUES(?,?,?,?,?)', (rel.id, kind, *read_names(rel.tags)))
            db.executemany('INSERT INTO members VALUES(?,?,?,?)',
                           ((rel.id, i, m.ref, m.role) for i, m in enumerate(rel.members) if m.type == 'w'))
        db.execute('CREATE INDEX by_member ON members(way_id)')
        # Only direct, unique main-channel membership can supply a missing name.
        # Side streams, tributaries and multiple relations remain separate evidence.
        db.execute("""CREATE TEMP TABLE main AS
            SELECT m.way_id, min(r.id) AS id, r.kind, r.name
            FROM members m JOIN relations r ON r.id=m.relation_id
            WHERE m.role IN ('','main_stream')
            GROUP BY m.way_id HAVING count(DISTINCT r.id)=1 AND r.name IS NOT NULL""")
        db.execute('CREATE UNIQUE INDEX main_way ON main(way_id)')
        count = 0
        for w in osmium.FileProcessor(source, osmium.osm.WAY):
            kind = w.tags.get('waterway')
            if kind not in ('river', 'canal') or len(w.nodes) < 2:
                continue
            name, wikidata, aliases = read_names(w.tags)
            origin = 'name' if name else None
            relation = None
            if not name:
                for key in OTHER_NAMES[:-1]:
                    value = (w.tags.get(key) or '').strip()
                    if value:
                        name, origin = value, key
                        break
            if not name:
                match = db.execute('SELECT id,name FROM main WHERE way_id=? AND (kind=? OR kind IS NULL)',
                                   (w.id, kind)).fetchone()
                if match:
                    relation, name = match
                    origin = 'relation'
            db.execute('INSERT INTO ways VALUES(?,?,?,?,?,?,?,?,?)',
                       (w.id, kind, name, origin, relation, wikidata, aliases, w.nodes[0].ref, w.nodes[-1].ref))
            count += 1
            if count % 500000 == 0:
                print(f"Indexed {count:,} ways", flush=True)
        print('Names by class:', db.execute(
            'SELECT kind,name_source,count(*) FROM ways GROUP BY kind,name_source').fetchall(), flush=True)
        db.execute('CREATE INDEX by_name ON ways(name) WHERE name IS NOT NULL')
        db.execute('CREATE INDEX by_relation_name ON relations(name) WHERE name IS NOT NULL')
        db.commit()
    finally:
        db.close()
