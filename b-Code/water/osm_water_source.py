"""Extract only river/canal ways, their nodes and waterway relations from Planet."""
from project_paths import PROJECT_ROOT
from storage.field_sources import BuildPath, cache as products, BUILD
from pathlib import Path
import hashlib
import osmium

ROOT = PROJECT_ROOT
PLANET = BuildPath(ROOT) / "b-Data/源数据/90g数据暂存/planet-261116.osm.pbf"
WATER = BUILD / "内水场"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def extract(planet=PLANET, cache=None):
    stat = planet.stat()
    key = hashlib.sha256(f"{planet.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()
    folder = products.require_staging(Path(cache)/key) if cache else products.asset('osm.water',key)
    folder.mkdir(parents=True, exist_ok=True)
    ways = folder / "ways.osm.pbf"
    nodes = folder / "nodes.osm.pbf"
    pool = osmium.io.ThreadPool(12)
    def select(path, types, selector):
        print(f"Extracting {path.name} from {planet.name}", flush=True)
        with products.pending_file(path) as pending:
            with osmium.io.Reader(planet, types, pool) as reader, osmium.SimpleWriter(pending, thread_pool=pool) as writer:
                osmium.apply(reader, selector, writer)
            if planet.stat().st_mtime_ns != stat.st_mtime_ns or pending.stat().st_size < 100:
                raise ValueError("Source changed or empty extraction")
        print(f"{path.name}: {path.stat().st_size:,} bytes", flush=True)
    if not ways.exists():
        select(ways, osmium.osm.WAY | osmium.osm.RELATION,
               osmium.filter.TagFilter(("waterway","river"), ("waterway","canal"), ("type","waterway")))
    if not nodes.exists():
        ids = osmium.IdTracker()
        for way in osmium.FileProcessor(ways, osmium.osm.WAY):
            ids.add_references(way)
        print(f"Referenced nodes: {len(ids.node_ids()):,}", flush=True)
        select(nodes, osmium.osm.NODE, ids.id_filter())
    return ways, nodes


if __name__ == "__main__":
    print(extract())
