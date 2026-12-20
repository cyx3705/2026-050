"""DATA-017 / MAP-TRAFFIC-001: verify the road package and native solver on a small fixture."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

from regions.region_index_io import ROOT
from storage.field_sources import cache as products

from transport import build_osm_roads as roads

OSM = """<osm version="0.6">
<node id="1" lat="-0.04" lon="0"/><node id="2" lat="0.04" lon="0"/>
<node id="3" lat="0" lon="179.99"/><node id="4" lat="0" lon="-179.99"/>
<node id="5" lat="-0.04" lon="-0.0359326"/><node id="6" lat="0.04" lon="-0.0359326"/>
<node id="7" lat="-0.04" lon="0.0359326"/><node id="8" lat="0.04" lon="0.0359326"/>
<node id="9" lat="-0.04" lon="-0.0718652"/><node id="10" lat="0.04" lon="-0.0718652"/>
<node id="11" lat="-0.04" lon="0.0718652"/><node id="12" lat="0.04" lon="0.0718652"/>
<way id="10"><nd ref="1"/><nd ref="2"/><tag k="highway" v="motorway"/></way>
<way id="11"><nd ref="3"/><nd ref="4"/><tag k="highway" v="secondary"/></way>
<way id="12"><nd ref="2"/><nd ref="3"/><tag k="highway" v="primary"/><tag k="access" v="private"/></way>
<way id="13"><nd ref="1"/><nd ref="3"/><tag k="highway" v="proposed"/></way>
<way id="14"><nd ref="5"/><nd ref="6"/><tag k="highway" v="trunk"/></way>
<way id="15"><nd ref="7"/><nd ref="8"/><tag k="highway" v="primary"/></way>
<way id="16"><nd ref="9"/><nd ref="10"/><tag k="highway" v="secondary"/></way>
<way id="17"><nd ref="11"/><nd ref="12"/><tag k="highway" v="tertiary"/></way>
</osm>"""


def request(identifier: int, traffic: str | None) -> bytes:
    params = dict(x0="-16000", x1="16000", y0="-4000", y1="4000", width="17", height="9")
    if traffic is not None:
        params["traffic"] = traffic
    header = json.dumps(dict(id=identifier, version=1, operation="frontline.grid", params=params)).encode()
    return struct.pack("<I", len(header)) + header


def responses(data: bytes):
    while data:
        length, = struct.unpack_from("<I", data)
        offset = length + 4
        header = json.loads(data[4:offset])
        end = offset + header["payloadBytes"]
        yield header["outcome"], data[offset:end]
        data = data[end:]


def fixture(base):
    """A flat global overview keyed by five independent native sources."""
    import sqlite3
    from contextlib import closing
    from storage.field_store import CHUNK, SCHEMA, ingest, catalog
    with closing(sqlite3.connect(catalog(base))) as db,db:
        db.executescript(SCHEMA)
        db.execute("INSERT INTO active VALUES(1,'test')")
        def register(name,obj):
            db.execute("INSERT INTO files VALUES('test',?,?)",(name,obj))
        for field in ('内水场','交通场'):
            for p in (base/field).iterdir():
                register(field+'/'+p.name,ingest(db,base,p,field+'/'+p.name))
        meta=base/'field.json'
        meta.write_bytes(b'{}')
        zero=base/'zero'
        zero.write_bytes(bytes(CHUNK))
        from storage.compile_display import sources
        # A single zero block repeated in every tile of each independent pack.
        block=zero.read_bytes()
        key=hashlib.sha256(block).hexdigest()
        digest=hashlib.sha256()
        for _ in range(8192):
            digest.update(block)
        grid=digest.hexdigest()
        db.execute('INSERT INTO objects VALUES(?,?)',(grid,8192*CHUNK))
        db.executemany('INSERT INTO pieces VALUES(?,?,?)',((grid,i*CHUNK,key) for i in range(8192)))
        register('边界场/exterior.bin',ingest(db,base,zero,'边界场/exterior.bin'))
        for name in ('内水场','高度场','经济场','景观场'):
            register(name+'/field.json',ingest(db,base,meta,name+'/field.json'))
            ingest(db,base,zero,name+'/zero')
            register(name+'/tiles.bin',grid)
        # frontline.grid also requires the compiled overview for the same sources.
        inputs=sources(db,'global')
        token=hashlib.sha256(''.join(inputs.values()).encode()).hexdigest()
        display=base.parent/'grid-cache'/'display-v3'/'global'/token
        display.mkdir(parents=True)
        (display/'manifest.json').write_text(json.dumps(dict(inputs=inputs)))
        with (display/'overview.bin').open('wb') as stream:
            stream.truncate(2048*1024*4*4)


def main():
    cache = products.cache_root()
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="nomos-traffic-", dir=cache) as scratch:
        base = Path(scratch)/"data"
        base.mkdir()
        source = base / "roads.osm"
        source.write_text(OSM, encoding="utf-8")
        transport = base / "交通场"
        transport.mkdir()
        roads.compile_roads(source, source, transport)
        revision = json.loads((transport / "latest.json").read_text())["revision"]
        metadata = json.loads((transport / f"transport-{revision}.json").read_text(encoding="utf-8"))
        binary = transport / metadata["file"]
        assert roads.digest_file(binary) == metadata["sha256"]
        assert metadata["source"]["sha256"] == roads.digest_file(source)
        core = {name: value for name, value in metadata.items() if name not in ("file", "revision")}
        assert hashlib.sha256(roads.json_bytes(core)).hexdigest() == revision
        assert metadata["ways"] == {"motorway": 1, "trunk": 1, "primary": 1, "secondary": 2, "tertiary": 1}
        segments = np.fromfile(binary, dtype="<f4").reshape(-1, 6)
        assert len(segments) == 10
        assert np.max(np.abs(segments[:, 0] - segments[:, 2])) < 1200, "dateline split"
        assert sum(tile["count"] for tile in metadata["overviewTiles"]) == 3

        water = base / "内水场"
        water.mkdir()
        (water / "water-lines.json").write_text('{"tiles":[{"origin":[0,0],"bounds":[-1,-1,1,1],"offset":0,"count":1}]}')
        (water / "water-lines.bin").write_bytes(struct.pack("<6f", -16000, 0, 16000, 0, 0, 0))
        fixture(base)
        binary = ROOT.parent / "2026-052-NomosCore/b-code-内核/build/NomosCompute.exe"
        batch = b"".join(request(i, rev) for i, rev in enumerate((None, revision, None, "b" * 64), 1))
        run = subprocess.run([binary, base], env=dict(os.environ,NOMOS_GRID_CACHE=str(base.parent/"grid-cache")), input=batch, capture_output=True, check=True)
        (ok, legacy), (road_ok, reduced), (restored, replayed), (missing, reason) = responses(run.stdout)
        assert (ok, road_ok, restored, missing) == (0, 0, 0, 2)
        assert reason == b"Requested transport index is unavailable"
        assert replayed == legacy
        before, after = (np.frombuffer(values, "<f4").reshape(9, 17) for values in (legacy, reduced))
        assert np.isfinite(after).all() and np.all(after <= before)
        grade_columns = [8, 6, 10, 4, 12]
        relief = 1 - after[4, grade_columns] / before[4, grade_columns]
        np.testing.assert_allclose(relief, [.70, .55, .40, .30, .20], atol=1e-6)
        assert after[4, 8] < after[4, 9] < before[4, 9]
        assert after[4, 0] == before[4, 0]
        print(f"DATA-017 / MAP-TRAFFIC-001: {np.round(relief * 100).astype(int).tolist()}% relief by road class")


if __name__ == "__main__":
    main()
