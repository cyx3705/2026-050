"""DATA-028: small, source-described northern North America frontier layers.

All emitted geometries are approximate land polygons in EPSG:4326.  They are
evidence overlays, not a replacement for the atlas sovereignty polygons.
"""
from functools import cache
from io import BytesIO
from collections import defaultdict, deque
import json
from pathlib import Path
from zipfile import ZipFile

import shapefile
import shapely as sh
from shapely.geometry import LineString, Polygon, box, shape


ROOT = Path(__file__).resolve().parent.parent
ADMIN1 = ROOT / "b-Data/源数据/NaturalEarth/5.1.1/ne_10m_admin_1_states_provinces.zip"
HYDRO = ROOT / "b-Data/源数据/HydroBASINS/v1c/hybas_na_lev12_v1c.zip"
HYDRO_SHA256 = "687c3e54f59b5d8d4548af6d8f72f762bf86e3c4ceadf6cb56302d8142ed3911"

MAINE_SOURCE = "https://etc.usf.edu/maps/pages/2100/2162/2162b.pdf"
MAINE_NARA = "https://docsteach.org/document/map-of-disputed-boundary-claims/"
ALASKA_SOURCE = "https://history.state.gov/historicaldocuments/frus1899/d297"
LABRADOR_SOURCE = "https://www.heritage.nf.ca/articles/politics/pdf/labrador-boundary-dispute-documents.pdf"


def _polygonal(g):
    if g.is_empty:
        return g
    g = sh.make_valid(g)
    if g.geom_type in ("Polygon", "MultiPolygon"):
        return g
    polys = [p for p in sh.get_parts(g) if p.geom_type == "Polygon"]
    return sh.union_all(polys) if polys else sh.GeometryCollection()


@cache
def _admin1():
    chosen = {"Maine", "New Brunswick", "Quebec"}
    out = {}
    with ZipFile(ADMIN1) as z:
        shpname = next(n for n in z.namelist() if n.endswith(".shp"))
        base = shpname[:-4]
        with z.open(shpname) as shp, z.open(base + ".dbf") as dbf, z.open(base + ".shx") as shx:
            r = shapefile.Reader(shp=shp, dbf=dbf, shx=shx, encoding="utf-8")
            for rec in r.iterShapeRecords():
                row = rec.record
                if row.adm0_a3 in {"USA", "CAN"} and row.name_en in chosen:
                    out[row.name_en] = _polygonal(shape(rec.shape.__geo_interface__))
            r.close()
    missing = chosen - out.keys()
    if missing:
        raise RuntimeError(f"Natural Earth ADM1 is missing: {sorted(missing)}")
    return out


def maine_claim_envelope():
    """Approximate overlap envelope traced from Hart's 1782–1842 claims map.

    This deliberately reports the contested district as a broad envelope,
    rather than pretending the schematic map provides survey coordinates.
    """
    # The plotted vertices follow the northern/western disputed tract visible
    # between the competing lines in Hart (1906), georeferenced by its graticule.
    envelope = Polygon([
        (-70.60, 47.60), (-68.20, 47.50), (-67.85, 46.00),
        (-68.10, 45.70), (-69.10, 45.80), (-70.10, 46.10),
        (-70.60, 47.00), (-70.60, 47.60),
    ])
    region = sh.union_all([_admin1()[n] for n in ("Maine", "New Brunswick", "Quebec")])
    return _polygonal(envelope.intersection(region))


def maine(land=None):
    """Return the 1783–1842 Maine/NB competing-claim envelope (EPSG:4326)."""
    return maine_claim_envelope()


def _labrador_atlantic_claim_area():
    """Approximate the Newfoundland-side Labrador claim from Atlantic basins.

    HydroBASINS main ocean outlets along Labrador's Atlantic coast seed a
    reverse NEXT_DOWN traversal of all tributary polygons. The union is a
    drainage-based proxy for the Newfoundland submission's coast-to-height-
    of-land claim, not a falsely precise watershed line.
    """
    import hashlib
    if not HYDRO.exists():
        raise FileNotFoundError(f"Required existing HydroBASINS source missing: {HYDRO}")
    # Lock against the repository's existing source archive index.
    sums = HYDRO.parent / "SHA256SUMS"
    if sums.exists():
        expected = next((ln.split()[0].lower() for ln in sums.read_text().splitlines()
                         if ln.rstrip().endswith(HYDRO.name)), None)
        if expected and expected != HYDRO_SHA256:
            raise ValueError("HydroBASINS archive SHA-256 differs from the registered source")
    # Verify the known archive digest at execution; this is an existing source,
    # so this module does not download or rewrite any source files.
    digest = hashlib.sha256(HYDRO.read_bytes()).hexdigest()
    if digest != HYDRO_SHA256:
        raise ValueError("HydroBASINS NA level-12 archive SHA-256 mismatch")
    with ZipFile(HYDRO) as z:
        shpname = next(n for n in z.namelist() if n.endswith(".shp"))
        base = shpname[:-4]
        r = shapefile.Reader(shp=BytesIO(z.read(shpname)), dbf=BytesIO(z.read(base + ".dbf")),
                             shx=BytesIO(z.read(base + ".shx")))
        upstream = defaultdict(list)
        candidates = {}
        atlantic_outlets = set()
        area = box(-69.5, 50.0, -54.5, 61.5)
        for item in r.iterShapeRecords():
            rec = item.record
            hid, target = int(rec.HYBAS_ID), int(rec.NEXT_DOWN)
            if target:
                upstream[target].append(hid)
            geom = shape(item.shape.__geo_interface__)
            p = geom.representative_point()
            # NEXT_DOWN=0 marks a final basin outlet. This outlet-point window
            # follows Labrador's Atlantic-facing coast (from Blanc-Sablon
            # toward Cape Chidley) while excluding Hudson Bay outlets and the
            # south-facing St Lawrence Gulf shore. Unlike COAST=1, main-river
            # outlet seeds let the reverse network search retain all tributary
            # catchments feeding Churchill/Hamilton Inlet and Goose Bay.
            if target == 0 and -64.5 < p.x < -55.4 and 51.4 < p.y < 61.0:
                atlantic_outlets.add(hid)
            # Keep Labrador-region geometries; the routing graph spans the
            # whole NA dataset so the selected tributary network is complete.
            if area.contains(p):
                candidates[hid] = geom
        r.close()
    if not atlantic_outlets:
        raise RuntimeError("No Labrador Atlantic main-river outlets selected from HydroBASINS")
    feeding = set(atlantic_outlets)
    queue = deque(atlantic_outlets)
    while queue:
        for child in upstream.get(queue.popleft(), ()):
            if child not in feeding:
                feeding.add(child)
                queue.append(child)
    selected = [g for hid, g in candidates.items() if hid in feeding]
    if not selected:
        raise RuntimeError("No upstream Atlantic basins selected within Labrador extent")
    return _polygonal(sh.union_all(selected, grid_size=0.00001))


def _alaska_provisional_line():
    """Approximate 1899 modus-vivendi line around the head of Lynn Canal."""
    # Official text describes peaks and river banks rather than coordinates.
    # The named pass and confluence coordinates are official BC gazetteer data;
    # the Porcupine location is USGS water-data coordinate metadata.
    # Intermediate straight segments are only cartographic approximations.
    points = [
        (-136.30, 59.43),     # approximate 6500-ft peak west of Porcupine Creek
        (-136.02, 59.47),     # approximate Klehini approach from the 5020/5025-ft peak
        (-135.9250, 59.4125), # Klehini–Chilkat confluence, BC Geographical Names
        (-135.80, 59.45),     # approximate 5410/5490-ft peak east of Chilkat
        (-135.2392, 59.6969), # Chilkoot Pass, official BC name coordinates
        (-135.1353, 59.6331), # White Pass, official BC gazetteer centre
    ]
    return LineString(points).buffer(0.0045, cap_style="flat", join_style="round")


def build(emit):
    """Emit northern historical boundary evidence; dates are ISO, half-open."""
    maine_area = maine_claim_envelope()
    if not maine_area.is_empty:
        emit("Maine–New Brunswick Boundary Dispute", "缅因—新不伦瑞克边界争议区局部示意（近似包络）",
             maine_area, "1783-09-03", "1842-08-09", "dispute", MAINE_SOURCE)

    alaska = _alaska_provisional_line()
    if not alaska.is_empty:
        emit("Alaska–Canada Provisional Boundary, Lynn Canal", "阿拉斯加—加拿大林恩运河临时界线（近似）",
             alaska, "1899-10-20", "1903-10-20", "boundary", ALASKA_SOURCE)

    labrador = _labrador_atlantic_claim_area()
    if not labrador.is_empty:
        emit("Newfoundland Labrador Atlantic Watershed Claim Area", "纽芬兰拉布拉多大西洋流域主张区（地形近似）",
             labrador, "1809-03-30", "1901-01-01", "dispute", LABRADOR_SOURCE)


if __name__ == "__main__":
    features = []
    build(lambda *row: features.append(row))
    for name, zh, geom, start, until, kind, src in features:
        if geom.geom_type not in ("Polygon", "MultiPolygon") or not geom.is_valid or geom.area <= 0:
            raise AssertionError(f"Invalid frontier geometry: {name}")
        if not (len(start) == 10 and len(until) == 10 and start < until):
            raise AssertionError(f"Invalid date window: {name}")
    print(json.dumps({"featureCount": len(features), "features": [
        {"name": f[0], "start": f[3], "until": f[4], "kind": f[5],
         "areaDeg2": round(f[2].area, 6), "valid": f[2].is_valid,
         "source": f[6]} for f in features]}, ensure_ascii=False, indent=2))
