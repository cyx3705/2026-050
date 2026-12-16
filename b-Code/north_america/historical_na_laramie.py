"""Treaty-associated 1851 Fort Laramie ranges traced from Royce schedules.

These are selected associated schedule polygons, not a complete reconstruction
of Article V or an exclusive claim to all homelands named by the treaty.
"""

from project_paths import PROJECT_ROOT
from north_america.historical_na_royce import combine

from shapely import union_all


START = "1851-09-17"
TREATY = "https://treatiesportal.unl.edu/treatyoffortlaramie1851/treaty.tfl.laramie51.html"
SCHEDULE = "https://www.loc.gov/item/13023487/"

# Groups approved against the Royce/USFS shapes and their associated dates.
# No geometry is inferred from later reservation parcels outside these sets.
GROUPS = (
    ("Northern Arikara-Gros Ventre-Mandan", "北方阿里卡拉—大腹族—曼丹关联范围",
     ("R620", "R529"), "1870-04-12"),
    ("Cheyenne-Arapaho", "夏延—阿拉帕霍关联范围",
     ("R426", "R477"), "1861-02-18"),
    ("Crow", "克罗关联范围", ("R517", "R619", "R635"), "1868-05-07"),
    ("Blackfoot", "黑脚关联范围", ("R398", "R399"), "1855-10-17"),
    ("Assiniboine", "阿西尼博因关联范围", ("R300",), "1901-01-01"),
)


# Article II describes the reservation, Article XVI the separate unceded
# territory. Do not infer either one from the 1851 reference ranges.
FORT_1868 = "https://www.archives.gov/milestone-documents/fort-laramie-treaty"
ACT_1877 = "https://www.govinfo.gov/app/details/STATUTE-19/STATUTE-19-Pg254"



def great_sioux():
    from hashlib import sha256
    import shapefile
    from pyproj import Transformer
    import shapely as sh
    from shapely.geometry import shape
    from north_america.historical_na_union import state

    archive = PROJECT_ROOT / "b-Data/源数据/NaturalEarth/5.1.2/ne_10m_rivers_lake_centerlines.zip"
    if sha256(archive.read_bytes()).hexdigest() != "ded71b01870855ccfe19b51f2ec14c9bb48fae23c0e9f3c11974d426433b5c38":
        raise ValueError("Missouri River geometry requires review")
    # Join the four successive reaches including the lake centreline segments.
    # The east bank at low water in 1868 cannot be recovered from these lines.
    with shapefile.Reader(str(archive), encoding_errors="replace") as source:
        segments = [g for r in source.iterShapeRecords() if r.record.name == "Missouri"
                    for g in sh.get_parts(shape(r.shape.__geo_interface__))
                    if g.bounds[1] < 46 and g.bounds[3] > 42.6]
    assert len(segments) == 4
    river = []
    for segment in sorted(segments, key=lambda g: -g.bounds[3]):
        pts = list(segment.coords)
        if pts[0][1] < pts[-1][1]:
            pts.reverse()
        if river and sh.Point(pts[0]).distance(sh.Point(river[-1])) > .015:
            raise ValueError("Disconnected Missouri reaches")
        if river and sh.Point(pts[0]).distance(sh.Point(river[-1])) < .002:
            pts.pop(0)
        river.extend(pts)
    # Stop at the Niobrara confluence. The 1868 northern boundary continues
    # west along the Niobrara and Keya Paha, not today's entire 43rd parallel.
    reach = sh.LineString(river).intersection(sh.box(-104, 42.5, -98.05, 46))
    assert reach.geom_type == "LineString" and abs(reach.coords[0][1] - 46) < .00001
    inverse = Transformer.from_crs(3857, 4326, always_xy=True)
    nebraska = sh.transform(state("ne_state", "1868-04-29"), inverse.transform, interleaved=False)
    west = sh.Polygon([(-104, 46), *reach.coords, (-98.05, 42.4), (-104, 42.4)])
    core = max(sh.get_parts(sh.make_valid(west).difference(nebraska)), key=lambda p:p.area)
    assert sh.contains_xy(core, -103.45, 44) and not sh.contains_xy(core, -99, 44.5)
    return core

def build(emit):
    """Emit reviewed 1851-associated Royce polygons, ending at later records."""
    indexed = {row["id"]: (row, geometry) for row, geometry in combine()}
    core = great_sioux()
    emit("Great Sioux Reservation · Article II, west of Missouri", "大苏族保留地（密苏里河西岸估计）",
         core, "1868-04-29", "1877-02-28", "treaty_extent", FORT_1868)
    emit("Sioux · associated lands outside reservation, R597", "苏族保留地外关联地块（含狩猎权）",
         indexed["R597"][1].difference(core), "1868-04-29", "1877-02-28", "treaty_extent", FORT_1868)
    # R632 continues the remaining core from 1882 until partition.
    emit("Great Sioux Reservation · remaining core after the 1877 Act", "大苏族保留地（1877 年后核心区）",
         indexed["R632"][1], "1877-02-28", "1882-01-24", "treaty_extent", ACT_1877)
    for name, zh, ids, until in GROUPS:
        missing = set(ids) - indexed.keys()
        if missing:
            raise ValueError(f"Missing Royce schedule polygons: {sorted(missing)}")
        selected = [indexed[item] for item in ids]
        if any(not any(event["date"] == START for event in row["events"])
               for row, _ in selected):
            raise ValueError(f"Selected Royce records lack the 1851 treaty date: {ids}")
        geometry = union_all([shape for _, shape in selected])
        if geometry.is_empty or not geometry.is_valid or geometry.area <= 0:
            raise ValueError(f"Invalid grouped Royce geometry: {name}")
        emit(name, zh, geometry, START, until, "treaty_extent", TREATY)


if __name__ == "__main__":
    raise SystemExit("Call build(emit) from the historical North America compiler.")
