"""Import Natural Earth 1:10m land boundary lines; standard library only."""
import hashlib
import json
import math
import struct
import sys
import urllib.request
import zipfile
from pathlib import Path
from field_sources import ADMIN_LINES

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "b-Data/ModernBorders"
SOURCE = "https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_admin_0_boundary_lines_land.zip"
NAME = "ne_10m_admin_0_boundary_lines_land"


def dbf_rows(data):
    count = struct.unpack_from("<I", data, 4)[0]
    header, length = struct.unpack_from("<HH", data, 8)
    fields = []
    offset = 32
    while data[offset] != 13:
        field = data[offset:offset + 32]
        fields.append((field[:11].split(b"\0")[0].decode(), field[16]))
        offset += 32
    rows = []
    for i in range(count):
        offset = header + i * length + 1
        row = {}
        for name, width in fields:
            row[name] = data[offset:offset + width].decode("utf-8", "replace").strip()
            offset += width
        rows.append(row)
    return rows


def project(lon, lat):
    lat = max(-85.05112878, min(85.05112878, lat))
    return [round(6378137 * math.radians(lon), 3),
            round(6378137 * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)), 3)]


def main():
    original = ADMIN_LINES
    original.parent.mkdir(parents=True, exist_ok=True)
    if not original.exists():
        with urllib.request.urlopen(SOURCE, timeout=90) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != '16ead035f539c8b6c23650c5845d86ad3556553e7456bdf9b4730210f26aacbe':
            raise ValueError('Downloaded boundary archive differs from pinned Natural Earth 5.1.0')
        temporary = original.with_suffix('.tmp')
        temporary.write_bytes(payload)
        temporary.replace(original)
    with zipfile.ZipFile(original) as archive:
        rows = dbf_rows(archive.read(NAME + ".dbf"))
        shp = archive.read(NAME + ".shp")
        version = archive.read(NAME + ".VERSION.txt").decode().strip()
    lines = []
    offset = 100
    record = 0
    while offset < len(shp):
        _, words = struct.unpack_from(">II", shp, offset)
        body = shp[offset + 8:offset + 8 + words * 2]
        offset += 8 + words * 2
        row = rows[record]
        record += 1
        kind = struct.unpack_from("<I", body)[0]
        if kind == 0:
            continue
        if kind != 3:
            raise ValueError("Expected PolyLine")
        parts, points = struct.unpack_from("<II", body, 36)
        starts = list(struct.unpack_from("<" + "I" * parts, body, 44)) + [points]
        coords = [project(*struct.unpack_from("<dd", body, 44 + parts * 4 + i * 16)) for i in range(points)]
        for a, b in zip(starts, starts[1:]):
            line = coords[a:b]
            box = [min(p[0] for p in line), min(p[1] for p in line), max(p[0] for p in line), max(p[1] for p in line)]
            left = "Republic of Serbia" if row["ADM0_LEFT"] == "Kosovo" else row["ADM0_LEFT"]
            right = "Republic of Serbia" if row["ADM0_RIGHT"] == "Kosovo" else row["ADM0_RIGHT"]
            if left == right:
                continue
            lines.append({"bounds": box, "points": line, "classification": row["FEATURECLA"],
                          "left": left, "right": right})
    result = {"crs": "EPSG:3857", "source": "Natural Earth", "version": version,
              "scale": "1:10m", "license": "Public domain", "lines": lines}
    if "--global-field" in sys.argv:
        target = OUT / "generated" / "global-border-field.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        result.update(sourceUrl=SOURCE, sourceSha256=hashlib.sha256(original.read_bytes()).hexdigest())
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        temporary.replace(target)
        print(f"Global border field: {len(lines)} lines, {sum(len(line['points']) for line in lines)} source vertices")
        return
    bounds = json.loads((ROOT / "b-Data/EuropeMediterranean/dataset.json").read_text(encoding="utf-8"))
    region = bounds["extentEdges"]
    lines[:] = [line for line in lines if line["bounds"][2] >= region[0] and line["bounds"][0] <= region[2]
                and line["bounds"][3] >= region[1] and line["bounds"][1] <= region[3]]
    target = OUT / "borders.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    meta = {"sourceUrl": SOURCE, "sourcePage": "https://www.naturalearthdata.com/downloads/10m-cultural-vectors/10m-admin-0-boundary-lines/",
            "license": "Public domain", "version": version, "crs": "EPSG:3857", "regionBounds": region,
            "sourceSha256": hashlib.sha256(original.read_bytes()).hexdigest(),
            "outputSha256": hashlib.sha256(target.read_bytes()).hexdigest(), "lineCount": len(lines),
            "note": "Generalized land boundaries; preserve source classifications. Not a live or surveyed boundary service; excludes maritime limits and coastline outlines."}
    (OUT / "dataset.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Imported {len(lines)} lines, {sum(len(line['points']) for line in lines)} points, Natural Earth {version}")


if __name__ == "__main__":
    main()
