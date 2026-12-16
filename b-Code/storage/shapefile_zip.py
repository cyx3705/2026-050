"""Read native Natural Earth shapes and their DBF attributes from a ZIP."""
from pathlib import Path
import struct
import zipfile

import numpy as np


def read_shapefile_zip(zip_path: Path):
    """Pure-Python ESRI Shapefile (.shp + .dbf) reader supporting Point/PolyLine/Polygon."""
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        shp_name = next(n for n in names if n.lower().endswith('.shp'))
        dbf_name = next(n for n in names if n.lower().endswith('.dbf'))
        shp = zf.read(shp_name)
        dbf = zf.read(dbf_name)

    # Parse DBF header
    nrec = struct.unpack_from('<I', dbf, 4)[0]
    hlen = struct.unpack_from('<H', dbf, 8)[0]
    rlen = struct.unpack_from('<H', dbf, 10)[0]
    fields = []
    pos = 32
    while pos < hlen - 1 and dbf[pos] != 0x0D:
        fname = dbf[pos:pos + 11].split(b'\x00')[0].decode('latin1').strip()
        ftype = chr(dbf[pos + 11])
        flen = dbf[pos + 16]
        fields.append((fname, ftype, flen))
        pos += 32

    records = []
    for i in range(nrec):
        off = hlen + i * rlen + 1  # skip deletion flag
        rec = {}
        for fname, ftype, flen in fields:
            raw = dbf[off:off + flen]
            off += flen
            try:
                s = raw.decode('utf-8').strip()
            except UnicodeDecodeError:
                s = raw.decode('latin1', errors='replace').strip()
            if ftype in ('N', 'F'):
                if not s:
                    rec[fname] = 0.0
                else:
                    try:
                        rec[fname] = float(s)
                    except ValueError:
                        rec[fname] = 0.0
            else:
                rec[fname] = s
        records.append(rec)

    # Parse SHP records
    spos = 100
    slen = len(shp)
    idx = 0
    out = []
    while spos + 8 <= slen:
        _rec_no, content_words = struct.unpack_from('>II', shp, spos)
        spos += 8
        content_bytes = content_words * 2
        next_pos = spos + content_bytes
        rec = records[idx] if idx < len(records) else {}
        idx += 1
        if content_bytes < 4:
            spos = next_pos
            continue
        stype = struct.unpack_from('<I', shp, spos)[0]
        if stype == 0:
            spos = next_pos
            continue
        if stype in (1, 11, 21):  # Point
            x, y = struct.unpack_from('<dd', shp, spos + 4)
            out.append((rec, stype, [np.array([[x, y]], dtype=np.float64)]))
        elif stype in (3, 5, 13, 15, 23, 25):  # PolyLine / Polygon
            nparts, npts = struct.unpack_from('<II', shp, spos + 36)
            parts = list(struct.unpack_from(f'<{nparts}I', shp, spos + 44))
            pts_off = spos + 44 + 4 * nparts
            pts = np.frombuffer(shp, dtype='<f8', count=npts * 2, offset=pts_off).reshape(npts, 2)
            parts.append(npts)
            part_arrays = [pts[parts[k]:parts[k + 1]] for k in range(nparts) if parts[k + 1] > parts[k]]
            out.append((rec, stype, part_arrays))
        spos = next_pos
    return out
