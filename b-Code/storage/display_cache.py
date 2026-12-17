"""DATA-053. Reconstruct the global display from native grid cells, without using a display as input."""
import argparse
from contextlib import ExitStack
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from storage.field_sources import DATA, RASTER_FIELDS, SHARED_DISPLAY

WIDTH, HEIGHT, TILE, HALO, STEP = 32768, 16384, 256, 2, 16
COLS, ROWS = WIDTH // TILE, HEIGHT // TILE
CHANNELS = ("height", "landscape", "coast-sdf", "economy")
FIELDS = (("height", ["height"]), ("landscape", ["landscape"]),
          ("coast", ["coast-sdf", "river-coverage"]), ("economy", ["economy"]))
FORMAT = dict(version=2, gridSize=[WIDTH, HEIGHT], tileSize=TILE, halo=HALO,
              overviewSize=[WIDTH//STEP, HEIGHT//STEP], channels=list(CHANNELS),
              encoding="rgba-f32-le", elevationSource="mapzen-terrarium-z7", riverEncoding="f32-le")


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def cache_directory(root):
    if not root.is_absolute():
        raise ValueError("Use an absolute cache root")
    path = (root / "display-v1").resolve()
    if os.name == "nt" and path.drive.upper() != "F:":
        raise ValueError("Display cache must resolve to drive F")
    return path


def sources(data):
    inputs = []
    identity = sha256()
    for field, channels in FIELDS:
        folder = data / RASTER_FIELDS[field]
        raw = (folder / "field.json").read_bytes()
        meta = json.loads(raw)
        identity.update(raw)
        path = folder / "tiles.bin"
        if (meta["id"] != field or meta["channels"] != channels or meta["encoding"] != "f32-le"
                or meta["sampleSpacing"] != 360/WIDTH or meta["noData"] != "0x7fc00000"
                or len(meta["sha256"]) != ROWS*COLS
                or path.stat().st_size != WIDTH*HEIGHT*4*len(channels)):
            raise ValueError(f"Incompatible grid or storage layout for {field}")
        inputs.append((path, meta["sha256"], len(channels)))
    return inputs, identity.hexdigest()


def bands(inputs):
    with ExitStack() as stack:
        files = [stack.enter_context(path.open("rb")) for path, _, _ in inputs]
        for row in range(ROWS):
            values = np.empty((TILE, WIDTH, 5), dtype="<f4")
            for i, (stream, (path, hashes, count)) in enumerate(zip(files, inputs)):
                for x in range(COLS):
                    name = f"{row}-{x}.bin"
                    raw = stream.read(TILE*TILE*4*count)
                    if sha256(raw).hexdigest() != hashes[name]:
                        raise ValueError(f"Source tile checksum mismatch: {path.parent.name}/{name}")
                    tile = np.frombuffer(raw, "<f4").reshape(TILE, TILE, count)
                    dest = values[:, x*TILE:(x+1)*TILE]
                    dest[:, :, i] = tile[:, :, 0]
                    if count == 2:
                        dest[:, :, 4] = tile[:, :, 1]
            yield values


def bordered(rows, halo=HALO):
    """One band of lookahead. Clamp latitude, wrap longitude including the four corners."""
    it = iter(rows)
    current = next(it)
    top = np.repeat(current[:1], halo, axis=0)
    while current is not None:
        following = next(it, None)
        bottom = following[:halo] if following is not None else np.repeat(current[-1:], halo, axis=0)
        band = np.concatenate((top, current, bottom))
        yield np.concatenate((band[:, -halo:], band, band[:, :halo]), axis=1)
        top, current = current[-halo:].copy(), following


def reduce_overview(band, step=STEP):
    # Keep the original Float32 reduction order, including the Terrarium polar mask.
    h, w, channels = band.shape
    result = np.empty((h//step, w//step, channels), "<f4")
    for i in range(channels):
        cells = band[:, :, i].reshape(h//step, step, w//step, step)
        if i == 0:
            count = np.isfinite(cells).sum(axis=(1, 3))
            result[:, :, i] = np.divide(np.nansum(cells, axis=(1, 3)), count,
                                        out=np.full(count.shape, np.nan, np.float32), where=count > 0)
        else:
            if i == 3:
                cells = np.nan_to_num(cells, nan=0.)
            result[:, :, i] = cells.mean(axis=(1, 3), dtype=np.float32)
    return result


def generate(inputs, folder=None, river_folder=None):
    """The river channel is checked alongside RGBA, but stays in the water field."""
    overview = np.empty((HEIGHT//STEP, WIDTH//STEP, 5), "<f4")
    display, river = sha256(), sha256()
    edge = TILE + 2*HALO
    with ExitStack() as stack:
        output = stack.enter_context((folder / "display.bin").open("xb")) if folder else None
        rivers = stack.enter_context((river_folder / "rivers.bin").open("xb")) if river_folder else None
        for row, b in enumerate(bordered(bands(inputs))):
            overview[row*(TILE//STEP):(row+1)*(TILE//STEP)] = reduce_overview(b[HALO:-HALO, HALO:-HALO])
            for x in range(COLS):
                tile = b[:, x*TILE:x*TILE+edge]
                rgba = tile[:, :, :4].tobytes()
                display.update(rgba)
                channel = tile[:, :, 4].tobytes()
                river.update(channel)
                if rivers:
                    rivers.write(channel)
                if output:
                    output.write(rgba)
            if (row+1) % 16 == 0:
                print(f"Reconstructed {(row+1)*COLS}/{ROWS*COLS} tiles", flush=True)
    rgba = overview[:, :, :4].tobytes()
    if folder:
        (folder / "overview.bin").write_bytes(rgba)
    if river_folder:
        (river_folder / "overview-river.bin").write_bytes(overview[:, :, 4].tobytes())
    return {"display.bin": display.hexdigest(), "overview.bin": sha256(rgba).hexdigest(),
            "rivers.bin": river.hexdigest(), "overview-river.bin": sha256(overview[:, :, 4].tobytes()).hexdigest()}


def block_hashes(folder, identity):
    """One source identifier, then independent SHA-256 entries for the overview and each tile."""
    out = bytearray.fromhex(identity)
    out.extend(bytes.fromhex(digest(folder / "overview.bin")))
    stride = (TILE + 2*HALO)**2*16
    with (folder / "display.bin").open("rb") as stream:
        for _ in range(ROWS*COLS):
            raw = stream.read(stride)
            if len(raw) != stride:
                raise ValueError("Truncated display tile")
            out.extend(sha256(raw).digest())
        if stream.read(1):
            raise ValueError("Extra data after display tiles")
    return out


# Byte baselines recorded before DATA-054. Other source revisions have different pixels.
BASELINES = {
    "3d1fd499ccbd2c06de0a42db22e165a87b9d94492874c1a551edb4edca1c3dcf": {
        "display.bin": "a40676364de7f16fb9a03da78f1d9d5a28ab047245b14f889466e65b904b7246",
        "overview.bin": "1b3b5ad8e8ce79bbe20cd918032052648d4b2eedad9352c7ce0f2a5789df62a9",
        "rivers.bin": "5aebe30ed237b4d3f6853e43821bde1acc7feae348b7a0ae9018ac169183c40d",
        "overview-river.bin": "7841ea1f5713816ffc082703a156f796f39d1041825dd0ffaaf4c46c76637442",
    }
}


def compare(data, identity, expected):
    for name, checksum in expected.items():
        if name in ("display.bin", "overview.bin") or not (data / RASTER_FIELDS["coast"] / name).exists():
            actual = BASELINES.get(identity, {}).get(name)
            if actual is None:
                print(name, checksum, "new source version, no archived digest")
                continue
        else:
            actual = digest(data / RASTER_FIELDS["coast"] / name)
        if actual != checksum:
            raise ValueError(f"{name}: expected {actual}, reconstructed {checksum}")
        print(name, actual, "match", flush=True)
    if sources(data)[1] != identity:
        raise ValueError("Source catalogs changed while processing")


def run(data, root, check, compare_live):
    inputs, identity = sources(data)
    parent = cache_directory(root)
    target = parent / identity
    if target.is_symlink() or target.resolve() != target:
        raise ValueError("Unexpected cache redirection")
    revision = sha256(("global-tiles-v2:" + identity).encode()).hexdigest()[:24]
    index = dict(FORMAT, revision=revision)
    with ExitStack() as stack:
        if check or target.exists():
            folder = target / SHARED_DISPLAY
            if json.loads((folder / "display.json").read_bytes()) != index:
                raise ValueError("Incorrect cached display metadata")
            expected = generate(inputs)
        else:
            parent.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(parent).free < ROWS*COLS*(TILE+2*HALO)**2*16 + 64*1024**2:
                raise OSError("Insufficient space for display cache")
            stage = Path(stack.enter_context(TemporaryDirectory(dir=parent))) / "staged"
            folder = stage / SHARED_DISPLAY
            folder.mkdir(parents=True)
            expected = generate(inputs, folder)
            (folder / "display.json").write_text(json.dumps(index, separators=(",", ":")), encoding="utf8")
            (stage / "checksums.json").write_text(json.dumps(expected, indent=2), encoding="utf8")
        for name in ("overview.bin", "display.bin"):
            if digest(folder / name) != expected[name]:
                raise ValueError(f"Cache mismatch: {name}")
        if json.loads((folder.parent / "checksums.json").read_bytes()) != expected:
            raise ValueError("Cache manifest differs from source fields")
        if compare_live:
            compare(data, identity, expected)
        hashes = block_hashes(folder, identity)
        sidecar = folder / "blocks.sha256"
        if check:
            if sidecar.read_bytes() != hashes:
                raise ValueError("Cache tile digests do not match")
        elif not sidecar.exists() or sidecar.read_bytes() != hashes:
            with TemporaryDirectory(dir=parent) as tmp:
                pending = Path(tmp) / sidecar.name
                pending.write_bytes(hashes)
                pending.replace(sidecar)
        if sources(data)[1] != identity:
            raise ValueError("Source catalogs changed while processing")
        if folder.parent != target:
            folder.parent.rename(target)
    print(f"Verified {len(inputs)*ROWS*COLS} native tiles. Cache: {target}", flush=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, default=os.environ.get("NOMOS_GRID_CACHE"))
    parser.add_argument("--check", action="store_true", help="Recompute and verify an existing cache, without writing")
    parser.add_argument("--compare", action="store_true", help="Check river files and known display baselines")
    parser.add_argument("--native-only", action="store_true", help="Reconstruct and verify without a cache")
    args = parser.parse_args()
    if args.native_only:
        if args.check:
            parser.error("--check requires a cache, use --native-only alone")
        inputs, identity = sources(DATA)
        compare(DATA, identity, generate(inputs))
        print(f"Verified {len(inputs)*ROWS*COLS} native tiles without cache")
        raise SystemExit(0)
    if args.cache_root is None:
        parser.error("Set --cache-root or NOMOS_GRID_CACHE, no home-directory fallback")
    run(DATA, args.cache_root, args.check, args.compare)
