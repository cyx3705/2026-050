"""Resume and verify the pinned OSM Planet snapshot over a direct connection."""
from project_paths import PROJECT_ROOT
from storage.field_sources import BUILD
import hashlib
import subprocess


NAME = "planet-261116.osm.pbf"
URL = f"https://ftp.fau.de/osm-planet/pbf/{NAME}"
SIZE = 95941737359
MD5 = "9c890459cd5c80cd9908837e32af2a4f"
ROOT = PROJECT_ROOT
SOURCE = BUILD / "ModernBorders/generated/region-original/osm-2026-11-16"


def main():
    SOURCE.mkdir(parents=True, exist_ok=True)
    complete = SOURCE / NAME
    partial = complete.with_suffix(".pbf.part")
    path = complete if complete.exists() else partial
    size = path.stat().st_size if path.exists() else 0
    if size > SIZE or (path == complete and size != SIZE):
        raise ValueError(f"Unexpected snapshot size: {size}")
    if size < SIZE:
        subprocess.run([
            "curl.exe", "--noproxy", "*", "--ipv4", "--fail", "--location", "--no-progress-meter",
            "--connect-timeout", "30", "--speed-limit", "1024", "--speed-time", "180",
            "--retry", "20", "--retry-all-errors", "--continue-at", "-",
            "--output", str(partial), URL,
        ], check=True)
    if path.stat().st_size != SIZE:
        raise ValueError("Incomplete OSM snapshot")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "md5").hexdigest()
    if digest != MD5:
        raise ValueError(f"OSM snapshot checksum mismatch: {digest}")
    if path == partial:
        partial.replace(complete)
    print(f"Verified {NAME}: {SIZE} bytes, MD5 {digest}")


if __name__ == "__main__":
    main()
