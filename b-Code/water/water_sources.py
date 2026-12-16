"""Pinned Natural Earth archives shared by hydrology and regional builders."""
from project_paths import PROJECT_ROOT
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ARCHIVE = PROJECT_ROOT / 'b-Data' / '源数据' / 'NaturalEarth'
LAND = ARCHIVE / '5.1.1' / 'ne_10m_land.zip'
LAKES = ARCHIVE / '5.0.0' / 'ne_10m_lakes.zip'
HASHES = {
    LAND: 'e547d749445eaa0964aba76738090ec88f5e63c4585122170f98c67a7ea922dc',
    LAKES: '0803a06f9c3cb4671d89b68c48b142aad9366ba40f665245e12a913fbc61722a',
}


def source_url(path):
    return 'https://naturalearth.s3.amazonaws.com/10m_physical/' + path.name


def ensure_archive(path):
    expected = HASHES[path]
    if path.is_file():
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Archive checksum mismatch: {path}')
        return path
    with urlopen(source_url(path), timeout=90) as response:
        content = response.read()
    if sha256(content).hexdigest() != expected:
        raise ValueError(f'Download differs from pinned archive: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_bytes(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path
