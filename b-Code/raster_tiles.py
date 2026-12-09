"""Fixed-stride, row-major Float32 tiles shared by field builders and readers."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def pack_writer(path):
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + '.', suffix='.tmp', delete=False) as out:
        temporary = Path(out.name)
    try:
        with temporary.open('wb') as out:
            yield out
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_tile(folder, row, col, columns, stride, river=False, *, pack_name='tiles.bin'):
    if not (0 <= row < columns // 2 and 0 <= col < columns):
        raise IndexError((row, col))
    pack = folder / ('rivers.bin' if river else pack_name)
    try:
        stream = pack.open('rb')
    except FileNotFoundError:
        suffix = '-river' if river else ''
        data = (folder / f'{row}-{col}{suffix}.bin').read_bytes()
    else:
        with stream:
            stream.seek((row * columns + col) * stride)
            data = stream.read(stride)
    if len(data) != stride:
        raise ValueError(f'Truncated tile {folder}/{row}-{col}')
    return data
