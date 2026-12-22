"""Check the 050 to 052 Windows page ABI, scope, size cap and corruption handling."""
import hashlib
import mmap
import subprocess
from contextlib import ExitStack

from project_paths import PROJECT_ROOT
from storage.resident_pages import Pages, tile_range


def main():
    assert tile_range((-180, -90, 180, 90), 360/128) == (range(128), range(64))
    assert tile_range((0, 0, 2.8125, 2.8125), 360/128) == (range(64, 65), range(31, 32))
    try:
        tile_range((5, 10, 1, 3), 1)
    except ValueError:
        pass
    else:
        raise AssertionError('Invalid bounds')
    addon = PROJECT_ROOT.parent/'2026-052-NomosCore/b-code-内核/build/NomosIpc.node'
    script = """
const {residentPage}=require(process.argv[1]);
const assert=require('node:assert/strict');
const key=process.argv[2], mode=process.argv[3];
if(mode==='valid'){
  const bytes=residentPage(key);
  assert.equal(bytes.toString(),'test');
  bytes[0]=0;
  assert.equal(residentPage(key).toString(),'test');
}else assert.throws(()=>residentPage(key),new RegExp(mode));
"""
    with ExitStack() as stack:
        pages = Pages(stack, 4096)
        pages.put('source', 7, b'test', 4)
        key = hashlib.sha256(f'{pages.session}:source:7'.encode('ascii')).hexdigest()
        cmd = ['node', '-e', script, str(addon), key]
        subprocess.run([*cmd, 'valid'], check=True)
        with mmap.mmap(-1, 40, tagname='Local\\NomosPageV1_'+key) as section:
            section[36] ^= 1
            subprocess.run([*cmd, 'checksum mismatch'], check=True)
        try:
            pages.put('source', 8, b'test', 4)
        except MemoryError:
            pass
        else:
            raise AssertionError('Budget exceeded')
    subprocess.run([*cmd, 'Missing resident page'], check=True)
    print('Resident page scope, budget, lifetime and checksum OK')


if __name__ == '__main__':
    main()
