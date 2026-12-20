"""Download the JRC 2025 3 arc-second collection into a resumable staging directory."""
import argparse
from storage.field_sources import require_staging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import threading
import time
import zipfile

import requests

URL = ('https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_POP_GLOBE_R2023A/'
       'GHS_POP_E2025_GLOBE_R2023A_4326_3ss/V1-0/tiles/')
NAME = r'GHS_POP_E2025_GLOBE_R2023A_4326_3ss_V1_0_R\d+_C\d+\.zip'
local = threading.local()
CHUNK = 8*1024**2


def request(name, offset=None):
    headers = {'Accept-Encoding': 'identity'}
    if offset is not None:
        headers['Range'] = f'bytes={offset}-{offset+CHUNK-1}'
    for attempt in range(20):
        try:
            if not hasattr(local, 'session'):
                local.session = requests.Session()
            r = local.session.get(URL+name, headers=headers, timeout=(12,65))
            r.raise_for_status()
            if offset is None:
                return r.text
            if r.status_code == 200 and offset == 0:
                return r.content, len(r.content)
            match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', r.headers.get('Content-Range',''))
            if match and int(match[1])==offset and len(r.content)==int(match[2])+1-offset:
                return r.content, int(match[3])
            raise ValueError('JRC returned a mismatched byte range')
        except (requests.RequestException, ValueError) as err:
            if attempt == 19:
                raise
            if attempt in (4,12):
                print('retry',name[-13:],offset,str(err)[:120],flush=True)
            time.sleep(min(4,.4*(attempt+1)))


def download(path):
    tmp = path.with_suffix('.partial')
    if not path.exists() and not zipfile.is_zipfile(tmp):
        start = tmp.stat().st_size if tmp.exists() else 0
        while True:
            data, size = request(path.name,start)
            with tmp.open('ab') as f:
                f.write(data)
            start += len(data)
            if start == size:
                break
    with zipfile.ZipFile(path if path.exists() else tmp) as archive:
        if path.stem+'.tif' not in archive.namelist() or archive.testzip():
            raise ValueError('Invalid JRC package '+path.name)
    if not path.exists():
        tmp.rename(path)
    print(path.name, path.stat().st_size, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--workers',type=int,default=6)
    args = parser.parse_args()
    args.directory = require_staging(args.directory)
    args.directory.mkdir(exist_ok=True,parents=True)
    listing = args.directory/'tiles.html'
    if not listing.exists():
        listing.write_text(request(''),encoding='utf8')
    html = listing.read_text(encoding='utf8')
    names = re.findall('href="('+NAME+')"',html)
    if len(set(names))!=348 or len(names)!=348:
        raise ValueError('JRC R2023A tile inventory changed')
    # Start the largest files first to avoid a single long tail.
    def size(name):
        line = next(s for s in html.splitlines() if name in s)
        m = re.search(r'right">\s*([0-9.]+)([KMG])<',line)
        return float(m[1])*1024**'KMG'.index(m[2]) if m else 0
    names.sort(key=size,reverse=True)
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {name:pool.submit(download,args.directory/name) for name in names}
        for name,job in jobs.items():
            try:
                job.result()
            except Exception as err:
                print(name,err,flush=True)
                errors.append(name)
    if errors:
        raise RuntimeError(f'{len(errors)} incomplete tiles, rerun to resume')
    print('Validated inventory',len(names))
