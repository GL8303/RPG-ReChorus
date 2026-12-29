"""Fetch the upstream Amazon 2014 five-core review and metadata files, without altering previous splits."""
import hashlib
import json
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from time import sleep

root = Path(__file__).resolve().parents[2]
src = 'https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/'
sets = json.loads((root/'audit/datasets_check.json').read_text())

def fetch(job):
    row, kind = job
    name = f'{kind}_{row["category"]}{"_5" if kind=="reviews" else ""}.json.gz'
    out = root/'raw'/('snap.' + name)
    tmp = Path(str(out)+'.part')
    if not out.exists():
        for i in range(5):
            if subprocess.call(['curl','-fLsS','--connect-timeout','15','--speed-time','45','--speed-limit','2000','-C','-',src+name,'-o',str(tmp)]) == 0:
                break
            sleep(i+1)
        else:
            raise RuntimeError(name)
    path = out if out.exists() else tmp
    digest = hashlib.sha256()
    with path.open('rb') as fp:
        for b in iter(lambda: fp.read(2**20), b''):
            digest.update(b)
    if kind=='reviews':
        assert digest.hexdigest()==row['sha256'], name
    else:
        subprocess.run(['gzip','-t',str(path)],check=True)
    if path==tmp:
        tmp.replace(out)
    print(digest.hexdigest(), out.relative_to(root),flush=True)

if __name__=='__main__':
    with ThreadPoolExecutor(4) as p:
        list(p.map(fetch, [(r,t) for r in sets for t in ('reviews','meta')]))
