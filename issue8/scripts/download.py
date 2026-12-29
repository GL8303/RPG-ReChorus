"""Fetch the public archive linked by facebookresearch/RPG_KDD2025#8. Verify all ranges and ZIP CRCs."""
import re,subprocess,time,os,zipfile,shutil,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
base=Path(__file__).resolve().parents[1]/'source'
base.mkdir(parents=True,exist_ok=True)
dest=base/'RPG-text-emb-3-large.zip'
url='https://drive.usercontent.google.com/download?id=1ZJG3r4Rqnupj3xK4665RcQ8ZPtf2mz6-&export=download&confirm=t'
size=1060303073
step=8*1024**2
parts=base/'parts'
parts.mkdir(exist_ok=True)
def fetch(i):
    j=min(i+step,size)-1
    f=parts/str(i)
    if f.exists() and f.stat().st_size==j-i+1:return
    for n in range(10):
        tmp=f.with_suffix('.part')
        h=f.with_suffix('.hdr')
        c=subprocess.run(['curl','-fLsS','-D',str(h),'--connect-timeout','20','--max-time','180','--speed-time','30','--speed-limit','10240','-r',f'{i}-{j}',url,'-o',str(tmp)])
        if c.returncode==0 and tmp.stat().st_size==j-i+1 and f'content-range: bytes {i}-{j}/{size}' in h.read_text().lower():
            tmp.replace(f)
            h.unlink()
            print('OK',i,j, time.strftime('%T'),flush=True)
            return
        time.sleep(min(30,2**n))
    raise RuntimeError(i)
if __name__=='__main__':
    if not dest.is_file():
        offsets=list(range(0,size,step))
        with ThreadPoolExecutor(12) as pool:
            list(pool.map(fetch,offsets))
        out=dest.with_suffix('.incomplete')
        with out.open('wb') as sink:
            for i in offsets:
                with (parts/str(i)).open('rb') as src:shutil.copyfileobj(src,sink)
        assert out.stat().st_size==size
        with zipfile.ZipFile(out) as z:assert z.testzip() is None
        out.replace(dest)
    with zipfile.ZipFile(dest) as z:z.printdir()
    h=hashlib.sha256()
    with dest.open('rb') as fp:
        for b in iter(lambda:fp.read(2**20),b''):h.update(b)
    assert h.hexdigest()=='2a66e95831652123ce2d21aaa9077b589114d61dcff81f52df79ad061c4a206a'
    print(h.hexdigest(), dest)
