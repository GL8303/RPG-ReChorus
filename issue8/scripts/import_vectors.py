"""Validate the issue #8 archive and locally reconstructed item order before training."""
import argparse, json, zipfile, io, shutil, time, os
from pathlib import Path
import numpy as np
from common import ROOT, STATS, PARAMS, folder, sha, save, write, REV
from download import base, dest, size, step, parts
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA

def extract(ds):
    member='RPG_KDD2025/cache/AmazonReviews2014/'+STATS[ds]['category']+'/processed/text-embedding-3-large.sent_emb'
    if dest.exists():
        z=zipfile.ZipFile(dest)
    elif (base/'tail').exists():
        # During a segmented transfer, expose only a complete member and its central directory.
        tail=(base/'tail').read_bytes()
        header=zipfile.ZipFile(io.BytesIO(tail)).getinfo(member)
        start=header.header_offset+size-len(tail)
        offsets=range((start//step)*step, min(size,start+header.compress_size+1024),step)
        if not all((parts/str(off)).is_file() for off in offsets):return False
        sparse=base/(ds+'.partial.zip')
        with sparse.open('wb') as fp:
            for off in offsets:
                fp.seek(off)
                with (parts/str(off)).open('rb') as a:shutil.copyfileobj(a,fp)
            fp.seek(size-len(tail))
            fp.write(tail)
        z=zipfile.ZipFile(sparse)
    else:return False
    d=folder(ds)
    f=d/'text-embedding-3-large.sent_emb'
    with z:
        meta=z.getinfo(member)
        assert meta.file_size==12288*STATS[ds]['items']
        tmp=f.with_suffix('.tmp')
        with z.open(member) as inp,tmp.open('wb') as out:shutil.copyfileobj(inp,out)
        if f.exists():
            assert sha(tmp)==sha(f)
            tmp.unlink()
        else:tmp.replace(f)
    if 'sparse' in locals():sparse.unlink()
    return True

def verify(ds):
    d=folder(ds)
    f=d/'text-embedding-3-large.sent_emb'
    x=np.memmap(f,dtype='<f4',mode='r').reshape(-1,3072)
    n=len(x)
    keys=json.loads((d/'asins.json').read_text())
    texts=json.loads((d/'texts.json').read_text())
    assert len(texts)==len(set(keys))==len(keys)==n==STATS[ds]['items']
    norm=np.linalg.norm(x,axis=1)
    assert np.isfinite(x).all() and abs(norm-1).max()<.001
    # Check correspondence independently of the OPQ and downstream task.
    # Find nearest text neighbors within a uniform subset and compare with shuffled pairs.
    rng=np.random.default_rng(2024)
    ids=rng.choice(n,min(n,5000),replace=False)
    A=TfidfVectorizer(max_df=.2,ngram_range=(1,2),dtype=np.float32).fit_transform([texts[j] for j in ids])
    sim=(A@A.T).toarray()
    np.fill_diagonal(sim,0)
    near=sim.argmax(1)
    active=np.flatnonzero(sim.max(1)>.3)
    paired=(x[ids[active]]*x[ids[near[active]]]).sum(axis=1)
    random=(x[ids[active]]*x[ids[rng.permutation(near[active])]]).sum(axis=1)
    dup={}
    dupcheck=[]
    for j,t in enumerate(texts):
        if t in dup:dupcheck.append(float(x[j]@x[dup[t]]))
        else:dup[t]=j
    stats=dict(dataset=ds,source='facebookresearch/RPG_KDD2025#8',commit=REV,rows=n,dimensions=x.shape[1],dtype='float32',sha256=sha(f),norm_min=float(norm.min()),norm_max=float(norm.max()),order='reconstructed via AmazonReviews2014._remap_ids (no ASIN file in ZIP)',asin_hash=sha(d/'asins.json'),tfidf_pairs=len(active),neighbor_cos=float(paired.mean()),shuffled_cos=float(random.mean()),duplicate_pairs=len(dupcheck),duplicate_mean_cos=float(np.mean(dupcheck)) if dupcheck else None)
    print(stats,flush=True)
    assert len(active)>100 and paired.mean()>random.mean()+.08, 'order unclear'
    write(d/'issue8.json',stats)
    write(d/'text-embedding-3-large.asins.json',keys)
    if not (d/'openai.npy').exists():save(d/'openai.npy',np.asarray(x))
    else:assert np.array_equal(x,np.load(d/'openai.npy',mmap_mode='r'))
    if not (d/'openai_pca.npy').exists():
        np.random.seed(2024)
        reduced=PCA(n_components=512,whiten=True).fit_transform(x)
        save(d/'openai_pca.npy',np.ascontiguousarray(reduced,np.float32))
    print('PCA complete',ds,flush=True)
def prepare(ds):
    while not ((folder(ds)/'metadata.json').exists() and extract(ds)):time.sleep(4)
    verify(ds)
if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    from subprocess import check_call
    import sys
    if sys.argv[1:]:
        for ds in sys.argv[1:]:prepare(ds)
    else:
        def worker(ds):check_call([sys.executable,'-u',__file__,ds])
        with ThreadPoolExecutor(4) as pool:list(pool.map(worker,PARAMS))
