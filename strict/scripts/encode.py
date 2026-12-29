"""Author Sentence-T5 / cached OpenAI embeddings, then PCA on all items and OPQ on train items."""
import argparse
import os
import json
from common import ROOT, folder, PARAMS, save, sha, write
import faiss
import numpy as np
from sklearn.decomposition import PCA

def encode(ds,encoder,lengths):
    d=folder(ds)
    keys=json.loads((d/'asins.json').read_text())
    meta=json.loads((d/'metadata.json').read_text())
    dest=d/f'{encoder}.npy'
    if not dest.exists():
        if encoder=='t5':
            from sentence_transformers import SentenceTransformer
            model=SentenceTransformer(str(ROOT/'raw/t5'),device=os.getenv("ENCODE_DEVICE","cuda"),local_files_only=True)
            texts=json.loads((d/'texts.json').read_text())
            vectors=model.encode(texts,convert_to_numpy=True,batch_size=128,show_progress_bar=True)
        else:
            # Author .sent_emb is a headerless array. Match the order manifest to prevent silent misalignment.
            former=json.loads((d/'text-embedding-3-large.asins.json').read_text())
            assert former==keys
            vectors=np.fromfile(d/'text-embedding-3-large.sent_emb',dtype=np.float32).reshape(len(keys),3072)
        assert vectors.shape==(len(keys),768 if encoder=='t5' else 3072) and np.isfinite(vectors).all()
        save(dest,vectors.astype(np.float32))
    x=np.load(dest)
    assert x.shape==(len(keys),768 if encoder=='t5' else 3072) and np.isfinite(x).all()
    np.random.seed(2024)
    reduced=np.ascontiguousarray(PCA(n_components=128 if encoder=='t5' else 512,whiten=True).fit_transform(x),dtype=np.float32)
    save(d/f'{encoder}_pca.npy',reduced)
    seen=np.load(d/'seen.npy')
    faiss.omp_set_num_threads(8)
    for m in lengths:
        f=d/f'{encoder}_{m}.npy'
        if f.exists():continue
        method=f'OPQ{m},IVF1,PQ{m}x8'
        idx=faiss.index_factory(reduced.shape[1],method,faiss.METRIC_INNER_PRODUCT)
        idx.train(reduced[seen])
        idx.add(reduced)
        lists=faiss.extract_index_ivf(idx).invlists
        n=lists.list_size(0)
        assert lists.code_size==m and n==len(keys)
        np.testing.assert_array_equal(faiss.rev_swig_ptr(lists.get_ids(0),n),np.arange(n))
        codes=np.zeros((n+1,m),np.uint8)
        codes[1:]=faiss.rev_swig_ptr(lists.get_codes(0),n*m).reshape(n,m)
        info=dict(items=n,unique=len(np.unique(codes[1:],axis=0)),encoder=encoder,texts=meta['sha256'],vectors=sha(dest),pca=reduced.shape[1],method=method,train_items=int(seen.sum()),faiss=faiss.__version__)
        write(f.with_suffix('.json'),info)
        save(f,codes)
        print(ds,info,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('datasets',nargs='+',choices=PARAMS)
    p.add_argument('--encoder',choices=('t5','openai'),default='t5')
    p.add_argument('--lengths',type=int,nargs='+')
    a=p.parse_args()
    for ds in a.datasets:encode(ds,a.encoder,a.lengths or (PARAMS[ds][0],4))
