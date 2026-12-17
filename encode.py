"""Fit item features and OPQ on training items only. No remote embedding service."""
import ast
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
import faiss

ROOT = Path(__file__).resolve().parent
CACHE, OUT = ROOT/'cache', ROOT/'results'


def features(name, content_only=False):
    folder = ROOT/'data'/name
    df = pd.read_csv(folder/'train.csv', sep='\t')
    meta = pd.read_csv(folder/'item_meta.csv', sep='\t').sort_values('item_id')
    n = len(meta)
    assert np.array_equal(meta.item_id, np.arange(1, n+1))
    user_item = sp.csr_matrix((np.ones(len(df), dtype='f'), (df.user_id, df.item_id-1)),
                              shape=(df.user_id.max()+1, n))
    mask = user_item.getnnz(axis=0) > 0
    if name == 'movie':
        texts = [t + ' ' + g.replace('|',' ') for t, g in zip(meta.title, meta.genres)]
    else:
        texts = ['cat'+str(c)+' '+' '.join('rel'+str(x) for x in ast.literal_eval(a)+ast.literal_eval(b))
                 for c, a, b in zip(meta.i_category, meta.r_complement, meta.r_substitute)]
    vec = TfidfVectorizer(dtype=np.float32)
    vec.fit(np.asarray(texts)[mask])
    X = vec.transform(texts)
    if not content_only:
        # Downweight heavy users before normalizing each item's interaction vector.
        behavior = normalize(normalize(user_item).T.tocsr())
        X = sp.hstack([X, behavior], format='csr')
    svd = TruncatedSVD(n_components=64, random_state=42, n_iter=8)
    svd.fit(X[mask])
    return np.ascontiguousarray(normalize(svd.transform(X)), dtype='f'), mask


def quantize(x, mask, m):
    # Equivalent single inverted list, with a learned OPQ rotation.
    index = faiss.index_factory(x.shape[1], f'OPQ{m},IVF1,PQ{m}x8', faiss.METRIC_INNER_PRODUCT)
    opq = faiss.downcast_VectorTransform(index.chain.at(0))
    opq.niter, opq.niter_pq_0, opq.niter_pq = 8, 10, 3
    index.train(x[mask])
    index.add(x)
    lists = faiss.extract_index_ivf(index).invlists
    assert lists.list_size(0) == len(x) and lists.code_size == m
    ids = faiss.rev_swig_ptr(lists.get_ids(0), len(x))
    code = faiss.rev_swig_ptr(lists.get_codes(0), len(x)*m).reshape(len(x), m)
    result = np.zeros((len(x)+1, m), np.uint8)
    result[ids+1] = code
    return result


def encode(name, content_only=False):
    x, mask = features(name, content_only)
    for m in ([16] if content_only else [16, 4]):
        tag = f'{name}_RPG{m}' + ('meta' if content_only else '')
        codes = quantize(x, mask, m)
        np.save(CACHE/f'{tag}.npy', codes)
        unique, counts = np.unique(codes[1:], axis=0, return_counts=True)
        info = dict(items=len(mask), train_items=int(mask.sum()), distinct=len(unique),
                    colliding_items=int(counts[counts>1].sum()), largest_bucket=int(counts.max()),
                    active_tokens=[len(np.unique(col)) for col in codes[1:].T])
        print(tag, info, flush=True)
        (OUT/f'{tag}_codes.json').write_text(json.dumps(info, indent=2), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--meta-only', action='store_true')
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    faiss.omp_set_num_threads(3)
    with threadpool_limits(limits=1, user_api='blas'):
        for name in ('grocery', 'movie'):
            encode(name, args.meta_only)
