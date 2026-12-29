"""Recreate official FAISS OPQ and the Table 3 residual quantization control."""
import json,sys,time,subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from common import PARAMS,folder,sha,save,write
import faiss
from threadpoolctl import threadpool_limits

def create(ds,m,kind):
    d=folder(ds)
    out=d/f'{kind}_{m}.npy'
    if out.exists():return
    x=np.load(d/'openai_pca.npy')
    seen=np.load(d/'seen.npy')
    assert x.shape==(len(seen),512)
    print(ds,m,kind,time.strftime('%T'),flush=True)
    if kind=='openai':
        method=f'OPQ{m},IVF1,PQ{m}x8'
        idx=faiss.index_factory(x.shape[1],method,faiss.METRIC_INNER_PRODUCT)
        idx.train(x[seen])
        idx.add(x)
        lst=faiss.extract_index_ivf(idx).invlists
        n=lst.list_size(0)
        assert lst.code_size==m and n==len(x)
        np.testing.assert_array_equal(faiss.rev_swig_ptr(lst.get_ids(0),n),np.arange(n))
        c=faiss.rev_swig_ptr(lst.get_codes(0),n*m).reshape(n,m).copy()
    else:
        method=f'greedy-RQ{m}x8 kmeans 25 iterations per level'
        r=x.copy()
        c=np.empty((len(r),m),np.uint8)
        for j in range(m):
            km=faiss.Kmeans(512,256,niter=25,seed=2024+j)
            km.train(r[seen])
            labels=km.index.search(r,1)[1].ravel()
            c[:,j]=labels
            r-=km.centroids[labels]
    meta=json.loads((d/'metadata.json').read_text())
    info=dict(items=len(x),unique=len(np.unique(c,axis=0)),encoder=kind,texts=meta['sha256'],vectors=sha(d/'openai.npy'),pca=512,method=method,train_items=int(seen.sum()),faiss=faiss.__version__)
    if out.exists():np.testing.assert_array_equal(c,np.load(out)[1:])
    else:
        write(out.with_suffix('.json'),info)
        save(out,np.pad(c,((1,0),(0,0))))
    print(ds,info,time.strftime('%T'),flush=True)

def group(ds,mode):
    m=PARAMS[ds][0]
    while not (folder(ds)/'openai_pca.npy').exists():time.sleep(3)
    if mode=='rq':create(ds,m,'rq')
    else:
        for n in ([m,4] if mode=='main' else [i for i in (8,16,32,64) if i!=m]):
            create(ds,n,'openai')
if __name__=='__main__':
    if len(sys.argv)>1:
        with threadpool_limits(limits=1,user_api='blas'):
            faiss.omp_set_num_threads(4)
            group(*sys.argv[1:])
    else:
        def work(a):subprocess.check_call([sys.executable,'-u',__file__,*a])
        with ThreadPoolExecutor(12) as pool:
            list(pool.map(work,[(ds,mode) for mode in ('main','rq','lengths') for ds in PARAMS]))
