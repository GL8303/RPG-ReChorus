"""Metadata for the FDSA and S3-Rec baselines, keyed by the same ASIN mapping as RPG."""
import ast, gzip, json, re, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from common import ROOT, PARAMS, folder, STATS, save, write
import numpy as np

def attributes(ds):
    d=folder(ds)
    keys=json.loads((d/'asins.json').read_text())
    wanted=set(keys)
    values={}
    with gzip.open(ROOT/'raw'/f"snap.meta_{STATS[ds]['category']}.json.gz",'rb') as f:
        for line in f:
            m=re.search(rb"""['"]asin['"]:\s*['"]([^'"]+)['"]""",line)
            if m and m[1].decode() not in wanted:continue
            r=ast.literal_eval(line.replace(b'true',b'True').replace(b'false',b'False').decode())
            if r['asin'] in wanted:
                cats={x for branch in r.get('categories',[]) for x in branch[1:]}
                values[r['asin']]=sorted(cats)
    assert len(values)==len(keys)
    freq=Counter(v for k in keys for v in values[k])
    keep=[v for v,n in freq.most_common(128) if n>=5]
    mapping={k:i+1 for i,k in enumerate(keep)}
    ids=np.zeros((len(keys)+1,8),dtype=np.int64)
    for i,k in enumerate(keys,1):
        attrs=sorted([mapping[v] for v in values[k] if v in mapping],reverse=True)[:8]
        ids[i,:len(attrs)]=attrs
    write(d/'attrs.json',keep)
    save(d/'attrs.npy',ids)
    print(ds,len(keep),float((ids[1:].sum(1)>0).mean()),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:list(pool.map(attributes,sys.argv[1:] or PARAMS))
