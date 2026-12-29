"""Rebuild author splits, training targets and metadata. No negative sampling."""
import ast
from collections import defaultdict
import gzip
import html
import json
import re
import sys
from types import SimpleNamespace
from typing import Union
import numpy as np
from common import ROOT, PARAMS, STATS, folder, upstream, sha, save, write

def split(ds):
    st=STATS[ds]
    p=folder(ds)
    if (p/'split.json').exists(): return
    rev=ROOT/'raw'/('snap.'+st['url'].split('/')[-1])
    assert sha(rev)==st['sha256']
    data=upstream('datasets/AmazonReviews2014/dataset',['_get_item_seqs','_remap_ids'],defaultdict=defaultdict)
    data.log=lambda x:None
    data.id_mapping={'user2id':{'[PAD]':0},'item2id':{'[PAD]':0},'id2item':['[PAD]'],'id2user':['[PAD]']}
    data.all_item_seqs={}
    with gzip.open(rev,'rt') as f:
        seq=data._get_item_seqs(data, ((r['reviewerID'],r['asin'],int(r['unixReviewTime'])) for r in map(json.loads,f)))
    seq,ids=data._remap_ids(data,seq)
    assert len(seq)==st['users'] and len(ids['item2id'])==st['items']+1
    write(p/'asins.json',ids['id2item'][1:])
    tok=upstream('models/RPG/tokenizer',['tokenize_function','_tokenize_first_n_items','_tokenize_later_items'])
    t=type('Tokenizer',(),vars(tok))()
    t.max_token_seq_len=50
    t.config={'max_item_seq_len':50}
    t.item2id=ids['item2id']
    t.ignored_label=-100
    seqs=[[t.item2id[k] for k in s] for s in seq.values()]
    train_mask=np.zeros(st['items']+1,bool)
    for s in seqs:train_mask[s[:-2]]=True
    save(p/'seen.npy',train_mask[1:])
    m=PARAMS[ds][0]
    random=np.random.default_rng(2024).integers(0,256,(st['items'],m),dtype=np.uint8)
    save(p/f'random_{m}.npy',np.pad(random,((1,0),(0,0))))
    details={}
    for part,n in [('train',-2),('val',-1),('test',None)]:
        h,l,y=[],[],[]
        for s in seq.values():
            row=t.tokenize_function({'item_seq':[s[:n]]},part)
            h.extend(row['input_ids'])
            y.extend(row['labels'])
            l.extend(row['seq_lens'])
        x=np.asarray(h,np.int32)
        z=np.asarray(y,np.int32)
        lens=np.asarray(l,np.int32)
        del h,y,l
        if part=='train':
            assert (z>0).sum()==st['train']-st['users']
            np.savez(p/'sequences.npz', flat=np.concatenate(seqs,dtype=np.int32), lengths=np.array(list(map(len,seqs))))
        else:
            z=z[:,0]
            assert len(z)==st['users']
        np.savez(p/(part+'.npz'),x=x,y=z,length=lens)
        details[part]=dict(windows=len(x),targets=int((z>0).sum()),sha256=sha(p/(part+'.npz')))
    details.update(users=len(seq),items=st['items'],seen=int(train_mask.sum()),asins_sha256=sha(p/'asins.json'),source_sha256=st['sha256'])
    write(p/'split.json',details)
    print(ds,details,flush=True)

def meta(ds):
    p=folder(ds)
    if (p/'metadata.json').exists():return
    f=ROOT/'raw'/f"snap.meta_{STATS[ds]['category']}.json.gz"
    keys=json.loads((p/'asins.json').read_text())
    wanted=set(keys)
    meta={}
    with gzip.open(f,'rb') as fp:
        for line in fp:
            match=re.search(rb"""['"]asin['"]:\s*['"]([^'"]+)['"]""",line)
            if match and match[1].decode() not in wanted:continue
            r=ast.literal_eval(line.replace(b'true',b'True').replace(b'false',b'False').decode())
            if r['asin'] in wanted:
                meta[r['asin']]={k:r[k] for k in ('title','price','brand','feature','categories','description') if k in r}
    assert set(meta)==wanted,(ds,len(wanted-set(meta)))
    util=upstream('utils',['list_to_str','clean_text'],html=html,re=re,Union=Union)
    fn=upstream('datasets/AmazonReviews2014/dataset',['_sent_process','_extract_meta_sentences'],tqdm=lambda x:x,clean_text=util.clean_text)
    adapter=type('Data',(),vars(fn))()
    adapter.log=lambda s:None
    txt=adapter._extract_meta_sentences(meta)
    vals=[txt[k] for k in keys]
    write(p/'texts.json',vals)
    info=dict(count=len(vals),unique=len(set(vals)),blank=sum(not s.strip() for s in vals),sha256=sha(p/'texts.json'),source_sha256=sha(f))
    write(p/'metadata.json',info)
    print(ds,info,flush=True)
if __name__=='__main__':
    for key in sys.argv[1:] or PARAMS:
        split(key)
        if (ROOT/'raw'/f"snap.meta_{STATS[key]['category']}.json.gz").exists():
            meta(key)
