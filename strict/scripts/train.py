"""Table 2 training. Save selection histories and only evaluate selected checkpoints on test."""
import argparse, json, os, random, time
from types import SimpleNamespace
from common import BASE, PARAMS, STATS, folder, sha, write
import numpy as np
import torch
from torch.nn import functional as F
from models.sequential.GRU4Rec import GRU4Rec
from models.sequential.SASRec import SASRec
from models.sequential.Caser import Caser

def dataset(ds,part,device,packed=False):
    d=folder(ds)
    raw=np.load(d/(part+'.npz'))
    x,y,l=[torch.as_tensor(raw[k],device=device,dtype=torch.long) for k in ('x','y','length')]
    uid=torch.arange(1,len(x)+1,device=device)
    if part=='train':
        lens=np.load(d/'sequences.npz')['lengths']
        uid=torch.as_tensor(np.repeat(np.arange(1,len(lens)+1),np.maximum(lens-52,1)),device=device)
        assert len(uid)==len(l)
        if not packed:
            row,col=(y>0).nonzero(as_tuple=True)
            l=col+1
            x=torch.where(torch.arange(x.size(1),device=device)[None,:]<l[:,None],x[row],0)
            uid=uid[row]
            y=y[row,col]
    return x,y,l,uid

def iter_data(data,batch,shuffle=False):
    n=len(data[0])
    if not shuffle:
        for i in range(0,n,batch):
            yield tuple(a[i:i+batch] for a in data)
    else:
        for idx in torch.randperm(n,device=data[0].device).split(batch):
            yield tuple(a.index_select(0,idx) for a in data)

def measures(ranks):
    r=np.asarray(ranks)
    assert r.min()>=1 and r.max()<=11
    return {f'{metric}@{k}':float(((r<=k)*weight).mean()) for k in (5,10) for metric,weight in [('Recall',1),('NDCG',1/np.log2(r+1))]}

def ranks_of(ids,y):
    hit=ids.eq(y[:,None])
    return torch.where(hit.any(dim=1),hit.int().argmax(dim=1)+1,11)

def setup(name,ds,device):
    st=STATS[ds]
    corpus=SimpleNamespace(n_items=st['items']+1,n_users=st['users']+1)
    args=SimpleNamespace(emb_size=64,hidden_size=128,num_layers=2,num_heads=2,history_max=50,dropout=.5,num_neg=1,test_all=True,device=device,buffer=0,model_path='',L=4,num_horizon=16,num_vertical=8)
    if name in ('GRU4Rec','SASRec','Caser'):
        net={'GRU4Rec':GRU4Rec,'SASRec':SASRec,'Caser':Caser}[name](args,corpus).to(device)
        if name=='SASRec':net.register_buffer('mask', torch.ones(1,1,50,50,device=device,dtype=torch.bool).tril(),persistent=False)
        return net
    if name=='HGN':
        from recbole.model.sequential_recommender import HGN
        cfg=dict(USER_ID_FIELD='uid',ITEM_ID_FIELD='iid',LIST_SUFFIX='_seq',ITEM_LIST_LENGTH_FIELD='length',NEG_PREFIX='neg_',MAX_ITEM_LIST_LENGTH=50,device=device,embedding_size=64,reg_weight=[0.,0.],pooling_type='average',loss_type='CE')
        corpus.num=lambda k:corpus.n_users if k=='uid' else corpus.n_items
        return HGN(cfg,corpus).to(device)
    from extensions import build
    return build(name,ds,device,corpus,args)

def vectors(net,name,x,l,u):
    if name=='GRU4Rec':
        h=net.rnn(net.i_embeddings(x))[0]
        return net.out(h[torch.arange(len(x),device=x.device),l-1]),net.i_embeddings.weight[1:]
    if name=='SASRec':
        p=(l[:,None]-net.len_range[None,:x.shape[1]]).clamp_min(0)
        h=net.i_embeddings(x)+net.p_embeddings(p)
        for layer in net.transformer_block:h=layer(h,net.mask[:,:,:x.shape[1],:x.shape[1]])
        return h[torch.arange(len(x),device=x.device),l-1],net.i_embeddings.weight[1:]
    if name=='Caser':
        v=net.i_embeddings(x).unsqueeze(1)
        ver=net.conv_v(v).flatten(1)
        hor=torch.cat([layer(v).flatten(2).relu().amax(-1) for layer in net.conv_h],1)
        ctx=net.fc(torch.cat([ver,hor],1)).relu()
        return net.out(torch.cat([ctx,net.u_embeddings(u)],1)),net.i_embeddings.weight[1:]
    if name=='HGN':return net(x,u),net.item_embedding_for_prediction.weight[1:]
    return net.vectors(x,l,u)

def baseline_loss(net,name,x,y,l,u):
    h,books=vectors(net,name,x,l,u)
    if name=='SASRec':
        idx=torch.randint(1,len(books)+1,y.shape,device=y.device)
        # One negative outside the observed prefix and the current target.
        for _ in range(4):
            used=(idx==y)|(x==idx[:,None]).any(-1)
            idx=torch.where(used,idx.remainder(len(books))+1,idx)
        valid=(idx!=y)&(x!=idx[:,None]).all(-1)
        return (F.softplus(-(h*books[y-1]).sum(-1))+F.softplus((h*books[idx-1]).sum(-1))*valid).mean()
    return F.cross_entropy(F.linear(h,books),y-1)

@torch.inference_mode()
def score(net,name,data):
    net.eval()
    out=[]
    for x,y,l,u in iter_data(data,512):
        if hasattr(net,'top10'): ids=net.top10(x,l,u)
        else:
            h,books=vectors(net,name,x,l,u)
            ids=F.linear(h,books).topk(10,dim=-1).indices+1
        out.append(ranks_of(ids,y))
    return torch.cat(out).cpu().numpy()
