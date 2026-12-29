"""Graph retrieval with the per-category settings in the upstream README."""
from collections import defaultdict
import numpy as np
import torch
from torch.nn import functional as F
from common import PARAMS,write
from train import iter_data,ranks_of,measures

def main_setting(net):
    return net.enc=='openai' and net.m==PARAMS[net.ds][0] and net.head=='full'

def graph(net,k):
    # Same mean of digit cosines and self-edges as RPG.build_ii_sim_mat.
    w=F.normalize(net.tokens,dim=-1)
    sim=.5*(torch.bmm(w,w.transpose(1,2))+1)
    adj=net.codes.new_zeros((net.item_num,k))
    codes=net.codes[1:].T.contiguous()
    for start in range(1,net.item_num,512):
        row=net.codes[start:start+512].T.contiguous()
        b=w.new_zeros((row.shape[1],net.item_num-1))
        for j in range(net.m):
            b.add_(sim[j].index_select(0,row[j]).index_select(1,codes[j]))
        adj[start:start+512]=(b/net.m).topk(k,1).indices+1
    return adj

def step(beam,edges,b,k,net,lp=None,scores=None):
    # Candidates are padded after sort/unique (scores for duplicates are masked).
    ns=edges[:,:k][beam].flatten(1).sort(1).values
    if scores is not None:
        s=scores.gather(1,ns-1)
    else:
        s=net.candidate_scores(lp,ns)
    s[:,1:].masked_fill_(ns[:,1:]==ns[:,:-1],-torch.inf)
    return ns.gather(1,s.topk(b,1).indices),ns

def as_np(items):
    return torch.cat(items).cpu().numpy()

def differences(net,lp,rng):
    ids=torch.randint(1,net.item_num,(len(lp),10),device='cuda',generator=rng)
    vals=net.candidate_scores(lp,ids)
    a,b=torch.triu_indices(10,10,1,device='cuda')
    codes=net.codes[ids]
    return (codes[:,a]!=codes[:,b]).sum(-1).flatten(),(vals[:,a]-vals[:,b]).abs().flatten()

@torch.inference_mode()
def evaluate_test(net,test,directory):
    main=main_setting(net)
    n=net.item_num-1
    # Use a fixed candidate list before taking the configured prefix, including tied similarities.
    adj=graph(net,500)
    start_rng=torch.Generator(device='cuda').manual_seed(2024)
    pair_rng=torch.Generator(device='cuda').manual_seed(2026)
    records=defaultdict(list)
    visits=[]
    predictions=[]
    diff,gaps=[],[]
    for x,y,l,u in iter_data(test,64 if net.ds=='CDs' else 256):
        lp=net.prob(x,l).contiguous()
        start=torch.randint(1,n+1,(len(y),net.width),device='cuda',generator=start_rng)
        beam=start
        seen=torch.zeros((len(x),n+1),device='cuda',dtype=torch.bool)
        seen.scatter_(1,beam,True)
        for q in range(net.steps):
            beam,neighbors=step(beam,adj,net.width,net.degree,net,lp=lp)
            seen.scatter_(1,neighbors,True)
        visits.append(seen.sum(1))
        predictions.append(beam[:,:10].int())
        records['test'].append(ranks_of(beam[:,:10],y))
        if main and net.ds=='Sports':
            d,g=differences(net,lp,pair_rng)
            diff.append(d)
            gaps.append(g)
    visits=as_np(visits)
    np.savez_compressed(directory/'graph.npz',visits=visits,top10=as_np(predictions))
    extra=dict(visited=float(visits.mean()),visited_fraction=float(visits.mean()/n))
    if diff:
        np.savez_compressed(directory/'differences.npz',digits=as_np(diff).astype(np.uint8),gap=as_np(gaps))
    return {k:as_np(v) for k,v in records.items()},extra
