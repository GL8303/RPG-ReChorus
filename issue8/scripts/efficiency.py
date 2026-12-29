"""Fig. 3: full Sports test epoch with larger candidate pools. Graph construction is offline."""
import time,sys,math,os,json
from pathlib import Path
from common import ROOT,BASE,write,sha
from train import dataset,iter_data,setup,vectors
from fit import seed_all
from fast_rpg import PackedRPG
from inference import step
from tiger_model import Tiger
import torch,triton
import triton.language as tl
from torch.nn import functional as F
import numpy as np

OUT=ROOT/'issue8/efficiency'
OUT.mkdir(parents=True,exist_ok=True)
sizes=[20000,30000,50000,80000,100000,200000,300000,500000]
@triton.jit
def _pairs(codes,lookup,scores,base,N:tl.constexpr,M:tl.constexpr,BH:tl.constexpr,BW:tl.constexpr):
    rows=tl.program_id(0)*BH+tl.arange(0,BH)
    cols=tl.program_id(1)*BW+tl.arange(0,BW)
    total=tl.full((BH,BW),0.,tl.float32)
    for j in tl.static_range(M):
        a=tl.load(codes+(base+rows)*M+j).to(tl.int32)
        b=tl.load(codes+cols*M+j,mask=cols<N,other=0).to(tl.int32)
        total+=tl.load(lookup+j*65536+a[:,None]*256+b[None,:])
    tl.store(scores+rows[:,None]*N+cols[None,:],total/M,mask=cols[None,:]<N)

def build_graph(net,ns):
    """One exact all-pairs scan is shared by all prefix catalogs, never copied in full."""
    n=max(ns)
    m=net.m
    codes=net.codes[1:].byte().contiguous()
    w=F.normalize(net.tokens,dim=-1)
    lookup=(1.+torch.bmm(w,w.transpose(1,2)))*.5
    adj={v:torch.zeros((v+1,net.degree),device='cuda',dtype=torch.int32) for v in ns}
    assert n%16==0
    block=512
    buf=torch.empty(block,n,device='cuda')
    for i in range(0,n,block):
        length=min(block,n-i)
        _pairs[(length//16,triton.cdiv(n,64))](codes,lookup,buf,i,n,m,16,64)
        if i==0:
            ref=sum(lookup[j].index_select(0,net.codes[1:9,j]).index_select(1,net.codes[1:1025,j]) for j in range(m))/m
            torch.testing.assert_close(buf[:8,:1024],ref)
        for v in ns:
            if i>=v:continue
            last=min(i+length,v)
            adj[v][i+1:last+1]=buf[:last-i,:v].topk(net.degree,1).indices+1
        if i%(block*100)==0:
            torch.cuda.synchronize()
            print('graph',i,n,flush=True)
    return adj

def winner(model):
    folder=BASE/'runs/Sports'
    paths=[]
    for f in folder.glob(model+'_lr*/result.json'):
        r=json.loads(f.read_text())
        if r['model']==model:paths.append((r['val']['NDCG@10'],f.parent,r))
    if not paths:raise FileNotFoundError(model)
    return max(paths,key=lambda z:z[0])[1:]

def run_batch(net,model,items,adj,x,y,l,u):
    if model=='RPG':
        lp=net.prob(x,l)
        beam=torch.randint(1,items+1,(len(x),net.width),device='cuda')
        for _ in range(net.steps):
            beam,_=step(beam,adj,net.width,net.degree,net,lp=lp)
        return beam[:,:10]
    if model=='TIGER':return net.beam(x,u)
    h,books=vectors(net,model,x,l,u)
    return F.linear(h,books).topk(10,1).indices+1

@torch.inference_mode()
def run(model,ns=sizes,batch=32):
    seed_all(2024)
    name='RPG-openai-16-full' if model=='RPG' else model
    d,r=winner(name)
    assert sha(d/'best.pt')==r['weight']
    net=Tiger('Sports','t5',4).cuda() if model=='TIGER' else setup(name,'Sports','cuda')
    net.load_state_dict(torch.load(d/'best.pt',map_location='cuda',weights_only=True))
    net.eval()
    test=dataset('Sports','test','cuda')
    n=18357
    count=max(ns)
    if model=='RPG':
        net.__class__=PackedRPG
        real=net.codes
        big=torch.cat([real,torch.randint(256,(count-n,net.m),device='cuda')])
        net.codes=big
        graphs=build_graph(net,ns)
    if model=='SASRec':
        real=net.i_embeddings.weight
        big=torch.cat([real,torch.randn(count-n,real.size(1),device='cuda')*.02])
    if model=='VQ-Rec':
        real=net.model.pq_codes
        big=torch.cat([real,torch.randint(1,257,(count-n,32),device='cuda')+torch.arange(32,device='cuda')*257])
    if model=='TIGER':
        # Synthetic unique 4-digit IDs sampled from the unused vocabulary.
        # Token generation has no catalog lookup except encoding the user's history.
        real=net.codes
        z=np.arange(count-n+len(real),dtype=np.int64)
        rng=np.random.default_rng(2024)
        z=(z*2654435761+2024)%2**32
        used=((real[1:].cpu().numpy()-1-np.arange(4)*256)@(256**np.arange(4)))
        z=z[~np.isin(z,used)][:count-n]
        a=(z[:,None]//(256**np.arange(4)))%256+1+256*np.arange(4)
        big=torch.cat([real,torch.as_tensor(a,device='cuda')])
    for v in ns:
        if model=='SASRec':net.i_embeddings.weight=torch.nn.Parameter(big[:v+1],requires_grad=False)
        elif model=='VQ-Rec':net.model.pq_codes=big[:v+1]
        else:net.codes=big[:v+1]
        adj=graphs[v] if model=='RPG' else None
        for i,data in enumerate(iter_data(test,batch)):
            run_batch(net,model,v,adj,*data)
            if i==4:break
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before=torch.cuda.memory_allocated()
        start=time.perf_counter()
        users=0
        for data in iter_data(test,batch):
            out=run_batch(net,model,v,adj,*data)
            users+=len(out)
            del out
        torch.cuda.synchronize()
        sec=time.perf_counter()-start
        assert users==35598
        res=dict(model=model,items=v,users=users,batch=batch,seconds=sec,MiB=(torch.cuda.max_memory_allocated()-before)/2**20,gpu=torch.cuda.get_device_name(),shared=True,weight=r['weight'],checkpoint=str(d.relative_to(ROOT)))
        if model=='RPG':res.update(b=net.width,k=net.degree,q=net.steps)
        print(res,flush=True)
        write(OUT/f'{model}_{v:06d}.json',res)
if __name__=='__main__':
    run(sys.argv[1],sizes if len(sys.argv)==2 else list(map(int,sys.argv[2:])))
