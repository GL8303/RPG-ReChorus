"""CUDA Graph acceleration of fixed-shape batches. No extra train step at capture."""
import argparse
import csv
import fcntl
import json
import random
import time
from common import BASE, folder, write, sha
from train import setup, dataset, score, measures, baseline_loss, iter_data
import numpy as np
import torch

def graph_embedding(module, items):
    # Avoid embedding_backward unique_by_key host synchronization in CUDA 11.
    x=module.weight[items]
    if module.padding_idx is None: return x
    return torch.where((items==module.padding_idx).unsqueeze(-1),x.detach(),x)

def stable_hgn_pool(self, features, user):
    """RecBole HGN average pooling, with log-domain normalization for tiny gates."""
    assert self.pool_type == 'average'
    logits = (self.w3(features) + self.w4(user).unsqueeze(2)).squeeze(-1)
    weights = self.sigmoid(logits)
    mass = weights.sum(dim=1, keepdim=True)
    tiny = mass < 1e-30
    # Both branches run in the CUDA graph. Never divide by a vanishing mass,
    # even in an unselected branch (its backward pass could still return NaN).
    normal = (weights.unsqueeze(2) * features).sum(dim=1) / mass.masked_fill(tiny, 1.)
    scaled = torch.nn.functional.logsigmoid(logits).softmax(dim=1)
    stable = (scaled.unsqueeze(2) * features).sum(dim=1)
    if self.training and hasattr(self, 'pool_stats'):
        self.pool_stats.add_(torch.stack((tiny.sum(), (mass == 0).sum())))
    return torch.where(tiny, stable, normal)

def train(ds,name,lr,seed=2024):
    directory=BASE/'runs'/ds/f'{name}_lr{lr:g}_s{seed}'
    directory.mkdir(parents=True,exist_ok=True)
    handle=(directory/'.baseline.lock').open('a')
    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (directory/'result.json').exists(): return
    device='cuda'
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.deterministic=True
    net=setup(name,ds,device)
    torch.autograd.set_detect_anomaly(False)
    from types import MethodType
    for layer in net.modules():
        if type(layer) is torch.nn.Embedding:
            assert layer.max_norm is None and not layer.scale_grad_by_freq and not layer.sparse
            layer.forward=MethodType(graph_embedding,layer)
    data=dataset(ds,'train',device,getattr(net,'packed',False))
    val=dataset(ds,'val',device)
    batch=256
    captured=not getattr(net,'dynamic',False)
    meta=dict(dataset=ds,model=name,lr=lr,seed=seed,history=50,patience=20,epochs=150,batch=batch,tf32=True,train_examples=len(data[0]),parameters=sum(p.numel() for p in net.parameters()),device=torch.cuda.get_device_name(),split_hash=sha(folder(ds)/'split.json'),packed=bool(getattr(net,'packed',False)),cuda_graph=captured,trainer='fit_baseline.py')
    meta.update(getattr(net,'settings',{}))
    recover_hgn = (ds, name, lr, seed) == ('CDs', 'HGN', .001, 2024)
    if recover_hgn:
        net.pool_stats = torch.zeros(2, dtype=torch.int64, device=device)
        net.instance_gating = MethodType(stable_hgn_pool, net)
        meta.update(hgn_pool='average, normalize sigmoid in log space if sum < 1e-30')
    if name=='FDSA':
        from fdsa_pool import grouped_features
        old=directory/'config.json'
        if not old.exists() or json.loads(old.read_text()).get('grouped_features'):
            layer=net.model.feature_embed_layer
            layer.embed_token_seq_fields=MethodType(grouped_features,layer)
            meta.update(grouped_features=True)
    write(directory/'config.json',meta)
    print(meta,flush=True)
    if hasattr(net,'pretrain'):net.pretrain(data,directory)
    opt=torch.optim.Adam(net.parameters(),lr=lr,fused=True,capturable=True)
    def step(inputs):
        opt.zero_grad(set_to_none=True)
        loss=net.train_loss(*inputs) if hasattr(net,'train_loss') else baseline_loss(net,name,*inputs)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=True)
        opt.step()
        return loss.detach()
    graph=None
    buf=tuple(v[:batch].clone() for v in data)
    peak,best,epoch,rows=-1,0,0,[]
    statefile=directory/'resume.pt'
    if statefile.exists():
        obj=torch.load(statefile,map_location='cpu',weights_only=True)
        net.load_state_dict(obj['weights'])
        opt.load_state_dict(obj['optimizer'])
        torch.cuda.set_rng_state(obj['rng'])
        peak,best,epoch,rows=obj['selection']
        del obj
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream),(directory/'history.csv').open('w') as log:
        print('epoch,loss,val_NDCG10,seconds',file=log)
        for r in rows:print(r,file=log)
        while epoch<150 and epoch-best<20:
            epoch+=1
            start=time.monotonic()
            net.train()
            total=torch.zeros((),device=device)
            for i,inputs in enumerate(iter_data(data,batch,True)):
                if not captured or len(inputs[0])!=batch or (graph is None and i<5):
                    loss=step(inputs)
                else:
                    for a,b in zip(buf,inputs):a.copy_(b)
                    if graph is None:
                        graph=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph,stream=stream):
                            captured_loss=step(buf)
                    graph.replay()
                    loss=captured_loss
                total+=loss*len(inputs[0])
            loss=float(total)/len(data[0])
            if recover_hgn:
                tiny,zero=net.pool_stats.tolist()
                print('HGN training gate counts since resume:',epoch,'tiny',tiny,'zero',zero,flush=True)
            assert np.isfinite(loss), (ds,name,lr,epoch,loss)
            ndcg=measures(score(net,name,val))['NDCG@10']
            if ndcg>peak:
                peak,best=ndcg,epoch
                torch.save(net.state_dict(),directory/'best.tmp')
                (directory/'best.tmp').replace(directory/'best.pt')
            row=f'{epoch},{loss:.9f},{ndcg:.12f},{time.monotonic()-start:.2f}'
            print(row,file=log,flush=True);print(ds,name,row,flush=True)
            rows.append(row)
            if epoch%10==0:
                torch.save(dict(weights=net.state_dict(),optimizer=opt.state_dict(),rng=torch.cuda.get_rng_state(),selection=(peak,best,epoch,rows)),directory/'resume.tmp')
                (directory/'resume.tmp').replace(statefile)
    torch.cuda.current_stream().wait_stream(stream)
    del graph,opt,data
    net.load_state_dict(torch.load(directory/'best.pt',map_location=device,weights_only=True))
    dev=score(net,name,val)
    assert abs(measures(dev)['NDCG@10']-peak)<1e-9,(measures(dev),peak)
    test=dataset(ds,'test',device)
    rr=score(net,name,test)
    np.savez_compressed(directory/'ranks.npz',val=dev,test=rr)
    result=dict(**meta,best=best,trained=epoch,val=measures(dev),metrics={'test':measures(rr)},queries=len(rr),weight=sha(directory/'best.pt'),ranks=sha(directory/'ranks.npz'))
    write(directory/'result.json',result)
    statefile.unlink(missing_ok=True)
    print(result)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ds')
    p.add_argument('model')
    p.add_argument('--lr',default=.003,type=float)
    a=p.parse_args()
    train(a.ds,a.model,a.lr)
