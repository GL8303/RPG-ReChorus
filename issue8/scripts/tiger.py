"""Train the T5 semantic-ID baseline in isolation and time an entire test pass."""
from common import BASE,folder,sha,write
from tiger_model import Tiger,blocks,test_model
from train import dataset,measures
from fit import seed_all
import torch,time,sys,math,fcntl,json
import numpy as np

def run(ds,name,lr,version='v2'):
    assert version in ('v2','20k')
    src,m=('t5',4) if name=='TIGER' else ('openai',int(name.split('-')[-1]))
    seed_all(2024)
    root=BASE/'runs' if version=='v2' else BASE.parent/'completion/tiger20k'
    d=root/ds/f'{name}_lr{lr:g}_s2024'
    d.mkdir(parents=True,exist_ok=True)
    lock=(d/'.fit.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (d/'result.json').exists():return
    code=folder(ds)/f'tiger_{version}_{src}_{m}.npy'
    if version=='20k':
        info=json.loads(code.with_suffix('.json').read_text())
        assert info['valid'] and info['code_hash']==sha(code) and info['epochs']==20000
        assert info['renew_every'] is None and info['sha256']==sha(folder(ds)/f'{src}.npy')
    net=Tiger(ds,src,m,version=version).cuda()
    if m in (8,16,32):
        from tiger_bias import cache_indices
        cache_indices(net)
    train=dataset(ds,'train','cuda')
    val=dataset(ds,'val','cuda')
    meta=dict(dataset=ds,model=name,lr=lr,seed=2024,history=50,patience=20,epochs=150,batch=256,tf32=True,train_examples=len(train[0]),parameters=sum(p.numel() for p in net.parameters()),device=torch.cuda.get_device_name(),split_hash=sha(folder(ds)/'split.json'),packed=False,trainer='issue8/scripts/tiger.py',encoder=src,digits=m,code_hash=sha(code),description='TIGER 独立实现，4+4 层 T5，6 头，码位词表约束，Beam 10，RQ-VAE 150 轮')
    if m in (8,16,32):meta.update(cached_relative_buckets=True)
    if version=='20k':
        meta.update(rqvae_epochs=20000,renew_every=None,description=meta['description'].replace('150 轮','20,000 轮，无中途更新'))
        if (d/'config.json').exists():assert json.loads((d/'config.json').read_text())==meta
    write(d/'config.json',meta)
    print(meta,flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=0.,fused=True)
    peak,best,epoch,steps,rows=-1,0,0,0,[]
    resume=d/'resume.pt'
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=True)
        net.load_state_dict(state['net'])
        opt.load_state_dict(state['opt'])
        torch.cuda.set_rng_state(state['cuda'])
        torch.set_rng_state(state['cpu'])
        peak,best,epoch,steps,rows=state['progress']
        del state
    x,y,l,u=train
    with (d/'history.csv').open('w') as log:
        print('epoch,loss,val_NDCG10,seconds',file=log)
        for row in rows:print(row,file=log)
        while epoch<150 and epoch-best<20:
            epoch+=1
            t=time.perf_counter()
            net.train()
            total=torch.zeros((),device='cuda')
            for idx,length,limit in blocks(train,m,True):
                steps+=1
                opt.param_groups[0]['lr']=lr*min(1.,math.sqrt(10000/steps))
                opt.zero_grad(set_to_none=True)
                for row in idx.split(limit):
                    loss=net.loss(x[row,:length],u[row],y[row])
                    (loss*(len(row)/len(idx))).backward()
                    total+=loss.detach()*len(row)
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
            loss=total.item()/len(x)
            assert math.isfinite(loss)
            v=test_model(net,val)
            ndcg=measures(v)['NDCG@10']
            if ndcg>peak:
                peak,best=ndcg,epoch
                torch.save(net.state_dict(),d/'temp.pt')
                (d/'temp.pt').replace(d/'best.pt')
            row=f'{epoch},{loss:.9f},{ndcg:.12f},{time.perf_counter()-t:.2f}'
            rows.append(row)
            print(row,file=log,flush=True)
            print(ds,name,row,flush=True)
            if epoch%5==0 or epoch==150 or epoch-best==20:
                torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),cuda=torch.cuda.get_rng_state(),cpu=torch.get_rng_state(),progress=(peak,best,epoch,steps,rows)),d/'state.tmp')
                (d/'state.tmp').replace(resume)
    net.load_state_dict(torch.load(d/'best.pt',map_location='cuda',weights_only=True))
    dev=test_model(net,val)
    assert abs(measures(dev)['NDCG@10']-peak)<1e-9
    test=dataset(ds,'test','cuda')
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    mem=torch.cuda.memory_allocated()
    t=time.perf_counter()
    ranks=test_model(net,test)
    sec=time.perf_counter()-t
    np.savez_compressed(d/'ranks.npz',val=dev,test=ranks)
    result=dict(**meta,best=best,trained=epoch,val=measures(dev),metrics={'test':measures(ranks)},queries=len(ranks),weight=sha(d/'best.pt'),ranks=sha(d/'ranks.npz'),seconds=sec,peak_MiB=(torch.cuda.max_memory_allocated()-mem)/2**20)
    write(d/'result.json',result)
    resume.unlink(missing_ok=True)
    print(result,flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],float(sys.argv[3]),'20k' if '--rq20k' in sys.argv else 'v2')
