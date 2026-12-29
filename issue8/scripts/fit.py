"""Train one RPG setting. Best checkpoint by exhaustive validation NDCG@10."""
from common import BASE,PARAMS,sha,folder,write
import torch,numpy as np, random,os,time,json,sys,fcntl
from train import dataset,iter_data,setup,measures,score
from fast_rpg import PackedRPG
from transformers.optimization import get_scheduler

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.deterministic=True

def fit(ds,name,lr,tau):
    seed=2024
    runid=f'{name}_lr{lr:g}_s{seed}'
    directory=BASE/'runs'/ds/runid
    directory.mkdir(exist_ok=True,parents=True)
    guard=(directory/'.fit.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    final=directory/'result.json'
    if final.exists():return
    seed_all(seed)
    net=setup(name,ds,'cuda')
    net.__class__=PackedRPG
    net.tau=tau
    net.settings.update(temperature=tau)
    train=dataset(ds,'train','cuda',True)
    val=dataset(ds,'val','cuda')
    batch,epochs=256,150
    meta=dict(dataset=ds,model=name,lr=lr,seed=seed,history=50,patience=20,epochs=epochs,batch=batch,tf32=True,train_examples=len(train[0]),parameters=sum(p.numel() for p in net.parameters()),device=torch.cuda.get_device_name(),split_hash=sha(folder(ds)/'split.json'),packed=True,trainer='issue8/scripts/fit.py',**net.settings)
    print(meta,flush=True)
    config=directory/'config.json'
    if config.exists():assert json.loads(config.read_text())==meta
    write(config,meta)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=0.,fused=True)
    scheduler=get_scheduler('cosine',opt,num_warmup_steps=10000,num_training_steps=epochs*((len(train[0])+batch-1)//batch))
    peak,best,epoch,rows=-1,0,0,[]
    resume=directory/'resume.pt'
    hist=directory/'history.csv'
    finished=directory/'fitted.json'
    if finished.exists():
        fit_info=json.loads(finished.read_text())

        peak,best,epoch=fit_info['score'],fit_info['best'],fit_info['epoch']
    else:
        if resume.exists():
            state=torch.load(resume,map_location='cpu',weights_only=True)
            net.load_state_dict(state['net'])
            opt.load_state_dict(state['opt'])
            scheduler.load_state_dict(state['scheduler'])
            torch.cuda.set_rng_state(state['rng'])
            peak,best,epoch,rows=state['summary']

            del state
        with hist.open('w') as log:
            print('epoch,loss,val_NDCG10,seconds',file=log)
            for r in rows:print(r,file=log)
            while epoch<epochs and epoch-best<20:
                epoch+=1
                t=time.perf_counter()
                net.train()
                total=torch.zeros((),device='cuda')
                for x,y,l,u in iter_data(train,batch,True):
                    opt.zero_grad(set_to_none=True)
                    loss=net.train_loss(x,y,l,u)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                    opt.step()
                    scheduler.step()
                    total+=loss.detach()*len(x)
                loss=float(total)/len(train[0])
                assert np.isfinite(loss)
                ndcg=measures(score(net,name,val))['NDCG@10']
                improved=ndcg>peak
                if improved:
                    peak,best=ndcg,epoch
                    torch.save(net.state_dict(),directory/'temp.pt')
                    (directory/'temp.pt').replace(directory/'best.pt')
                row=f'{epoch},{loss:.9f},{ndcg:.12f},{time.perf_counter()-t:.2f}'
                rows.append(row)
                print(row,file=log,flush=True)
                print(ds,name,row,flush=True)
                if epoch%10==0:
                    torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),scheduler=scheduler.state_dict(),rng=torch.cuda.get_rng_state(),summary=(peak,best,epoch,rows)),directory/'resume.tmp')
                    (directory/'resume.tmp').replace(resume)
        write(finished,dict(score=peak,best=best,epoch=epoch))
    resume.unlink(missing_ok=True)
    del opt,scheduler,train
    net.load_state_dict(torch.load(directory/'best.pt',map_location='cuda',weights_only=True))
    net.eval()
    dev=score(net,name,val)
    assert abs(measures(dev)['NDCG@10']-peak)<1e-9
    report=dict(**meta,best=best,trained=epoch,val=measures(dev),weight=sha(directory/'best.pt'))
    from inference import evaluate_test
    test=dataset(ds,'test','cuda')
    records,extra=evaluate_test(net,test,directory)
    np.savez_compressed(directory/'ranks.npz',val=dev,**records)
    report.update(metrics={k:measures(r) for k,r in records.items()},queries=len(test[0]),ranks=sha(directory/'ranks.npz'),**extra)
    print(report,flush=True)
    write(final,report)

if __name__=='__main__':
    ds=sys.argv[1]
    m,lr,*_=PARAMS[ds]
    name=sys.argv[2] if len(sys.argv)>2 else f'RPG-openai-{m}-full'
    fit(ds,name,lr,.03)
