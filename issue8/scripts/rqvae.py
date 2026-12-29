"""TIGER tokenizer. See Rajput et al., NeurIPS 2023, sections 3.1 and 4."""
from common import folder,sha,write,save,PARAMS
import faiss,torch,numpy as np,sys,time,json,os,subprocess
from torch import nn
from torch.nn import functional as F
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

def mlp(dims):
    layers=[]
    for i,(a,b) in enumerate(zip(dims,dims[1:])):
        if i:layers.append(nn.ReLU())
        layer=nn.Linear(a,b)
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
        layers.append(layer)
    return nn.Sequential(*layers)

class RQVAE(nn.Module):
    def __init__(self,d,m):
        super().__init__()
        widths=[d,512,256,128,32]
        self.enc=mlp(widths)
        self.dec=mlp(widths[::-1])
        self.books=nn.Parameter(torch.zeros(m-1,256,32))
    def quantize(self,x,init=False):
        z=self.enc(x)
        residual=z
        loss=0
        quant=0
        codes=[]
        for j,book in enumerate(self.books.unbind()):
            if init:
                km=faiss.Kmeans(32,256,niter=25,seed=2024+j)
                km.train(residual.detach().numpy())
                book.data.copy_(torch.tensor(km.centroids))
            with torch.no_grad():
                ix=(book.square().sum(1)-2*residual@book.T).argmin(1)
            codes.append(ix)
            emb=F.embedding(ix,book)
            loss=loss+F.mse_loss(emb,residual.detach())+.25*F.mse_loss(residual,emb.detach())
            quant=quant+emb
            residual=residual-emb.detach()
        recon=self.dec(z+(quant-z).detach())
        return torch.stack(codes,1),F.mse_loss(recon,x),loss

@torch.no_grad()
def renew(model,train):
    # Split unused centroids using residuals from train items only.
    residual=torch.cat([model.enc(t) for t in train.split(1024)])
    for book in model.books.unbind():
        ids=torch.cat([(book.square().sum(1)-2*a@book.T).argmin(1) for a in residual.split(2048)])
        dead=(torch.bincount(ids,minlength=256)==0)
        if dead.any():
            book[dead]=residual[torch.randperm(len(train))[:int(dead.sum())]]
            ids=torch.cat([(book.square().sum(1)-2*a@book.T).argmin(1) for a in residual.split(2048)])
        residual-=book[ids]

def fit(ds,source,m,epochs=150):
    d=folder(ds)
    out=d/f'tiger_v2_{source}_{m}.npy'
    if out.exists():return
    file=d/('t5.npy' if source=='t5' else 'openai.npy')
    while not file.is_file():time.sleep(5)
    torch.manual_seed(2024)
    torch.set_num_threads(4)
    faiss.omp_set_num_threads(3)
    x=torch.from_numpy(np.load(file))
    train=x[np.load(d/'seen.npy')]
    model=RQVAE(x.shape[1],m)
    opt=torch.optim.Adagrad(model.parameters(),lr=.4,initial_accumulator_value=.1)
    history=[]
    for ep in range(epochs):
        for i,ids in enumerate(torch.randperm(len(train)).split(1024)):
            opt.zero_grad(set_to_none=True)
            codes,recon,qloss=model.quantize(train[ids],init=(ep==i==0))
            loss=recon*(x.size(1)/32)+qloss
            loss.backward()
            opt.step()
        if (ep+1)%10==0:renew(model,train)
        if ep%25==0 or ep+1==epochs:
            with torch.no_grad():
                c=torch.cat([model.quantize(t)[0] for t in x.split(1024)]).numpy()
            hist=dict(epoch=ep+1,loss=loss.item(),mse=recon.item(),usage=[len(np.unique(a)) for a in c.T],unique=len(np.unique(c,axis=0)))
            history.append(hist)
            print(ds,source,m,hist,flush=True)
    ix=Counter()
    result=np.zeros((len(c)+1,m),np.int32)
    result[1:,:-1]=c
    for j,row in enumerate(c,1):
        key=tuple(row)
        result[j,-1]=ix[key]
        ix[key]+=1
    assert result.max()<256 and len(np.unique(result[1:],axis=0))==len(c)
    torch.save(model.state_dict(),out.with_suffix('.pt'))
    write(out.with_suffix('.json'),dict(source=source,sha256=sha(file),epochs=epochs,train=len(train),renew_every=10,sizes=[x.shape[1],512,256,128,32],batch=1024,beta=.25,lr=.4,seed=2024,usage=history,max_suffix=int(result[:,-1].max())))
    save(out,result.astype(np.uint8))

if __name__=='__main__':
    if len(sys.argv)>1:fit(*sys.argv[1:3],int(sys.argv[3]))
    else:
        jobs=[(d,s,4) for s in ('t5','openai') for d in PARAMS]+[('Sports','openai',m) for m in (8,16,32)]
        def run(job):subprocess.check_call([sys.executable,'-u',__file__,*map(str,job)])
        with ThreadPoolExecutor(8) as pool:list(pool.map(run,jobs))
