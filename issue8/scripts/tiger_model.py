"""TIGER reimplementation. T5 encoder, autoregressive decoder with shared encoder KV across beams."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common import folder
from transformers import T5Config,T5ForConditionalGeneration

class Tiger(nn.Module):
    def __init__(self,ds,src,m,version='v2'):
        super().__init__()
        assert version in ('v2','20k')
        ids=np.load(folder(ds)/f'tiger_{version}_{src}_{m}.npy')
        assert ids.dtype==np.uint8 and ids.shape[1]==m
        assert len(np.unique(ids[1:],axis=0))==len(ids)-1
        codes=torch.from_numpy(ids.astype('int64'))+torch.arange(m)*256+1
        codes[0]=0
        self.register_buffer('codes',codes)
        self.m=m
        config=T5Config(vocab_size=256*m+2001,d_model=128,d_kv=64,d_ff=1024,num_layers=4,num_decoder_layers=4,num_heads=6,dropout_rate=.1,feed_forward_proj='relu',decoder_start_token_id=0,pad_token_id=0,eos_token_id=None,use_cache=False)
        self.t5=T5ForConditionalGeneration(config)
    def inputs(self,x,u):
        uid=1+self.m*256+(u*2654435761)%2000
        return torch.cat([uid[:,None],self.codes[x].flatten(1)],1)
    def loss(self,x,u,y):
        ids=self.inputs(x,u)
        return self.t5(input_ids=ids,attention_mask=ids.ne(0),labels=self.codes[y],use_cache=False).loss
    def encode(self,x,u):
        ids=self.inputs(x,u)
        mask=ids.ne(0)
        out=self.t5.encoder(input_ids=ids,attention_mask=mask,return_dict=True).last_hidden_state
        return out,mask
    def prepare(self,enc,mask):
        batch=enc.shape[0]
        bias=self.t5.decoder.block[0].layer[0].SelfAttention.compute_bias(self.m,self.m)
        cross=[]
        for layer in self.t5.decoder.block:
            a=layer.layer[1].EncDecAttention
            cross.append([p(enc).reshape(batch,-1,6,64).transpose(1,2) for p in (a.k,a.v)])
        mask=torch.zeros_like(mask,dtype=enc.dtype).masked_fill_(~mask,-torch.inf)[:,None,None,:]
        return cross,mask,bias
    def advance(self,tok,cache,prepared,j):
        cross,mask,bias=prepared
        b,w=tok.shape
        h=self.t5.shared(tok)
        kv=[]
        for i,layer in enumerate(self.t5.decoder.block):
            sa,ca,ff=layer.layer
            z=sa.layer_norm(h)
            a=sa.SelfAttention
            q,k,v=[p(z).reshape(b*w,6,1,64) for p in (a.q,a.k,a.v)]
            if j:
                k=torch.cat([cache[i][0],k],2)
                v=torch.cat([cache[i][1],v],2)
            kv.append((k,v))
            z=F.scaled_dot_product_attention(q,k,v,attn_mask=bias[:,:,j:j+1,:j+1],scale=1.)
            h=h+a.o(z.view(b,w,384))
            a=ca.EncDecAttention
            q=a.q(ca.layer_norm(h)).view(b,w,6,64).transpose(1,2)
            z=F.scaled_dot_product_attention(q,*cross[i],attn_mask=mask,scale=1.)
            h=ff(h+a.o(z.transpose(1,2).reshape(b,w,384)))
        z=self.t5.decoder.final_layer_norm(h)*(128**-.5)
        return self.t5.lm_head(z).float(),kv
    def beam(self,x,u,width=10):
        b=len(x)
        prepared=self.prepare(*self.encode(x,u))
        seq=x.new_empty((b,1,0))
        tok=x.new_zeros((b,1))
        prev=torch.zeros((b,1),device=x.device)
        cache=[]
        for j in range(self.m):
            logits,kv=self.advance(tok,cache,prepared,j)
            step=logits.log_softmax(-1)[:,:,j*256+1:j*256+257]
            prev,pair=(prev[:,:,None]+step).flatten(1).topk(width,1)
            parent=pair//256
            tok=pair%256+j*256+1
            seq=torch.cat([seq.gather(1,parent[:,:,None].expand(-1,-1,j)),tok[:,:,None]],2)
            if j+1<self.m:
                order=(parent+torch.arange(b,device=x.device)[:,None]*len(step[0])).flatten()
                cache=[(k.index_select(0,order),v.index_select(0,order)) for k,v in kv]
        return seq
    def rank(self,x,u,y):
        hit=(self.beam(x,u)==self.codes[y][:,None,:]).all(2)
        return torch.where(hit.any(1),hit.int().argmax(1)+1,11)

def blocks(data,m,train=False):
    x,y,l,u=data
    if train:
        # Shuffle in pools, keeping similarly sized histories together within batches.
        idx=torch.randperm(len(x),device=x.device)
        order=[]
        for pool in idx.split(4096):
            order.extend(pool[l[pool].argsort(stable=True)].split(256))
        batches=[order[i] for i in torch.randperm(len(order)).tolist()]
    else:batches=l.argsort(stable=True).split(256)
    maxima=torch.stack([l.index_select(0,i).max() for i in batches]).tolist()
    for idx,length in zip(batches,maxima):
        t=length*m+1
        limit=min(256,max(1,(1800000 if train else 3500000)//(t*t)))
        yield idx,length,limit

@torch.inference_mode()
def test_model(net,data):
    net.eval()
    x,y,l,u=data
    out=torch.zeros_like(y)
    for idx,length,limit in blocks(data,net.m):
        for row in idx.split(limit):
            out[row]=net.rank(x[row,:length],u[row],y[row])
    return out.cpu().numpy()

if __name__=='__main__':
    import sys
    from train import dataset
    ds=sys.argv[1]
    torch.manual_seed(2024)
    net=Tiger(ds,'t5',4).cuda()
    x,y,l,u=[v[:16] for v in dataset(ds,'train','cuda')]
    loss=net.loss(x,u,y)
    loss.backward()
    assert loss.isfinite()
    print('params',sum(p.numel() for p in net.parameters()),'loss',float(loss))
    net.eval()
    with torch.no_grad():
        enc,mask=net.encode(x,u)
        prepared=net.prepare(enc,mask)
        target=net.codes[y]
        start=x.new_zeros((len(y),1))
        dec=torch.cat([start,target[:,:-1]],1)
        ref=net.t5(input_ids=net.inputs(x,u),attention_mask=mask,decoder_input_ids=dec).logits
        cache=[]
        for j in range(net.m):
            pred,cache=net.advance(dec[:,j:j+1],cache,prepared,j)
            print(j,(pred-ref[:,j:j+1]).abs().max().item())
            torch.testing.assert_close(pred,ref[:,j:j+1],rtol=1e-4,atol=1e-5)
        assert net.beam(x,u).shape==(len(x),10,4)
        print('TIGER tests passed')
