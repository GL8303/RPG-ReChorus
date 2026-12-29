"""Author-initialized RPG in ReChorus with batched projection and blocked decoding."""
import json
from types import SimpleNamespace
from common import REPO, PARAMS, folder, sha, upstream
import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F
from models.sequential.RPG import RPG
from models.BaseModel import SequentialModel

def official(cfg,codes):
    from transformers import GPT2Config, GPT2Model
    class Base(nn.Module):
        def __init__(self,config,dataset,tokenizer):
            super().__init__()
            self.config,self.dataset,self.tokenizer=config,dataset,tokenizer
    M=codes.shape[1]
    tokens=(codes[1:].astype(np.int64)+np.arange(M)*256+1).tolist()
    tok=SimpleNamespace(vocab_size=M*256+2,n_digit=M,codebook_size=256,max_token_seq_len=50,eos_token=M*256+1,ignored_label=-100,item2tokens=dict(enumerate(tokens,1)))
    data=SimpleNamespace(n_items=len(codes),item2id=range(len(codes)))
    mod=upstream('models/RPG/model',['ResBlock','RPG'],torch=torch,nn=nn,F=F,AbstractModel=Base,AbstractDataset=object,AbstractTokenizer=object,GPT2Config=GPT2Config,GPT2Model=GPT2Model)
    return mod.RPG(cfg,data,tok)

class PaperRPG(RPG):
    packed=True
    cosine=True
    def __init__(self,name,ds,device,corpus,args):
        SequentialModel.__init__(self,args,corpus)
        _,enc,digits,head=name.split('-')
        self.ds,self.enc,self.m,self.head=ds,enc,int(digits),head
        assert head in ('full','none','shared')
        self.k,self.d,self.tau=256,448,.03
        _,_,self.width,self.degree,self.steps=PARAMS[ds]
        file=folder(ds)/f'{enc}_{self.m}.npy'
        ids=np.load(file)
        assert ids.shape==(corpus.n_items,self.m) and ids.dtype==np.uint8
        self.register_buffer('codes',torch.as_tensor(ids,dtype=torch.long))
        self.register_buffer('offset',torch.arange(self.m)*self.k)
        cfg=yaml.safe_load((REPO/'genrec/models/RPG/config.yaml').read_text())
        cfg['layer_norm_epsilon']=float(cfg['layer_norm_epsilon'])
        cfg.update(device='cpu',temperature=self.tau,n_codebook=self.m,num_beams=self.width,n_edges=self.degree,propagation_steps=self.steps)
        init=official(cfg,ids)
        self.gpt2=init.gpt2
        self.gpt2.config.use_cache=False
        if self.head!='none':
            heads=init.pred_heads if self.head=='full' else init.pred_heads[:1]
            self.head_w=nn.Parameter(torch.stack([a.linear.weight for a in heads]))
            self.head_b=nn.Parameter(torch.stack([a.linear.bias for a in heads]))
        self.settings=dict(encoder=enc,digits=self.m,heads=head,code_hash=sha(file),temperature=.03,k=self.degree,q=self.steps,b=self.width)
    @property
    def tokens(self):
        return self.gpt2.wte.weight[1:-1].view(self.m,self.k,self.d)
    def logits(self,x,sel):
        # Mean token embedding at each history position. Only the last hidden state
        # for each active label is projected. Right-hand padding cannot affect it.
        pool=F.embedding_bag((self.codes[x.flatten()]+self.offset).reshape(-1,self.m),self.tokens.flatten(0,1),mode='mean')
        h=self.gpt2(inputs_embeds=pool.view(*x.shape,self.d),use_cache=False).last_hidden_state[sel]
        if self.head=='none':
            states=h[:,None].expand(-1,self.m,-1)
        else:
            g=F.linear(h,self.head_w.flatten(0,1),self.head_b.flatten()).view(len(h),-1,self.d)
            states=(h[:,None,:]+F.silu(g)).expand(-1,self.m,-1)
        states=F.normalize(states,dim=-1)
        return torch.bmm(states.transpose(0,1),F.normalize(self.tokens,dim=-1).transpose(1,2)).transpose(0,1)/self.tau
    def train_loss(self,x,y,l,u):
        sel=(y>0).nonzero(as_tuple=True)
        return self.mtp_loss(self.logits(x,sel),y[sel])
    def prob(self,x,l):
        return self.logits(x,(torch.arange(len(x),device=x.device),l-1)).log_softmax(-1).flatten(1)
    def full_ids(self,lp):
        items=self.codes[1:]+self.offset
        if self.ds=='CDs':
            from fused_lookup import catalog
            scores=catalog(lp,items)
        else:
            scores=lp.index_select(1,items.flatten()).view(len(lp),len(items),self.m).mean(-1)
        return scores.topk(10,1).indices+1
    def top10(self,x,l,u):
        return self.full_ids(self.prob(x,l))
