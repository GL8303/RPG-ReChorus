"""Packed evaluation of the authors' RPG. Uses unchanged GPT-2 and projection parameters."""
import torch, triton
import triton.language as tl
from torch.nn import functional as F
from paper_rpg import PaperRPG

@triton.jit
def _catalog(scores,codes,out,N:tl.constexpr,M:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0)
    i=tl.program_id(1)*B+tl.arange(0,B)
    j=tl.arange(0,M)
    ix=tl.load(codes+i[:,None]*M+j[None,:],i[:,None]<N,0).to(tl.int32)
    vals=tl.load(scores+row*(M*256)+j[None,:]*256+ix)
    tl.store(out+row*N+i,tl.sum(vals,1)/M,i<N)

def catalog(lp,codes):
    n,m=codes.shape
    assert codes.is_contiguous() and lp.is_contiguous()
    out=lp.new_empty((len(lp),n))
    b=max(32,1024//m)
    _catalog[(len(lp),triton.cdiv(n,b))](lp,codes,out,n,m,b)
    return out

class PackedRPG(PaperRPG):
    def logits(self,x,sel):
        # Pack only valid rows for the linear layers. Causal attention cannot
        # attend to right padding. Position IDs are still local to each row.
        b,t=x.shape
        idx=torch.where(x.flatten()!=0)[0]
        pooled=F.embedding_bag(self.codes[x.flatten()[idx]]+self.offset,self.tokens.flatten(0,1),mode='mean')
        g=self.gpt2
        h=g.drop(pooled+g.wpe(idx%t))
        for layer in g.h:
            z=layer.attn.c_attn(layer.ln_1(h))
            z=z.new_zeros((b*t,z.size(1))).index_copy_(0,idx,z)
            q,k,v=z.view(b,t,3,4,self.d//4).permute(2,0,3,1,4).unbind(0)
            ctx=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=.5 if self.training else 0.)
            ctx=ctx.transpose(1,2).reshape(b*t,-1).index_select(0,idx)
            h=h+layer.attn.c_proj(ctx)
            h=h+layer.mlp(layer.ln_2(h))
        pos=torch.searchsorted(idx,sel[0]*t+sel[1])
        h=g.ln_f(h.index_select(0,pos))
        if self.head=='none':
            states=h[:,None].expand(-1,self.m,-1)
        else:
            z=F.linear(h,self.head_w.flatten(0,1),self.head_b.flatten()).view(len(h),-1,self.d)
            states=(h[:,None,:]+F.silu(z)).expand(-1,self.m,-1)
        states=F.normalize(states,dim=-1)
        return torch.bmm(states.transpose(0,1),F.normalize(self.tokens,dim=-1).transpose(1,2)).transpose(0,1)/self.tau
    def full_ids(self,lp):
        return catalog(lp.contiguous(),self.codes[1:].byte()).topk(10,1).indices+1
