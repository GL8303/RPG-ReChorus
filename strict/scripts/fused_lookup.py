"""Blocked token-score lookup for large catalogs, without a B x N x M temporary."""
import torch
import triton
import triton.language as tl

@triton.jit
def _lookup(lp,items,out,N:tl.constexpr,M:tl.constexpr,B:tl.constexpr):
    b=tl.program_id(0)
    pos=tl.program_id(1)*B+tl.arange(0,B)
    offsets=pos[:,None]*M+tl.arange(0,M)[None,:]
    tokens=tl.load(items+offsets,mask=pos[:,None]<N,other=0).to(tl.int32)
    vals=tl.load(lp+b*M*256+tokens)
    tl.store(out+b*N+pos,tl.sum(vals,axis=1)/M,mask=pos<N)

def catalog(lp,items):
    n,m=items.shape
    assert lp.is_contiguous() and items.is_contiguous()
    out=lp.new_empty((len(lp),n))
    _lookup[(len(lp),triton.cdiv(n,64))](lp,items,out,n,m,64)
    return out
