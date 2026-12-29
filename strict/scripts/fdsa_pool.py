"""Pool the class feature exactly as RecBole. Group repeated indices in backward."""
import torch

class CategoryMean(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, ids):
        keep=ids.ne(0).float()
        norm=keep.sum(-1,keepdim=True)+1e-8
        ctx.save_for_backward(ids,norm)
        ctx.n=len(weight)
        return (weight[ids]*keep[...,None]).sum(-2)/norm

    @staticmethod
    def backward(ctx, grad):
        ids,norm=ctx.saved_tensors
        counts=grad.new_zeros((*ids.shape[:-1],ctx.n))
        counts.scatter_add_(-1,ids,torch.ones_like(ids,dtype=grad.dtype))
        counts[...,0]=0
        # Replace many contested atomic adds with a grouped FP32 reduction.
        prev=torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32=False
            out=counts.flatten(0,-2).T@(grad/norm).flatten(0,-2)
        finally:
            torch.backends.cuda.matmul.allow_tf32=prev
        return out,None

def grouped_features(self,token_seq_fields,type):
    assert len(token_seq_fields)==1 and self.pooling_mode=='mean'
    weight=self.token_seq_embedding_table[type][0].weight
    return CategoryMean.apply(weight,token_seq_fields[0]).unsqueeze(-2)
