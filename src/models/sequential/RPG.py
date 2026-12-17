"""Parallel semantic ID prediction (Hou et al., KDD 2025) in ReChorus."""
import torch
from torch import nn
import torch.nn.functional as F

from models.BaseModel import SequentialModel


class CausalBlock(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3*d)
        self.project = nn.Linear(d, d)
        self.ffn = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2*d),
                                 nn.GELU(approximate='tanh'), nn.Linear(2*d, d))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b,t,3,self.heads,-1).permute(2,0,3,1,4)
        h = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.project(h.transpose(1,2).reshape(b,t,d))
        return x + self.ffn(x)


class RPG(SequentialModel):
    reader = 'SeqReader'
    runner = 'BaseRunner'

    def __init__(self, args, corpus, codes=None):
        super().__init__(args, corpus)
        if codes is None:
            import numpy as np
            codes = torch.tensor(np.load(args.codes), dtype=torch.long)
        assert codes.size(0) == self.item_num and 0 <= codes.min() and codes.max() < 256
        d, m = args.emb_size, codes.size(1)
        self.temperature = getattr(args, 'temperature', .07)
        self.register_buffer('codes', codes)
        self.register_buffer('offset', torch.arange(m)*256)
        self.tokens = nn.Parameter(torch.randn(m,256,d)*.02)
        self.position = nn.Embedding(args.history_max, d)
        nn.init.normal_(self.position.weight, std=.02)
        self.drop = nn.Dropout(self.dropout)
        self.backbone = nn.Sequential(*[CausalBlock(d, args.num_heads)
                                        for _ in range(args.num_layers)], nn.LayerNorm(d))
        self.W = nn.Parameter(torch.zeros(m,d,d))
        self.bias = nn.Parameter(torch.zeros(m,1,d))

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--codes', required=True)
        parser.add_argument('--temperature', type=float, default=.07)
        parser.add_argument('--emb_size', type=int, default=32)
        parser.add_argument('--num_heads', type=int, default=2)
        parser.add_argument('--num_layers', type=int, default=1)
        return SequentialModel.parse_model_args(parser)

    def logits(self, feed):
        hist, length = feed['history_items'], feed['lengths']
        # Each row of the bag is one item. The zero ID is right padding.
        indices = (self.codes[hist]+self.offset).flatten(0,1)
        x = F.embedding_bag(indices, self.tokens.flatten(0,1), mode='mean')
        x = x.view(*hist.shape,-1).masked_fill((hist == 0).unsqueeze(-1), 0)
        x = self.drop(x + self.position.weight[:hist.size(1)])
        h = self.backbone(x)[torch.arange(len(x), device=x.device), length-1]
        # M independent residual heads; one shared encoder forward.
        z = h + F.silu(torch.matmul(h, self.W) + self.bias)
        return torch.bmm(F.normalize(z, dim=-1),
                         F.normalize(self.tokens, dim=-1).transpose(1,2)) / self.temperature

    def cache_scores(self, feed):
        return self.logits(feed).log_softmax(-1).transpose(0,1).flatten(1)

    def score(self, cache, items):
        idx = (self.codes[items] + self.offset)
        return cache.gather(1, idx.flatten(1)).view_as(idx).mean(-1)

    def forward(self, feed_dict):
        items = feed_dict['item_id']
        if self.training:
            labels = self.codes[items[:,0]].T.reshape(-1)
            return {'mtp': F.cross_entropy(self.logits(feed_dict).flatten(0,1), labels)}
        return {'prediction': self.score(self.cache_scores(feed_dict), items)}

    def loss(self, out_dict):
        return out_dict['mtp']
