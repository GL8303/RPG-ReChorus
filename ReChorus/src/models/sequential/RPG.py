"""RPG (Hou et al., KDD 2025) for ReChorus sequential Top-K recommendation.

Equations 1-3 and Section 2.3 of arXiv:2506.05781. The offline tokenizer
writes one row per item; 0 is padding. No learned item-ID embedding.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models.BaseModel import SequentialModel


class CausalBlock(nn.Module):
    """Pre-normalized GPT-2 block. All histories use right padding."""

    def __init__(self, d, heads, inner, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm1 = nn.LayerNorm(d, eps=1e-12)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d, eps=1e-12)
        self.mlp = nn.Sequential(nn.Linear(d, inner), nn.GELU(approximate="tanh"), nn.Linear(inner, d))

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        context = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        x = x + self.out(context.transpose(1, 2).reshape(b, n, d))
        return x + self.mlp(self.norm2(x))


class RPG(SequentialModel):
    reader, runner = "SeqReader", "BaseRunner"
    extra_log_args = ["digits", "emb_size", "temperature"]

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument("--digits", type=int, default=16)
        parser.add_argument("--emb_size", type=int, default=128)
        parser.add_argument("--num_layers", type=int, default=2)
        parser.add_argument("--num_heads", type=int, default=4)
        parser.add_argument("--inner_size", type=int, default=0, help="0 uses 2 times emb_size")
        parser.add_argument("--temperature", type=float, default=0.05)
        parser = SequentialModel.parse_model_args(parser)
        parser.set_defaults(history_max=50, dropout=0.2, num_neg=0)
        return parser

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        m, k, d = args.digits, 256, args.emb_size
        if args.temperature <= 0 or d % args.num_heads or self.history_max <= 0:
            raise ValueError("Invalid temperature, dimension/heads or history_max")
        sid = np.load(Path(args.path) / args.dataset / f"sid_{m}.npy")
        if sid.shape != (self.item_num, m) or sid.dtype != np.uint8:
            raise ValueError("Invalid SID array for this catalog")
        self.register_buffer("codes", torch.as_tensor(sid, dtype=torch.long))
        self.register_buffer("offset", torch.arange(m) * k)
        self.m, self.k, self.d, self.tau = m, k, d, args.temperature
        self.tokens = nn.Parameter(torch.empty(m, k, d))
        self.positions = nn.Embedding(self.history_max, d)
        self.drop = nn.Dropout(args.dropout)
        self.encoder = nn.Sequential(
            *[
                CausalBlock(d, args.num_heads, args.inner_size or 2 * d, args.dropout)
                for _ in range(args.num_layers)
            ],
            nn.LayerNorm(d, eps=1e-12),
        )
        self.head_w = nn.Parameter(torch.zeros(m, d, d))
        self.head_b = nn.Parameter(torch.zeros(m, d))
        for layer in self.modules():
            if isinstance(layer, (nn.Embedding, nn.Linear)):
                nn.init.normal_(layer.weight, std=0.02)
                if isinstance(layer, nn.Linear):
                    nn.init.zeros_(layer.bias)
        nn.init.normal_(self.tokens, std=0.02)

    def token_logits(self, feed, positions=None):
        history, lens = feed["history_items"], feed["lengths"]
        # Pool each code once per item, then look up history rows. This is
        # differentiable and avoids a [batch, length, digits, dim] allocation.
        pooled = F.embedding_bag(self.codes[1:] + self.offset, self.tokens.flatten(0, 1), mode="mean")
        x = F.embedding(history, F.pad(pooled, (0, 0, 1, 0)))
        x = self.drop(x + self.positions.weight[: history.size(1)])
        if positions is None:
            positions = torch.arange(len(lens), device=x.device), lens - 1
        h = self.encoder(x)[positions]
        # Each residual head has its own parameters. Digits do not condition on one another.
        delta = F.linear(h, self.head_w.flatten(0, 1), self.head_b.flatten()).view(-1, self.m, self.d)
        states = F.normalize(h[:, None, :] + F.silu(delta), dim=-1)
        books = F.normalize(self.tokens, dim=-1)
        return torch.bmm(states.transpose(0, 1), books.transpose(1, 2)).transpose(0, 1) / self.tau

    def mtp_loss(self, logits, target):
        return F.cross_entropy(logits.reshape(-1, self.k), self.codes[target].reshape(-1))

    def catalog_scores(self, logits):
        lp = F.log_softmax(logits, dim=-1).flatten(1)
        return lp[:, self.codes[1:] + self.offset].mean(-1)

    def candidate_scores(self, logp, items):
        # logp is [batch,m*k]; gather only the requested (valid) item rows.
        idx = self.codes[items] + self.offset
        return logp.gather(1, idx.flatten(1)).view_as(idx).mean(-1)

    def forward(self, feed_dict):
        logits = self.token_logits(feed_dict)
        pred = self.candidate_scores(logits.log_softmax(-1).flatten(1), feed_dict["item_id"])
        out = {"prediction": pred}
        if self.training:
            out["mtp"] = self.mtp_loss(logits, feed_dict["rpg_target"])
        return out

    def loss(self, out_dict):
        return out_dict["mtp"]

    class Dataset(SequentialModel.Dataset):
        def _get_feed_dict(self, index):
            feed = super()._get_feed_dict(index)
            if self.phase == "train":
                # BaseRunner shuffles candidate columns before calling forward().
                feed["rpg_target"] = self.data["item_id"][index]
            return feed

    @torch.no_grad()
    def build_graph(self, k=100, chunk=512):
        """Top-k neighbors under the mean of per-codebook cosines (including self)."""
        if not 1 <= k < self.item_num:
            raise ValueError("Invalid graph degree")
        books = F.normalize(self.tokens, dim=-1)
        table = torch.bmm(books, books.transpose(1, 2))
        codes = self.codes[1:]
        edges = [torch.zeros((1, k), device=codes.device, dtype=torch.long)]
        for start in range(0, len(codes), chunk):
            sub = codes[start : start + chunk]
            sim = self.tokens.new_zeros(len(sub), len(codes))
            for j in range(self.m):
                sim.add_(table[j].index_select(0, sub[:, j]).index_select(1, codes[:, j]))
            # Force a self-loop even if several items have identical IDs.
            sim.diagonal(offset=start).fill_(float("inf"))
            edges.append(sim.topk(k, dim=1).indices + 1)
        return torch.cat(edges)

    @torch.no_grad()
    def graph_step(self, logp, edges, beam):
        """Compute Eq. (3) only for distinct neighbors within each query."""
        neighbors = edges[beam].flatten(1).sort(1).values
        keep = torch.ones_like(neighbors, dtype=torch.bool)
        keep[:, 1:] = neighbors[:, 1:] != neighbors[:, :-1]
        row, col = keep.nonzero(as_tuple=True)
        idx = self.codes[neighbors[row, col]] + self.offset
        scores = logp.new_full(neighbors.shape, -torch.inf)
        scores[row, col] = logp[row[:, None], idx].mean(-1)
        selected = scores.topk(beam.size(1), dim=1)
        return neighbors.gather(1, selected.indices), selected.values, neighbors
