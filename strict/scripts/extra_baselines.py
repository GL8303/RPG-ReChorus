"""Table 2 adapters. Model-specific implementation choices are persisted in each config."""

import json
import sys
from types import MethodType

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import yaml

from common import BASE, folder, sha


def append_target(x, y, length):
    """Append a label and keep at most 50 items, without dropping the first item of short rows."""
    seq = F.pad(x, (0, 1)).scatter(1, length[:, None], y[:, None])
    offset = (length == x.shape[1]).long()
    ids = torch.arange(x.shape[1], device=x.device) + offset[:, None]
    return seq.gather(1, ids), (length + 1).clamp_max(x.shape[1])


class Cloze(nn.Module):
    dynamic = True

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.settings = dict(
            description="RecBole BERT4Rec，20% 随机掩码，半数批次掩盖末项，保留短序列首项",
            mask_ratio=0.2,
            ft_ratio=0.5,
        )

    def predictions(self, states):
        m = self.model
        return F.linear(states, m.item_embedding.weight[1:-1], m.output_bias[1:])

    def train_loss(self, x, y, lengths, u):
        seq, n = append_target(x, y, lengths)
        pos = torch.arange(seq.shape[1], device=x.device)[None, :]
        last = pos == n[:, None] - 1
        mask = (torch.rand(seq.shape, device=x.device) < self.model.mask_ratio) & (
            seq != 0
        )
        mask = mask & (
            mask.flip(1).int().cumsum(1).flip(1) <= self.model.mask_item_length
        )
        mask = torch.where(
            (torch.rand((), device=x.device) < 0.5) | (~mask.any(1, keepdim=True)),
            last,
            mask,
        )
        h = self.model(seq.masked_fill(mask, self.model.mask_token))
        return F.cross_entropy(self.predictions(h[mask]), seq[mask] - 1)

    def top10(self, x, lengths, u):
        seq, n = append_target(
            x, torch.full_like(lengths, self.model.mask_token), lengths
        )
        states = self.model.gather_indexes(self.model(seq), n - 1)
        return self.predictions(states).topk(10, 1).indices + 1


def pooled_features(self, token_seq_fields, type):
    # Same as RecBole mean pooling, keeping the epsilon on device for graph replay.
    assert len(token_seq_fields) == 1 and self.pooling_mode == "mean"
    ids = token_seq_fields[0]
    mask = ids.ne(0).float()
    emb = self.token_seq_embedding_table[type][0](ids)
    return (
        (emb * mask[..., None]).sum(-2) / (mask.sum(-1, keepdim=True) + 1.0e-8)
    ).unsqueeze(-2)


class Dual(nn.Module):
    def __init__(self, model, ds):
        super().__init__()
        self.model = model
        self.settings = dict(
            description="RecBole FDSA，商品 ID 与 Amazon 类别两个通道，类别内平均，CE",
            attr_hash=sha(folder(ds) / "attrs.npy"),
        )
        layer = model.feature_embed_layer
        layer.embed_token_seq_fields = MethodType(pooled_features, layer)

    def vectors(self, x, lengths, u):
        return self.model(x, lengths), self.model.item_embedding.weight[1:]


class SelfSupervised(nn.Module):
    def __init__(self, model, ds):
        super().__init__()
        self.model = model
        self.ds = ds
        self.settings = dict(
            description="RecBole S³-Rec，AAP/MIP/MAP/SP 预训练 10 轮，类别属性，因果微调",
            pretrain_epochs=10,
            pretrain_lr=0.001,
            attr_hash=sha(folder(ds) / "attrs.npy"),
        )

    def vectors(self, x, lengths, u):
        m = self.model
        h = m(x, bidirectional=False)
        return m.gather_indexes(h, lengths - 1), m.item_embedding.weight[1:-1]

    def pretrain(self, data, directory):
        from train import iter_data, dataset

        m = self.model
        dest = directory / "pretrain.pt"
        device = data[0].device
        if dest.exists():
            m.load_state_dict(torch.load(dest, map_location=device, weights_only=True))
        else:
            # Distinct training windows, with their last training item restored for SSL.
            x, y, lengths, u = dataset(self.ds, "train", device, True)
            seq, n = append_target(
                x, y.gather(1, (lengths - 1)[:, None]).flatten(), lengths
            )
            ordered = (seq, n)
            opt = torch.optim.Adam(m.parameters(), lr=self.settings["pretrain_lr"])
            attrs = m.item_feat["class"].to(device)
            feats = torch.zeros((len(attrs), m.n_features + 1), device=device).scatter_(
                1, attrs, 1.0
            )[:, 1:]
            with (directory / "pretraining.csv").open("w") as log:
                print("epoch,loss_per_window", file=log)
                for epoch in range(1, self.settings["pretrain_epochs"] + 1):
                    m.train()
                    total = torch.zeros((), device=device)
                    for s, length in iter_data(ordered, 256, True):
                        opt.zero_grad(set_to_none=True)
                        loss = m.pretrain(*self.corrupt(s, length, feats)) / len(s)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                        opt.step()
                        total += loss.detach() * len(s)
                    avg = float(total) / len(seq)
                    assert np.isfinite(avg)
                    print(f"{epoch},{avg}", file=log, flush=True)
                    print("SSL", self.ds, epoch, avg, flush=True)
            torch.save(m.state_dict(), directory / "pretrain.tmp")
            (directory / "pretrain.tmp").replace(dest)
        m.train_stage = "finetune"
        m.loss_fct = nn.CrossEntropyLoss()

    def corrupt(self, seq, n, features):
        # Vectorized equivalent of the four input tasks. All negatives use training items only.
        m = self.model
        batch, width = seq.shape
        dev = seq.device
        pos = torch.arange(width, device=dev)[None, :] - (width - n[:, None])
        original = seq.gather(1, pos.clamp_min(0)).masked_fill(pos < 0, 0)
        mask = (torch.rand(original.shape, device=dev) < m.mask_ratio) & (original != 0)
        masked = original.masked_fill(mask, m.mask_token)
        neg = torch.randint(1, m.mask_token, original.shape, device=dev)

        def collision(a):
            return (a[:, :, None] == original[:, None, :]).any(-1) & mask

        bad = collision(neg)
        while bad.any():
            neg = torch.where(bad, torch.randint_like(neg, 1, m.mask_token), neg)
            bad = collision(neg)
        neg = torch.where(mask, neg, original)
        size = 1 + (torch.rand(batch, device=dev) * (n // 2)).long()
        start = (torch.rand(batch, device=dev) * (n - size + 1)).long()
        segment = (pos >= start[:, None]) & (pos < (start + size)[:, None])
        stream = seq[seq != 0]
        neg_start = (torch.rand(batch, device=dev) * (len(stream) - size + 1)).long()
        source = (neg_start[:, None] + pos - start[:, None]).clamp(0, len(stream) - 1)
        pos_segment = original.masked_fill((pos >= 0) & ~segment, m.mask_token)
        neg_segment = torch.where(segment, stream[source], pos_segment)
        return (
            features[original],
            masked,
            original,
            neg,
            original.masked_fill(segment, m.mask_token),
            pos_segment,
            neg_segment,
        )


class VQ(nn.Module):
    dynamic = True

    def __init__(self, model, path):
        super().__init__()
        self.model = model
        self.settings = dict(
            description="作者 VQ-Rec 从头训练，text-embedding-3-large OPQ32，300 维，温度 0.07，无跨域预训练",
            code_hash=sha(path),
            pretrained=False,
        )

    def vectors(self, x, lengths, u):
        m = self.model
        # Algebraically identical to model.forward and calculate_item_emb, without
        # materializing an (item_count,32,300) intermediate on every update.
        books = F.embedding_bag(m.pq_codes[1:], m.pq_code_embedding.weight, mode="mean")
        table = torch.cat([m.pq_code_embedding.weight[:1].detach(), books])
        pos = torch.arange(x.shape[1], device=x.device).expand_as(x)
        h = m.dropout(m.LayerNorm(table[x] + m.position_embedding(pos)))
        h = m.trm_encoder(h, m.get_attention_mask(x), output_all_encoded_layers=True)[
            -1
        ]
        h = m.gather_indexes(h, lengths - 1)
        return F.normalize(h, dim=1) / m.temperature, F.normalize(books, dim=1)


class JPQ(nn.Module):
    def __init__(self, args, corpus, ds):
        super().__init__()
        from models.sequential.SASRec import SASRec

        self.model = SASRec(args, corpus)
        del self.model.i_embeddings
        path = folder(ds) / "jpq_8.npy"
        ids = torch.as_tensor(np.load(path), dtype=torch.long)
        self.register_buffer("ids", ids[1:] + torch.arange(8) * 256)
        self.register_buffer(
            "causal", torch.ones(1, 1, 50, 50, dtype=torch.bool).tril()
        )
        self.centroids = nn.Parameter(torch.empty(8 * 256, 8).uniform_(-0.05, 0.05))
        self.settings = dict(
            description="RecJPQ 原 SVD 分配，8 个 8 维子码本拼接，ReChorus SASRec 骨干，全库 CE",
            code_hash=sha(path),
        )

    def vectors(self, x, lengths, u):
        m = self.model
        books = self.centroids[self.ids].flatten(1)
        h = F.pad(books, (0, 0, 1, 0))[x] + m.p_embeddings(
            (lengths[:, None] - torch.arange(x.shape[1], device=x.device)).clamp_min(0)
        )
        for layer in m.transformer_block:
            h = layer(h, self.causal[:, :, : x.size(1), : x.size(1)])
        return h[torch.arange(len(h), device=h.device), lengths - 1], books


class STULayer(nn.Module):
    """Dense equivalent of the SiLU + relative position variant in refs/hstu.py."""

    def __init__(self, d=128, heads=4):
        super().__init__()
        self.heads = heads
        self.uvqk = nn.Parameter(torch.empty(d, 4 * d).normal_(std=0.02))
        self.out = nn.Linear(d, d)
        nn.init.xavier_uniform_(self.out.weight)
        self.bias = nn.Parameter(torch.empty(99).normal_(std=0.02))
        p = torch.arange(50)
        self.register_buffer("relative", 49 + p[None, :] - p[:, None])

    def forward(self, x):
        b, t, d = x.shape
        u, v, q, k = F.silu(F.layer_norm(x, (d,)) @ self.uvqk).chunk(4, -1)

        def split(a):
            return a.reshape(b, t, self.heads, -1).transpose(1, 2)

        dots = split(q) @ split(k).transpose(-1, -2)
        score = F.silu(dots + self.bias[self.relative[:t, :t]]) / t
        h = (score.tril() @ split(v)).transpose(1, 2).reshape_as(x)
        return x + self.out(
            F.dropout(u * F.layer_norm(h, (d,)), p=0.2, training=self.training)
        )


class HSTU(nn.Module):
    def __init__(self, ds):
        super().__init__()
        path = folder(ds) / "openai_4.npy"
        ids = torch.as_tensor(np.load(path), dtype=torch.long)
        self.register_buffer("ids", ids[1:] + torch.arange(4) * 256)
        self.tokens = nn.Embedding(4 * 256, 128)
        self.position = nn.Embedding(50, 128)
        for a in (self.tokens, self.position):
            nn.init.normal_(a.weight, std=0.02)
        self.blocks = nn.Sequential(STULayer(), STULayer())
        self.settings = dict(
            description="HSTU 稠密实现，OPQ4 均值，位置偏置，无时间偏置，2 层 4 头，余弦 CE",
            code_hash=sha(path),
            temperature=0.07,
        )

    def vectors(self, x, lengths, u):
        books = self.tokens(self.ids).mean(1)
        v = F.pad(books, (0, 0, 1, 0))[x] + self.position(
            torch.arange(x.shape[1], device=x.device)
        )
        h = self.blocks(v)[torch.arange(len(x), device=x.device), lengths - 1]
        return F.normalize(h, dim=1) / self.settings["temperature"], F.normalize(
            books, dim=1
        )


def create(name, ds, device, corpus, args):
    if name == "RecJPQ":
        return JPQ(args, corpus, ds).to(device)
    if name == "HSTU":
        return HSTU(ds).to(device)
    from recbole.data.interaction import Interaction
    from recbole.utils import FeatureType
    from recbole.model.sequential_recommender import BERT4Rec, FDSA, S3Rec

    path = folder(ds)
    feature = Interaction(
        {"class": torch.as_tensor(np.load(path / "attrs.npy"), dtype=torch.long)}
    )
    nclass = 1 + len(json.loads((path / "attrs.json").read_text()))
    corpus.get_item_feature = lambda: feature
    corpus.item_num = corpus.n_items
    corpus.field2type = {"class": FeatureType.TOKEN_SEQ}
    corpus.num = lambda field: {
        "uid": corpus.n_users,
        "iid": corpus.n_items,
        "class": nclass,
    }[field]
    source = (
        BASE
        / "recbole_pkg/recbole/properties/model"
        / (name.replace("-", "") + ".yaml")
    )
    if name == "VQ-Rec":
        source = BASE / "refs/VQ-Rec/props/VQRec.yaml"
    cfg = yaml.safe_load(source.read_text())
    cfg.update(
        USER_ID_FIELD="uid",
        ITEM_ID_FIELD="iid",
        LIST_SUFFIX="_seq",
        ITEM_LIST_LENGTH_FIELD="length",
        NEG_PREFIX="neg_",
        MAX_ITEM_LIST_LENGTH=50,
        device=device,
    )
    cfg["layer_norm_eps"] = float(cfg["layer_norm_eps"])
    if name == "BERT4Rec":
        cfg.update(
            MASK_ITEM_SEQ="mask", POS_ITEMS="pos", NEG_ITEMS="neg", MASK_INDEX="idx"
        )
        return Cloze(BERT4Rec(cfg, corpus)).to(device)
    if name == "FDSA":
        return Dual(FDSA(cfg, corpus), ds).to(device)
    if name == "S3-Rec":
        return SelfSupervised(S3Rec(cfg, corpus), ds).to(device)
    if name == "VQ-Rec":
        sys.path.insert(0, str(BASE / "refs/VQ-Rec"))
        from vqrec import VQRec

        p = path / "openai_32.npy"
        codes = torch.tensor(np.load(p), dtype=torch.long) + 1 + 257 * torch.arange(32)
        codes[0].zero_()
        corpus.pq_codes = codes.to(device)
        return VQ(VQRec(cfg, corpus), p).to(device)
    raise ValueError(name)
