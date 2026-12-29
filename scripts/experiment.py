"""Full-catalog runner for ReChorus. Use exactly one positive per prefix."""

import argparse
import json
import math
from pathlib import Path
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ReChorus/src"))
from helpers.BaseRunner import BaseRunner
from helpers.SeqReader import SeqReader
from models.sequential.GRU4Rec import GRU4Rec, GRU4RecBase
from models.sequential.SASRec import SASRec, SASRecBase
from utils import utils

MODELS = {"GRU4Rec": GRU4Rec, "SASRec": SASRec}
BASES = {"GRU4Rec": GRU4RecBase, "SASRec": SASRecBase}
PHASES = ("train", "dev", "test")


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=[*MODELS, "RPG"], required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument(
        "--packed", action="store_true", help="Group RPG training prefixes as in the paper code"
    )
    p.add_argument("--inner", type=int, default=0)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--digits", type=int, default=16)
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--history", type=int, default=50)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--warmup", type=int, default=0, help="Warmup in steps. Zero uses one epoch.")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--lr", type=float)
    p.add_argument("--out", default="results")
    p.add_argument("--evaluate-only", action="store_true")
    p.add_argument("--gpu", default="0")
    p.add_argument("--shuffle-codes", action="store_true")
    return p.parse_args()


def build_args(cfg):
    if cfg.model == "RPG":
        from models.sequential.RPG import RPG

        MODELS["RPG"] = RPG
    cls = MODELS[cfg.model]
    p = argparse.ArgumentParser()
    for setup in (SeqReader.parse_data_args, BaseRunner.parse_runner_args, cls.parse_model_args):
        p = setup(p)
    a = p.parse_args([])
    a.path, a.dataset = str(ROOT / "ReChorus/data"), cfg.dataset
    a.device = torch.device("cuda" if cfg.gpu and torch.cuda.is_available() else "cpu")
    a.buffer, a.emb_size, a.hidden_size, a.history_max = 0, cfg.dim, cfg.dim, cfg.history
    a.dropout, a.num_layers, a.num_heads = getattr(cfg, "dropout", 0.2), 2, 4
    a.inner_size = getattr(cfg, "inner", 0)
    a.digits, a.temperature = cfg.digits, cfg.temperature
    a.train, a.batch_size, a.eval_batch_size = 1, cfg.batch, 512
    a.lr, a.optimizer = cfg.lr or (0.001 if cfg.model == "RPG" else 0.003), "AdamW"
    a.warmup = getattr(cfg, "warmup", 0)
    a.epoch, a.early_stop, a.main_metric = cfg.epochs, cfg.patience, "NDCG@10"
    a.topk, a.metric = "5,10", "HR,NDCG"
    tag = (
        (f"RPG{a.digits}" + ("shuffle" if cfg.shuffle_codes else ""))
        if cfg.model == "RPG"
        else cfg.model
    )
    folder = ROOT / cfg.out / a.dataset / tag / str(cfg.seed)
    folder.mkdir(exist_ok=True, parents=True)
    a.log_file, a.model_path = str(folder / "train.csv"), str(folder / "best.pt")
    return cls, a, folder


def make_split(dataset, limit, device):
    """Vectorize SequentialModel.Dataset._get_feed_dict with identical right padding."""
    d, corpus = dataset.data, dataset.corpus
    n = len(dataset)
    uid = np.asarray(d["user_id"], dtype=np.int64)
    pos = np.asarray(d["position"], dtype=np.int64)
    target = np.asarray(d["item_id"], dtype=np.int64)
    prefix = [0] * limit
    offset = np.zeros(corpus.n_users, dtype=np.int64)
    for user, events in corpus.user_his.items():
        offset[user] = len(prefix)
        prefix.extend(i for i, _ in events)
    prefix = np.asarray(prefix)
    end = offset[uid] + pos
    assert (prefix[end] == target).all()
    lengths = np.minimum(pos, limit)
    history = np.zeros((n, limit), dtype=np.int64)
    for j in range(limit):
        valid = lengths > j
        history[valid, j] = prefix[end[valid] - lengths[valid] + j]
    fields = {
        "history_items": history,
        "lengths": lengths,
        "target": target,
        "user_id": uid,
        "position": pos,
    }
    if dataset.phase != "train":
        fields["neg"] = np.asarray(d["neg_items"], dtype=np.int64)
        assert fields["neg"].shape == (n, 99)
        assert not np.any(fields["neg"] == target[:, None])
    return {k: torch.as_tensor(v, device=device) for k, v in fields.items()}


def pack_prefixes(split):
    """Compute targets 1..L together; subsequent targets use one sliding window each."""
    x, pos, uid = split["history_items"], split["position"], split["user_id"]
    limit = x.size(1)
    last_row = torch.ones_like(pos, dtype=torch.bool)
    last_row[:-1] = uid[:-1] != uid[1:]
    keep = last_row | (pos >= limit)
    hist = x[keep]
    length = split["lengths"][keep]
    targets = torch.zeros_like(hist)
    targets[:, :-1] = hist[:, 1:]
    targets[pos[keep] > limit] = 0
    targets.scatter_(1, (length - 1)[:, None], split["target"][keep, None])
    assert (targets != 0).sum() == len(pos)
    return {"history_items": hist, "lengths": length, "packed": targets}


def batches(split, batch_size, shuffle=False):
    n = len(split["lengths"])
    ix = (
        torch.randperm(n, device=split["lengths"].device)
        if shuffle
        else torch.arange(n, device=split["lengths"].device)
    )
    for idx in ix.split(batch_size):
        batch = {k: v.index_select(0, idx) for k, v in split.items()}
        batch["batch_size"] = len(idx)
        yield batch


def baseline_scores(model, batch):
    # Use the upstream encoders verbatim. A single dummy candidate exposes
    # the shared user vector without allocating [batch, catalog, dim].
    feed = dict(batch, item_id=torch.ones_like(batch["lengths"][:, None]))
    state = BASES[type(model).__name__].forward(model, feed)["u_v"][:, 0]
    return F.linear(state, model.i_embeddings.weight[1:])


def metrics(rank):
    return {
        f"{m}@{k}": float(np.mean((rank <= k) / (np.log2(rank + 1) if m == "NDCG" else 1.0)))
        for k in (5, 10)
        for m in ("HR", "NDCG")
    }


class CatalogRunner(BaseRunner):
    def __init__(self, args):
        super().__init__(args)
        self.warmup_steps = args.warmup

    def fit_catalog(self, model, train, epoch):
        model.train()
        total = torch.zeros((), device=model.device)
        n = len(train["lengths"])
        for i, b in enumerate(batches(train, self.batch_size, True)):
            t = epoch - 1 + i / math.ceil(n / self.batch_size)
            mult = (
                min(1.0, t + 0.05)
                if t < 1
                else 0.5 * (1 + math.cos(math.pi * (t - 1) / max(1, self.epoch - 1)))
            )
            if self.warmup_steps:
                nbatches = math.ceil(n / self.batch_size)
                step = (epoch - 1) * nbatches + i
                w = self.warmup_steps
                mult = (
                    step / w
                    if step < w
                    else 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, self.epoch * nbatches - w)))
                )
            for group in model.optimizer.param_groups:
                group["lr"] = self.learning_rate * mult
            model.optimizer.zero_grad(set_to_none=True)
            if "packed" in b:
                positions = b["packed"].nonzero(as_tuple=True)
                loss = model.mtp_loss(model.token_logits(b, positions), b["packed"][positions])
            elif hasattr(model, "token_logits"):
                loss = model.mtp_loss(model.token_logits(b), b["target"])
            else:
                loss = F.cross_entropy(baseline_scores(model, b), b["target"] - 1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            model.optimizer.step()
            total += loss.detach() * b["batch_size"]
        if not torch.isfinite(total):
            raise ValueError("Non-finite loss")
        return total.item() / n

    @torch.inference_mode()
    def rank(self, model, split, sampled=False):
        model.eval()
        ranks, candidates = [], []
        for b in batches(split, self.eval_batch_size):
            if hasattr(model, "token_logits"):
                scores = model.catalog_scores(model.token_logits(b))
            else:
                scores = baseline_scores(model, b)
            pos = scores.gather(1, b["target"][:, None] - 1)
            ranks.append((scores >= pos).sum(dim=1))
            if sampled:
                candidates.append(torch.cat([pos, scores.gather(1, b["neg"] - 1)], 1))
        rank = torch.cat(ranks).cpu().numpy()
        assert rank.min() >= 1
        summary = {"full": metrics(rank)}
        if sampled:
            pred = torch.cat(candidates).cpu().numpy()
            summary["sampled"] = self.evaluate_method(pred, self.topk, self.metrics)
            ranks99 = (pred >= pred[:, 0:1]).sum(1)
            assert metrics(ranks99) == summary["sampled"]
            return summary, rank, ranks99
        return summary["full"]

    def run(self, model, data, folder, evaluate_only):
        best_epoch, best = 0, -1.0
        if not evaluate_only:
            model.optimizer = self._build_optimizer(model)
            with (folder / "train.csv").open("w") as log:
                print("epoch,train_loss,dev_HR10,dev_NDCG10,seconds", file=log)
                for epoch in range(1, self.epoch + 1):
                    start = time.perf_counter()
                    loss = self.fit_catalog(model, data["train"], epoch)
                    dev = self.rank(model, data["dev"])
                    elapsed = time.perf_counter() - start
                    print(
                        epoch,
                        loss,
                        dev["HR@10"],
                        dev[self.main_metric],
                        elapsed,
                        sep=",",
                        file=log,
                        flush=True,
                    )
                    print(
                        f"{epoch:02} loss={loss:.5f} dev={dev[self.main_metric]:.6f} {elapsed:.2f}s",
                        flush=True,
                    )
                    if dev[self.main_metric] > best:
                        best, best_epoch = dev[self.main_metric], epoch
                        model.save_model()
                    if epoch - best_epoch >= self.early_stop:
                        break
        else:
            history = np.loadtxt(folder / "train.csv", delimiter=",", skiprows=1, ndmin=2)
            best_epoch = int(history[history[:, 3].argmax(), 0])
        model.load_state_dict(
            torch.load(folder / "best.pt", map_location=model.device, weights_only=True)
        )
        dev = self.rank(model, data["dev"])
        summary, rank, rank99 = self.rank(model, data["test"], True)
        test = data["test"]
        np.savez_compressed(
            folder / "ranks.npz",
            full=rank,
            sampled=rank99,
            **{k: test[k].cpu().numpy() for k in ["user_id", "position", "target"]},
        )
        return dict(best_epoch=best_epoch, dev=dev, test=summary)


def setup(cfg):
    os.environ["CUDA_VISIBLE_DEVICES"] = cfg.gpu
    utils.init_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    cls, a, folder = build_args(cfg)
    corpus = SeqReader(a)
    model = cls(a, corpus).to(a.device)
    if cfg.shuffle_codes:
        # A fixed catalog permutation preserves collisions and marginal token frequencies.
        perm = np.random.default_rng(2024).permutation(model.item_num - 1) + 1
        model.codes[1:] = model.codes[perm].clone()
    splits = {s: make_split(cls.Dataset(model, corpus, s), a.history_max, a.device) for s in PHASES}
    return model, a, folder, splits, corpus


if __name__ == "__main__":
    cfg = arguments()
    model, a, folder, data, corpus = setup(cfg)
    print(folder, a.device, model.count_variables(), flush=True)
    stats = {
        s: dict(
            rows=len(corpus.data_df[s]),
            examples=len(data[s]["target"]),
            users=corpus.data_df[s].user_id.nunique(),
        )
        for s in PHASES
    }
    stats.update(items=int(corpus.n_items - 1), users=int(corpus.n_users - 1))
    if cfg.packed:
        if cfg.model != "RPG":
            raise ValueError("Packed training requires RPG")
        data["train"] = pack_prefixes(data["train"])
        stats["packed_windows"] = len(data["train"]["lengths"])
    result = CatalogRunner(a).run(model, data, folder, cfg.evaluate_only)
    result.update(
        stats=stats,
        parameters=model.count_variables(),
        config=vars(cfg),
        learning_rate=a.lr,
        device=torch.cuda.get_device_name() if a.device.type == "cuda" else "cpu",
    )
    print(json.dumps(result, indent=2))
    (folder / "metrics.json").write_text(json.dumps(result, indent=2))
