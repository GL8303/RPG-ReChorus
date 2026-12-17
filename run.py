"""CPU runner for ReChorus. Cache histories once and select only on dev NDCG@10."""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'src'))
from helpers.SeqReader import SeqReader
from helpers.BaseRunner import BaseRunner
from models.sequential.GRU4Rec import GRU4Rec
from models.sequential.SASRec import SASRec

CACHE, OUT = ROOT/'cache', ROOT/'results'
H = 12
BASE = {'GRU4Rec': GRU4Rec, 'SASRec': SASRec}


def histories(corpus, phase):
    df = corpus.data_df[phase]
    keep = df[df.position > 0]
    assert len(keep) == len(df) - (corpus.n_users-1 if phase == 'train' else 0)
    lens = np.minimum(keep.position.to_numpy(), H)
    x = np.zeros((len(keep), H), np.int64)
    for idx, (u, t) in enumerate(zip(keep.user_id, keep.position)):
        x[idx, :lens[idx]] = [i for i, _ in corpus.user_his[u][max(0, t-H):t]]
    y = keep.item_id.to_numpy()[:, None]
    if phase != 'train':
        neg = np.array(keep.neg_items.tolist(), dtype=np.int64)
        assert np.all(neg != y) and neg.min() > 0
        y = np.column_stack((y, neg))
    return tuple(torch.tensor(a, dtype=torch.long) for a in (x, lens, y, keep.user_id.to_numpy()))


def load(name):
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    f = CACHE/f'{name}_{H}.pt'
    if f.exists():
        return torch.load(f, weights_only=True)
    reader = SeqReader(SimpleNamespace(dataset=name, path=str(ROOT/'data'), sep='\t'))
    parts = {p: histories(reader, p) for p in ['train','dev','test']}
    n, m = int(reader.n_users), int(reader.n_items)
    seen = torch.zeros(n, m, dtype=torch.bool)
    train = reader.data_df['train']
    seen[train.user_id.to_numpy(copy=True), train.item_id.to_numpy(copy=True)] = True
    for u, items in reader.user_his.items():
        assert [i for i, _ in items[:len(reader.train_clicked_set[u])]] == [
            i for i, _ in items if i in reader.train_clicked_set[u]]
    print(name, n-1, m-1, [tuple(p[2].shape) for p in parts.values()], flush=True)
    torch.save((parts, seen), f)
    return parts, seen


def feed(part, index, items=None):
    x, lens, y, u = part
    length = lens[index]
    return dict(history_items=x[index, :int(length.max())], lengths=length,
                item_id=y[index] if items is None else items, user_id=u[index],
                batch_size=len(length))


def negatives(seen, u, rng):
    y = torch.randint(1, seen.size(1), u.shape, generator=rng)
    invalid = seen[u, y]
    while invalid.any():
        y[invalid] = torch.randint(1, seen.size(1), (int(invalid.sum()),), generator=rng)
        invalid = seen[u, y]
    return y[:,None]


@torch.no_grad()
def evaluate(model, part):
    model.eval()
    scores = torch.cat([model(feed(part, idx))['prediction']
                        for idx in torch.arange(len(part[0])).split(512)]).numpy()
    assert np.isfinite(scores).all()
    ranks = (scores >= scores[:, :1]).sum(1)
    return BaseRunner.evaluate_method(scores, [5,10,20], ['HR','NDCG']), ranks


def build(name, dataset, seen):
    args = SimpleNamespace(device='cpu', model_path='', buffer=0, num_neg=1, dropout=.2,
                           test_all=0, history_max=H, emb_size=32, hidden_size=32,
                           num_layers=1, num_heads=2)
    corpus = SimpleNamespace(n_users=seen.size(0), n_items=seen.size(1))
    if name in BASE:
        return BASE[name](args, corpus)
    from models.sequential.RPG import RPG
    codes = torch.tensor(np.load(CACHE/f'{dataset}_{name}.npy')).long()
    return RPG(args, corpus, codes)


def experiment(dataset, name, seed, parts, seen, epochs, batch):
    tag = f'{dataset}_{name}_{seed}'
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build(name, dataset, seen)
    lr = .003
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    rng = torch.Generator().manual_seed(seed)
    nrng = torch.Generator().manual_seed(seed + 1)
    train = parts['train']
    best = -1
    log = dict(dataset=dataset, model=name, seed=seed, history=H, dimension=32,
               batch=batch, lr=lr, params=sum(p.numel() for p in model.parameters()),
               targets=len(train[0]), curve=[])
    path = CACHE/f'{tag}.pt'
    for epoch in range(1, epochs+1):
        tick = time.perf_counter()
        model.train()
        labels = train[2]
        if name in BASE:
            labels = torch.cat([labels, negatives(seen, train[3], nrng)], dim=1)
        total = 0.
        for idx in torch.randperm(len(labels), generator=rng).split(batch):
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(model(feed(train, idx, labels[idx])))
            if not torch.isfinite(loss):
                raise ArithmeticError(tag)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        metrics, _ = evaluate(model, parts['dev'])
        score = metrics['NDCG@10']
        elapsed = time.perf_counter()-tick
        log['curve'].append(dict(epoch=epoch, loss=total/len(labels), dev=metrics,
                                 seconds=round(elapsed, 3)))
        print(tag, epoch, round(total/len(labels),5), round(score,6), round(elapsed,2), flush=True)
        if score > best:
            best = score
            log['best_epoch'] = epoch
            torch.save(model.state_dict(), path)
        if epoch - log['best_epoch'] >= 3:
            break
    model.load_state_dict(torch.load(path, weights_only=True))
    log['test'], ranks = evaluate(model, parts['test'])
    np.save(CACHE/f'{tag}_ranks.npy', ranks)
    (OUT/f'{tag}.json').write_text(json.dumps(log, indent=2), encoding='utf8')
    print(tag, log['test'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', nargs='+', default=['grocery','movie'], choices=['grocery','movie'])
    p.add_argument('--models', nargs='+', default=['GRU4Rec','SASRec','RPG16','RPG4'])
    p.add_argument('--seeds', nargs='+', type=int, default=[42])
    p.add_argument('--epochs', type=int, default=8)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--threads', type=int, default=5)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    for d in a.data:
        parts, seen = load(d)
        for seed in a.seeds:
            for name in a.models:
                experiment(d, name, seed, parts, seen, a.epochs, a.batch)

