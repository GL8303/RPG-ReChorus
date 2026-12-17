"""Compare RPG graph search and exact catalog top-10 on identical cached log probabilities."""
import argparse
import json
from time import perf_counter
import numpy as np
import torch
from torch.nn.functional import normalize

from run import load, build, CACHE, OUT, feed


@torch.no_grad()
def adjacency(tokens, codes, k, block=256):
    """Top k by sum of within-codebook cosines. Force self loops, even on collisions."""
    features = normalize(tokens, dim=-1)[torch.arange(tokens.size(0)), codes[1:]].flatten(1)
    result = []
    for i in range(0, len(features), block):
        scores = features[i:i+block] @ features.T
        j = torch.arange(len(scores))
        scores[j, i+j] = torch.inf
        result.append(scores.topk(k).indices+1)
    return np.vstack([np.zeros((1, k), dtype=np.int64), torch.cat(result).numpy()])


def top(items, values, k):
    # Deterministic item-id tie break for graph vs. catalog comparison only.
    return items[np.lexsort((items, -values))[:k]]


def make_postings(ids):
    groups = [[] for _ in range(ids.shape[1]*256)]
    for i, row in enumerate(ids[1:], 1):
        for c in row:
            groups[c].append(i)
    return [np.array(g, dtype=np.int64) for g in groups]


def search(logp, ids, adj, initial, steps, postings=None):
    width = len(initial)
    visited = set()
    def rank(pool):
        visited.update(pool.tolist())
        scores = logp[ids[pool]].mean(axis=1)
        return top(pool, scores, width)
    if postings is not None:
        # Take two best tokens from each head and rerank the union of their posting lists.
        k = np.argpartition(-logp.reshape(-1,256), 1, axis=1)[:,:2]
        anchors = (k+np.arange(len(k))[:,None]*256).ravel()
        pool = np.unique(np.concatenate([initial]+[postings[c] for c in anchors]))
        beam = rank(pool)
    else:
        beam = initial
        visited.update(beam.tolist())
    for _ in range(steps):
        beam = rank(np.unique(adj[beam]))
    return beam, len(visited)


@torch.no_grad()
def benchmark(dataset, seed, count, k=50, width=10, steps=3):
    parts, seen = load(dataset)
    tag = f'{dataset}_RPG16_{seed}'
    model = build('RPG16', dataset, seen)
    model.load_state_dict(torch.load(CACHE/f'{tag}.pt', weights_only=True))
    model.eval()
    rng = np.random.default_rng(seed)
    test = parts['test']
    subset = torch.tensor(rng.choice(len(test[0]), size=count, replace=False))
    queries = model.cache_scores(feed(test, subset)).numpy()
    ids = (model.codes + model.offset).numpy()
    catalog = np.arange(1, len(ids))
    adj = adjacency(model.tokens, model.codes, k)
    posts = make_postings(ids)
    print(dataset, 'graph ready', flush=True)
    assert (adj[1:,0] == catalog).all()
    results = {name: [] for name in ['exact','random','postings']}
    for logp in queries:
        beam = rng.choice(catalog, width, replace=False)
        t = perf_counter()
        scores = logp[ids[1:]].mean(axis=1)
        exact = top(catalog, scores, 10)
        results['exact'].append((1.,len(catalog),perf_counter()-t))
        for name, index in [('random', None), ('postings', posts)]:
            t = perf_counter()
            selected, visited = search(logp, ids, adj, beam, steps, index)
            elapsed = perf_counter()-t
            overlap = len(set(selected[:10]) & set(exact))/10
            results[name].append((overlap, visited, elapsed))
    summary = dict(queries=count, edges=k, beam=width, steps=steps, seed=seed)
    for name, records in results.items():
        overlap, visited, latency = np.array(records).T
        summary[name] = dict(overlap10=float(overlap.mean()), visited=float(visited.mean()),
                             fraction=float(visited.mean()/len(catalog)),
                             median_ms=float(np.median(latency)*1000))
    print(dataset, summary, flush=True)
    (OUT/f'{tag}_graph.json').write_text(json.dumps(summary, indent=2), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', nargs='+', default=['grocery','movie'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--count', type=int, default=512)
    args = parser.parse_args()
    torch.set_num_threads(3)
    for name in args.data:
        benchmark(name, args.seed, args.count)
