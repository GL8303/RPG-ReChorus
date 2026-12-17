"""Reconstruct test metrics from ranks and estimate user-clustered paired intervals."""
import argparse
import json
import numpy as np
import torch
from run import load, CACHE, OUT, build, evaluate


def measures(ranks, k=10):
    hit = (ranks <= k).astype(float)
    return np.stack([hit, hit/np.log2(ranks+1)], axis=-1)


def cluster_ci(diff, users, seed=42, reps=2000):
    # Resample whole users, then recompute the interaction-weighted mean.
    _, group, counts = np.unique(users, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), diff.shape[1]))
    np.add.at(sums, group, diff)
    rng = np.random.default_rng(seed)
    estimates = []
    for start in range(0, reps, 50):
        ix = rng.integers(len(counts), size=(min(50,reps-start), len(counts)))
        estimates.append(sums[ix].sum(1)/counts[ix].sum(1, keepdims=True))
    low, high = np.percentile(np.vstack(estimates), [2.5, 97.5], axis=0)
    return np.stack([diff.mean(0), low, high], axis=1).tolist()


def analyze(dataset, seed, verify):
    parts, seen = load(dataset)
    test = parts['test']
    users = test[3].numpy()
    freq = seen.sum(0).numpy()[test[2][:,0].numpy()]
    stats = dict(users=seen.size(0)-1, items=seen.size(1)-1, test_users=len(set(users)),
                 targets={key:len(part[0]) for key,part in parts.items()},
                 models={}, paired={}, target_counts={})
    results = {}
    for name in ['GRU4Rec','SASRec','RPG16','RPG4']:
        tag = f'{dataset}_{name}_{seed}'
        log = json.loads((OUT/f'{tag}.json').read_text(encoding='utf8'))
        ranks = np.load(CACHE/f'{tag}_ranks.npy')
        assert len(ranks) == len(users)
        assert log['best_epoch'] == 1+int(np.argmax([row['dev']['NDCG@10'] for row in log['curve']]))
        if verify:
            model = build(name, dataset, seen)
            model.load_state_dict(torch.load(CACHE/f'{tag}.pt', weights_only=True))
            _, check = evaluate(model, test)
            np.testing.assert_array_equal(check, ranks)
        for k in (5,10,20):
            np.testing.assert_allclose(measures(ranks,k).mean(0),
                [log['test'][f'{metric}@{k}'] for metric in ('HR','NDCG')], atol=1e-10)
        results[name] = measures(ranks)
        stats['models'][name] = dict(top1=float((ranks==1).mean()), bins={})
        for label, mask in [('1-5',ranks<=5),('6-10',(ranks>5)&(ranks<=10)),
                            ('11-20',(ranks>10)&(ranks<=20))]:
            stats['models'][name]['bins'][label] = int(mask.sum())
        for label, mask in [('low', freq<=np.median(freq)), ('high',freq>np.median(freq))]:
            stats['target_counts'][label] = int(mask.sum())
            stats['models'][name][label] = results[name][mask].mean(0).tolist()
    stats['median_train_users'] = float(np.median(freq))
    for other in ['GRU4Rec','SASRec','RPG4']:
        stats['paired'][other] = cluster_ci(results['RPG16']-results[other], users, seed)
    print(dataset, stats, flush=True)
    (OUT/f'{dataset}_{seed}_analysis.json').write_text(json.dumps(stats, indent=2), encoding='utf8')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--data', nargs='+', default=['grocery','movie'])
    p.add_argument('--verify', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(5)
    for name in a.data:
        analyze(name, a.seed, a.verify)
