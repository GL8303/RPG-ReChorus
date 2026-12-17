"""Sensitivity of the sampled ranking metrics to duplicates and timestamp ties."""
import json
import numpy as np
import torch

from run import load, build, evaluate, CACHE, OUT, ROOT, SeqReader, SimpleNamespace


def clean_candidates(part, reader, seed):
    rng = np.random.default_rng(seed)
    x, length, y, users = part
    data = y.numpy().copy()
    count = 0
    for uid, row in zip(users.tolist(), data):
        if len(set(row)) == len(row):
            continue
        # Preserve all distinct original candidates; redraw only repeated positions.
        blocked = reader.train_clicked_set[uid] | reader.residual_clicked_set[uid] | set(row)
        seen = set()
        for j, item in enumerate(row):
            if item in seen:
                repl = rng.integers(1, reader.n_items)
                while repl in blocked:
                    repl = rng.integers(1, reader.n_items)
                row[j] = repl
                blocked.add(repl)
                count += 1
            seen.add(item)
        assert len(set(row)) == len(row)
    return (x, length, torch.from_numpy(data), users), count


if __name__ == '__main__':
    torch.set_num_threads(3)
    dataset = 'grocery'
    parts, seen = load(dataset)
    reader = SeqReader(SimpleNamespace(dataset=dataset, path=str(ROOT/'data'), sep='\t'))
    cleaned, n = clean_candidates(parts['test'], reader, 42)
    frame = reader.data_df['test']
    strict = np.array([reader.user_his[u][p-1][1] < t
                       for u,p,t in zip(frame.user_id, frame.position, frame.time)])
    stats = dict(replaced=n, strictly_later=int(strict.sum()), models={})
    for name in ('GRU4Rec','SASRec','RPG16','RPG4'):
        model = build(name, dataset, seen)
        model.load_state_dict(torch.load(CACHE/f'{dataset}_{name}_42.pt', weights_only=True))
        metrics, ranks = evaluate(model, cleaned)
        stats['models'][name] = dict(unique=metrics, unique_later_ndcg10=float(
            ((ranks[strict]<=10)/np.log2(ranks[strict]+1)).mean()))
    print(stats, flush=True)
    (OUT/'grocery_sensitivity.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
