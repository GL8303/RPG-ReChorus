"""RPG graph-constrained decoding and a half-popularity initialization control."""

import json
import argparse
import os
import numpy as np
import torch

from experiment import ROOT, SeqReader, batches, build_args, make_split, metrics


def init_beams(rows, nitems, popular, seed=2024, width=10):
    # Independent of ground truth. Use shared random starting points for the two runs.
    rng = np.random.default_rng(seed)
    random = np.empty((rows, width), dtype=np.int64)
    mixed = np.empty_like(random)
    for i in range(rows):
        cand = rng.choice(nitems, 2 * width, replace=False) + 1
        random[i] = cand[:width]
        mixed[i] = np.r_[popular, cand[~np.isin(cand, popular)][: width - len(popular)]]
    return random, mixed


@torch.inference_mode()
def evaluate(cfg, corpus, split):
    cls, a, folder = build_args(cfg)
    model = cls(a, corpus).to(a.device)
    model.load_state_dict(torch.load(folder / "best.pt", map_location=a.device, weights_only=True))
    model.eval()
    edges = model.build_graph(k=100)
    assert torch.equal(edges[1:, 0], torch.arange(1, model.item_num, device=a.device))
    nitems = int(model.item_num - 1)
    freq = np.bincount(corpus.data_df["train"].item_id, minlength=model.item_num)
    popular = np.argsort(-freq, kind="stable")[:5]
    starts = init_beams(len(split["target"]), nitems, popular, seed=cfg.seed)
    methods = ["random", "mixed"]
    inputs = {
        **split,
        **{key: torch.as_tensor(val, device=a.device) for key, val in zip(methods, starts)},
    }
    counters = {f"{key}{q}": [] for key in methods for q in (1, 2, 3)}
    exact_rank = []
    for b in batches(inputs, a.eval_batch_size):
        logits = model.token_logits(b)
        lp = logits.log_softmax(-1).flatten(1)
        # Reference only. Neither beam initialization nor propagation sees these scores.
        full = model.catalog_scores(logits)
        exact_ids = full.topk(10, dim=1).indices + 1
        exact_rank.append((full >= full.gather(1, b["target"][:, None] - 1)).sum(1).cpu().numpy())
        del full
        for key in methods:
            beam = b[key]
            visited = []
            for step in (1, 2, 3):
                beam, vals, neighbors = model.graph_step(lp, edges, beam)
                visited.append(neighbors)
                # Count unique nodes, including starting points via their self-loops.
                ordered = torch.cat(visited, dim=1).sort(1).values
                count = 1 + (ordered[:, 1:] != ordered[:, :-1]).sum(1)
                match = beam == b["target"][:, None]
                target_score = vals.masked_fill(~match, -torch.inf).amax(1)
                rank = (vals >= target_score[:, None]).sum(1).masked_fill(~match.any(1), 11)
                overlap = (beam[:, :, None] == exact_ids[:, None, :]).any(-1).sum(-1)
                counters[f"{key}{step}"].append(torch.stack([rank, count, overlap]).cpu().numpy())
    exact_rank = np.concatenate(exact_rank)
    ranks = np.load(folder / "ranks.npz")["full"]
    print(
        "rank mismatches",
        np.sum(exact_rank != ranks),
        "max",
        np.max(np.abs(exact_rank - ranks)),
        flush=True,
    )
    assert np.array_equal(exact_rank, ranks), "Full ranking mismatch"
    summary = {"n_items": nitems, "beam": 10, "neighbors": 100, "exact": metrics(exact_rank)}
    arrays = {}
    for key, chunks in counters.items():
        values = np.concatenate(chunks, axis=1)
        arrays[key] = values
        summary[key] = dict(
            **metrics(values[0]),
            visited=values[1].mean(),
            fraction=values[1].mean() / nitems,
            overlap10=values[2].mean() / 10,
        )
    np.savez_compressed(folder / "graph_ranks.npz", **arrays)
    (folder / "graph.json").write_text(json.dumps(summary, indent=2))
    print(folder, summary["random3"], summary["mixed3"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--digits", type=int, default=16)
    p.add_argument("--seeds", nargs="+", type=int, default=[2024, 2025, 2026])
    p.add_argument("--gpu", default="0")
    args = p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    torch.backends.cuda.matmul.allow_tf32 = True
    cache = None
    for seed in args.seeds:
        folder = ROOT / "results" / args.dataset / f"RPG{args.digits}" / str(seed)
        cfg = argparse.Namespace(**json.loads((folder / "metrics.json").read_text())["config"])
        cfg.gpu = args.gpu
        cls, a, _ = build_args(cfg)
        if cache is None:
            corp = SeqReader(a)
            cache = make_split(cls.Dataset(cls(a, corp), corp, "test"), cfg.history, a.device)
        evaluate(cfg, corp, cache)
