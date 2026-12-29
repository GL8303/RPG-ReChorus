"""Recompute metrics from saved test ranks, validate logs and aggregate by seed."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MAIN = ["Grocery_and_Gourmet_Food", "MovieLens_1M"]
SEEDS = [2024, 2025, 2026]
MODELS = ["GRU4Rec", "SASRec", "RPG16"]
METRICS = ["HR@5", "NDCG@5", "HR@10", "NDCG@10"]


def read(folder, name):
    return json.loads((folder / name).read_text())


def ndcg(r, k=10):
    return (r <= k) / np.log2(1 + r)


def verify(rank, expected):
    assert rank.min() >= 1
    for k in (5, 10):
        assert abs((rank <= k).mean() - expected[f"HR@{k}"]) < 1e-12
        assert abs(ndcg(rank, k).mean() - expected[f"NDCG@{k}"]) < 1e-12


def paired_bootstrap(uids, diff, repeats=2000):
    """Resample users jointly across models and seeds. Keep per-event weighting."""
    _, group = np.unique(uids, return_inverse=True)
    n, totals = np.bincount(group), np.bincount(group, weights=diff)
    rng = np.random.default_rng(2024)
    boot = []
    for start in range(0, repeats, 100):
        rows = rng.integers(0, len(n), size=(min(100, repeats - start), len(n)))
        boot.extend(totals[rows].sum(1) / n[rows].sum(1))
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(delta=diff.mean(), lo=lo, hi=hi, users=len(n), events=len(uids))


def aggregate(frame, keys, cols):
    mean = frame.groupby(keys, sort=False)[cols].mean()
    sd = frame.groupby(keys, sort=False)[cols].std().add_suffix("_sd")
    return mean.join(sd).reset_index()


def summarize(require_weights=False):
    runs, graphs, ablation, paired = [], [], [], []
    for ds in [*MAIN, "Beauty"]:
        folder = RESULTS / ds
        expected = [(m, s) for m in MODELS for s in SEEDS] + [("RPG4", 2024), ("RPG32", 2024)]
        if ds == MAIN[0]:
            expected.append(("RPG16shuffle", 2024))
        if ds == "Beauty":
            expected = [("RPG32", 2024)]
        query = None
        measures = {}
        for model, seed in expected:
            sub = folder / model / str(seed)
            record = read(sub, "metrics.json")
            hist = pd.read_csv(sub / "train.csv")
            best = hist.loc[hist.dev_NDCG10.idxmax()]
            assert record["best_epoch"] == best.epoch
            assert abs(record["dev"]["NDCG@10"] - best.dev_NDCG10) < 1e-12
            assert record["config"]["seed"] == seed and record["config"]["dataset"] == ds
            if require_weights:
                assert (sub / "best.pt").is_file()
            rank = np.load(sub / "ranks.npz")
            fields = ("group", "query") if "group" in rank else ("user_id", "position", "target")
            keys = np.stack([rank[k] for k in fields])
            if query is None:
                query = keys
            np.testing.assert_array_equal(query, keys)
            assert len(rank["full"]) == record["stats"]["test"]["examples"]
            for mode in ("full", "sampled"):
                verify(rank[mode], record["test"][mode])
                runs.append(
                    dict(
                        dataset=ds,
                        model=model,
                        seed=seed,
                        mode=mode,
                        params=record["parameters"],
                        epoch=int(best.epoch),
                        trained=len(hist),
                        dev_NDCG10=best.dev_NDCG10,
                        **record["test"][mode],
                    )
                )
            measures[model, seed] = ndcg(rank["full"])
            if model == ("RPG32" if ds == "Beauty" else "RPG16"):
                graph = read(sub, "graph.json")
                assert graph["exact"] == record["test"]["full"]
                with np.load(sub / "graph_ranks.npz") as samples:
                    for method in ("random", "mixed"):
                        for q in (1, 2, 3):
                            label = method + str(q)
                            r, nodes, hits = samples[label]
                            verify(r, graph[label])
                            assert (
                                abs(nodes.mean() / graph["n_items"] - graph[label]["fraction"]) < 1e-12
                            )
                            assert abs(hits.mean() / 10 - graph[label]["overlap10"]) < 1e-12
                            if q > 1:
                                assert np.all(nodes >= samples[method + str(q - 1)][1])
                            graphs.append(
                                dict(
                                    dataset=ds,
                                    model=model,
                                    seed=seed,
                                    init=method,
                                    steps=q,
                                    **graph[label],
                                )
                            )
                            if label == "random3":
                                measures["Graph", seed] = ndcg(r)
            if seed == 2024 and model.startswith("RPG"):
                m = record["config"]["digits"]
                sid = np.load(ROOT / "ReChorus/data" / ds / f"sid_{m}.npy")[1:]
                unique, counts = np.unique(sid, axis=0, return_counts=True)
                ablation.append(
                    dict(
                        dataset=ds,
                        model=model,
                        params=record["parameters"],
                        digits=m,
                        unique=len(unique),
                        items=len(sid),
                        shared=counts[counts > 1].sum(),
                        full_NDCG10=record["test"]["full"]["NDCG@10"],
                        sampled_NDCG10=record["test"]["sampled"]["NDCG@10"],
                    )
                )
        if ds in MAIN:
            for treatment, control in [
                ("RPG16", "GRU4Rec"),
                ("RPG16", "SASRec"),
                ("Graph", "GRU4Rec"),
                ("Graph", "SASRec"),
                ("Graph", "RPG16"),
            ]:
                diff = np.mean([measures[treatment, s] - measures[control, s] for s in SEEDS], axis=0)
                paired.append(
                    dict(
                        dataset=ds,
                        treatment=treatment,
                        control=control,
                        **paired_bootstrap(query[0], diff),
                    )
                )
    frame = pd.DataFrame(runs)
    graphs = pd.DataFrame(graphs)
    groups = frame[frame.model.isin(MODELS) & frame.dataset.isin(MAIN)]
    summary = aggregate(groups, ["dataset", "model", "mode"], METRICS)
    graph_summary = aggregate(
        graphs, ["dataset", "model", "init", "steps"], [*METRICS, "visited", "fraction", "overlap10"]
    )
    tables = dict(
        runs=frame,
        summary=summary,
        graphs=graphs,
        graph_summary=graph_summary,
        ablations=pd.DataFrame(ablation),
        paired=pd.DataFrame(paired),
    )
    for name, table in tables.items():
        table.to_csv(RESULTS / (name + ".csv"), index=False, float_format="%.10f")
    print(f"Verified {len(frame) // 2} sets of predictions and {len(graphs)} graph settings")
    print(summary.to_string(index=False))
    print(tables["paired"].to_string(index=False))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--require-weights", action="store_true")
    summarize(parser.parse_args().require_weights)
