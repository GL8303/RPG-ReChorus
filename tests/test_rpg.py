"""Small CPU tests. No network, GPU or external catalogs required."""

import argparse
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from experiment import (
    SeqReader,
    BaseRunner,
    build_args,
    baseline_scores,
    make_split,
    pack_prefixes,
    batches,
    metrics,
)
from graph import init_beams


class RPGTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.cfg = argparse.Namespace(
            gpu="",
            dataset="tiny",
            seed=0,
            digits=4,
            history=3,
            dim=16,
            temperature=0.05,
            model="RPG",
            lr=0.001,
            batch=4,
            epochs=2,
            patience=1,
            out=str(root),
            shuffle_codes=False,
        )
        (root / "tiny").mkdir(exist_ok=True)
        codes = np.random.default_rng(7).integers(0, 256, (25, 4), dtype=np.uint8)
        np.save(root / "tiny/sid_4.npy", codes)
        (root / "tiny/train.csv").write_text(
            "user_id\titem_id\ttime\n"
            + "".join(
                f"{u}\t{i + 6 * (u - 1)}\t{i}\n" for u, n in [(1, 6), (2, 3)] for i in range(1, n + 1)
            )
        )
        for name, items, t in [("dev", [12, 13], 7), ("test", [23, 24], 8)]:
            (root / "tiny" / (name + ".csv")).write_text(
                "user_id\titem_id\ttime\tneg_items\n"
                + "".join(f"{u}\t{i}\t{t}\t[14, 15, 16]\n" for u, i in enumerate(items, 1))
            )
        cls, a, _ = build_args(self.cfg)
        a.path = str(root)
        self.corpus = SeqReader(a)
        self.model = cls(a, self.corpus).eval()
        self.ds = cls.Dataset(self.model, self.corpus, "train")
        self.ds.actions_before_epoch()
        self.split = make_split(self.ds, 3, "cpu")
        self.batch = next(batches(self.split, 4))

    def tearDown(self):
        self.temp.cleanup()

    def test_history_and_packed_equivalence(self):
        for i in range(len(self.ds)):
            n = self.ds[i]["lengths"]
            np.testing.assert_array_equal(
                self.split["history_items"][i, :n], self.ds[i]["history_items"]
            )
        block = pack_prefixes(self.split)
        pos = block["packed"].nonzero(as_tuple=True)
        torch.testing.assert_close(block["packed"][pos], self.split["target"])
        torch.testing.assert_close(
            self.model.token_logits(block, pos), self.model.token_logits(self.split)
        )
        ds = self.model.Dataset(self.model, self.corpus, "test")
        self.assertEqual(ds[0]["history_items"].tolist(), [5, 6, 12])

    def test_parallel_outputs_and_cross_entropy(self):
        m, b = self.model, self.batch
        logits = m.token_logits(b)
        ref = torch.stack(
            [F.cross_entropy(logits[:, j], m.codes[b["target"], j]) for j in range(m.m)]
        ).mean()
        torch.testing.assert_close(ref, m.mtp_loss(logits, b["target"]))
        ids = torch.tensor([[1, 4, 8], [2, 9, 6], [2, 10, 5], [3, 4, 8]])
        lp = logits.log_softmax(-1)
        truth = torch.stack(
            [
                torch.stack([lp[r, torch.arange(m.m), m.codes[item]].mean() for item in row])
                for r, row in enumerate(ids)
            ]
        )
        torch.testing.assert_close(truth, m.candidate_scores(lp.flatten(1), ids))
        torch.testing.assert_close(truth, m.catalog_scores(logits).gather(1, ids - 1))
        torch.testing.assert_close(truth, m(dict(b, item_id=ids))["prediction"])
        ref.backward()
        self.assertTrue((m.head_w.grad.abs().sum((1, 2)) > 0).all())
        self.assertTrue(torch.isfinite(m.tokens.grad).all())

    def test_graph_exhaustive_limit_and_self_loops(self):
        m = self.model
        logits = m.token_logits(self.batch)
        graph = m.build_graph(24, chunk=5)
        self.assertEqual(graph[1:, 0].tolist(), list(range(1, 25)))
        beam = torch.arange(1, 11).expand(4, -1)
        ids, score, _ = m.graph_step(logits.log_softmax(-1).flatten(1), graph, beam)
        top = m.catalog_scores(logits).topk(10)
        torch.testing.assert_close(score, top.values)
        self.assertTrue(torch.equal(ids, top.indices + 1))
        starts = init_beams(4, 24, np.arange(1, 6))
        self.assertTrue(all(len(set(row)) == 10 for arr in starts for row in arr))

    def test_framework_baseline_equivalence(self):
        for name in ("GRU4Rec", "SASRec"):
            self.cfg.model = name
            cls, a, _ = build_args(self.cfg)
            model = cls(a, self.corpus).eval()
            ids = torch.tensor([[1, 3, 8]] * 4)
            raw = model(dict(self.batch, item_id=ids))["prediction"]
            torch.testing.assert_close(raw, baseline_scores(model, self.batch).gather(1, ids - 1))

    def test_ties_match_rechorus(self):
        pred = np.array([[3.0, 3.0, 1.0], [2.0, 3.0, 4.0], [8.0, 0.0, 0.0]])
        expected = BaseRunner.evaluate_method(pred, [5, 10], ["HR", "NDCG"])
        self.assertEqual(expected, metrics(np.array([2, 3, 1])))


if __name__ == "__main__":
    unittest.main()
