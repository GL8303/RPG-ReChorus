"""Small CPU tests; no downloads or training data required."""
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F

from run import negatives, BaseRunner
from models.sequential.RPG import RPG
from graph import adjacency, search, make_postings
from analyze import cluster_ci


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        args = SimpleNamespace(device='cpu', model_path='', buffer=0, num_neg=1, dropout=0.,
                               test_all=0, history_max=4, emb_size=8, num_layers=1, num_heads=2)
        codes = torch.randint(0,256,(13,4))
        codes[0] = 0
        codes[2] = codes[1]
        self.m = RPG(args, SimpleNamespace(n_users=4,n_items=13), codes)
        self.batch = dict(history_items=torch.tensor([[1,3,0],[4,5,6]]),
                          lengths=torch.tensor([2,3]), item_id=torch.tensor([[5,6,7],[1,2,4]]))

    def test_causal_and_padding(self):
        self.m.eval()
        ref = self.m.logits(self.batch)
        self.batch['history_items'][0,-1] = 8
        torch.testing.assert_close(ref, self.m.logits(self.batch))
        self.batch['history_items'] = F.pad(self.batch['history_items'],(0,1))
        torch.testing.assert_close(ref, self.m.logits(self.batch))

    def test_batched_heads_and_loss(self):
        logits = self.m.logits(self.batch)
        target = self.m.codes[self.batch['item_id'][:,0]]
        expected = torch.stack([F.cross_entropy(logits[j], target[:,j]) for j in range(4)]).mean()
        loss = self.m.loss(self.m(self.batch))
        torch.testing.assert_close(loss,expected)
        loss.backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in self.m.parameters()))
        self.assertTrue((self.m.W.grad.abs().sum((1,2)) > 0).all())

    def test_cache_matches_direct(self):
        self.m.eval()
        logp = self.m.logits(self.batch).log_softmax(-1)
        pred = self.m(self.batch)['prediction']
        for b, items in enumerate(self.batch['item_id']):
            for j, item in enumerate(items):
                ref = logp[torch.arange(4),b,self.m.codes[item]].mean()
                torch.testing.assert_close(pred[b,j], ref)
        self.assertEqual(pred[1,0],pred[1,1])

    def test_graph_with_full_neighbors(self):
        self.m.eval()
        adj = adjacency(self.m.tokens, self.m.codes, 12, block=5)
        np.testing.assert_array_equal(adj[1:,0], np.arange(1,13))
        ids = (self.m.codes+self.m.offset).numpy()
        lp = self.m.cache_scores(self.batch)[0].detach().numpy()
        reference = np.argsort(-lp[ids[1:]].mean(1), kind='stable')[:3]+1
        for index in [None,make_postings(ids)]:
            out, visited = search(lp, ids, adj, np.array([1,2,3]), 1, index)
            np.testing.assert_array_equal(out, reference)
            self.assertEqual(visited,12)

    def test_sampling(self):
        seen = torch.ones(4,8,dtype=torch.bool)
        seen[:,6] = False
        sample = negatives(seen, torch.arange(4), torch.Generator().manual_seed(42))
        self.assertTrue((sample==6).all())

    def test_tie_and_discount(self):
        score = np.array([[1.,1.,0.],[3.,1.,2.]])
        result = BaseRunner.evaluate_method(score,[1,2],['HR','NDCG'])
        self.assertEqual(result['HR@1'], .5)
        self.assertAlmostEqual(result['NDCG@2'], (.5+.5/np.log2(3)))

    def test_cluster_resampling(self):
        diff = np.array([[1.],[0.],[0.]])
        interval = cluster_ci(diff,np.array([1,2,2]))[0]
        np.testing.assert_allclose(interval, [1/3,0,1])


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
