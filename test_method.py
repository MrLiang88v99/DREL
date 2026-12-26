"""Fast CPU contract tests for evidence, gradient boundaries and score direction."""

import unittest
import torch
import numpy as np
from relation import Net
from train import split, inject
from metrics import auroc


class Contract(unittest.TestCase):
    def test_evidence(self):
        torch.manual_seed(301)
        model = Net([5, 7, 9], 4).eval()
        xs = [torch.randn(8, d) for d in [5, 7, 9]]
        f, q, E = model(xs, parts=True)
        torch.testing.assert_close(f.sum(1), E)
        torch.testing.assert_close(q.sum(1), torch.ones(8))
        torch.testing.assert_close(4 / (1 + f).sum(1), 4 / (4 + E))
        _, _, rank = model(xs, training_outputs=True)
        rank.sum().backward()
        self.assertTrue(all(p.grad is None for p in model.enc.parameters()))
        self.assertTrue(all(p.grad is None for p in model.readout.parameters()))
        self.assertTrue(all(p.grad is not None for p in model.pairs.parameters()))
        self.assertTrue(all(p.grad is not None for p in model.strength.parameters()))

    def test_split(self):
        y = np.repeat(np.arange(4), 20)
        a, b, c = split(y, 301)
        np.testing.assert_array_equal(np.sort(np.r_[a, b, c]), np.arange(len(y)))
        views = [torch.tensor(c[:, None]) for _ in range(3)]
        _, swapped, v, d = inject(views, c, y, 3301, "cpu")
        self.assertTrue(np.isin(d, c).all() and np.all(y[d] != y[c]))
        for j, x in enumerate(swapped):
            np.testing.assert_array_equal(x[:, 0], np.where(v == j, d, c))

    def test_auc(self):
        a = np.array([0.0, 1.0])
        self.assertEqual(auroc(a, a), 50)
        self.assertEqual(auroc(a, a + 2), 100)
        self.assertEqual(auroc(a + 2, a), 0)


if __name__ == "__main__":
    unittest.main()
