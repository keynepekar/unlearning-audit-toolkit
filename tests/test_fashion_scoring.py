from importlib.util import find_spec
from math import exp, log1p
import unittest


@unittest.skipUnless(find_spec("torch"), "PyTorch is not installed")
class FashionScoringTests(unittest.TestCase):
    def test_small_losses_keep_their_order_and_ordinary_losses_agree(self):
        import torch
        from examples.fashion_audit import stable_cross_entropy

        logits = torch.tensor([[100.0, 0.0], [80.0, 0.0], [2.0, -1.0], [0.0, 100.0]])
        targets = torch.tensor([0, 0, 0, 0])
        losses = stable_cross_entropy(logits, targets).tolist()
        self.assertAlmostEqual(losses[0] / log1p(exp(-100)), 1.0)
        self.assertAlmostEqual(losses[1] / log1p(exp(-80)), 1.0)
        self.assertAlmostEqual(losses[2], log1p(exp(-3)))
        self.assertAlmostEqual(losses[3], 100.0)
        self.assertLess(0.0, losses[0])
        self.assertLess(losses[0], losses[1])
