"""Paired comparisons must match examples by ID and reject incompatible runs."""

import unittest

import numpy as np

from scripts.analyze import align, adaptation_interaction
from src import metrics as M


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.a = {"qids": ["x", "y"], "labels": [0, 1],
                  "probs": [[0.9, 0.1], [0.2, 0.8]]}

    def test_permuted_storage_order_preserves_pairs(self):
        b = {"qids": ["y", "x"], "labels": [1, 0],
             "probs": [[0.3, 0.7], [0.8, 0.2]]}
        _, bp, labels = align(self.a, b)
        np.testing.assert_array_equal(labels, [0, 1])
        np.testing.assert_allclose(bp, [[0.8, 0.2], [0.3, 0.7]])

    def test_different_evaluation_samples_are_rejected(self):
        with self.assertRaises(ValueError):
            align(self.a, dict(self.a, qids=["x", "z"]))

    def test_label_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            align(self.a, dict(self.a, labels=[1, 0]))

    def test_interaction_measures_gain_difference_not_final_level_difference(self):
        probs = lambda conf: np.tile([conf, 1-conf], (20,1))
        labels = np.zeros(20,dtype=int)
        metric = lambda p,y: M.ece(M.confidence(p), M.correctness(p,y))
        equal = adaptation_interaction(probs(.8),probs(.9),probs(.6),probs(.7),labels,metric,30)
        self.assertAlmostEqual(equal.value,0)
        self.assertAlmostEqual(equal.lo,0)
        larger = adaptation_interaction(probs(.8),probs(.9),probs(.6),probs(.8),labels,metric,30)
        self.assertAlmostEqual(larger.value,-.1)


if __name__ == "__main__":
    unittest.main()
