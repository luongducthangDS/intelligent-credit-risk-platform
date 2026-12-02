import unittest

import numpy as np

from credit_risk.crossfit import rank_for_review, review_metrics, split_development


class ResearchProtocolTests(unittest.TestCase):
    def test_same_budget_and_stable_tie_break(self):
        ids = np.array([20, 9, 5, 12, 2])
        truth = np.array([0, 1, 0, 0, 1])
        ranks = rank_for_review(np.array([0.4, 0.5, 0.5, 0.1, 0.8]), ids)
        np.testing.assert_array_equal(ranks, [4, 3, 2, 5, 1])
        self.assertEqual(review_metrics(truth, ranks, 0.4), {"reviewed": 2, "captured": 1})
        permutation = np.array([3, 2, 4, 0, 1])
        scores = np.array([0.4, 0.5, 0.5, 0.1, 0.8])
        np.testing.assert_array_equal(
            rank_for_review(scores[permutation], ids[permutation]), ranks[permutation]
        )

    def test_development_partitions_stay_inside_outer_training(self):
        target = np.tile([0, 0, 0, 1], 100)
        train = np.arange(320)
        partitions = [set(part) for part in split_development(target, train, 42)]
        self.assertEqual(set.union(*partitions), set(train))
        self.assertEqual(sum(map(len, partitions)), len(train))
        self.assertTrue(all({0, 1} == set(target[list(part)]) for part in partitions))
