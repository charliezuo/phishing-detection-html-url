"""Decision-policy correctness matters especially with tied scores and recall limits."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from precision_core import choose_threshold, decision_metrics


class PrecisionPolicyTests(unittest.TestCase):
    def test_tied_scores_are_not_split_to_invent_precision(self):
        y = np.array([1, 0, 1, 0, 1, 0])
        score = np.array([.9, .9, .7, .7, .2, .1])
        policy = choose_threshold(y, score, 1.)
        self.assertEqual(policy['tp'], 3)
        self.assertEqual(policy['fp'], 2)
        self.assertEqual(policy['threshold'], .2)
        self.assertEqual(policy['precision'], .6)

    def test_required_recall_is_satisfied_at_the_saved_threshold(self):
        y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        score = np.array([.99, .95, .8, .3, .7, .6, .2, .1])
        policy = choose_threshold(y, score, .75)
        actual = decision_metrics(y, score, policy['threshold'])
        self.assertGreaterEqual(actual['recall'], .75)
        self.assertEqual(policy['precision'], actual['precision'])
        self.assertEqual(policy['tp'], actual['tp'])

    def test_cannot_meet_an_impossible_recall_floor(self):
        with self.assertRaises(ValueError):
            choose_threshold(np.array([1, 0]), np.array([.9, .2]), 1.01)
