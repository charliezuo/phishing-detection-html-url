"""Behavioral checks for train-only global AND ranked-recall policy selection."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from context_experiment import constrained_policy


class ContextPolicyTests(unittest.TestCase):
    def setUp(self):
        self.y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        self.score = np.array([.95, .9, .8, .3, .7, .6, .2, .1])

    def assertAppliedPolicy(self, result, y, score, ranked):
        # Recompute the deployed >= decision directly, rather than relying on
        # precision_recall_curve's threshold-array indexing conventions.
        predicted = score >= result['threshold']
        tp = int(np.count_nonzero((y == 1) & predicted))
        fp = int(np.count_nonzero((y == 0) & predicted))
        tn = int(np.count_nonzero((y == 0) & ~predicted))
        fn = int(np.count_nonzero((y == 1) & ~predicted))
        for key, expected in [('tp', tp), ('fp', fp), ('tn', tn), ('fn', fn)]:
            self.assertEqual(result[key], expected, key)
        self.assertAlmostEqual(result['precision'], tp / (tp + fp))
        self.assertAlmostEqual(result['recall'], tp / (tp + fn))
        self.assertGreaterEqual(result['recall'] + 1e-12, result['required_global_recall'])
        support = int(np.count_nonzero((y == 1) & ranked))
        self.assertEqual(result['ranked_phishing_support'], support)
        if support:
            observed = np.count_nonzero((y == 1) & ranked & predicted) / support
            self.assertAlmostEqual(result['ranked_phishing_recall'], observed)
            self.assertGreaterEqual(observed + 1e-12, result['required_ranked_phishing_recall'])
        else:
            self.assertIsNone(result['ranked_phishing_recall'])

    def test_tied_positive_negative_scores_are_kept_together(self):
        y = np.array([1, 1, 1, 0, 0, 0])
        score = np.array([.9, .8, .7, .7, .2, .1])
        ranked = np.array([True, False, True, False, False, False])
        result = constrained_policy(y, score, ranked, global_floor=1., ranked_floor=1.)
        self.assertEqual(result['threshold'], .7)
        self.assertEqual(result['tp'], 3)
        self.assertEqual(result['fp'], 1)
        self.assertAppliedPolicy(result, y, score, ranked)
        # Raising the applied threshold even slightly excludes both tied rows.
        self.assertEqual(np.count_nonzero((y == 1) & (score >= np.nextafter(.7, 1.))), 2)

    def test_global_floor_can_force_lower_threshold_even_when_ranked_recall_is_satisfied(self):
        ranked = np.array([True, True, False, False, False, False, False, False])
        relaxed = constrained_policy(self.y, self.score, ranked, .75, 1.)
        preserving = constrained_policy(self.y, self.score, ranked, 1., 1.)
        self.assertEqual(relaxed['threshold'], .8)
        self.assertEqual(preserving['threshold'], .3)
        self.assertEqual(preserving['ranked_phishing_recall'], 1.)
        self.assertAppliedPolicy(preserving, self.y, self.score, ranked)

    def test_ranked_floor_is_enforced_in_addition_to_global_floor(self):
        ranked = np.array([False, False, False, True, False, False, False, False])
        global_only = constrained_policy(self.y, self.score, ranked, .75, 0.)
        both = constrained_policy(self.y, self.score, ranked, .75, 1.)
        self.assertEqual(global_only['threshold'], .8)
        self.assertEqual(global_only['recall'], .75)
        self.assertEqual(global_only['ranked_phishing_recall'], 0.)
        self.assertEqual(both['threshold'], .3)
        self.assertEqual(both['ranked_phishing_recall'], 1.)
        self.assertAppliedPolicy(both, self.y, self.score, ranked)

    def test_empty_ranked_phishing_stratum_is_unknown_and_does_not_add_a_constraint(self):
        for ranked in [np.zeros(len(self.y), dtype=bool), self.y == 0]:
            with self.subTest(ranked_rows=int(ranked.sum())):
                result = constrained_policy(self.y, self.score, ranked, .75, 1.)
                self.assertEqual(result['threshold'], .8)
                self.assertEqual(result['ranked_phishing_support'], 0)
                self.assertIsNone(result['ranked_phishing_recall'])
                self.assertAppliedPolicy(result, self.y, self.score, ranked)

    def test_ranked_benign_membership_does_not_change_phishing_recall_constraint(self):
        positives_only = np.array([False, False, False, True, False, False, False, False])
        includes_benign = positives_only | (self.y == 0)
        a = constrained_policy(self.y, self.score, positives_only, .75, 1.)
        b = constrained_policy(self.y, self.score, includes_benign, .75, 1.)
        self.assertEqual(a, b)

    def test_selected_policy_is_invariant_to_input_row_order(self):
        ranked = np.array([False, False, False, True, True, False, True, False])
        expected = constrained_policy(self.y, self.score, ranked, .75, 1.)
        permutation = np.array([7, 3, 5, 0, 6, 1, 4, 2])
        actual = constrained_policy(self.y[permutation], self.score[permutation], ranked[permutation], .75, 1.)
        self.assertEqual(actual, expected)
        self.assertAppliedPolicy(actual, self.y, self.score, ranked)

    def test_probability_boundary_threshold_is_applied_inclusively(self):
        y = np.array([1, 1, 0, 0])
        score = np.array([1., 1., 0., 0.])
        ranked = np.array([True, False, True, False])
        result = constrained_policy(y, score, ranked, 1., 1.)
        self.assertEqual(result['threshold'], 1.)
        self.assertAppliedPolicy(result, y, score, ranked)
        self.assertEqual(result['precision'], 1.)
        self.assertEqual(result['recall'], 1.)

    def test_infeasible_global_or_supported_ranked_floor_raises(self):
        ranked = np.array([False, False, False, True, False, False, False, False])
        for global_floor, ranked_floor in [(1.01, 1.), (.75, 1.01)]:
            with self.subTest(global_floor=global_floor, ranked_floor=ranked_floor):
                with self.assertRaises(ValueError):
                    constrained_policy(self.y, self.score, ranked, global_floor, ranked_floor)


if __name__ == '__main__':
    unittest.main()
