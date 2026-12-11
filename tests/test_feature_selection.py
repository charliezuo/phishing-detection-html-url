import unittest
from feature_selection import GROUPS,FEATURES,columns_without,retention


class FeatureSelectionTests(unittest.TestCase):
    def test_groups_partition_schema_without_overlap(self):
        flat=[c for group in GROUPS.values() for c in group]
        self.assertEqual(len(flat),59)
        self.assertEqual(set(flat),set(FEATURES))

    def test_removal_preserves_training_column_order(self):
        result=columns_without(['forms','hostname_context'])
        self.assertEqual(len(result),39)
        self.assertEqual(result,[c for c in FEATURES if c not in GROUPS['forms']+GROUPS['hostname_context']])

    def test_invalid_or_empty_subsets_rejected(self):
        with self.assertRaises(ValueError):columns_without(['not_a_group'])
        with self.assertRaises(ValueError):columns_without(list(GROUPS))

    def test_retention_requires_all_four_behavior_guards(self):
        ref=dict(precision=.95,recall=.85,ranked_phishing_recall=.8,average_precision=.97)
        boundary=dict(precision=.945,recall=.84,ranked_phishing_recall=.78,average_precision=.965)
        self.assertTrue(retention(boundary,ref))
        for metric in ref:
            bad=boundary.copy();bad[metric]-=.0001
            self.assertFalse(retention(bad,ref),metric)
