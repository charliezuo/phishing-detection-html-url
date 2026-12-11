"""Held-out evaluation must retain source rows and isolate development identities."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
from heldout_test import audit_test_identity,metrics_at_threshold


class HeldoutProtocolTests(unittest.TestCase):
    def test_overlap_audit_follows_transitive_test_links_without_filtering_primary(self):
        cols=['domain_group','url_group','html_group','html_prefix_group']
        development=pd.DataFrame([['dev-domain','dev-url','dev-html','dev-prefix']],columns=cols)
        test=pd.DataFrame([
            ['dev-domain','test-1','kit-1','prefix-1'],
            ['new-domain','test-2','kit-1','prefix-2'],
            ['separate','test-3','new-kit','prefix-3'],
        ],columns=cols).assign(y=[0,1,0])
        audit,novel,groups=audit_test_identity(development,test)
        np.testing.assert_array_equal(novel,[False,False,True])
        self.assertEqual(audit['test_rows'],3)
        self.assertEqual(audit['test_rows_connected_to_any_development_identity'],2)
        self.assertEqual(audit['direct_overlap']['domain_group']['test_rows_linked'],1)
        self.assertFalse(audit['primary_test_rows_filtered_or_deduplicated'])
        self.assertEqual(groups[0],groups[1])

    def test_test_duplicates_still_count_and_threshold_ties_are_positive(self):
        y=np.array([1,1,0,0])
        score=np.array([.7,.7,.7,.2])
        result=metrics_at_threshold(y,score,.7)
        self.assertEqual(result['rows'],4)
        self.assertEqual(result['tp'],2)
        self.assertEqual(result['fp'],1)
        self.assertEqual(result['precision'],2/3)
        self.assertEqual(result['recall'],1.)

    def test_single_class_slice_uses_undefined_metrics_instead_of_fake_recall(self):
        result=metrics_at_threshold(np.array([0,0]),np.array([.8,.1]),.5)
        self.assertIsNone(result['recall'])
        self.assertIsNone(result['average_precision'])
        self.assertEqual(result['false_positive_rate'],.5)
