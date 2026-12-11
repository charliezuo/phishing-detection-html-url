import io
from pathlib import Path
import sys
import unittest
import zipfile
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from compphish_external import identity_audit,metrics,decode_html,html_index,IDENTITIES


def identities(**values):
    return {k:values.get(k,'') for k in IDENTITIES}


class ExternalAssessmentTests(unittest.TestCase):
    def test_external_bridges_propagate_prior_overlap(self):
        refs=pd.DataFrame([identities(domain_group='known')])
        external=pd.DataFrame([identities(domain_group='known',html_group='bridge'),identities(html_group='bridge'),identities(domain_group='new')])
        novel,groups,flags,direct=identity_audit(external,[('prior_train_dev',refs)])
        self.assertEqual(novel.tolist(),[False,False,True])
        self.assertEqual(groups[0],groups[1])
        self.assertEqual(flags['prior_train_dev'].tolist(),[True,True,False])
        self.assertEqual(direct['domain_group'],1)

    def test_hash_namespaces_and_missing_identities_do_not_collide(self):
        refs=pd.DataFrame([identities(domain_group='same')])
        external=pd.DataFrame([identities(url_group='same'),identities()])
        novel,*_=identity_audit(external,[('prior_train_dev',refs)])
        self.assertTrue(novel.all())

    def test_previous_test_overlap_reported_separately(self):
        train=pd.DataFrame([identities(domain_group='train')]);old=pd.DataFrame([identities(url_group='test')])
        ext=pd.DataFrame([identities(url_group='test'),identities(domain_group='train')])
        novel,_,flags,_=identity_audit(ext,[('prior_train_dev',train),('previously_inspected_test',old)])
        self.assertFalse(novel.any())
        self.assertEqual(flags['prior_train_dev'].tolist(),[False,True])
        self.assertEqual(flags['previously_inspected_test'].tolist(),[True,False])

    def test_frozen_threshold_ties_are_positive(self):
        result=metrics(np.array([1,0,1,0]),np.array([.5,.49,.1,.9]),.5)
        self.assertEqual((result['tp'],result['fp'],result['fn'],result['tn']),(1,1,1,1))

    def test_empty_and_one_class_populations_stay_undefined(self):
        empty=metrics(np.array([],dtype=int),np.array([]),.5)
        self.assertIsNone(empty['precision']);self.assertIsNone(empty['recall'])
        benign=metrics(np.array([0,0]),np.array([.1,.2]),.5)
        self.assertIsNone(benign['recall']);self.assertIsNone(benign['average_precision'])
        self.assertEqual(benign['false_positive_rate'],0)

    def test_decode_policy_records_fallback_and_bom(self):
        self.assertEqual(decode_html(b'\xef\xbb\xbf<html>ok</html>'),('<html>ok</html>',False))
        self.assertEqual(decode_html(b'caf\xe9'),('caf\u00e9',True))

    def test_archive_mapping_is_numeric_and_path_safe(self):
        content=io.BytesIO()
        with zipfile.ZipFile(content,'w') as z:z.writestr('All_HTML/0002.txt','<p>test</p>')
        with zipfile.ZipFile(content) as z:
            index,_=html_index(z,dict(html_file_max_bytes=1024,archive_max_uncompressed_bytes=4096))
            self.assertEqual(index,{'2':'All_HTML/0002.txt'})
        malicious=io.BytesIO()
        with zipfile.ZipFile(malicious,'w') as z:z.writestr('../2.txt','bad')
        with zipfile.ZipFile(malicious) as z:
            with self.assertRaises(ValueError):html_index(z,dict(html_file_max_bytes=1024,archive_max_uncompressed_bytes=4096))

    def test_ambiguous_archive_serials_fail(self):
        content=io.BytesIO()
        with zipfile.ZipFile(content,'w') as z:
            z.writestr('a/2.txt','a');z.writestr('b/002.txt','b')
        with zipfile.ZipFile(content) as z:
            with self.assertRaises(ValueError):html_index(z,dict(html_file_max_bytes=1024,archive_max_uncompressed_bytes=4096))
