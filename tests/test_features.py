import math
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from features import extract_features,html_features,url_features,registered
from analysis import component_groups
import pandas as pd


class FeatureTests(unittest.TestCase):
    def test_url_measurements_and_offline_psl(self):
        f=url_features('https://login.example.org/account/verify?id=12&x=3')
        self.assertEqual(f['has_https'],1)
        self.assertEqual(f['subdomain_count'],1)
        self.assertEqual(f['query_parameter_count'],2)
        self.assertEqual(f['path_depth'],2)
        self.assertEqual(registered('a.b.example.co.uk'),'example.co.uk')
        self.assertNotEqual(registered('tenant-a.github.io'),registered('tenant-b.github.io'))

    def test_form_domains_are_compared_on_registered_domain(self):
        html='<form action="https://forms.other.test/save"><input type=password><input type=hidden></form>'
        f=html_features(html,'https://login.example.org')
        self.assertEqual(f['external_form_count'],1)
        self.assertEqual(f['password_input_count'],1)
        self.assertEqual(f['hidden_input_count'],1)
        self.assertEqual(html_features('<form action="https://auth.example.org/save"></form>',
                                     'https://login.example.org')['external_form_count'],0)

    def test_script_text_is_not_visible_text(self):
        f=html_features('<script>password password password</script><style>login</style><p>Hello</p>','https://example.org')
        self.assertEqual(f['login_terms_per_1k_chars'],0)
        self.assertEqual(f['script_count'],1)

    def test_caps_are_audited_and_full_hash_is_preserved(self):
        a=html_features('<p>Éva</p>'+'x'*100,'https://example.org',max_html_bytes=11)
        b=html_features('<p>Éva</p>'+'y'*100,'https://example.org',max_html_bytes=11)
        self.assertEqual(a['html_truncated'],1)
        self.assertNotEqual(a['html_group'],b['html_group'])
        self.assertEqual(a['html_prefix_group'],b['html_prefix_group'])

    def test_transitive_leakage_groups_connect_domains_and_html(self):
        rows=pd.DataFrame({'domain_group':['a','a','b','c'],'url_group':['1','2','3','4'],
                           'html_group':['h1','h2','h2','h3'],'html_prefix_group':['p1','p2','p2','p3']})
        groups=component_groups(rows)
        self.assertEqual(len(set(groups[:3])),1)
        self.assertNotEqual(groups[0],groups[3])

    def test_metadata_is_separate_and_raw_content_not_retained(self):
        row={'label':'phish','url':'https://sample.example.org/login','html':'<p>Verify</p>',
             'target':'Example Bank','sha256':'synthetic-id','date':'2025-01-01'}
        f=extract_features(row,'train-000.parquet',0)
        self.assertNotIn('url',f)
        self.assertNotIn('html',f)
        self.assertNotIn('target',f)
        self.assertEqual(f['target_available'],1)
        self.assertEqual(f['y'],1)


if __name__=='__main__':unittest.main()
