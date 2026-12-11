"""Full-test paired transitions and independent grouping sensitivity checks."""
import unittest
import numpy as np
import pandas as pd
from context_data import IDENTITIES,identity_components
from targeted_data import tenant_identities
from full_context_assessment import icann_identities,paired_deltas,transition_counts,audit_with_icann

class FullContextTests(unittest.TestCase):
    def test_transition_counts_reconcile_confusion_deltas_and_ties(self):
        y=np.array([0,0,0,1,1,1]);old=np.array([.5,.2,.8,.5,.1,.9]);new=np.array([.2,.5,.8,.2,.5,.9])
        t=transition_counts(y,old,new)
        self.assertEqual(t,dict(benign_false_positives_fixed=1,new_benign_false_positives=1,phishing_misses_fixed=1,new_phishing_misses=1,total_decisions_changed=4))
    def test_identical_scores_have_zero_paired_bootstrap_delta(self):
        y=np.array([0,1,0,1,0,1]);s=np.array([.1,.9,.7,.8,.2,.4]);groups=np.array([1,1,2,2,3,3])
        r=paired_deltas(y,s,s,groups,repeats=50)
        self.assertEqual(r['point'],dict(precision=0.,recall=0.,false_positive_rate=0.))
        self.assertTrue(all(v==[0.,0.] for v in r['intervals'].values()))
    def test_actual_icann_projection_merges_shared_platform_tenants(self):
        f=pd.DataFrame([{**{c:f'{c}{i}' for c in IDENTITIES},'ctx_private_suffix':1,'ctx_site_group':'tenant'+str(i)} for i in range(2)])
        tenant=tenant_identities(f);public=icann_identities(f,['https://a.netlify.app/login','https://b.netlify.app/'])
        self.assertEqual(len(set(identity_components(tenant))),2)
        self.assertEqual(len(set(identity_components(public))),1)
    def test_invalid_empty_domains_do_not_connect_unrelated_rows(self):
        f=pd.DataFrame([{c:f'{c}{i}' for c in IDENTITIES} for i in range(2)])
        public=icann_identities(f,['mailto:test@example.com','javascript:void(0)'])
        self.assertEqual(public.domain_group.tolist(),['',''])
        self.assertEqual(len(set(identity_components(public))),2)
    def test_extra_icann_links_preserve_existing_edges_and_transitive_overlap(self):
        ref=pd.DataFrame([{**{c:'ref-'+c for c in IDENTITIES},'icann_group':'provider'}])
        test=pd.DataFrame([{**{c:f'{c}{i}' for c in IDENTITIES},'icann_group':'provider' if i==0 else 'different'+str(i)} for i in range(3)])
        test.loc[1,'html_group']=test.loc[0,'html_group']
        novel,groups,flags,direct=audit_with_icann(test,[('training',ref)])
        self.assertEqual(novel.tolist(),[False,False,True]);self.assertEqual(groups[0],groups[1])

if __name__=='__main__':unittest.main()
