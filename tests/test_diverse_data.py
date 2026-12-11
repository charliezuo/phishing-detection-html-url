"""Safety properties of the learning curves, using meaningful synthetic bridges."""
import unittest
import numpy as np
import pandas as pd
from context_data import IDENTITIES
from diverse_data import COHORTS,partition,nested_benign,exact_prior_mask,clean_training,membership_hash

def records(n,prefix):
    return pd.DataFrame([dict(sample_key=f'{prefix}{i}',y=i%2,connected_group=i,official_split='trainval',
        **{c:f'{prefix}_{c}_{i}' for c in IDENTITIES},**{c:int(i%3==0) for c in COHORTS}) for i in range(n)])

class DiverseTests(unittest.TestCase):
    def test_test_bridge_quarantines_base_and_new(self):
        base=records(8,'b');new=records(60,'n');new.loc[0,'official_split']='test'
        base.loc[0,'domain_group']=new.loc[0,'domain_group']
        new.loc[1,'html_group']=base.loc[0,'html_group']
        b,t,v,te,a=partition(base,new)
        self.assertNotIn('b0',set(b.sample_key));self.assertNotIn('n1',set(t.sample_key)|set(v.sample_key))
        self.assertEqual(a['new_test_quarantine'],1)
        self.assertFalse(set(t.connected_group)&set(v.connected_group))
    def test_nested_whole_groups_deterministic(self):
        f=records(80,'n');f['y']=0;f['connected_group']=np.arange(80)//3
        a=nested_benign(f,[0,.25,.5,.75,1],42);b=nested_benign(f,[0,.25,.5,.75,1],42)
        self.assertEqual(len(a[0]),0);self.assertEqual(len(a[1]),80)
        prior=set()
        for frac,part in a.items():
            now=set(part.sample_key);self.assertTrue(prior<=now);prior=now
            self.assertEqual(now,set(b[frac].sample_key))
            for group in part.connected_group.unique():self.assertEqual(len(part.loc[part.connected_group.eq(group)]),len(f.loc[f.connected_group.eq(group)]))
    def test_prior_capture_filter_does_not_filter_shared_domain_alone(self):
        f=records(4,'n');ref=f.iloc[:1].copy();f.loc[1,'domain_group']=ref.iloc[0].domain_group
        f.loc[2,'ctx_normalized_text_group']=ref.iloc[0].ctx_normalized_text_group
        self.assertEqual(exact_prior_mask(f,[ref]).tolist(),[True,False,True,False])
    def test_conflicts_removed_core_duplicate_wins(self):
        b=records(3,'b');n=records(3,'n')
        for c in ['url_group','html_group']:n.loc[0,c]=b.loc[0,c];n.loc[1,c]=b.loc[1,c]
        n.loc[1,'y']=0
        bb,nn,a=clean_training(b,n)
        self.assertIn('b0',set(bb.sample_key));self.assertNotIn('n0',set(nn.sample_key))
        self.assertNotIn('b1',set(bb.sample_key));self.assertNotIn('n1',set(nn.sample_key))
        self.assertEqual(a['contradictory_training_rows'],2)
    def test_membership_order_independent(self):
        self.assertEqual(membership_hash(['a','b']),membership_hash(['b','a']))
        self.assertNotEqual(membership_hash(['a']),membership_hash(['b']))
    def test_identical_endpoints_share_actual_fits_and_phish_stays_fixed(self):
        from benign_learning import make_jobs
        base=records(10,'b');base['dataset_source']='phreshphish'
        new=records(80,'n');new['dataset_source']='phish360'
        jobs,aliases=make_jobs(base,new,dict(fractions=[0,.25,.5,.75,1],sampling_seeds=[42,123,20261210]))
        for fraction in [0,1]:
            self.assertEqual(len({a['key'] for a in aliases if a['fraction']==fraction}),1)
        phish=set(new.loc[new.y.eq(1)].sample_key)
        for a in aliases:
            if a['kind']=='benign_curve':self.assertTrue(phish<=set(jobs[a['key']].sample_key))
        self.assertTrue(all(f.sample_key.tolist()==sorted(f.sample_key) for f in jobs.values()))
    def test_empty_hash_is_not_a_capture_match(self):
        f=records(2,'n');ref=records(2,'r')
        for c in ['url_group','html_group','html_prefix_group','ctx_normalized_text_group']:f[c]='';ref[c]=''
        self.assertFalse(exact_prior_mask(f,[ref]).any())

if __name__=='__main__':unittest.main()
