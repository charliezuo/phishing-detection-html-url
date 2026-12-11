"""Target provenance, tenant leakage and validation-only recall guard checks."""
import copy
import unittest
import pandas as pd
from targeted_acquire import demo_urls,sso_documents
from targeted_data import official_idp,tenant_identities,stratified_roles
from context_data import IDENTITIES,identity_components
from targeted_experiment import choose_candidate,benign_metrics

def candidates():
    def result(mult,recall,sso,hosted):return dict(multiplier=mult,prior_validation=dict(recall=recall),target_validation=[
        dict(slice='sso_provider_html',false_positive_rate=sso),dict(slice='hosted_demos',false_positive_rate=hosted)])
    return dict(matched_old_only=result(1,.9,.7,.7),augmented_x1=result(1,.86,.3,.3),augmented_x3=result(3,.8,.1,.1))

class TargetedTests(unittest.TestCase):
    def test_exact_provider_hosts_not_shared_user_content(self):
        self.assertTrue(official_idp('https://accounts.google.com/o/oauth2/v2/auth?client_id=x','GOOGLE'))
        self.assertFalse(official_idp('https://sites.google.com/view/login','GOOGLE'))
        self.assertFalse(official_idp('https://accounts.google.com.evil.example/login','GOOGLE'))
        self.assertFalse(official_idp('http://accounts.google.com/login','GOOGLE'))
        self.assertFalse(official_idp('https://github.com/example/project','GITHUB'))
        self.assertTrue(official_idp('https://github.com/login/oauth/authorize','GITHUB'))
    def test_catalog_html_and_markdown_only_explicit_demos(self):
        html='<a href="https://example.vercel.app/">View Demo</a><a href="https://evil.example/">View Demo</a>'
        self.assertEqual(demo_urls(html),['https://example.vercel.app/'])
        self.assertEqual(demo_urls('[View demo](https://official.netlify.app/)'),['https://official.netlify.app/'])
        self.assertEqual(demo_urls('[Marketing](https://not-a-demo.vercel.app/)'),[])
    def test_har_body_filter_rejects_unsuccessful_and_non_html(self):
        def entry(status,mime,url='https://accounts.google.com/signin'):return dict(request=dict(url=url),response=dict(status=status,content=dict(mimeType=mime,text='<html><body>Authentication</body></html>')))
        har=dict(log=dict(entries=[entry(200,'text/html'),entry(403,'text/html'),entry(200,'application/javascript'),entry(200,'text/html','https://evil.example/login')]))
        self.assertEqual(len(sso_documents(har,'service.example')),1)
    def test_private_tenants_separate_but_html_bridge_still_connects(self):
        f=pd.DataFrame([{**{c:f'{c}{i}' for c in IDENTITIES},'domain_group':'provider','ctx_site_group':'tenant'+str(i),'ctx_private_suffix':1} for i in range(3)])
        t=tenant_identities(f);self.assertEqual(len(set(identity_components(t))),3)
        t.loc[1,'html_group']=t.loc[0,'html_group'];self.assertEqual(len(set(identity_components(t))),2)
        self.assertEqual(f.domain_group.nunique(),1)
    def test_same_private_tenant_cannot_split(self):
        f=pd.DataFrame([{**{c:f'{c}{i}' for c in IDENTITIES},'domain_group':'provider','ctx_site_group':'same-tenant','ctx_private_suffix':1} for i in range(2)])
        self.assertEqual(len(set(identity_components(tenant_identities(f)))),1)
    def test_target_split_whole_groups_each_category_present(self):
        f=pd.DataFrame([dict(connected_group=i,source_sso_flow=int(i<10)) for i in range(20) for _ in range(2)])
        role=stratified_roles(f);self.assertTrue(role.equals(stratified_roles(f)))
        for r in ['train','validation','test']:self.assertEqual(set(f.loc[role.eq(r)].source_sso_flow),{0,1})
        self.assertTrue(all(role.loc[f.connected_group.eq(g)].nunique()==1 for g in f.connected_group.unique()))
    def test_guard_rejects_best_fpr_if_recall_loss_exceeds_budget(self):
        r=candidates();self.assertEqual(choose_candidate(r),'augmented_x1');self.assertFalse(r['augmented_x3']['recall_guard_pass'])
    def test_no_qualified_model_falls_back_and_tie_prefers_lower_weight(self):
        r=candidates();r['augmented_x1']['prior_validation']['recall']=.7;self.assertEqual(choose_candidate(r),'matched_old_only')
        r=candidates();r['augmented_x3']['prior_validation']['recall']=.87
        for s in r['augmented_x3']['target_validation']:s['false_positive_rate']=.3
        self.assertEqual(choose_candidate(r),'augmented_x1')
    def test_benign_only_report_does_not_invent_phishing_recall(self):
        import numpy as np
        r=benign_metrics(pd.DataFrame(dict(y=[0,0,0],connected_group=[1,2,3])),np.array([.7,.2,.1]))
        self.assertEqual(r['false_positives'],1);self.assertNotIn('recall',r);self.assertNotIn('precision',r)

if __name__=='__main__':unittest.main()
