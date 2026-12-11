"""Provenance screening and tenant-aware, whole-component targeted holdouts."""
import json
from pathlib import Path
import re
from urllib.parse import urlsplit
import numpy as np
import pandas as pd
from context_data import IDENTITIES,identity_components
from context_runtime import ContextPhishingModel
from diverse_extract import BUNDLE,cohort_flags,dump
from diverse_data import exact_prior_mask,clean_training,membership_hash
from dataio import sha_file
from targeted_acquire import STAGE,HOSTED_ROOTS,under

IDP_HOSTS={
 'GOOGLE':{'accounts.google.com'},'APPLE':{'appleid.apple.com','idmsa.apple.com'},
 'FACEBOOK':{'facebook.com','www.facebook.com','m.facebook.com','mbasic.facebook.com','web.facebook.com'},
 'MICROSOFT':{'login.microsoftonline.com','login.live.com','login.microsoft.com','account.live.com'},
 'GITHUB':{'github.com'},'LINKEDIN':{'www.linkedin.com','linkedin.com'},
 'TWITTER':{'api.twitter.com','twitter.com','x.com','api.x.com'},
 'QQ':{'graph.qq.com','xui.ptlogin2.qq.com','ssl.ptlogin2.qq.com','ui.ptlogin2.qq.com','ptlogin2.qq.com'},
 'WECHAT':{'open.weixin.qq.com','open.wechat.com'},
 'SINA_WEIBO':{'api.weibo.com','passport.weibo.com','weibo.com','open.weibo.com'},
 'BAIDU':{'openapi.baidu.com','passport.baidu.com'}}

def official_idp(url,provider):
    try:
        p=urlsplit(url)
        key='TWITTER' if str(provider).startswith('TWITTER') else provider
        if p.scheme!='https' or p.hostname not in IDP_HOSTS.get(key,set()):return False
        if key=='GITHUB':return bool(re.match(r'^/(?:login|session|signin|oauth|two-factor|account)',p.path))
        if key=='FACEBOOK':return bool(re.search(r'(?i)(?:oauth|login|checkpoint|dialog|recover)',p.path))
        return True
    except ValueError:return False

def tenant_identities(frame):
    """Private PSL tenant replaces coarse provider root; URL/HTML/text still connect."""
    frame=frame.copy()
    private=frame.ctx_private_suffix.eq(1)&frame.ctx_site_group.fillna('').ne('')
    frame.loc[private,'domain_group']='private-tenant:'+frame.loc[private,'ctx_site_group'].astype(str)
    return frame

def stratified_roles(new,seed=20261210):
    """Reserve20% test and20% validation groups within the two target categories."""
    category={}
    for group,part in new.groupby('connected_group',sort=True):
        category[group]='sso' if part.source_sso_flow.eq(1).any() else 'hosted'
    rng=np.random.default_rng(seed);roles={}
    for kind in ['sso','hosted']:
        groups=np.array(sorted(g for g,c in category.items() if c==kind))
        if len(groups)<5:raise ValueError('Insufficient independent '+kind+' groups for train/validation/test')
        groups=groups[rng.permutation(len(groups))];n=max(1,int(np.floor(.2*len(groups))))
        for i,g in enumerate(groups):roles[g]='test' if i<n else 'validation' if i<2*n else 'train'
    return new.connected_group.map(roles)

def extract(root):
    root=Path(root);source=root/'data/raw'/STAGE/'private_captures.parquet'
    audit=json.loads((source.parent/'acquisition_audit.json').read_text(encoding='utf-8'))
    if sha_file(source)!=audit['captures_sha256']:raise ValueError('Captured source checksum differs')
    directory=root/'data/derived'/STAGE/'extracted';directory.mkdir(parents=True,exist_ok=True)
    captures=pd.read_parquet(source);runtime=ContextPhishingModel(root/BUNDLE)
    identity=dict(captures_sha256=sha_file(source),extractor_sha256=sha_file(Path(__file__)),frozen_bundle_manifest_sha256=sha_file(root/BUNDLE/'manifest.json'))
    screened=[];rejected=[]
    for idx,row in captures.iterrows():
        ok=official_idp(row.url,row.source_provider) if row.source_sso_flow else under(urlsplit(row.url).hostname or '',HOSTED_ROOTS)
        if ok:screened.append(idx)
        else:rejected.append(dict(source_id=row.source_id,reason='not an approved exact IdP authentication host/path'))
    valid=captures.loc[screened].reset_index(drop=True)
    for chunk,start in enumerate(range(0,len(valid),100)):
        path=directory/f'chunk_{chunk:03d}.parquet';receipt=path.with_suffix('.json')
        if path.exists() and receipt.exists():
            pin=json.loads(receipt.read_text(encoding='utf-8'))
            if pin['identity']!=identity or pin['sha256']!=sha_file(path):raise ValueError('Target feature cache differs')
            continue
        records=[]
        for _,row in valid.iloc[start:start+100].iterrows():
            measured=runtime.extract_page(row.url,row.html)
            records.append(dict(**measured,**cohort_flags(row.url,measured),y=0,url=row.url,sample_key=row.source_id,
                dataset_source=STAGE,source_kind=row.source_kind,source_sso_flow=int(row.source_sso_flow),source_hosted_demo=int(row.source_hosted_demo),
                source_provider=row.source_provider,source_context=row.source_context,source_id=row.source_id))
        pd.DataFrame(records).to_parquet(path,index=False);dump(receipt,dict(identity=identity,rows=len(records),sha256=sha_file(path)))
        print('Targeted feature chunk',chunk,'rows',len(records),flush=True)
    dump(directory.parent/'screening_audit.json',dict(captured_rows=len(captures),screened_rows=len(valid),rejected=len(rejected),rejections=rejected,
        identity=identity,screening='Exact official IdP authentication hosts/path; platform-catalog provenance for hosted demos. No score-based filtering.'))
    return valid

def prepare(root):
    root=Path(root);directory=root/'data/derived'/STAGE;models=root/'artifacts/models'/STAGE
    plan=json.loads((models/'prespecified_protocol.json').read_text(encoding='utf-8'))
    parts=[]
    for path in sorted((directory/'extracted').glob('*.parquet')):
        pin=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        if pin['sha256']!=sha_file(path) or pin['identity']['extractor_sha256']!=sha_file(Path(__file__)):raise ValueError('Target extraction changed')
        parts.append(pd.read_parquet(path))
    new=pd.concat(parts,ignore_index=True).sort_values('sample_key').reset_index(drop=True)
    source_screen=json.loads((directory/'screening_audit.json').read_text(encoding='utf-8'))
    if len(new)!=source_screen['screened_rows'] or not new.sample_key.is_unique:raise ValueError('Incomplete targeted features')
    previous=root/'data/derived/benign_learning_v4'
    base=pd.concat([pd.read_parquet(previous/(n+'.parquet')) for n in ['base','new_train']],ignore_index=True)
    oldval=pd.read_parquet(previous/'validation.parquet');oldtest=pd.read_parquet(previous/'test.parquet')
    references=[oldtest,pd.read_parquet(root/'data/derived/compphish_v4/private_predictions.parquet',columns=IDENTITIES)]
    seen=exact_prior_mask(new,references);new=new.loc[~seen].copy()
    # Identical source copies are excluded before selecting components; targets never relabel old pairs.
    new=new.loc[~new.duplicated(['url_group','html_group','y'])].copy()
    base,new,clean=clean_training(base,new)
    allrows=tenant_identities(pd.concat([base,new,oldval,oldtest],ignore_index=True));groups=identity_components(allrows)
    frames=[];start=0
    for part in [base,new,oldval,oldtest]:
        f=allrows.iloc[start:start+len(part)].copy();f['connected_group']=groups[start:start+len(part)];frames.append(f);start+=len(part)
    base,new,oldval,oldtest=frames
    roles=stratified_roles(new,plan['split_seed']);new['role']=roles.to_numpy()
    validation=new.loc[new.role.eq('validation')].copy();test=new.loc[new.role.eq('test')].copy();train=new.loc[new.role.eq('train')].copy()
    blocked=set(validation.connected_group)|set(test.connected_group)
    purged=base.connected_group.isin(blocked);base=base.loc[~purged].copy()
    fitgroups=set(base.connected_group)|set(train.connected_group)
    # Historical benchmark subsets are fixed by identities before obtaining predictions.
    oldval=oldval.loc[~oldval.connected_group.isin(fitgroups|set(test.connected_group))].copy()
    selection_groups=set(validation.connected_group)|set(oldval.connected_group)
    oldtest=oldtest.loc[~oldtest.connected_group.isin(fitgroups|selection_groups)].copy()
    for name,frame in [('base',base),('new_train',train),('validation',validation),('test',test),('prior_validation_eligible',oldval),('prior_test_eligible',oldtest)]:
        frame.sort_values('sample_key').reset_index(drop=True).to_parquet(directory/(name+'.parquet'),index=False)
    audit=dict(prior_training_rows=30213,prior_training_purged_for_new_assessments=int(purged.sum()),base_retained=len(base),
        prior_capture_matches_excluded=int(seen.sum()),training_deduplication=clean,screening=source_screen,
        populations=[dict(population=name,rows=len(f),benign=int(f.y.eq(0).sum()),phishing=int(f.y.eq(1).sum()),groups=f.connected_group.nunique(),
            sso=int(f.source_sso_flow.fillna(0).sum()) if 'source_sso_flow' in f else 0,
            hosted=int(f.source_hosted_demo.fillna(0).sum()) if 'source_hosted_demo' in f else 0) for name,f in
            [('base',base),('new_train',train),('validation',validation),('test',test),('prior_validation_eligible',oldval),('prior_test_eligible',oldtest)]],
        grouping='Private PSL tenant replaces ICANN provider root; all remaining six identities and cross-row bridges retained. Identity graph includes previous validation/test.',
        partitions_sha256={n:sha_file(directory/(n+'.parquet')) for n in ['base','new_train','validation','test','prior_validation_eligible','prior_test_eligible']})
    for a,b in [(base,validation),(base,test),(train,validation),(train,test),(validation,test)]:
        if set(a.connected_group)&set(b.connected_group):raise AssertionError('Target split overlap')
    dump(directory/'partition_audit.json',audit)
    print('Target partitions',audit['populations'],flush=True)
    return audit
