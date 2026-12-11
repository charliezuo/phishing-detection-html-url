"""Identity quarantine and nested benign sampling, independent of model scores."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from context_data import IDENTITIES, identity_components
from dataio import sha_file
from diverse_extract import dump

COHORTS=['cohort_query','cohort_login_sso','cohort_sso_url','cohort_hosted_tenant']
EXACT=['url_group','html_group','html_prefix_group','ctx_normalized_text_group']

def membership_hash(keys):
    return hashlib.sha256('\n'.join(sorted(map(str,keys))).encode()).hexdigest()

def partition(base,new,seed=20261210):
    """Official test anchors components first; validation then quarantines base."""
    base=base.copy();new=new.copy()
    allrows=pd.concat([base,new],ignore_index=True)
    groups=identity_components(allrows)
    base['connected_group']=groups[:len(base)]
    new['connected_group']=groups[len(base):]
    test=new.loc[new.official_split.eq('test')].copy()
    blocked=set(test.connected_group)
    btest=base.connected_group.isin(blocked)
    ntest=new.connected_group.isin(blocked)&new.official_split.eq('trainval')
    eligible=new.loc[new.official_split.eq('trainval')&~ntest].copy()
    splitter=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed)
    ti,vi=next(splitter.split(eligible,eligible.y,eligible.connected_group))
    train=eligible.iloc[ti].copy();validation=eligible.iloc[vi].copy()
    if validation.y.nunique()!=2 or train.y.nunique()!=2:raise ValueError('Predeclared split lacks a class')
    bval=base.connected_group.isin(set(validation.connected_group))
    retained=base.loc[~btest&~bval].copy()
    audit=dict(original_base_rows=len(base),base_test_quarantine=int(btest.sum()),
        base_validation_quarantine=int((bval&~btest).sum()),new_test_quarantine=int(ntest.sum()),
        base_retained_rows=len(retained),new_training_rows=len(train),validation_rows=len(validation),test_rows=len(test))
    return retained,train,validation,test,audit

def exact_prior_mask(frame,references):
    result=np.zeros(len(frame),dtype=bool)
    for col in EXACT:
        seen=set()
        for ref in references:
            if col in ref:seen.update(ref[col].dropna().loc[lambda x:x.ne('')])
        result|=frame[col].fillna('').ne('').to_numpy()&frame[col].isin(seen).to_numpy()
    return result

def clean_training(base,new):
    """Core takes precedence; conflicting identical URL/full HTML pairs are excluded."""
    joined=pd.concat([base,new],ignore_index=True)
    contradictory=joined.groupby(['url_group','html_group']).y.transform('nunique').gt(1)
    duplicate=joined.duplicated(['url_group','html_group','y'])
    keep=~contradictory&~duplicate
    return joined.iloc[:len(base)].loc[keep.iloc[:len(base)]].copy(),joined.iloc[len(base):].loc[keep.iloc[len(base):]].copy(),dict(
        contradictory_training_rows=int(contradictory.sum()),duplicate_training_rows=int((duplicate&~contradictory).sum()))

def nested_benign(frame,fractions,seed):
    benign=frame.loc[frame.y.eq(0)].copy()
    rows=[]
    for group,part in benign.groupby('connected_group',sort=True):
        category=next((c for c in ['cohort_hosted_tenant','cohort_query','cohort_login_sso'] if part[c].any()),'other')
        rows.append(dict(group=group,category=category,rows=len(part)))
    groups=pd.DataFrame(rows,columns=['group','category','rows']);rng=np.random.default_rng(seed)
    orders=[]
    for category,part in groups.groupby('category',sort=True):
        orders.append(part.iloc[rng.permutation(len(part))])
    selected={}
    for fraction in fractions:
        chosen=set()
        for part in orders:
            target=int(np.ceil(fraction*part.rows.sum()))
            if target:
                count=min(len(part),int(np.searchsorted(part.rows.cumsum(),target,side='left'))+1)
                chosen.update(part.iloc[:count].group)
        selected[fraction]=benign.loc[benign.connected_group.isin(chosen)].copy()
    return selected

def load_new(root):
    root=Path(root);parts=[]
    manifest=json.loads((root/'data/raw/phish360/source_manifest.json').read_text(encoding='utf-8'))
    sources={f['name']:f['sha256'] for f in manifest['files']}
    from diverse_extract import BUNDLE
    for path in sorted((root/'data/derived/benign_learning_v4/extracted').glob('*.parquet')):
        receipt=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        if receipt['sha256']!=sha_file(path):raise ValueError('New extraction checksum differs')
        if receipt['identity']['extractor_sha256']!=sha_file(root/'src/diverse_extract.py'):raise ValueError('Extractor changed')
        if receipt['identity']['bundle_manifest_sha256']!=sha_file(root/BUNDLE/'manifest.json'):raise ValueError('Frozen bundle changed')
        part=pd.read_parquet(path)
        if len(part)!=receipt['rows'] or set(part.source_shard.map(sources))!={receipt['identity']['source_sha256']}:
            raise ValueError('Extraction source receipt differs')
        parts.append(part)
    frame=pd.concat(parts,ignore_index=True)
    if len(frame)!=10748 or frame.sample_key.nunique()!=10748:raise ValueError('Incomplete new corpus')
    return frame

def prepare(root):
    root=Path(root);directory=root/'data/derived/benign_learning_v4';directory.mkdir(exist_ok=True)
    base=pd.read_parquet(root/'data/derived/context_v2/expanded.parquet')
    if 'y' not in base:base['y']=base.label.astype(int)
    base['dataset_source']='phreshphish'
    base['sample_key']=['phresh:'+str(s)+':'+str(i) for s,i in zip(base.source_shard,base.source_row)]
    # URL-only projection recovers cohort proxies; no raw HTML is reparsed here.
    import pyarrow.parquet as pq
    from diverse_extract import cohort_flags
    for shard,part in base.groupby('source_shard'):
        urls=pq.read_table(root/'data/raw'/shard,columns=['url']).column('url').to_pylist()
        for idx,row in part.iterrows():
            flags=cohort_flags(str(urls[int(row.source_row)] or ''),row)
            for c,v in flags.items():base.loc[idx,c]=v
    new=load_new(root)
    base,train,validation,test,audit=partition(base,new)
    refs=[];hashes={}
    for path in sorted((root/'data/derived/context_v2/extracted').glob('*.parquet')):
        refs.append(('prior_train_dev',pd.read_parquet(path,columns=IDENTITIES)))
        hashes[str(path.relative_to(root))]=sha_file(path)
    old=root/'data/derived/official_test_features.parquet'
    oldtest=pd.read_parquet(old,columns=IDENTITIES[:4]);refs.append(('prior_official_test',oldtest));hashes[str(old.relative_to(root))]=sha_file(old)
    cp=root/'data/derived/compphish_v4/private_predictions.parquet'
    comp=pd.read_parquet(cp,columns=IDENTITIES);refs.append(('prior_compphish',comp));hashes[str(cp.relative_to(root))]=sha_file(cp)
    seen=exact_prior_mask(train,[oldtest,comp]);audit['new_training_prior_capture_quarantine']=int(seen.sum())
    train=train.loc[~seen].copy()
    base,train,clean=clean_training(base,train);audit.update(clean)
    for name,frame in [('base',base),('new_train',train),('validation',validation),('test',test)]:
        frame.sort_values('sample_key').reset_index(drop=True).to_parquet(directory/(name+'.parquet'),index=False)
    # Prior exposures are audited without consulting old scores or labels.
    from compphish_external import identity_audit
    novel,groups,flags,direct=identity_audit(test,refs)
    test=test.sort_values('sample_key').reset_index(drop=True)
    # Recompute after canonical order so masks cannot silently drift.
    novel,groups,flags,direct=identity_audit(test,refs)
    test['novel_to_prior']=novel
    test.to_parquet(directory/'test.parquet',index=False)
    audit.update(base_final_rows=len(base),new_final_rows=len(train),novel_test_rows=int(novel.sum()),
        prior_overlap={k:int(v.sum()) for k,v in flags.items()},direct_prior_matches=direct,prior_cache_sha256=hashes)
    for a,b in [(base,validation),(base,test),(train,validation),(train,test),(validation,test)]:
        if set(a.connected_group)&set(b.connected_group):raise AssertionError('Fit/assessment identity overlap')
    populations=[]
    for name,frame in [('base',base),('new_train',train),('validation',validation),('test',test),('test_novel',test.loc[test.novel_to_prior])]:
        for label in [0,1]:
            part=frame.loc[frame.y.eq(label)]
            populations.append(dict(population=name,label=label,rows=len(part),groups=part.connected_group.nunique(),**{c:int(part[c].sum()) for c in COHORTS}))
    audit['populations']=populations
    audit['partitions_sha256']={n:sha_file(directory/(n+'.parquet')) for n in ['base','new_train','validation','test']}
    dump(directory/'partition_audit.json',audit)
    print(json.dumps({k:v for k,v in audit.items() if k not in ['populations','prior_cache_sha256']},indent=2),flush=True)
    return audit
