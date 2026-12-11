"""Frozen v5/v4 comparison on all168060 original test rows; no fitting."""
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from context_data import IDENTITIES,identity_components
from context_runtime import ContextPhishingModel
from dataio import sha_file
from diverse_data import membership_hash
from diverse_extract import dump
from full_context_extract import STAGE,PLAN,load_plan,load_features
from targeted_data import tenant_identities
from domain_reputation import ICANN,parsed_host
from features import fingerprint
from compphish_external import identity_audit,metrics,group_intervals

def restore_urls(root,frame):
    """Read URL columns only to audit public-suffix grouping; never fetch websites."""
    root=Path(root);urls=pd.Series('',index=frame.index,dtype='str')
    if 'url' in frame:
        urls=frame.url.fillna('').copy()
    missing=urls.eq('')
    if missing.any():
        for shard,part in frame.loc[missing].groupby('source_shard'):
            path=root/'data/raw'/str(shard)
            if str(shard).startswith('test-'):path=root/'data/raw/official_test'/str(shard)
            col='url'
            if str(shard).startswith('Phish360_'):path=root/'data/raw/phish360'/str(shard);col='URL'
            captured=pq.read_table(path,columns=[col]).column(col).to_pylist()
            urls.loc[part.index]=[str(captured[int(i)] or '') for i in part.source_row]
    return urls

def icann_identities(frame,urls):
    frame=frame.copy();groups=[]
    for u in urls:
        _,host=parsed_host(u)
        if host:
            public=ICANN(host);groups.append(fingerprint(public.top_domain_under_public_suffix or host))
        else:groups.append('')
    frame['domain_group']=groups
    return frame

def audit_with_icann(external,references):
    """Add public-domain links without discarding any tenant-aware identity edges."""
    columns=IDENTITIES+['icann_group'];frames=[]
    for role,part in references:
        copy=part[columns].fillna('').copy();copy['_role']=role;frames.append(copy)
    reference=pd.concat(frames,ignore_index=True);tests=external[columns].fillna('').copy();tests['_role']='external'
    allrows=pd.concat([reference,tests],ignore_index=True);components=identity_components(allrows,columns)
    testgroups=components[len(reference):];flags={}
    for role in reference._role.unique():
        seen=set(components[allrows._role.eq(role).to_numpy()]);flags[role]=np.isin(testgroups,list(seen))
    any_seen=np.zeros(len(external),bool)
    for m in flags.values():any_seen|=m
    direct={col:int(external[col].fillna('').ne('').mul(external[col].isin(set(reference.loc[reference[col].ne(''),col]))).sum()) for col in columns}
    return ~any_seen,testgroups,flags,direct

def references(root,plan):
    root=Path(root);previous=root/'data/derived/benign_learning_v4';target=root/'data/derived/targeted_benign_v5'
    v4=pd.concat([pd.read_parquet(previous/(n+'.parquet')) for n in ['base','new_train']],ignore_index=True)
    new=pd.concat([pd.read_parquet(p) for p in sorted((target/'extracted').glob('*.parquet'))],ignore_index=True)
    lookup=pd.concat([v4,new],ignore_index=True).set_index('sample_key',drop=False)
    if not lookup.index.is_unique:raise ValueError('Training source lookup has ambiguous sample keys')
    manifest=json.loads((root/plan['models']['expanded_v4']['bundle']/'manifest.json').read_text(encoding='utf-8'))
    if membership_hash(v4.sample_key)!=manifest['training_identity']['membership_sha256']:raise ValueError('v4 training membership differs')
    membership=root/'artifacts/models/targeted_benign_v5/augmented_x3/private_membership.parquet'
    members=pd.read_parquet(membership)
    selected_manifest=json.loads((root/plan['models']['targeted_v5']['bundle']/'manifest.json').read_text(encoding='utf-8'))
    if membership_hash(members.sample_key)!=selected_manifest['training_identity']['membership_sha256']:raise ValueError('v5 training membership differs')
    v5=lookup.loc[members.sample_key].reset_index(drop=True)
    if not np.array_equal(v5.y.to_numpy(),members.y.to_numpy()):raise ValueError('v5 source labels differ from saved membership')
    v4val=pd.read_parquet(previous/'validation.parquet')
    targetval=pd.read_parquet(target/'validation.parquet')
    # Restore original metadata from the extraction lookup for targeted validation.
    targetval=lookup.loc[targetval.sample_key].reset_index(drop=True)
    priorval=pd.read_parquet(target/'prior_validation_eligible.parquet')
    refs=[('v4_training',v4),('v5_training',v5),('v4_validation',v4val),
          ('v5_validation',pd.concat([targetval,priorval],ignore_index=True))]
    hashes={str(membership.relative_to(root)):sha_file(membership)}
    for p in [previous/'base.parquet',previous/'new_train.parquet',previous/'validation.parquet',target/'validation.parquet',target/'prior_validation_eligible.parquet']:
        hashes[str(p.relative_to(root))]=sha_file(p)
    return refs,hashes

def paired_deltas(y,old,new,groups,repeats=1000):
    """Paired whole-component bootstrap; metric differences reported in points."""
    if not len(y):return dict(repeats=0,point={},intervals={})
    y=np.asarray(y);codes=np.unique(groups,return_inverse=True)[1];counts=np.zeros((codes.max()+1,8),dtype=int)
    for offset,s in [(0,old),(4,new)]:
        p=s>=.5
        for i,m in enumerate([p&(y==1),p&(y==0),~p&(y==1),~p&(y==0)]):counts[:,offset+i]=np.bincount(codes,weights=m,minlength=len(counts)).astype(int)
    def compute(v):
        a,b,c,d=v
        return dict(precision=a/(a+b) if a+b else np.nan,recall=a/(a+c) if a+c else np.nan,
            false_positive_rate=b/(b+d) if b+d else np.nan)
    oldm=compute(counts.sum(axis=0)[:4]);newm=compute(counts.sum(axis=0)[4:]);rng=np.random.default_rng(20261210)
    values={k:[] for k in oldm}
    for _ in range(repeats):
        sample=counts[rng.integers(0,len(counts),len(counts))].sum(axis=0);a=compute(sample[:4]);b=compute(sample[4:])
        for k in values:
            if np.isfinite(a[k]) and np.isfinite(b[k]):values[k].append(100*(b[k]-a[k]))
    return dict(repeats=repeats,point={k:float(100*(newm[k]-oldm[k])) if np.isfinite(oldm[k]) and np.isfinite(newm[k]) else None for k in oldm},
        intervals={k:[float(np.percentile(v,2.5)),float(np.percentile(v,97.5))] if v else None for k,v in values.items()})

def transition_counts(y,old,new):
    a=old>=.5;b=new>=.5
    return dict(benign_false_positives_fixed=int(((y==0)&a&~b).sum()),new_benign_false_positives=int(((y==0)&~a&b).sum()),
        phishing_misses_fixed=int(((y==1)&~a&b).sum()),new_phishing_misses=int(((y==1)&a&~b).sum()),total_decisions_changed=int((a!=b).sum()))

def assess(root):
    root=Path(root);plan=load_plan(root);directory=root/'data/derived'/STAGE;reports=root/'artifacts/reports'
    frame=load_features(root);print('All168060 rows aligned to original source/cache',flush=True)
    refs,reference_hashes=references(root,plan)
    tenant_frame=tenant_identities(frame)
    novel,groups,flags,direct=identity_audit(tenant_frame,[(name,tenant_identities(f)) for name,f in refs])
    print('Tenant-aware overlap audit complete; novel',int(novel.sum()),flush=True)
    public_frame=tenant_frame.copy();public_frame['icann_group']=icann_identities(frame,restore_urls(root,frame)).domain_group.to_numpy()
    public_refs=[]
    for name,f in refs:
        p=tenant_identities(f);p['icann_group']=icann_identities(f,restore_urls(root,f)).domain_group.to_numpy();public_refs.append((name,p))
    conservative,cgroups,cflags,cdirect=audit_with_icann(public_frame,public_refs)
    if np.any(conservative&~novel):raise AssertionError('Adding ICANN edges unexpectedly created novel rows')
    print('Conservative ICANN audit complete; novel',int(conservative.sum()),flush=True)
    # The legacy domain_group already uses private suffixes. The ICANN audit
    # explicitly rebuilds registrable public-domain roots from URL projections.
    masks={'all_original_test':np.ones(len(frame),bool),'outside_fit_validation_tenant':novel,'outside_fit_validation_icann':conservative,
        'query_present':frame.cohort_query.eq(1).to_numpy(),'login_sso_proxy':frame.cohort_login_sso.eq(1).to_numpy(),
        'strict_sso_query':frame.cohort_sso_url.eq(1).to_numpy(),'hosted_tenant_proxy':frame.cohort_hosted_tenant.eq(1).to_numpy(),
        'complete_html_prefix':frame.ctx_html_truncated.eq(0).to_numpy(),'truncated_html':frame.ctx_html_truncated.eq(1).to_numpy(),
        'body_not_seen':frame.ctx_body_seen.eq(0).to_numpy()}
    probabilities={};results={};rows=[];timings={}
    x=frame[plan['columns']].to_numpy(float);y=frame.y.to_numpy(int)
    for name,descriptor in plan['models'].items():
        model=ContextPhishingModel(root/descriptor['bundle']);started=time.perf_counter()
        s=model.predict_features(x)[0];elapsed=time.perf_counter()-started
        if len(s)!=168060 or not np.isfinite(s).all():raise ValueError('Invalid full-test scores')
        probabilities[name]=s;timings[name]=dict(prediction_seconds=elapsed,preextracted_rows=len(s),
            milliseconds_per_row=elapsed/len(s)*1000,extraction_load_network_queue_excluded=True,
            model_bytes=(root/descriptor['bundle']/'model.txt').stat().st_size)
        results[name]={}
        for population,mask in masks.items():
            m=metrics(y[mask],s[mask],.5);results[name][population]=m;rows.append(dict(model=name,population=population,threshold=.5,**m))
        print('Scored',name,'primary',results[name]['all_original_test'],flush=True)
    private=frame[['sample_key','source_shard','source_row','sample_id','y','collection_date']].copy()
    private['outside_fit_validation_tenant']=novel;private['outside_fit_validation_icann']=conservative;private['tenant_component']=groups
    for name,s in probabilities.items():private[name+'_score']=s
    private.to_parquet(directory/'private_predictions.parquet',index=False)
    paired={};intervals={}
    for population,mask in [('all_original_test',masks['all_original_test']),('outside_fit_validation_tenant',novel)]:
        paired[population]=dict(transitions=transition_counts(y[mask],probabilities['expanded_v4'][mask],probabilities['targeted_v5'][mask]),
            bootstrap_delta_points=paired_deltas(y[mask],probabilities['expanded_v4'][mask],probabilities['targeted_v5'][mask],groups[mask]))
        intervals[population]={name:group_intervals(y[mask],s[mask],groups[mask],.5) for name,s in probabilities.items()}
    dates=pd.to_datetime(frame.collection_date,errors='coerce',utc=True,format='mixed');months=dates.dt.strftime('%Y-%m').fillna('unknown')
    monthly=[]
    for month in sorted(months.unique()):
        mask=months.eq(month).to_numpy()
        for name,s in probabilities.items():monthly.append(dict(month=month,model=name,**metrics(y[mask],s[mask],.5)))
    quality=[dict(label=label,rows=len(p),truncated=int(p.ctx_html_truncated.sum()),parse_failed=int(p.ctx_html_parse_failed.sum()),
        missing=int(p.ctx_html_missing.sum()),body_not_seen=int(p.ctx_body_seen.eq(0).sum())) for label,p in frame.groupby('y')]
    duplicates=int(frame.duplicated(['url_group','html_group']).sum())
    contradictions=int(frame.groupby(['url_group','html_group']).y.transform('nunique').gt(1).sum())
    # Raw/string and model reload checks use one original capture per source file.
    parity=0;selected=ContextPhishingModel(root/plan['models']['targeted_v5']['bundle'])
    for shard,part in frame.groupby('source_shard',sort=True):
        first=next(pq.ParquetFile(root/'data/raw/official_test'/shard).iter_batches(batch_size=1,columns=['url','html'])).to_pylist()[0]
        measured=selected.extract_page(first['url'],first['html']);expected=part.iloc[0]
        if not np.allclose([measured[c] for c in plan['columns']],expected[plan['columns']].to_numpy(float),rtol=0,atol=1e-12):raise AssertionError('Raw source feature parity failed')
        idx=part.index[0];score=selected.predict_features([measured[c] for c in plan['columns']])[0][0]
        if abs(score-probabilities['targeted_v5'][idx])>1e-12:raise AssertionError('Raw source score parity failed')
        parity+=1
    load_plan(root) # verifies saved model and driver hashes again
    result=dict(schema_version=1,plan=plan,plan_sha256=sha_file(root/PLAN),primary_population_rows=len(frame),
        classifiers_refitted=False,thresholds_retuned=False,primary_test_rows_removed=0,original_row_label_and_hash_alignment_verified=True,
        full_context_features_sha256=sha_file(directory/'features.parquet'),metrics=results,paired=paired,group_bootstrap95=intervals,
        overlap=dict(reference_cache_sha256=reference_hashes,reference_rows=sum(len(f) for _,f in refs),
            tenant_aware=dict(outside_fit_validation_rows=int(novel.sum()),per_role_connected_rows={n:int(m.sum()) for n,m in flags.items()},direct_matches=direct),
            conservative_icann=dict(outside_fit_validation_rows=int(conservative.sum()),per_role_connected_rows={n:int(m.sum()) for n,m in cflags.items()},direct_matches=cdirect),
            caveat='Outside fit/validation identifies nonoverlap with available identity keys, not independence from historical inspection or all similar kits. Legacy domain_group already used private PSL; the extra ICANN audit is explicitly rebuilt from URL columns.'),
        quality=quality,duplicates_after_first=duplicates,rows_in_contradictory_URL_HTML_pairs=contradictions,
        timing=timings,raw_parity_pages=parity,previous_model_manifests_unchanged=True,
        assessment_implementation_sha256=sha_file(Path(__file__)),
        limitations=['This full original test was previously inspected; model iterations were informed by prior error analysis. It is a historical regression evaluation, not a fresh independent benchmark.',
            'Primary metrics retain all168060 observations, including overlaps and duplicates. Both models share identical input rows and threshold0.5.',
            'New training used weak benign labels from official IdP responses and platform-curated demos; labels can be imperfect.',
            'Group-bootstrap intervals describe this sampled corpus; they do not undo repeated benchmark inspection or selection bias.',
            'Precision reflects this corpus phishing prevalence, not a production base rate. Static HTML does not assess full dynamic phishing behavior.'])
    dump(reports/'full_official_v6.json',result)
    pd.DataFrame(rows).to_csv(reports/'full_official_v6_metrics.csv',index=False)
    pd.DataFrame(monthly).to_csv(reports/'full_official_v6_monthly.csv',index=False)
    pd.DataFrame(quality).to_csv(reports/'full_official_v6_quality.csv',index=False)
    charts(root,result)
    print('Completed frozen full-original-test assessment',flush=True)
    return result

def charts(root,r):
    import matplotlib.pyplot as plt
    import analysis
    analysis.SUBTITLE='Original168060-page historical test | saved v4/v5 models | fixed threshold0.5; no fitting'
    directory=root/'artifacts/charts';names=['expanded_v4','targeted_v5'];labels=['Expanded v4','Targeted v5']
    fig,axes=plt.subplots(1,2,figsize=(13,6.5));x=np.arange(3);w=.35
    for ax,pop in zip(axes,['all_original_test','outside_fit_validation_tenant']):
        for i,(name,label) in enumerate(zip(names,labels)):
            m=r['metrics'][name][pop];bars=ax.bar(x+(i-.5)*w,[m[k]*100 if m[k] is not None else np.nan for k in ['precision','recall','false_positive_rate']],w,label=label)
            ax.bar_label(bars,fmt='%.2f',fontsize=8,padding=3)
        title='Full original test' if pop=='all_original_test' else 'Outside training / validation identities'
        ax.set_xticks(x,['Precision','Recall','Benign FPR']);ax.set(ylim=(0,110),ylabel='Percent',title=f'{title}\nn={r["metrics"][names[0]][pop]["rows"]:,}');ax.legend(fontsize=8)
    analysis.save_chart(fig,directory,'39_full_official_v6_quality','Saved v5 versus v4 on the full original test')
    fig,axes=plt.subplots(1,2,figsize=(13,6.5));sl=['query_present','login_sso_proxy','hosted_tenant_proxy'];x=np.arange(len(sl))
    for i,(name,label) in enumerate(zip(names,labels)):
        for ax,metric in zip(axes,['false_positive_rate','recall']):
            values=[r['metrics'][name][p][metric] for p in sl]
            bars=ax.bar(x+(i-.5)*w,[v*100 if v is not None else np.nan for v in values],w,label=label);ax.bar_label(bars,labels=[f'{v*100:.1f}' if v is not None else '' for v in values],fontsize=8,padding=3)
            support=[r['metrics'][name][p] for p in sl]
            ticklabels=[title+f'\nB={m["benign_rows"]:,} / P={m["phishing_rows"]:,}' for title,m in zip(['Query URLs','Login/SSO proxy','Hosted tenant proxy'],support)]
            ax.set_xticks(x,ticklabels);ax.set(ylim=(0,110),ylabel=metric.replace('_',' ').title()+' (%)');ax.legend(fontsize=8)
    analysis.SUBTITLE='B/P = benign/phishing support; absent bars have no class support | historical test; fixed threshold0.5'
    analysis.save_chart(fig,directory,'40_full_official_v6_slices','Behavior slices: false alarms and phishing coverage')
