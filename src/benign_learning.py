"""Prespecified LightGBM learning curves: fixed features, model and threshold."""
import json
from pathlib import Path
import shutil
import time
import joblib
import numpy as np
import pandas as pd
from diverse_data import COHORTS,membership_hash,nested_benign,prepare
from diverse_extract import BUNDLE,dump
from dataio import sha_file
from context_runtime import ContextPhishingModel
from precision_core import fit_native,predict_native,save_native,load_native
from compphish_external import metrics,group_intervals

STAGE='benign_learning_v4'
CONFIG=dict(name='reference',rounds=200,depth=4,l2=None,weighted=True)

def slices(frame,score):
    masks={'all':np.ones(len(frame),bool)}
    masks.update({c:frame[c].eq(1).to_numpy() for c in COHORTS})
    return [dict(slice=n,**metrics(frame.y.to_numpy()[m],score[m],.5)) for n,m in masks.items()]

def make_jobs(base,new,plan):
    jobs={};aliases=[]
    def add(frame,kind,fraction,seed):
        frame=frame.sort_values('sample_key').reset_index(drop=True)
        identity=membership_hash(frame.sample_key)
        key='fit_'+identity[:16]
        if key not in jobs:jobs[key]=frame
        aliases.append(dict(key=key,kind=kind,fraction=fraction,seed=seed,rows=len(frame),
            benign_rows=int(frame.y.eq(0).sum()),phishing_rows=int(frame.y.eq(1).sum()),membership_sha256=identity,
            new_benign_rows=int((frame.dataset_source.eq('phish360')&frame.y.eq(0)).sum())))
    add(base,'old_only',None,None)
    phish=new.loc[new.y.eq(1)]
    for seed in plan['sampling_seeds']:
        selections=nested_benign(new,plan['fractions'],seed)
        for fraction,benign in selections.items():
            add(pd.concat([base,phish,benign],ignore_index=True),'benign_curve',fraction,seed)
    return jobs,aliases

def bundle(root,destination,model,imputer,plan,training_identity=None):
    source=root/BUNDLE;destination.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    shutil.copytree(source/'runtime',destination/'runtime',dirs_exist_ok=True)
    shutil.copy2(source/'runtime_requirements.txt',destination/'runtime_requirements.txt')
    save_native('lightgbm',model,destination);joblib.dump(imputer,destination/'imputer.joblib')
    dump(destination/'experiment_plan.json',plan)
    dump(destination/'frozen_policies.json',{'policies':{'full_augmented/lightgbm':{'policies':{'fixed_0_5':{'threshold':.5}}}}})
    manifest.update(threshold=.5,stage='full_augmented',policy_name='fixed_0_5',
        status='research_cross_corpus_evaluated_not_deployment_qualified',training_identity=training_identity)
    files=['model.txt','imputer.joblib','runtime_requirements.txt','experiment_plan.json','frozen_policies.json']
    files+=['runtime/'+n for n in ['features.py','domain_reputation.py','context_features.py','context_runtime.py']]
    manifest['files']={n:sha_file(destination/n) for n in files}
    manifest['plan_sha256']=manifest['files']['experiment_plan.json'];manifest['policy_sha256']=manifest['files']['frozen_policies.json']
    dump(destination/'manifest.json',manifest)
    return ContextPhishingModel(destination)

def run(root):
    root=Path(root);directory=root/'data/derived'/STAGE;models=root/'artifacts/models'/STAGE
    models.mkdir(parents=True,exist_ok=True)
    protocol=models/'prespecified_protocol.json';plan=json.loads(protocol.read_text(encoding='utf-8'))
    if plan['threshold']!=.5 or plan['feature_count']!=59:raise ValueError('Unexpected protocol')
    frozen_before=sha_file(root/BUNDLE/'manifest.json')
    audit=prepare(root)
    frames={n:pd.read_parquet(directory/(n+'.parquet')) for n in ['base','new_train','validation','test']}
    original=ContextPhishingModel(root/BUNDLE);columns=original.columns
    jobs,aliases=make_jobs(frames['base'],frames['new_train'],plan)
    # Membership and model settings frozen before obtaining any validation scores.
    jobplan=dict(protocol_sha256=sha_file(protocol),config=CONFIG,columns=columns,threshold=.5,unique_fits=len(jobs),jobs=aliases,
        partitions_sha256=audit['partitions_sha256'])
    target=models/'frozen_job_plan.json'
    if target.exists() and json.loads(target.read_text(encoding='utf-8'))!=jobplan:raise ValueError('Frozen memberships changed')
    dump(target,jobplan)
    results={};loaded={};validation=frames['validation'];test=frames['test']
    for key,train in jobs.items():
        output=models/key;output.mkdir(exist_ok=True)
        identity=dict(jobplan_sha256=sha_file(target),membership_sha256=membership_hash(train.sample_key))
        receipt=output/'result.json'
        if receipt.exists():
            result=json.loads(receipt.read_text(encoding='utf-8'))
            if result['identity']!=identity:raise ValueError('Fit cache identity changed')
            for n,h in result['files'].items():
                if sha_file(output/n)!=h:raise ValueError('Fit payload changed')
            model=load_native('lightgbm',output/'model.txt');imputer=joblib.load(output/'imputer.joblib')
        else:
            started=time.perf_counter()
            model,imputer,params=fit_native('lightgbm',CONFIG,train[columns].to_numpy(float),train.y.to_numpy())
            elapsed=time.perf_counter()-started
            score=predict_native('lightgbm',model,imputer,validation[columns].to_numpy(float))
            save_native('lightgbm',model,output);joblib.dump(imputer,output/'imputer.joblib')
            train[['sample_key','connected_group','dataset_source','y']].to_parquet(output/'private_membership.parquet',index=False)
            pd.DataFrame(dict(sample_key=validation.sample_key,score=score)).to_parquet(output/'private_validation_scores.parquet',index=False)
            result=dict(identity=identity,training_rows=len(train),fit_seconds=elapsed,params=params,validation=slices(validation,score),
                files={n:sha_file(output/n) for n in ['model.txt','imputer.joblib','private_membership.parquet','private_validation_scores.parquet']})
            dump(receipt,result)
        results[key]=result;loaded[key]=(model,imputer)
        print('Completed',key,'rows',len(train),'validation',result['validation'][0],flush=True)
    curve=[];cohorts=[]
    for alias in aliases:
        result=results[alias['key']]
        curve.append(dict(**alias,fit_seconds=result['fit_seconds'],**{k:v for k,v in result['validation'][0].items() if k not in ['slice','rows','benign_rows','phishing_rows']},
            validation_rows=result['validation'][0]['rows']))
        for sl in result['validation']:cohorts.append(dict(key=alias['key'],fraction=alias['fraction'],seed=alias['seed'],kind=alias['kind'],**sl))
    curveframe=pd.DataFrame(curve)
    reportdir=root/'artifacts/reports';reportdir.mkdir(exist_ok=True)
    curveframe.to_csv(reportdir/'benign_learning_v4_curves.csv',index=False)
    pd.DataFrame(cohorts).to_csv(reportdir/'benign_learning_v4_slices.csv',index=False)
    # Seal validation artifacts before final assessment. No seed or size selection.
    dump(models/'validation_complete.json',dict(jobplan_sha256=sha_file(target),curves_sha256=sha_file(reportdir/'benign_learning_v4_curves.csv'),
        slices_sha256=sha_file(reportdir/'benign_learning_v4_slices.csv'),final_fraction=1.0,threshold=.5))
    baseline=next(a['key'] for a in aliases if a['kind']=='old_only')
    final=next(a['key'] for a in aliases if a['kind']=='benign_curve' and a['fraction']==1.)
    paired={};all_scores={}
    for name,key in [('purged_old_only',baseline),('full_augmented',final)]:
        model,imputer=loaded[key]
        score=predict_native('lightgbm',model,imputer,test[columns].to_numpy(float));all_scores[name]=score
        paired[name]={}
        for population,mask in [('official_test',np.ones(len(test),bool)),('novel_to_prior',test.novel_to_prior.to_numpy(bool))]:
            part=test.loc[mask];s=score[mask]
            paired[name][population]=dict(metrics=metrics(part.y.to_numpy(),s,.5),slices=slices(part,s),
                group_bootstrap95=group_intervals(part.y.to_numpy(),s,part.connected_group.to_numpy(),.5))
    private=test[['sample_key','y','connected_group','novel_to_prior',*COHORTS]].copy()
    for n,s in all_scores.items():private[n+'_score']=s
    private.to_parquet(directory/'private_test_scores.parquet',index=False)
    saved=bundle(root,models/'full_augmented/bundle',*loaded[final],plan,dict(rows=len(jobs[final]),
        membership_sha256=membership_hash(jobs[final].sample_key),frozen_job_plan_sha256=sha_file(target)))
    raw=frames['test'][columns].to_numpy(float)
    reload_score=saved.predict_features(raw)[0]
    if not np.allclose(reload_score,all_scores['full_augmented'],rtol=0,atol=1e-12):raise AssertionError('Bundle numeric parity failed')
    # Original raw strings, not cached measurements, exercise frozen extraction parity.
    import pyarrow.parquet as pq
    wanted=test.iloc[np.linspace(0,len(test)-1,min(24,len(test)),dtype=int)]
    parity=[]
    for shard,part in wanted.groupby('source_shard'):
        source=pq.read_table(root/'data/raw/phish360'/shard,columns=['URL','full_html'])
        for idx,row in part.iterrows():
            captured=source.slice(int(row.source_row),1).to_pylist()[0]
            measured=saved.extract_page(captured['URL'],captured['full_html'])
            value=np.array([measured[c] for c in columns],float)
            if not np.allclose(value,row[columns].to_numpy(float),rtol=0,atol=1e-12):raise AssertionError('Raw extraction parity failed')
            score=saved.predict_features(value.reshape(1,-1))[0][0]
            if abs(score-all_scores['full_augmented'][idx])>1e-12:raise AssertionError('Raw prediction parity failed')
            parity.append(float(score))
    if sha_file(root/BUNDLE/'manifest.json')!=frozen_before:raise AssertionError('Prior release modified')
    report=dict(schema_version=1,protocol=plan,protocol_sha256=sha_file(protocol),jobplan_sha256=sha_file(target),
        source_manifest=json.loads((root/'data/raw/phish360/source_manifest.json').read_text(encoding='utf-8')),
        source_manifest_sha256=sha_file(root/'data/raw/phish360/source_manifest.json'),partition=audit,unique_fits=len(jobs),curve=curve,
        final_key=final,baseline_key=baseline,threshold=.5,features=59,paired_test=paired,
        numeric_reload_max_error=float(np.max(np.abs(reload_score-all_scores['full_augmented']))),raw_parity_pages=len(parity),
        old_model_manifest_unchanged=True,old_model_manifest_sha256=frozen_before,full_bundle_manifest_sha256=sha_file(models/'full_augmented/bundle/manifest.json'),
        limitations=['Phish360 captures are from2020–2023: this is cross-corpus, not temporal-forward evaluation.',
          'Published labels and login/hosted proxies are imperfect; private suffix does not imply a legitimate application.',
          'Precision depends on phishing prevalence; these sampled corpora do not establish production precision.',
          'Seed spread measures benign-subset variation, not a confidence interval. Endpoint fits are not independent repeats.',
          'Prior official-test cache has only four identities; exact hashes cannot detect all similar phishing kits.',
          'Prior test/CompPhish source identities informed quarantine only; no CompPhish labels or scores fitted this model.',
          'Historical and cross-source collection artifacts can remain despite six-identity group quarantine.'])
    dump(reportdir/'benign_learning_v4.json',report)
    summarize(root)
    print('Completed learning curves and paired final test',flush=True)
    return report

def summarize(root):
    """Rebuild aggregate conclusions/figures from completed results; no new scoring."""
    root=Path(root);path=root/'artifacts/reports/benign_learning_v4.json'
    report=json.loads(path.read_text(encoding='utf-8'));frame=pd.DataFrame(report['curve'])
    summary=[]
    for fraction,part in frame.loc[frame.kind.eq('benign_curve')].groupby('fraction'):
        unique=part.drop_duplicates('key')
        summary.append(dict(fraction=float(fraction),unique_subsets=len(unique),new_benign_rows_mean=float(part.new_benign_rows.mean()),
            **{metric+'_'+stat:float(getattr(unique[metric],stat)()) if len(unique)>1 or stat=='mean' else None
               for metric in ['precision','recall','false_positive_rate'] for stat in ['mean','std']}))
    report['learning_curve_summary']=summary
    report['fit_seconds_total_unique']=float(frame.drop_duplicates('key').fit_seconds.sum())
    report['coverage_limit']='Only10 added benign hosted-tenant proxies; zero benign strict SSO-query proxies; zero benign hosted-tenant validation rows. Hosted-app/SSO generalization is not established.'
    report['official_test_queries_remaining_fp']=next(s['fp'] for s in report['paired_test']['full_augmented']['official_test']['slices'] if s['slice']=='cohort_query')
    report['implementation_sha256']={n:sha_file(root/n) for n in ['src/diverse_extract.py','src/diverse_data.py','src/benign_learning.py','scripts/run_benign_learning.py']}
    dump(path,report)
    pd.DataFrame(summary).to_csv(root/'artifacts/reports/benign_learning_v4_curve_summary.csv',index=False)
    charts(root,report)
    return report

def charts(root,report):
    import matplotlib.pyplot as plt
    import analysis
    analysis.SUBTITLE='Fixed LightGBM59, threshold0.5 | group-disjoint Phish360 assessment'
    directory=root/'artifacts/charts';frame=pd.DataFrame(report['curve']);curve=frame.loc[frame.kind.eq('benign_curve')]
    fig,axes=plt.subplots(1,2,figsize=(13,6.5))
    for ax,metric in zip(axes,['precision','recall']):
        for seed,part in curve.groupby('seed'):
            ax.plot(part.new_benign_rows,part[metric]*100,alpha=.35,marker='o',label=str(int(seed)))
        summary=curve.groupby('fraction').agg(x=('new_benign_rows','mean'),m=(metric,'mean'),s=(metric,'std'))
        ax.errorbar(summary.x,summary.m*100,yerr=summary.s.fillna(0)*100,color='black',lw=2,capsize=4,label='Mean ± subset SD')
        base=frame.loc[frame.kind.eq('old_only')].iloc[0]
        ax.axhline(base[metric]*100,color='#bf6337',ls='--',label='Purged old data only')
        ax.set(xlabel='Added benign training captures',ylabel=metric.title()+' (%)',title='Validation '+metric)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    analysis.save_chart(fig,directory,'34_benign_learning_curves','Benign diversity learning curves; added phishing held fixed')
    fig,axes=plt.subplots(1,2,figsize=(13,6.5))
    sl=pd.read_csv(root/'artifacts/reports/benign_learning_v4_slices.csv')
    labels={'cohort_query':'Query URLs','cohort_login_sso':'Login / SSO proxy','cohort_hosted_tenant':'Hosted tenant proxy'}
    for c,label in labels.items():
        selected=sl.loc[sl.kind.eq('benign_curve')&sl['slice'].eq(c)]
        if selected.benign_rows.sum():
            part=selected.groupby('fraction').false_positive_rate.mean()
            axes[0].plot(part.index*100,part*100,marker='o',label=label)
    axes[0].text(.04,.05,'Hosted-tenant benign validation n=0; no FPR estimate',transform=axes[0].transAxes,fontsize=8)
    axes[0].set(xlabel='Eligible new benign data (%)',ylabel='Validation benign false-positive rate (%)',title='False alarms by behavior');axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
    pop=pd.DataFrame(report['partition']['populations']);pop=pop.loc[pop.label.eq(0)&pop.population.isin(['base','new_train','validation','test'])]
    x=np.arange(len(pop));width=.25
    for i,(c,label) in enumerate(labels.items()):axes[1].bar(x+(i-1)*width,pop[c],width,label=label)
    axes[1].set_xticks(x,pop.population);axes[1].set(ylabel='Benign captures (overlapping cohorts)',title='Available cohort support');axes[1].legend(fontsize=8)
    analysis.save_chart(fig,directory,'35_benign_learning_cohorts','Cohort coverage and validation false alarms')
    fig,axes=plt.subplots(1,2,figsize=(13,6.5))
    names=['purged_old_only','full_augmented'];x=np.arange(3);width=.35
    for ax,population in zip(axes,['official_test','novel_to_prior']):
        for i,name in enumerate(names):
            m=report['paired_test'][name][population]['metrics'];vals=[m[k]*100 if m[k] is not None else np.nan for k in ['precision','recall','false_positive_rate']]
            bars=ax.bar(x+(i-.5)*width,vals,width,label=name.replace('_',' '))
            ax.bar_label(bars,fmt='%.1f',fontsize=8,padding=3)
        m=report['paired_test'][names[0]][population]['metrics']
        ax.set_xticks(x,['Precision','Recall','Benign FPR']);ax.set(ylim=(0,108),ylabel='Percent',title=f'{population}: {m["benign_rows"]} benign / {m["phishing_rows"]} phishing')
        ax.legend(fontsize=8)
    analysis.save_chart(fig,directory,'36_benign_learning_test','Predeclared old-only versus full augmentation: final paired assessment')
