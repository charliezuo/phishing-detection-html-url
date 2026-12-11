"""Targeted benign augmentation: validation selection and sealed false-positive test."""
import json
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.utils.class_weight import compute_sample_weight
from context_runtime import ContextPhishingModel
from precision_core import save_native,load_native,predict_native
from diverse_data import membership_hash
from diverse_extract import BUNDLE,dump
from dataio import sha_file
from targeted_acquire import STAGE
from targeted_data import prepare
from compphish_external import metrics,group_intervals

FROZEN_V4='artifacts/models/benign_learning_v4/full_augmented/bundle'

def benign_metrics(frame,score):
    if frame.y.ne(0).any():raise ValueError('Benign-only false positive population required')
    n=len(frame);fp=int((score>=.5).sum());p=fp/n if n else None
    if n:
        z=1.96;den=1+z*z/n;center=(p+z*z/(2*n))/den;radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
        interval=[float(max(0,center-radius)),float(min(1,center+radius))]
    else:interval=None
    return dict(rows=n,false_positives=fp,false_positive_rate=p,wilson95=interval,groups=int(frame.connected_group.nunique()))

def benign_slices(frame,score):
    masks={'all':np.ones(len(frame),bool),'sso_provider_html':frame.source_sso_flow.eq(1).to_numpy(),
        'hosted_demos':frame.source_hosted_demo.eq(1).to_numpy(),'query_present':frame.cohort_query.eq(1).to_numpy(),
        'strict_sso_query':frame.cohort_sso_url.eq(1).to_numpy()}
    return [dict(slice=n,**benign_metrics(frame.loc[m],score[m])) for n,m in masks.items()]

def choose_candidate(results,budget=.05):
    baseline=results['matched_old_only']['prior_validation']['recall']
    if baseline is None:raise ValueError('Recall guard has no phishing support')
    eligible=[]
    for name,value in results.items():
        if name=='matched_old_only':continue
        recall=value['prior_validation']['recall'];cohorts={s['slice']:s for s in value['target_validation']}
        rates=[cohorts[n]['false_positive_rate'] for n in ['sso_provider_html','hosted_demos']]
        passed=recall is not None and recall>=baseline-budget-1e-12 and all(p is not None for p in rates)
        value['recall_guard_pass']=bool(passed);value['macro_target_fpr']=float(np.mean(rates)) if all(p is not None for p in rates) else None
        if passed:eligible.append((value['macro_target_fpr'],value['multiplier'],name))
    return min(eligible)[2] if eligible else 'matched_old_only'

def fit(frame,columns,multiplier):
    import lightgbm as lgb
    x=frame[columns].to_numpy(float);y=frame.y.to_numpy(int);imputer=SimpleImputer(strategy='median');x=imputer.fit_transform(x)
    weights=compute_sample_weight('balanced',y)
    targeted=frame.dataset_source.eq(STAGE).to_numpy()
    if np.any(targeted&(y!=0)):raise AssertionError('Target multiplier must apply only to new benign')
    weights[targeted]*=multiplier
    params=dict(objective='binary',metric='binary_logloss',boosting_type='gbdt',learning_rate=.05,num_leaves=15,
        min_data_in_leaf=20,lambda_l2=1.,feature_fraction=1.,bagging_fraction=1.,bagging_freq=0,num_threads=1,
        device_type='cpu',seed=42,deterministic=True,force_col_wise=True,verbosity=-1)
    started=time.perf_counter();model=lgb.train(params,lgb.Dataset(x,label=y,weight=weights),num_boost_round=200)
    return model,imputer,time.perf_counter()-started,params

def write_bundle(root,model,imputer,plan,selection,training):
    import shutil
    directory=root/'artifacts/models'/STAGE/'selected/bundle';directory.mkdir(parents=True,exist_ok=True)
    source=root/BUNDLE;manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    shutil.copytree(source/'runtime',directory/'runtime',dirs_exist_ok=True)
    shutil.copy2(source/'runtime_requirements.txt',directory/'runtime_requirements.txt')
    save_native('lightgbm',model,directory);joblib.dump(imputer,directory/'imputer.joblib')
    dump(directory/'experiment_plan.json',dict(protocol=plan,validation_selection=selection))
    dump(directory/'frozen_policies.json',dict(policies={'targeted_selected/lightgbm':dict(policies={'fixed_0_5':dict(threshold=.5)})}))
    manifest.update(stage='targeted_selected',policy_name='fixed_0_5',threshold=.5,
        status='research_targeted_benign_weak_labels_not_deployment_qualified',training_identity=training)
    files=['model.txt','imputer.joblib','experiment_plan.json','frozen_policies.json','runtime_requirements.txt']
    files+=['runtime/'+n for n in ['features.py','domain_reputation.py','context_features.py','context_runtime.py']]
    manifest['files']={n:sha_file(directory/n) for n in files};manifest['plan_sha256']=manifest['files']['experiment_plan.json'];manifest['policy_sha256']=manifest['files']['frozen_policies.json']
    dump(directory/'manifest.json',manifest)
    return ContextPhishingModel(directory)

def run(root):
    root=Path(root);directory=root/'data/derived'/STAGE;models=root/'artifacts/models'/STAGE
    planpath=models/'prespecified_protocol.json';plan=json.loads(planpath.read_text(encoding='utf-8'))
    if plan['features']!=59 or plan['threshold']!=.5:raise ValueError('Frozen protocol differs')
    audit=prepare(root);names=['base','new_train','validation','test','prior_validation_eligible','prior_test_eligible']
    frames={n:pd.read_parquet(directory/(n+'.parquet')) for n in names}
    frozen=ContextPhishingModel(root/FROZEN_V4);old_manifest_sha=sha_file(root/FROZEN_V4/'manifest.json');columns=frozen.columns
    jobs={'matched_old_only':(frames['base'],1)}
    for mult in plan['new_benign_weight_multipliers']:
        jobs['augmented_x'+str(mult)]=(pd.concat([frames['base'],frames['new_train']],ignore_index=True).sort_values('sample_key').reset_index(drop=True),mult)
    jobplan=dict(protocol_sha256=sha_file(planpath),partitions_sha256=audit['partitions_sha256'],threshold=.5,columns=columns,
        implementation_sha256={n:sha_file(root/n) for n in ['src/targeted_data.py','src/targeted_experiment.py','src/targeted_acquire.py']},
        jobs={k:dict(rows=len(f),membership_sha256=membership_hash(f.sample_key),multiplier=m) for k,(f,m) in jobs.items()})
    target=models/'frozen_job_plan.json'
    if target.exists() and json.loads(target.read_text(encoding='utf-8'))!=jobplan:raise ValueError('Frozen target jobs changed')
    dump(target,jobplan)
    results={};loaded={}
    for name,(train,multiplier) in jobs.items():
        output=models/name;output.mkdir(exist_ok=True);receipt=output/'result.json'
        if receipt.exists():
            result=json.loads(receipt.read_text(encoding='utf-8'))
            if result['jobplan_sha256']!=sha_file(target):raise ValueError('Fit cache differs')
            if any(sha_file(output/n)!=h for n,h in result['files'].items()):raise ValueError('Fit payload changed')
            model=load_native('lightgbm',output/'model.txt');imputer=joblib.load(output/'imputer.joblib')
        else:
            model,imputer,elapsed,params=fit(train,columns,multiplier)
            newscore=predict_native('lightgbm',model,imputer,frames['validation'][columns].to_numpy(float))
            oldscore=predict_native('lightgbm',model,imputer,frames['prior_validation_eligible'][columns].to_numpy(float))
            save_native('lightgbm',model,output);joblib.dump(imputer,output/'imputer.joblib')
            train[['sample_key','connected_group','dataset_source','y']].to_parquet(output/'private_membership.parquet',index=False)
            result=dict(jobplan_sha256=sha_file(target),multiplier=multiplier,fit_seconds=elapsed,training_rows=len(train),params=params,
                target_validation=benign_slices(frames['validation'],newscore),prior_validation=metrics(frames['prior_validation_eligible'].y.to_numpy(),oldscore,.5),
                files={n:sha_file(output/n) for n in ['model.txt','imputer.joblib','private_membership.parquet']})
            dump(receipt,result)
        results[name]=result;loaded[name]=(model,imputer)
        print('Completed validation',name,'target FPR',result['target_validation'][0]['false_positive_rate'],'prior recall',result['prior_validation']['recall'],flush=True)
    selected=choose_candidate(results,plan['requested_recall_loss_budget'])
    selection=dict(selected=selected,qualified_augmentation=selected!='matched_old_only',threshold=.5,results=results,jobplan_sha256=sha_file(target))
    dump(models/'validation_selection.json',selection)
    # Only now may final test scores be computed. No test-dependent weight/threshold choice.
    final={};scores={};regression=frames['prior_test_eligible'];test=frames['test']
    evaluated=dict(matched_old_only=loaded['matched_old_only'],selected=loaded[selected])
    for name in ['frozen_v4','matched_old_only','selected']:
        if name=='frozen_v4':
            s=frozen.predict_features(test[columns].to_numpy(float))[0];o=frozen.predict_features(regression[columns].to_numpy(float))[0]
        else:
            model,imputer=evaluated[name];s=predict_native('lightgbm',model,imputer,test[columns].to_numpy(float));o=predict_native('lightgbm',model,imputer,regression[columns].to_numpy(float))
        final[name]=dict(target_test=benign_slices(test,s),prior_test_regression=metrics(regression.y.to_numpy(),o,.5),
            target_group_bootstrap95=group_intervals(test.y.to_numpy(),s,test.connected_group.to_numpy(),.5)['intervals']['false_positive_rate'])
        scores[name]=(s,o)
    for population,frame,idx in [('target_test',test,0),('prior_test_regression',regression,1)]:
        private=frame[['sample_key','connected_group','y']].copy()
        for name,value in scores.items():private[name+'_score']=value[idx]
        private.to_parquet(directory/('private_'+population+'_scores.parquet'),index=False)
    training=jobplan['jobs'][selected]
    saved=write_bundle(root,*loaded[selected],plan,selection,training)
    actual=saved.predict_features(test[columns].to_numpy(float))[0];error=float(np.max(np.abs(actual-scores['selected'][0])))
    if error>1e-12:raise AssertionError('Selected bundle reload differs')
    captures=pd.read_parquet(root/'data/raw'/STAGE/'private_captures.parquet').set_index('source_id')
    parity=0
    for _,row in test.iloc[np.linspace(0,len(test)-1,min(20,len(test)),dtype=int)].iterrows():
        original=captures.loc[row.source_id];measured=saved.extract_page(original.url,original.html)
        if not np.allclose([measured[c] for c in columns],row[columns].to_numpy(float),rtol=0,atol=1e-12):raise AssertionError('Target raw feature parity differs')
        parity+=1
    assert sha_file(root/FROZEN_V4/'manifest.json')==old_manifest_sha
    report=dict(schema_version=1,protocol=plan,protocol_sha256=sha_file(planpath),jobplan=jobplan,
        acquisition=json.loads((root/'data/raw'/STAGE/'acquisition_audit.json').read_text(encoding='utf-8')),
        partition=audit,selection=selection,final=final,raw_parity_pages=parity,reload_max_score_error=error,
        frozen_v4_manifest_unchanged=True,frozen_v4_manifest_sha256=old_manifest_sha,
        selected_bundle_manifest_sha256=sha_file(models/'selected/bundle/manifest.json'),
        limitations=['New targeted test contains benign captures only; its FPR is measurable but phishing recall and deployment precision are not.',
          'SSO responses and platform-curated demos have provenance-based weak labels; official hosting and SSO presence do not guarantee harmless behavior.',
          'SSO provider domains stay in whole connected groups; test may hold out an entire provider. Hosted tenants use private PSL-aware identities.',
          'Prior Phish360 test has already been inspected and is used only as an identity-eligible regression benchmark.',
          'Archive2023 SSO and current hosted-demo capture styles differ; capture/source shortcuts can remain.',
          'Static HTML cannot verify an entire SSO flow, consent safety or dynamic application behavior.'])
    reports=root/'artifacts/reports';dump(reports/'targeted_benign_v5.json',report)
    pd.DataFrame([dict(model=n,**s) for n,v in final.items() for s in v['target_test']]).to_csv(reports/'targeted_benign_v5_test_slices.csv',index=False)
    pd.DataFrame([dict(model=n,**v['prior_test_regression']) for n,v in final.items()]).to_csv(reports/'targeted_benign_v5_regression.csv',index=False)
    pd.DataFrame([dict(model=n,multiplier=v['multiplier'],recall_guard_pass=v.get('recall_guard_pass'),macro_target_fpr=v.get('macro_target_fpr'),
        prior_recall=v['prior_validation']['recall'],**s) for n,v in results.items() for s in v['target_validation']]).to_csv(reports/'targeted_benign_v5_validation.csv',index=False)
    charts(root,report)
    print('Targeted experiment complete; selected',selected,flush=True)
    return report

def charts(root,r):
    import matplotlib.pyplot as plt
    import analysis
    analysis.SUBTITLE='Fixed LightGBM59 / threshold0.5 | new benign test; prior phishing regression reported separately'
    directory=root/'artifacts/charts'
    fig,axes=plt.subplots(1,2,figsize=(13,6.5));names=['frozen_v4','matched_old_only','selected'];labels=['Frozen v4','Matched baseline','Selected augmentation']
    slices=['all','sso_provider_html','hosted_demos'];x=np.arange(len(slices));w=.25
    for i,(name,label) in enumerate(zip(names,labels)):
        values={s['slice']:s for s in r['final'][name]['target_test']}
        bars=axes[0].bar(x+(i-1)*w,[100*values[n]['false_positive_rate'] for n in slices],w,label=label)
        axes[0].bar_label(bars,fmt='%.1f',fontsize=8,padding=3)
    axes[0].set_xticks(x,['All new benign','SSO IdP HTML','Hosted demos']);axes[0].set(ylabel='False-positive rate (%)',title='Reserved benign test');axes[0].legend(fontsize=8)
    vals=[r['final'][n]['prior_test_regression']['recall']*100 for n in names];bars=axes[1].bar(labels,vals)
    axes[1].bar_label(bars,fmt='%.2f',padding=3);axes[1].set(ylabel='Phishing recall (%)',ylim=(0,108),title='Prior benchmark: eligible regression subset');axes[1].tick_params(axis='x',labelsize=8)
    analysis.save_chart(fig,directory,'37_targeted_benign_results','Targeted benign augmentation: false alarms and phishing recall')
    fig,axes=plt.subplots(1,2,figsize=(13,6.5));pop=pd.DataFrame(r['partition']['populations']);p=pop.loc[pop.population.isin(['new_train','validation','test'])]
    x=np.arange(len(p));axes[0].bar(x-.18,p.sso,.36,label='SSO IdP HTML');axes[0].bar(x+.18,p.hosted,.36,label='Hosted demos')
    axes[0].set_xticks(x,p.population);axes[0].set(ylabel='Capture count',title='Targeted source support');axes[0].legend()
    for name,value in r['selection']['results'].items():
        ss={s['slice']:s for s in value['target_validation']}
        axes[1].plot([0,1],[100*ss[s]['false_positive_rate'] for s in ['sso_provider_html','hosted_demos']],marker='o',label=name)
    axes[1].set_xticks([0,1],['SSO IdP HTML','Hosted demos']);axes[1].set(ylabel='Benign false-positive rate (%)',title='Validation-only candidate selection');axes[1].legend(fontsize=8);axes[1].grid(alpha=.2)
    analysis.save_chart(fig,directory,'38_targeted_benign_coverage','New coverage and validation-only weighting comparison')
