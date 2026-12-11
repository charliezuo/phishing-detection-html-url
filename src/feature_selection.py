"""Bounded training-OOF group pruning, with development scored only after freezing choices."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score

from analysis import save_chart
from context_features import FEATURES,NORMALIZED_FEATURES,FEATURE_VERSION,HOST_CONTEXT_FEATURES
from features import FEATURES as LEGACY
from context_experiment import constrained_policy,folds_for,FAMILIES,EXTENSIONS
from context_data import source_plan,verify_extracted_sources
from context_worker import software
from dataio import sha_file
from precision_core import decision_metrics,LABELS
from reputation_experiment import slice_metrics

GROUPS={
 'url_lexical':['url_log_chars','host_log_chars','host_entropy','url_digit_ratio','host_digit_ratio','hyphen_count','percent_escape_count','has_ip_host','has_punycode','has_nonascii_host','has_userinfo'],
 'url_structure':['path_log_chars','query_log_chars','path_depth','subdomain_count','query_parameter_count','has_https','auth_keyword_count'],
 'text_size':['html_log_chars','visible_log_chars','title_log_chars','tag_count','login_terms_per_1k_chars','ctx_word_log_count','ctx_text_density'],
 'links_scripts':['link_count','external_link_ratio','empty_link_ratio','script_count','script_char_ratio','iframe_count','meta_refresh'],
 'forms':['form_count','password_input_count','hidden_input_count','external_form_count','external_form_ratio','ctx_search_form_count','ctx_contact_form_count','ctx_password_form_count','ctx_active_password_input_count','ctx_cross_site_password_form_count','ctx_same_site_password_form_count','ctx_hidden_password_input_count','ctx_disabled_password_input_count','ctx_formless_password_input_count'],
 'hostname_context':HOST_CONTEXT_FEATURES,
 'capture_context':['ctx_html_missing','ctx_html_truncated','ctx_html_parse_failed','ctx_body_seen','ctx_app_mount_hint','ctx_challenge_hint','ctx_capture_fraction']}


def dump(path,value):
    def scalar(x):
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False,default=scalar),encoding='utf-8')


def columns_without(groups):
    unknown=set(groups)-set(GROUPS)
    if unknown:raise ValueError('Unknown feature groups')
    removed={f for g in groups for f in GROUPS[g]}
    columns=[f for f in FEATURES if f not in removed]
    if not columns:raise ValueError('Cannot remove every feature')
    return columns


def retention(candidate,reference):
    return bool(candidate['precision']>=reference['precision']-.005-1e-12
                and candidate['recall']>=reference['recall']-.01-1e-12
                and candidate['ranked_phishing_recall']>=reference['ranked_phishing_recall']-.02-1e-12
                and candidate['average_precision']>=reference['average_precision']-.005-1e-12)


def run(root):
    root=Path(root);directory=root/'artifacts/models/feature_selection_v3';directory.mkdir(parents=True,exist_ok=True)
    derived=root/'data/derived/feature_selection_v3';derived.mkdir(parents=True,exist_ok=True)
    reports=root/'artifacts/reports';previous=root/'artifacts/models/normalized_context_v2'
    old_plan=json.loads((previous/'experiment_plan.json').read_text(encoding='utf-8'))
    expanded_path=root/'data/derived/context_v2/expanded.parquet';dev_path=root/'data/derived/context_v2/development.parquet'
    for path in (expanded_path,dev_path):
        if sha_file(path)!=old_plan['matrix_sources_sha256'][path.name]:raise ValueError('Expanded/development rows changed')
    verify_extracted_sources(root,source_plan(root))
    train=pd.read_parquet(expanded_path);dev=pd.read_parquet(dev_path)
    original=np.load(root/'data/derived/context_v2/context_expanded_training_only.npz',allow_pickle=False)
    fold,audit=folds_for(train)
    if not np.array_equal(fold,original['fold_id']) or not np.array_equal(train[FEATURES].to_numpy(dtype=float),original['x_train']):
        raise ValueError('Frozen training matrix or grouped folds differ')
    if original['columns'].tolist()!=FEATURES:raise ValueError('Frozen 59-column order differs')
    flat=[c for group in GROUPS.values() for c in group]
    if len(flat)!=59 or set(flat)!=set(FEATURES):raise ValueError('Groups must partition all 59 columns exactly')
    protected=[root/'artifacts/models/releases/phishing_tabular_v1_2026-12-08.zip',previous/'experiment_plan.json',previous/'frozen_policies.json']
    protected_hashes={str(p.relative_to(root)):sha_file(p) for p in protected}
    plan=dict(schema_version=1,scope='Inspected-development experiment; no fresh test claim. All subsets/policies selected from training OOF only.',
              training_rows=len(train),development_rows=len(dev),fold_audit=audit,groups=GROUPS,
              data_sha256={str(p.relative_to(root)):sha_file(p) for p in (expanded_path,dev_path)},
              source_sha256={n:sha_file(root/'src'/n) for n in ('feature_selection.py','context_worker.py','context_runtime.py','context_features.py')},
              presets='Fixed v1 presets; original35 versus full59 across four families. Normalized35 and seven group omissions plus one optional combined omission on LightGBM.',
              retention_tolerances=dict(precision_loss_pp=.5,recall_loss_pp=1,ranked_recall_loss_pp=2,average_precision_loss=.005),
              policy='Common OOF global/ranked recall floors: full59 at 0.5 minus1pp/minus2pp. Optimize precision Wilson lower bound. Retain smallest eligible reduced set; ties: Wilson bound then AP. Test one combined union of individually eligible removals; no development-guided retries.',
              protected_hashes=protected_hashes,official_test_accessed=False,selection_is_nested_cv=False,
              extraction_note='Subset inference still computes the complete 59-feature extractor before projection. No extraction-speed saving is assumed.')
    plan_path=directory/'experiment_plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text())!=plan:raise ValueError('Existing selection plan differs; use a new experiment version')
    dump(plan_path,plan);plan_hash=sha_file(plan_path);dump(directory/'feature_groups.json',GROUPS)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLCONFIGDIR=str(root/'work/matplotlib'),CUDA_VISIBLE_DEVICES='')
    env['PYTHONPATH']=os.pathsep.join(str(p) for p in sys.path if p and Path(p).exists())
    variants={};training={}
    def raw(frame,columns,legacy=False):
        result=frame[columns].copy()
        if legacy:
            for name in NORMALIZED_FEATURES:result[name]=frame['legacy_'+name]
        return result.to_numpy(dtype=float)
    def verify_cache(target,inputs,family):
        p=target/'training_report.json'
        if not p.exists():return None
        value=json.loads(p.read_text())
        if value['inputs_sha256']!=sha_file(inputs) or value['source_sha256']!=sha_file(root/'src/context_worker.py') or value['software']!=software(family):
            raise ValueError('Training cache input/software/source mismatch')
        for name,expected in value['artifact_sha256'].items():
            if sha_file(target/name)!=expected:raise ValueError('Training artifact changed')
        return value
    def launch(mode,family,target,inputs,policy=None):
        cmd=[sys.executable,'-u','-B',str(root/'src/context_worker.py'),'--mode',mode,'--model',family,'--inputs',str(inputs),'--output',str(target)]
        if policy:cmd+=['--policies',str(policy)]
        with (target/(mode+'.log')).open('w',encoding='utf-8') as log:
            result=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=3600,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        if result.returncode:raise RuntimeError('Worker failed: '+str(target/(mode+'.log')))
        return json.loads((target/('training_report.json' if mode=='train' else 'assessment_report.json')).read_text())
    def add(variant,family,columns,legacy=False,reuse59=False,removed=None):
        key=variant+'/'+family;target=directory/variant/family;target.mkdir(parents=True,exist_ok=True)
        inputs=derived/(variant+'_'+family+'_train.npz')
        np.savez(inputs,x_train=raw(train,columns,legacy),y_train=train.y.to_numpy(),fold_id=fold,columns=np.array(columns,dtype='U'))
        if reuse59 and not (target/'training_report.json').exists():
            source=previous/'context_expanded'/family
            if verify_cache(source,inputs,family) is None:raise ValueError('Missing full59 reference')
            info=json.loads((source/'training_report.json').read_text())
            for name in [*info['artifact_sha256'],'training_report.json']:shutil.copyfile(source/name,target/name)
        info=verify_cache(target,inputs,family)
        if info is None:info=launch('train',family,target,inputs)
        variants[key]=dict(variant=variant,family=family,columns=columns,legacy=legacy,removed_groups=removed or [],training_source='verified_previous_full59' if reuse59 else 'new_or_verified_cache')
        training[key]=info
        print('TRAIN ready:',key,len(columns),'features',flush=True)
    for family in FAMILIES:add('full59',family,FEATURES,reuse59=True)
    for family in FAMILIES:add('original35',family,LEGACY,legacy=True)
    add('normalized35','lightgbm',LEGACY,removed=['all24_context_additions'])
    for group in GROUPS:add('without_'+group,'lightgbm',columns_without([group]),removed=[group])
    y=train.y.to_numpy();ranked=train.diag_ranked.eq(1).to_numpy();policies={};oof_rows=[];anchors={}
    def oof_policy(key):
        variant=variants[key];family=variant['family'];target=directory/key
        score=np.load(target/'training_oof_scores.npy',allow_pickle=False)
        reference=np.load(directory/'full59'/family/'training_oof_scores.npy',allow_pickle=False)
        full_fixed=decision_metrics(y,reference,.5)
        rank_fixed=slice_metrics(y[ranked],reference[ranked],.5)['recall']
        selected=constrained_policy(y,score,ranked,max(0.,full_fixed['recall']-.01),max(0.,rank_fixed-.02))
        selected['average_precision']=float(average_precision_score(y,score))
        row=dict(key=key,variant=variant['variant'],family=family,feature_count=len(variant['columns']),removed_groups=variant['removed_groups'],**selected)
        return row
    for key in variants:oof_rows.append(oof_policy(key))
    full_ref=next(r for r in oof_rows if r['key']=='full59/lightgbm')
    eligible=[r for r in oof_rows if r['variant'].startswith('without_') and retention(r,full_ref)]
    combined=[g for g in GROUPS if any(g in r['removed_groups'] for r in eligible)]
    if len(combined)>1 and sum(len(GROUPS[g]) for g in combined)<59:
        add('combined_removal','lightgbm',columns_without(combined),removed=combined)
        oof_rows.append(oof_policy('combined_removal/lightgbm'))
    reduced=[r for r in oof_rows if r['family']=='lightgbm' and r['variant'] not in ('full59','original35') and retention(r,full_ref)]
    winner=min(reduced,key=lambda r:(r['feature_count'],-r['precision_wilson_lower'],-r['average_precision'],r['key'])) if reduced else full_ref
    for row in oof_rows:
        row['retains_full59_oof_performance']=retention(row,full_ref) if row['family']=='lightgbm' else None
    for key,variant in variants.items():
        row=next(r for r in oof_rows if r['key']==key)
        value=dict(schema_version=1,model_family=variant['family'],training_report_sha256=sha_file(directory/key/'training_report.json'),
                   policies={'selected':row},uses_development_scores=False)
        dump(directory/key/'frozen_policies.json',value);policies[key]=value
    frozen=dict(plan_sha256=plan_hash,selected_key=winner['key'],selected_columns=variants[winner['key']]['columns'],selection_uses_development=False,
                policies=policies,oof_results=oof_rows)
    dump(directory/'frozen_policies.json',frozen);frozen_hash=sha_file(directory/'frozen_policies.json')
    print('FROZEN training-only choice:',winner['key'],winner['feature_count'],'features',flush=True)
    # Only now provide development rows to fresh assessment workers.
    metrics=[];slices=[];assessments={};scores={}
    dy=dev.y.to_numpy();masks={'all':np.ones(len(dev),dtype=bool),'ranked':dev.diag_ranked.eq(1).to_numpy(),
        'unknown':dev.diag_ranked.eq(0).to_numpy(),'private_tenant':dev.ctx_private_suffix.eq(1).to_numpy(),
        'shared_content':dev.diag_shared_content.eq(1).to_numpy()}
    for key,variant in variants.items():
        inputs=derived/(key.replace('/','_')+'_dev.npz')
        np.savez(inputs,x_dev=raw(dev,variant['columns'],variant['legacy']),y_dev=dy,columns=np.array(variant['columns'],dtype='U'))
        target=directory/key;cached=target/'assessment_report.json';info=None
        if cached.exists():
            info=json.loads(cached.read_text())
            if info['inputs_sha256']!=sha_file(inputs) or info['frozen_policies_sha256']!=sha_file(target/'frozen_policies.json') or info['score_sha256']!=sha_file(target/'development_scores.npy'):
                raise ValueError('Assessment cache changed')
        if info is None:info=launch('assess',variant['family'],target,inputs,target/'frozen_policies.json')
        assessments[key]=info;score=np.load(target/'development_scores.npy',allow_pickle=False);scores[key]=score
        for record in info['metrics']:
            metrics.append(dict(key=key,variant=variant['variant'],family=variant['family'],model=LABELS[variant['family']],feature_count=len(variant['columns']),**record,average_precision=info['average_precision']))
            for name,mask in masks.items():slices.append(dict(key=key,policy=record['policy'],slice=name,**slice_metrics(dy[mask],score[mask],record['threshold'])))
        print('ASSESS ready:',key,flush=True)
    reference_rows={(r['family'],r['policy']):r for r in metrics if r['variant']=='full59'}
    rank_slices={(r['key'],r['policy']):r for r in slices if r['slice']=='ranked'}
    for r in metrics:
        ref=reference_rows[(r['family'],r['policy'])];rank_ref=rank_slices[('full59/'+r['family'],r['policy'])]
        r['precision_delta_pp_vs_full59']=100*(r['precision']-ref['precision'])
        r['recall_delta_pp_vs_full59']=100*(r['recall']-ref['recall'])
        r['ranked_phishing_recall']=rank_slices[(r['key'],r['policy'])]['recall']
        r['ranked_recall_delta_pp_vs_full59']=100*(r['ranked_phishing_recall']-rank_ref['recall'])
        r['development_retention_guard']=bool(r['precision']>=ref['precision']-.005-1e-12 and r['recall']>=ref['recall']-.01-1e-12 and r['ranked_phishing_recall']>=rank_ref['recall']-.02-1e-12 and r['average_precision']>=ref['average_precision']-.005-1e-12)
    selected_key=winner['key'];bundle=save_bundle(root,directory,selected_key,variants[selected_key],winner['threshold'],plan_hash,frozen_hash)
    runtime_check=check_bundle(root,bundle,dev,variants[selected_key],scores[selected_key])
    for path,expected in protected_hashes.items():
        if sha_file(root/path)!=expected:raise ValueError('Prior model release changed')
    if sha_file(plan_path)!=plan_hash or sha_file(directory/'frozen_policies.json')!=frozen_hash:raise ValueError('Frozen selection changed during assessment')
    report=dict(schema_version=1,scope=plan['scope'],plan=plan,plan_sha256=plan_hash,frozen_policies_sha256=frozen_hash,
        selected_key=selected_key,selected_columns=variants[selected_key]['columns'],selected_feature_count=len(variants[selected_key]['columns']),
        selected_removed_groups=variants[selected_key]['removed_groups'],oof_results=oof_rows,metrics=metrics,slices=slices,
        training=training,assessments=assessments,runtime_check=runtime_check,bundle=str(bundle.relative_to(root)),prior_releases_unchanged=True,
        official_test_accessed=False,development_used_for_selection=False,
        limitations=['OOF scores are reused for threshold and subset selection; they are search evidence, not nested-CV generalization estimates.',
        'Development data has already informed feature design. A fresh domain/time assessment remains necessary.',
        'Group removal is a bounded seven-group search plus one combined test, not exhaustive subset optimization.',
        'All59 extraction still runs before subset projection; fewer model features do not imply lower extraction latency.',
        'Absence of benign query URLs and sparse shared-host benign support remain training limitations.'])
    dump(reports/'feature_selection_v3.json',report)
    pd.DataFrame(metrics).to_csv(reports/'feature_selection_v3_metrics.csv',index=False)
    pd.DataFrame(oof_rows).to_csv(reports/'feature_selection_v3_oof.csv',index=False)
    pd.DataFrame(slices).to_csv(reports/'feature_selection_v3_slices.csv',index=False)
    charts(root,report);export(root)
    return report


def save_bundle(root,directory,key,variant,threshold,plan_hash,policy_hash):
    target=directory/key;bundle=directory/'selected_bundle';bundle.mkdir(exist_ok=True);(bundle/'runtime').mkdir(exist_ok=True)
    for name in ('features.py','domain_reputation.py','context_features.py','context_runtime.py'):shutil.copyfile(root/'src'/name,bundle/'runtime'/name)
    for name in ('model.txt','imputer.joblib'):shutil.copyfile(target/name,bundle/name)
    for name in ('experiment_plan.json','frozen_policies.json','feature_groups.json'):shutil.copyfile(directory/name,bundle/name)
    pins={p:__import__('importlib.metadata',fromlist=['version']).version(p) for p in ('numpy','scikit-learn','joblib','threadpoolctl','tldextract','idna','lightgbm')}
    (bundle/'runtime_requirements.txt').write_text(''.join(f'{p}=={v}\n' for p,v in pins.items()),encoding='utf-8')
    manifest=dict(schema_version=1,model_family='lightgbm',feature_mode='subset',columns=variant['columns'],extractor_version=FEATURE_VERSION,
        stage=variant['variant'],policy_name='selected',threshold=threshold,max_html_bytes=262144,software=pins,
        status='experimental_pending_independent_assessment',plan_sha256=plan_hash,policy_sha256=policy_hash,
        files={p.relative_to(bundle).as_posix():sha_file(p) for p in bundle.rglob('*') if p.is_file() and p.name!='manifest.json' and '__pycache__' not in p.parts})
    dump(bundle/'manifest.json',manifest);return bundle


def check_bundle(root,bundle,dev,variant,expected):
    from context_runtime import ContextPhishingModel
    from features import canonical_url,fingerprint
    model=ContextPhishingModel(bundle);actual,_=model.predict_features(dev[variant['columns']].to_numpy(dtype=float))
    delta=float(np.max(np.abs(actual-expected)))
    if delta>1e-12:raise ValueError('Subset numeric reload differs')
    lookup={(r.url_group,r.html_group):i for i,r in enumerate(dev.itertuples())}
    pages=json.loads((root/'work/precision_pipeline_inputs.json').read_text(encoding='utf-8'))['rows'][:32]
    times=[];raw_delta=[]
    for page in pages:
        i=lookup[(fingerprint(canonical_url(page['url'])),fingerprint(page['html']))]
        for repeat in range(2):
            tick=time.perf_counter_ns();result=model.predict_page(page['url'],page['html'])
            if repeat:times.append((time.perf_counter_ns()-tick)/1e6)
        raw_delta.append(abs(result['score']-expected[i]))
    if max(raw_delta)>1e-12:raise ValueError('Subset URL/HTML parity differs')
    return dict(numeric_reload_max_abs_difference=delta,raw_page_max_abs_difference=float(max(raw_delta)),raw_pages=len(times),
        warm_raw_page_ms_p50=float(np.median(times)),warm_raw_page_ms_p95=float(np.percentile(times,95)),
        bundle_bytes=sum(p.stat().st_size for p in bundle.rglob('*') if p.is_file()),
        note='Warm32-page local CPU sample; complete59-feature extraction still executes before projection. Not a serving SLA.')


def charts(root,report):
    table=pd.DataFrame(report['metrics']);fig,axes=plt.subplots(1,2,figsize=(13,6))
    part=table[table.variant.isin(['original35','full59']) & table.policy.eq('fixed_0_5')]
    for ax,metric in zip(axes,['precision','recall']):
        (part.pivot(index='model',columns='variant',values=metric)[['original35','full59']]*100).plot.bar(ax=ax,color=['#9aa5af','#247991'],rot=15)
        ax.set(ylabel=metric.capitalize()+' (%)',xlabel='',title='Same expanded TRAIN and development; threshold0.5')
        ax.legend(['Original35','Normalized/context59'],frameon=False)
    save_chart(fig,root/'artifacts/charts','28_expanded_35_vs_59','Matched fixed v1 presets; feature representation changes, training rows stay fixed')
    rows=pd.DataFrame(report['oof_results']);rows=rows[rows.family.eq('lightgbm')]
    fig,axes=plt.subplots(1,2,figsize=(14,7))
    labels=rows.variant.str.replace('without_','minus ',regex=False)
    colors=['#398452' if k==report['selected_key'] else '#9aa5af' for k in rows.key]
    axes[0].barh(labels,rows.feature_count,color=colors);axes[0].invert_yaxis();axes[0].set(xlabel='Model input count',title='Training-OOF selection; green = frozen candidate')
    axes[1].scatter(rows.recall*100,rows.precision*100,c=colors)
    for r in rows.itertuples():axes[1].annotate(r.variant,(r.recall*100,r.precision*100),fontsize=7,xytext=(3,3),textcoords='offset points')
    axes[1].set(xlabel='OOF recall (%)',ylabel='OOF precision (%)',title='Selection scores; reused for search, not a test')
    save_chart(fig,root/'artifacts/charts','29_group_feature_selection','Seven prespecified groups; individual omissions and one optional combined omission')
    part=table[table.family.eq('lightgbm') & table.policy.eq('selected')].set_index('key')
    keys=list(dict.fromkeys(['full59/lightgbm','original35/lightgbm',report['selected_key']]))
    fig,axes=plt.subplots(1,2,figsize=(13,6));part=part.loc[keys]
    (part[['precision','recall']]*100).plot.bar(ax=axes[0],rot=15,color=['#247991','#d26a38'])
    axes[0].set(title='Development after subset/policy freeze',ylabel='Percent',xlabel='')
    axes[1].bar(range(len(part)),part.fp,color='#ba4c5a')
    for i,r in enumerate(part.itertuples()):axes[1].text(i,r.fp+.2,f'FP{r.fp}\nFN{r.fn}',ha='center')
    axes[1].set(xticks=range(len(part)),xticklabels=part.index,title='Observed errors; no development-guided reselection',ylabel='False positives',ylim=(0,max(part.fp)*1.3+1))
    axes[1].tick_params(axis='x',rotation=15)
    save_chart(fig,root/'artifacts/charts','30_reduced_candidate_development','Retention must also be checked on ranked-domain phishing and a new independent assessment')


def export(root):
    root=Path(root);paths=list((root/'artifacts/reports').glob('feature_selection_v3*'))
    for prefix in ('28_','29_','30_'):paths+=list((root/'artifacts/charts').glob(prefix+'*'))
    for name in ('notebooks/08_feature_selection.ipynb','artifacts/08_feature_selection_executed.ipynb'):
        if (root/name).exists():paths.append(root/name)
    with zipfile.ZipFile(root/'artifacts/feature_selection_v3_artifacts.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(paths):z.write(p,p.relative_to(root).as_posix())
