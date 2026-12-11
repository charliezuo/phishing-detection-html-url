"""Four fixed v1-family ablations: normalize, add context, then expand TRAIN coverage."""
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold

from analysis import save_chart
from context_data import identity_components,IDENTITIES,write_json,source_plan,verify_extracted_sources,quarantined_split
from context_features import FEATURES as CONTEXT_FEATURES,FEATURE_VERSION,NORMALIZED_FEATURES
from dataio import sha_file
from features import FEATURES as ORIGINAL_FEATURES,canonical_url,fingerprint
from precision_core import decision_metrics,wilson_lower,LABELS
from reputation_experiment import slice_metrics

FAMILIES=['random_forest','xgboost','lightgbm','catboost']
STAGES=['original','normalized','context','context_expanded']
MODES={'original':'legacy','normalized':'normalized','context':'context','context_expanded':'context'}
EXTENSIONS={'random_forest':'joblib','xgboost':'ubj','lightgbm':'txt','catboost':'cbm'}
RELEASE='phishing_tabular_v1_2026-12-08'


def matrix(frame,stage):
    columns=CONTEXT_FEATURES if MODES[stage]=='context' else ORIGINAL_FEATURES
    values=frame[columns].copy()
    if stage=='original':
        for name in NORMALIZED_FEATURES:values[name]=frame['legacy_'+name]
    return values.to_numpy(dtype=float),columns


def constrained_policy(y,score,ranked,global_floor,ranked_floor):
    """Precision Wilson bound on OOF only, with global AND ranked-phish recall constraints."""
    precision,recall,thresholds=precision_recall_curve(y,score)
    counts=len(score)-np.searchsorted(np.sort(score),thresholds,side='left')
    ranked_positive=np.sort(score[(y==1)&ranked])
    rank_recall=(len(ranked_positive)-np.searchsorted(ranked_positive,thresholds,side='left'))/len(ranked_positive) if len(ranked_positive) else np.ones(len(thresholds))
    valid=np.flatnonzero((recall[:-1]>=global_floor-1e-12)&(rank_recall>=ranked_floor-1e-12))
    if not len(valid):raise ValueError('OOF thresholds cannot meet recall constraints')
    lower=wilson_lower(precision[:-1],counts)
    i=max(valid,key=lambda i:(lower[i],precision[i],recall[i],-thresholds[i]))
    threshold=float(thresholds[i])
    return dict(threshold=threshold,**decision_metrics(y,score,threshold),
                ranked_phishing_recall=float(rank_recall[i]) if len(ranked_positive) else None,
                ranked_phishing_support=len(ranked_positive),required_global_recall=float(global_floor),
                required_ranked_phishing_recall=float(ranked_floor),precision_wilson_lower=float(lower[i]))


def folds_for(frame):
    groups=identity_components(frame)
    y=frame.y.to_numpy();fold=np.full(len(frame),-1,dtype=int);audit=[]
    for f,(ti,ci) in enumerate(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42).split(frame,y,groups)):
        if len(np.unique(y[ti]))!=2 or len(np.unique(y[ci]))!=2:raise ValueError('Calibration fold lacks both labels')
        overlaps={c:len(set(frame.iloc[ti][c][frame.iloc[ti][c].ne('')])&set(frame.iloc[ci][c][frame.iloc[ci][c].ne('')])) for c in IDENTITIES}
        if any(overlaps.values()):raise ValueError('OOF identity overlap')
        fold[ci]=f
        membership=lambda ii:__import__('hashlib').sha256(frame.iloc[ii][['source_shard','source_row']].to_csv(index=False).encode()).hexdigest()
        audit.append(dict(fold=f,fit_rows=len(ti),calibration_rows=len(ci),phishing_rows=int(y[ci].sum()),
                          fit_membership_sha256=membership(ti),calibration_membership_sha256=membership(ci),overlap=overlaps))
    if (fold<0).any():raise ValueError('Unassigned calibration rows')
    return fold,audit


def original_parity(root,core,dev):
    """Independently compare all retained legacy measurements with the frozen pilot cache."""
    original=pd.read_parquet(root/'data/derived/pilot_features.parquet').set_index(['source_shard','source_row'])
    part=pd.concat([core,dev])
    expected=original.loc[list(zip(part.source_shard,part.source_row)),ORIGINAL_FEATURES].to_numpy(dtype=float)
    actual,_=matrix(part,'original')
    delta=float(np.max(np.abs(actual-expected)))
    if not np.allclose(actual,expected,rtol=1e-12,atol=1e-12):raise ValueError('Context extractor changed legacy representation beyond three intended normalized metrics')
    return delta


def run(root):
    root=Path(root);models=root/'artifacts/models/normalized_context_v2';models.mkdir(parents=True,exist_ok=True)
    reports=root/'artifacts/reports';derived=root/'data/derived/context_v2'
    verify_extracted_sources(root,source_plan(root))
    core,expanded,dev,data_report=quarantined_split(root)
    source_names=['features.py','domain_reputation.py','context_features.py','context_data.py','context_worker.py','context_runtime.py','context_experiment.py','precision_core.py']
    release_files=[root/'artifacts/models/releases'/(RELEASE+'.zip'),root/'artifacts/models/releases'/RELEASE/'release_manifest.json']
    old_hashes={str(p.relative_to(root)):sha_file(p) for p in release_files}
    parity=original_parity(root,core,dev)
    corefold,coreaudit=folds_for(core);extrafold,extraaudit=folds_for(expanded)
    versions={p:importlib.metadata.version(p) for p in ('numpy','scikit-learn','xgboost','lightgbm','catboost','joblib','threadpoolctl','tldextract','idna')}
    plan=dict(schema_version=1,feature_version=FEATURE_VERSION,stages=STAGES,model_families=FAMILIES,
              data_report_sha256=sha_file(reports/'context_v2_data.json'),data=data_report,
              matrix_sources_sha256={p.name:sha_file(p) for p in [derived/'core.parquet',derived/'expanded.parquet',derived/'development.parquet']},
              source_sha256={n:sha_file(root/'src'/n) for n in source_names},software=versions,
              core_fold_audit=coreaudit,expanded_fold_audit=extraaudit,legacy_cache_max_difference=parity,
              configs='Exact v1 selected presets: RF original200/minleaf2/balanced_subsample; XGB and LGB reference200/depth4; CatBoost selected400/depth3/L2=5. No configuration search.',
              threshold_policy='OOF only: maximize Wilson precision lower bound with global recall >= original-core OOF recall at 0.5 minus3pp AND ranked-phish recall >= original-core OOF ranked recall at0.5 minus2pp. Also show a zero-global-loss OOF policy. Both selected before development predictions.',
              recall_budget_pp=5,global_oof_margin_pp=2,ranked_oof_max_loss_pp=2,
              old_v1_hashes=old_hashes,official_test_accessed=False,development_already_inspected=True,
              acceptance='Experimental until a fresh domain/time assessment. Do not overwrite v1 or retune policies on this dev set.')
    write_json(models/'experiment_plan.json',plan);plan_hash=sha_file(models/'experiment_plan.json')
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',MPLCONFIGDIR=str(root/'work/matplotlib'))
    env['PYTHONPATH']=os.pathsep.join(str(p) for p in sys.path if p and Path(p).exists())
    def worker(mode,family,stage,inputs,policy=None):
        directory=models/stage/family;directory.mkdir(parents=True,exist_ok=True)
        log=directory/(mode+'.log')
        command=[sys.executable,'-u','-B',str(root/'src/context_worker.py'),'--mode',mode,'--model',family,'--inputs',str(inputs),'--output',str(directory)]
        if policy:command+=['--policies',str(policy)]
        with log.open('w',encoding='utf-8') as output:
            process=subprocess.run(command,env=env,stdout=output,stderr=subprocess.STDOUT,timeout=3600,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        if process.returncode:raise RuntimeError('Context worker failed: '+str(log))
        print(mode,stage,family,'complete',flush=True)
        return json.loads((directory/('training_report.json' if mode=='train' else 'assessment_report.json')).read_text(encoding='utf-8'))
    training={};inputs={}
    # Workers in this phase receive no development features or labels.
    for stage in STAGES:
        part=expanded if stage=='context_expanded' else core
        raw,columns=matrix(part,stage)
        path=derived/(stage+'_training_only.npz')
        np.savez(path,x_train=raw,y_train=part.y.to_numpy(),fold_id=extrafold if stage=='context_expanded' else corefold,columns=np.array(columns,dtype='U'))
        inputs[stage]=path
        for family in FAMILIES:training[stage+'/'+family]=worker('train',family,stage,path)
    policies={};floors={}
    for family in FAMILIES:
        original=np.load(models/'original'/family/'training_oof_scores.npy',allow_pickle=False)
        anchor=decision_metrics(core.y.to_numpy(),original,.5)['recall']
        rmask=core.diag_ranked.eq(1).to_numpy();rankbase=slice_metrics(core.y.to_numpy()[rmask],original[rmask],.5)['recall']
        ranked_floor=max(0.,rankbase-.02) if rankbase is not None else 0.
        floors[family]=dict(original_core_oof_recall=anchor,original_core_oof_ranked_phish_recall=rankbase,
                            selected_global_floor=max(0.,anchor-.03),ranked_floor=ranked_floor)
        for stage in STAGES:
            part=expanded if stage=='context_expanded' else core
            p=np.load(models/stage/family/'training_oof_scores.npy',allow_pickle=False)
            selected=constrained_policy(part.y.to_numpy(),p,part.diag_ranked.eq(1).to_numpy(),max(0.,anchor-.03),ranked_floor)
            no_loss=constrained_policy(part.y.to_numpy(),p,part.diag_ranked.eq(1).to_numpy(),anchor,ranked_floor)
            policy=dict(schema_version=1,model_family=family,stage=stage,plan_sha256=plan_hash,
                        training_report_sha256=sha_file(models/stage/family/'training_report.json'),
                        policies=dict(selected=selected,recall_preserving=no_loss),uses_development_scores=False)
            path=models/stage/family/'frozen_policies.json';write_json(path,policy);policies[stage+'/'+family]=policy
    write_json(models/'frozen_policies.json',dict(plan_sha256=plan_hash,floors=floors,policies=policies))
    frozen_hash=sha_file(models/'frozen_policies.json')
    rows=[];slices=[];assessments={};importance=[];score_map={}
    y=dev.y.to_numpy()
    masks={'all':np.ones(len(dev),dtype=bool),'ranked':dev.diag_ranked.eq(1).to_numpy(),
           'unknown':dev.diag_ranked.eq(0).to_numpy(),'private_tenant':dev.ctx_private_suffix.eq(1).to_numpy(),
           'shared_content':dev.diag_shared_content.eq(1).to_numpy(),
           'compact_benign_shape':(dev.path_log_chars.le(np.log1p(5))&dev.link_count.le(5)&dev.html_bytes.le(65536)).to_numpy()}
    for stage in STAGES:
        raw,columns=matrix(dev,stage);path=derived/(stage+'_assessment.npz')
        np.savez(path,x_dev=raw,y_dev=y,columns=np.array(columns,dtype='U'))
        for family in FAMILIES:
            key=stage+'/'+family;directory=models/stage/family
            assessment=worker('assess',family,stage,path,directory/'frozen_policies.json');assessments[key]=assessment
            score=np.load(directory/'development_scores.npy',allow_pickle=False);score_map[key]=score
            for record in assessment['metrics']:
                rows.append(dict(stage=stage,model=LABELS[family],family=family,**record,average_precision=assessment['average_precision']))
                for name,mask in masks.items():
                    slices.append(dict(stage=stage,family=family,model=LABELS[family],policy=record['policy'],slice=name,
                                       **slice_metrics(y[mask],score[mask],record['threshold'])))
    baselines={r['family']:r for r in rows if r['stage']=='original' and r['policy']=='fixed_0_5'}
    ranked_baselines={r['family']:r['recall'] for r in slices if r['stage']=='original' and r['policy']=='fixed_0_5' and r['slice']=='ranked'}
    for row in slices:
        if row['slice']=='ranked':
            anchor=ranked_baselines[row['family']]
            row['recall_delta_pp_vs_original_core_fixed']=100*(row['recall']-anchor) if row['recall'] is not None and anchor is not None else None
            row['within_2pp_ranked_recall_budget']=bool(row['recall']>=anchor-.02-1e-12) if row['recall'] is not None and anchor is not None else None
    for row in rows:
        baseline=baselines[row['family']]
        row.update(recall_delta_pp_vs_original_core_fixed=100*(row['recall']-baseline['recall']),
                   precision_delta_pp_vs_original_core_fixed=100*(row['precision']-baseline['precision']),
                   within_5pp_recall_budget=bool(row['recall']>=baseline['recall']-.05-1e-12))
        subgroup=next(s for s in slices if s['family']==row['family'] and s['stage']==row['stage'] and s['policy']==row['policy'] and s['slice']=='ranked')
        row['within_2pp_ranked_recall_budget']=subgroup['within_2pp_ranked_recall_budget']
        row['ranked_phishing_recall']=subgroup['recall']
    # Exact saved v1 is a separate diagnostic control, not refit or replaced.
    from model_release_runtime import FrozenPhishingModel
    old_dev=pd.read_parquet(root/'data/derived/pilot_features.parquet').set_index(['source_shard','source_row']).loc[list(zip(dev.source_shard,dev.source_row))]
    frozen=[]
    for family in FAMILIES:
        modelid=family+('/original' if family=='random_forest' else '/selected')
        detector=FrozenPhishingModel(root/'artifacts/models/releases'/RELEASE,modelid)
        score,_=detector.predict_features(old_dev[ORIGINAL_FEATURES].to_numpy(dtype=float))
        frozen.append(dict(family=family,model=LABELS[family],policy='saved_v1',threshold=detector.threshold,
                           **decision_metrics(y,score,detector.threshold),average_precision=float(average_precision_score(y,score))))
    bundles={};runtime_checks={}
    for family in FAMILIES:
        directory=models/'context_expanded'/family
        bundle=save_bundle(root,models,directory,family,policies['context_expanded/'+family]['policies']['selected']['threshold'],versions,plan_hash,frozen_hash)
        bundles[family]=str(bundle.relative_to(root))
        runtime_checks[family]=check_runtime(root,bundle,dev,score_map['context_expanded/'+family])
    if sha_file(models/'frozen_policies.json')!=frozen_hash or sha_file(models/'experiment_plan.json')!=plan_hash:raise ValueError('Frozen experiment plan/policies changed')
    for name,expected in old_hashes.items():
        if sha_file(root/name)!=expected:raise ValueError('Saved v1 changed')
    for name,expected in plan['source_sha256'].items():
        if sha_file(root/'src'/name)!=expected:raise ValueError('Source changed during frozen experiment')
    report=dict(schema_version=1,scope='Inspected development evidence, not a fresh test. Fixed v1-family presets, four ablations, train-only calibration; no official test accessed.',
                status='experimental_pending_independent_assessment',feature_version=FEATURE_VERSION,
                baseline_features=35,context_features=len(CONTEXT_FEATURES),stages=STAGES,model_families=FAMILIES,
                core_rows=len(core),expanded_rows=len(expanded),development_rows=len(dev),data=data_report,
                plan_sha256=plan_hash,frozen_policies_sha256=frozen_hash,threshold_floors=floors,metrics=rows,slices=slices,
                saved_v1_control_metrics=frozen,training=training,assessments=assessments,bundles=bundles,runtime_checks=runtime_checks,
                legacy_cache_max_abs_difference=parity,saved_v1_unchanged=True,saved_v1_hashes=old_hashes,official_test_accessed=False,
                limitations=['This development set has already informed feature work and is not an independent improvement confirmation.',
                  'Four additional random training shards improve breadth but remain a bounded sample, not all 56 shards.',
                  'New grouping may remove old training rows; original/normalized/context core ablations share exactly that purged core.',
                  'Zero or small shared/private benign supports do not establish production false-positive rates.',
                  'Static prefix parsing cannot observe remote CSS/JS behavior or fields beyond the parse cap.',
                  'Scores are uncalibrated; popularity is diagnostic/cohort metadata only, never a model input in this experiment.',
                  'CPU timings are warm local measurements, excluding network/service queuing and runtime packages.'])
    write_json(reports/'context_v2_experiment.json',report)
    pd.DataFrame(rows).to_csv(reports/'context_v2_metrics.csv',index=False)
    pd.DataFrame(slices).to_csv(reports/'context_v2_slices.csv',index=False)
    pd.DataFrame(frozen).to_csv(reports/'context_v2_saved_v1_controls.csv',index=False)
    charts(root,report);export_aggregates(root)
    return report


def save_bundle(root,models,directory,family,threshold,versions,plan_hash,policy_hash):
    bundle=directory/'bundle';bundle.mkdir(exist_ok=True);(bundle/'runtime').mkdir(exist_ok=True)
    for name in ('context_features.py','features.py','domain_reputation.py','context_runtime.py'):
        shutil.copyfile(root/'src'/name,bundle/'runtime'/name)
    for name in ('model.'+EXTENSIONS[family],'imputer.joblib'):shutil.copyfile(directory/name,bundle/name)
    for name in ('experiment_plan.json','frozen_policies.json'):shutil.copyfile(models/name,bundle/name)
    family_package={'random_forest':'scikit-learn','xgboost':'xgboost','lightgbm':'lightgbm','catboost':'catboost'}[family]
    software={p:versions[p] for p in {'numpy','scikit-learn','joblib','threadpoolctl','tldextract','idna',family_package}}
    (bundle/'runtime_requirements.txt').write_text(''.join(f'{p}=={v}\n' for p,v in sorted(software.items())),encoding='utf-8')
    manifest=dict(schema_version=1,model_family=family,columns=CONTEXT_FEATURES,feature_mode='context',extractor_version=FEATURE_VERSION,
                  stage='context_expanded',policy_name='selected',
                  threshold=threshold,max_html_bytes=262144,software=software,status='experimental_pending_independent_assessment',
                  plan_sha256=plan_hash,policy_sha256=policy_hash,
                  files={p.relative_to(bundle).as_posix():sha_file(p) for p in bundle.rglob('*') if p.is_file() and p.name!='manifest.json' and '__pycache__' not in p.parts})
    write_json(bundle/'manifest.json',manifest)
    return bundle


def check_runtime(root,bundle,dev,expected):
    from context_runtime import ContextPhishingModel
    start=time.perf_counter();model=ContextPhishingModel(bundle);load_ms=(time.perf_counter()-start)*1000
    actual,_=model.predict_features(dev[CONTEXT_FEATURES].to_numpy(dtype=float))
    delta=float(np.max(np.abs(actual-expected)))
    if delta>1e-12:raise ValueError('Context bundle reload differs')
    pages=json.loads((root/'work/precision_pipeline_inputs.json').read_text(encoding='utf-8'))['rows']
    index={(r.url_group,r.html_group):i for i,r in enumerate(dev.itertuples())};timings=[];raw_delta=[]
    for page in pages[:32]:
        i=index[(fingerprint(canonical_url(page['url'])),fingerprint(page['html']))]
        if fingerprint(page['html'])!=dev.iloc[i].html_group:raise ValueError('Timing input differs from dev capture')
        for repeat in range(2):
            start=time.perf_counter_ns();result=model.predict_page(page['url'],page['html'])
            if repeat:timings.append((time.perf_counter_ns()-start)/1e6)
        raw_delta.append(abs(result['score']-expected[i]))
    if max(raw_delta)>1e-12:raise ValueError('Raw URL/HTML feature pipeline differs from training cache')
    return dict(numeric_reload_max_abs_difference=delta,raw_page_max_abs_difference=float(max(raw_delta)),
                warm_process_bundle_load_ms=load_ms,warm_raw_page_ms_p50=float(np.median(timings)),warm_raw_page_ms_p95=float(np.percentile(timings,95)),
                raw_page_rows=len(timings),bundle_bytes=sum(p.stat().st_size for p in bundle.rglob('*') if p.is_file()),
                notes='Already-imported process; one warmup and one timed call per each of 32 fixed dev URL/HTML strings; includes extraction/imputation/prediction. No network or serving queues.')


def charts(root,report):
    table=pd.DataFrame(report['metrics'])
    fig,axes=plt.subplots(1,2,figsize=(13,6))
    stages=STAGES
    for ax,metric in zip(axes,['precision','recall']):
        for family in FAMILIES:
            part=table.loc[table.family.eq(family)&table.policy.eq('fixed_0_5')].set_index('stage').loc[stages]
            ax.plot(range(4),part[metric]*100,marker='o',label=LABELS[family])
        ax.set(xticks=range(4),xticklabels=['Original','Normalized','+ context','+ more TRAIN'],ylabel=metric.capitalize()+' (%)',title='Fixed threshold 0.5; same inspected development rows')
        ax.tick_params(axis='x',rotation=15);ax.legend(frameon=False,fontsize=8)
    save_chart(fig,root/'artifacts/charts','25_context_feature_ablation','Fixed v1 presets; core held constant for first three stages')
    fig,axes=plt.subplots(1,2,figsize=(13,6))
    for ax,metric in zip(axes,['precision','recall']):
        part=table.loc[table.stage.eq('context_expanded')]
        pivot=part.pivot(index='model',columns='policy',values=metric)*100
        pivot[['fixed_0_5','selected','recall_preserving']].plot.bar(ax=ax,rot=15,color=['#9aa5af','#247991','#d26a38'])
        ax.set(ylabel=metric.capitalize()+' (%)',xlabel='',title='Expanded training; OOF-frozen operating policies')
        ax.legend(['0.5','Precision + recall constraints','Recall preserving'],frameon=False,fontsize=7)
    save_chart(fig,root/'artifacts/charts','26_context_operating_policies','Policies fixed before development scoring; five-point global and ranked-phish recall checks')
    fig,axes=plt.subplots(1,2,figsize=(13,6))
    slices=pd.DataFrame(report['slices'])
    for stage in ['original','context_expanded']:
        part=slices.loc[slices.stage.eq(stage)&slices.policy.eq('fixed_0_5')&slices.slice.eq('ranked')].set_index('model')
        axes[0].plot(part.index,part.recall*100,marker='o',label=stage)
    axes[0].set(title='Ranked-domain phishing recall (175 dev cases)',ylabel='Recall (%)');axes[0].legend(frameon=False);axes[0].tick_params(axis='x',rotation=15)
    d=report['data'];names=['All phishing','Ranked phishing','Shared phishing','Compact benign']
    keys=['phishing','ranked_phishing','shared_phishing','compact_benign'];x=np.arange(4)
    axes[1].bar(x-.18,[d['core'][k] for k in keys],.36,label='Core',color='#9aa5af')
    axes[1].bar(x+.18,[d['expanded'][k] for k in keys],.36,label='Expanded',color='#398452')
    axes[1].set(xticks=x,xticklabels=names,ylabel='TRAIN rows after quarantine',title='Actual training coverage; no test rows added')
    axes[1].tick_params(axis='x',rotation=15);axes[1].legend(frameon=False)
    save_chart(fig,root/'artifacts/charts','27_context_phishing_coverage','Inspected development behavior and bounded training expansion; fresh assessment still required')


def export_aggregates(root):
    root=Path(root);paths=list((root/'artifacts/reports').glob('context_v2*'))
    for prefix in ('25_context','26_context','27_context'):paths+=list((root/'artifacts/charts').glob(prefix+'*'))
    for relative in ('notebooks/07_normalized_context.ipynb','artifacts/07_normalized_context_executed.ipynb'):
        if (root/relative).exists():paths.append(root/relative)
    target=root/'artifacts/context_v2_artifacts.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(paths):archive.write(path,path.relative_to(root).as_posix())
    return target
