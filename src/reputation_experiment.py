"""One fixed LightGBM ablation; training-only folds and inspected development assessment."""
import importlib.metadata
import json
from pathlib import Path
import shutil
import time
import zipfile

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from analysis import component_groups, save_chart
from boosting_benchmark import benchmark_split
from domain_reputation import DomainReputation, REPUTATION_FEATURES, checksum
from features import FEATURES, canonical_url, fingerprint
from precision_core import fit_native, predict_native, decision_metrics, choose_threshold, measure_prediction

CONFIG = dict(name='reference', rounds=200, depth=4, l2=None, weighted=True)
COLUMNS = FEATURES+REPUTATION_FEATURES
RELEASE = 'phishing_tabular_v1_2026-12-08'


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def augment_pilot(root, snapshot):
    frame = pd.read_parquet(root/'data/derived/pilot_features.parquet')
    earliest = pd.to_datetime(frame.collection_date, utc=True).min()
    lookup = DomainReputation.from_snapshot(snapshot, capture_cutoff=earliest)
    urls = {}
    # Read URL columns from the three existing TRAIN files. Never access official test.
    for shard in sorted(frame.source_shard.unique()):
        if Path(shard).name != shard or not shard.startswith('train-'):
            raise ValueError('Expected local training shard')
        values = pq.read_table(root/'data/raw'/shard, columns=['url']).column('url').to_pylist()
        for row in frame.loc[frame.source_shard.eq(shard)].itertuples():
            url = str(values[row.source_row] or '')
            if fingerprint(canonical_url(url)) != row.url_group:
                raise ValueError('Training URL differs from cached identity')
            urls[(shard, row.source_row)] = url
    contexts = [lookup.features(urls[(r.source_shard, r.source_row)]) for r in frame.itertuples()]
    extra = pd.DataFrame(contexts, index=frame.index)
    if not np.isfinite(extra.to_numpy(dtype=float)).all():
        raise ValueError('Non-finite reputation features')
    augmented = pd.concat([frame, extra], axis=1)
    augmented.to_parquet(root/'data/derived/pilot_reputation_v2_features.parquet', index=False)
    return augmented, urls, lookup


def slice_metrics(y, score, threshold):
    # Empty/one-class strata must not manufacture recall/precision values.
    predicted = score >= threshold
    tp = int(((y == 1) & predicted).sum()); fp = int(((y == 0) & predicted).sum())
    positives = int((y == 1).sum()); negatives = int((y == 0).sum())
    return dict(rows=len(y), phishing_rows=positives, benign_rows=negatives, tp=tp, fp=fp,
                precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/positives if positives else None,
                false_positive_rate=fp/negatives if negatives else None)


def run(root):
    root = Path(root)
    reports = root/'artifacts/reports'
    models = root/'artifacts/models/domain_reputation_v2'
    models.mkdir(parents=True, exist_ok=True)
    snapshot = root/'data/reputation/tranco_20240701_uts46'
    release_zip = root/'artifacts/models/releases'/(RELEASE+'.zip')
    release_manifest = root/'artifacts/models/releases'/RELEASE/'release_manifest.json'
    old_hashes = {str(p.relative_to(root)):checksum(p) for p in (release_zip,release_manifest)}
    frame, urls, lookup = augment_pilot(root, snapshot)
    train, dev, split = benchmark_split(frame)
    reference_split = json.loads((reports/'boosting_benchmark.json').read_text(encoding='utf-8'))['split']
    if split != reference_split: raise ValueError('Do not change the frozen development membership')
    groups = component_groups(train)
    folds = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42).split(train,train.y,groups))
    fold_audit = []
    for i,(ti,ci) in enumerate(folds):
        overlap = {c:len(set(train.iloc[ti][c][train.iloc[ti][c].ne('')]) &
                         set(train.iloc[ci][c][train.iloc[ci][c].ne('')]))
                   for c in ('domain_group','url_group','html_group','html_prefix_group')}
        if any(overlap.values()):raise ValueError('Grouped calibration overlap')
        fold_audit.append(dict(fold=i,fit_rows=len(ti),calibration_rows=len(ci),identity_overlap=overlap))
    versions = {p:importlib.metadata.version(p) for p in
                ('numpy','scikit-learn','joblib','lightgbm','tldextract','idna','threadpoolctl')}
    plan = dict(protocol=1, config=CONFIG, split=split, folds=fold_audit,
                columns={'base':FEATURES,'reputation':COLUMNS}, software=versions,
                snapshot=lookup.metadata, feature_cache_sha256=checksum(root/'data/derived/pilot_features.parquet'),
                source_sha256={n:checksum(root/'src'/n) for n in
                               ('features.py','domain_reputation.py','reputation_experiment.py','precision_core.py',
                                'analysis.py','boosting_benchmark.py','reputation_runtime.py')},
                policy='Same preset, 3 training-only group folds; maximize Wilson precision lower bound at a common recall floor: base OOF recall at 0.5 minus 3pp (5pp budget with 2pp margin).',
                development_already_inspected=True, official_test_accessed_this_experiment=False,
                acceptance='Development-only; fresh domain/time assessment required before replacing v1.')
    write_json(models/'experiment_plan.json', plan)
    plan_sha = checksum(models/'experiment_plan.json')
    y = train.y.to_numpy(); dy = dev.y.to_numpy()
    oof = {}; fitted = {}; fit_seconds = {}
    with threadpool_limits(limits=1):
        for variant, columns in [('base',FEATURES),('reputation',COLUMNS)]:
            raw = train[columns].to_numpy(dtype=float)
            score = np.full(len(train), np.nan)
            start = time.perf_counter()
            for ti,ci in folds:
                model, imputer, _ = fit_native('lightgbm', CONFIG, raw[ti], y[ti])
                score[ci] = predict_native('lightgbm', model, imputer, raw[ci])
            if not np.isfinite(score).all(): raise ValueError('Incomplete OOF predictions')
            oof[variant] = score
            fitted[variant] = fit_native('lightgbm', CONFIG, raw, y)[:2]
            fit_seconds[variant] = time.perf_counter()-start
            print('Completed three grouped OOF fits and full training refit:',variant,flush=True)
    recall_floor = max(0.,decision_metrics(y,oof['base'],.5)['recall']-.03)
    policies = {v:choose_threshold(y,p,recall_floor) for v,p in oof.items()}
    write_json(models/'frozen_policies.json', dict(policies=policies,recall_floor=recall_floor,
               uses_development_scores=False,plan_sha256=plan_sha))
    policy_sha = checksum(models/'frozen_policies.json')
    # Policies are frozen before dev predictions; no dev/test threshold tuning.
    scores = {}; rows = []; importance = []; timing = {}
    for variant,columns in [('base',FEATURES),('reputation',COLUMNS)]:
        directory = models/variant;directory.mkdir(exist_ok=True)
        model,imputer = fitted[variant]
        model.save_model(str(directory/'model.txt'))
        joblib.dump(imputer,directory/'imputer.joblib')
        raw = dev[columns].to_numpy(dtype=float)
        score = predict_native('lightgbm',model,imputer,raw);scores[variant] = score
        np.save(directory/'development_scores.npy',score,allow_pickle=False)
        np.save(directory/'training_oof_scores.npy',oof[variant],allow_pickle=False)
        timing[variant] = measure_prediction('lightgbm',model,imputer,raw,policies[variant]['threshold'])
        for policy,threshold in [('fixed_0_5',.5),('oof_precision',policies[variant]['threshold'])]:
            rows.append(dict(variant=variant,policy=policy,threshold=threshold,
                             average_precision=float(average_precision_score(dy,score)),
                             **decision_metrics(dy,score,threshold)))
        gain = model.feature_importance(importance_type='gain'); total = gain.sum()
        for c,g,n in zip(columns,gain,model.feature_importance(importance_type='split')):
            importance.append(dict(variant=variant,feature=c,gain_share=float(g/total) if total else 0.,splits=int(n)))
    base_recall = rows[0]['recall']
    for row in rows:
        row['recall_loss_pp_vs_base_fixed'] = 100*(base_recall-row['recall'])
        row['within_5pp_recall_loss_vs_base_fixed'] = bool(row['recall_loss_pp_vs_base_fixed'] <= 5+1e-9)
    masks = {'all':np.ones(len(dev),dtype=bool),
             'ranked':dev.rep_listed.eq(1).to_numpy(),'unknown_or_shared':dev.rep_listed.eq(0).to_numpy(),
             'shared_content':dev.rep_shared_content_surface.eq(1).to_numpy(),
             'private_suffix':dev.rep_private_suffix.eq(1).to_numpy()}
    strata = []
    for name,mask in masks.items():
        for variant in ('base','reputation'):
            for policy,threshold in [('fixed_0_5',.5),('oof_precision',policies[variant]['threshold'])]:
                strata.append(dict(slice=name,variant=variant,policy=policy,
                                   **slice_metrics(dy[mask],scores[variant][mask],threshold)))
    coverage = []
    for part_name,part in [('training',train),('development',dev)]:
        for label,group in part.groupby('label'):
            coverage.append(dict(partition=part_name,label=label,rows=len(group),
                ranked_rows=int(group.rep_listed.sum()),ranked_fraction=float(group.rep_listed.mean()),
                private_suffix_rows=int(group.rep_private_suffix.sum()),shared_content_rows=int(group.rep_shared_content_surface.sum())))
    bundle = save_bundle(root,models,fitted['reputation'],policies['reputation']['threshold'],lookup,versions,plan_sha,policy_sha)
    # Verify reload parity on the whole development matrix and source URL/HTML parity on existing timing inputs.
    from reputation_runtime import ReputationPhishingModel
    start = time.perf_counter();runtime = ReputationPhishingModel(bundle);startup_ms=(time.perf_counter()-start)*1000
    restored,_ = runtime.predict_features(dev[COLUMNS].to_numpy(dtype=float))
    parity = float(np.max(np.abs(restored-scores['reputation'])))
    if parity>1e-12:raise ValueError('Model reload differs')
    lookup_ms=[]
    dev_urls=[urls[(r.source_shard,r.source_row)] for r in dev.itertuples()]
    for url in dev_urls[:200]:
        start=time.perf_counter_ns();runtime.lookup.features(url);lookup_ms.append((time.perf_counter_ns()-start)/1e6)
    warm_ms=[]
    for url in dev_urls[:200]:
        start=time.perf_counter_ns();runtime.lookup.features(url);warm_ms.append((time.perf_counter_ns()-start)/1e6)
    pipeline=[];page_parity=[];extraction_parity=[]
    pipeline_path=root/'work/precision_pipeline_inputs.json'
    if pipeline_path.exists():
        sample=json.loads(pipeline_path.read_text(encoding='utf-8'))['rows']
        dev_identities=set(zip(dev.url_group,dev.html_group))
        for page in sample[:32]:
            if (fingerprint(canonical_url(page['url'])),fingerprint(page['html'])) not in dev_identities:
                raise ValueError('Timing page is not in the frozen development partition')
            measured={**runtime.extractor.url_features(page['url']),**runtime.extractor.html_features(page['html'],page['url'])}
            original=np.array([measured[c] for c in FEATURES],dtype=float)
            cached=np.array(page['expected_features'],dtype=float)
            if original.shape!=cached.shape or not np.allclose(original,cached,rtol=1e-12,atol=1e-12):
                raise ValueError('Runtime extraction differs from frozen cached training/development features')
            extraction_parity.append(float(np.max(np.abs(original-cached))))
            measured.update(runtime.lookup.features(page['url']))
            expected=runtime.predict_features([measured[c] for c in COLUMNS])[0][0]
            start=time.perf_counter_ns();result=runtime.predict_page(page['url'],page['html'])
            pipeline.append((time.perf_counter_ns()-start)/1e6);page_parity.append(abs(expected-result['score']))
    if page_parity and max(page_parity)>1e-12:raise ValueError('Raw page parity differs')
    new_hashes={p:checksum(root/p) for p in old_hashes}
    if new_hashes!=old_hashes:raise ValueError('Saved v1 changed')
    if checksum(models/'frozen_policies.json')!=policy_sha:raise ValueError('Frozen policies changed')
    if checksum(models/'experiment_plan.json')!=plan_sha:raise ValueError('Frozen plan changed')
    report=dict(scope='Post-test-inspired feature experiment on previously inspected TRAIN/DEV only. Not fresh held-out or production performance.',
                status='experimental_not_deployment_qualified',official_test_accessed_this_experiment=False,
                official_test_already_inspected=True,train_rows=len(train),development_rows=len(dev),
                feature_count=42,baseline_feature_count=35,split=split,fold_audit=fold_audit,
                snapshot=lookup.metadata,earliest_pilot_capture=str(pd.to_datetime(frame.collection_date,utc=True).min()),
                plan_sha256=plan_sha,frozen_policy_sha256=policy_sha,training_oof_policies=policies,
                development_metrics=rows,development_slices=strata,coverage=coverage,fit_4_models_seconds=fit_seconds,
                feature_timing=timing,bundle_bytes=sum(p.stat().st_size for p in bundle.rglob('*') if p.is_file()),
                native_model_bytes=(bundle/'model.txt').stat().st_size,rank_index_bytes=(bundle/'reputation/ranks.sqlite').stat().st_size,
                warm_process_bundle_load_ms=startup_ms,lookup_first_pass_ms_p50=float(np.median(lookup_ms)),lookup_first_pass_ms_p95=float(np.percentile(lookup_ms,95)),
                lookup_warm_ms_p50=float(np.median(warm_ms)),lookup_warm_ms_p95=float(np.percentile(warm_ms,95)),
                raw_page_sample_rows=len(pipeline),raw_page_pipeline_ms_p50=float(np.median(pipeline)) if pipeline else None,
                raw_page_pipeline_ms_p95=float(np.percentile(pipeline,95)) if pipeline else None,
                max_reload_score_difference=parity,max_raw_page_score_difference=max(page_parity) if page_parity else None,
                max_original_feature_extraction_difference=max(extraction_parity) if extraction_parity else None,
                timing_notes='One local CPU process; libraries already imported for bundle loading; warm-cache page timing after parity extraction, one pass over 32 fixed dev pages. Not cold start, service throughput or directly matched to the older pipeline harness.',
                saved_v1_unchanged=True,saved_v1_hashes=old_hashes,software=versions,
                limitations=['Popularity is not a security verdict; ranked domains can be compromised and unknown domains can be benign.',
                             'Shared-content exclusions are a conservative starter policy, not an exhaustive hosting taxonomy.',
                             'Dated 2024-07-01 ranks avoid future leakage for this pilot, but are stale for current operational reputation.',
                             'Fixed sample of three smallest training files; class/popularity correlation and sampling bias require independent validation.',
                             'Model scores are uncalibrated; no allowlist override or manually forced importance.',
                             'CPU timings are local measurements, not throughput/SLA claims. Runtime libraries are excluded from bundle bytes.',
                             'Raw ranking and index stay private; consult upstream/provider terms before redistribution or commercial deployment.'])
    write_json(reports/'domain_reputation_experiment.json',report)
    pd.DataFrame(rows).to_csv(reports/'domain_reputation_development_metrics.csv',index=False)
    pd.DataFrame(strata).to_csv(reports/'domain_reputation_development_slices.csv',index=False)
    pd.DataFrame(coverage).to_csv(reports/'domain_reputation_coverage.csv',index=False)
    pd.DataFrame(importance).to_csv(reports/'domain_reputation_feature_importance.csv',index=False)
    write_charts(root,report,pd.DataFrame(importance))
    export_aggregates(root)
    return report


def save_bundle(root,models,fitted,threshold,lookup,versions,plan_sha,policy_sha):
    bundle=models/'bundle';bundle.mkdir(exist_ok=True)
    (bundle/'runtime').mkdir(exist_ok=True);(bundle/'reputation').mkdir(exist_ok=True)
    for name in ('features.py','domain_reputation.py','reputation_runtime.py'):
        shutil.copyfile(root/'src'/name,bundle/'runtime'/name)
    for name in ('ranks.sqlite','snapshot_manifest.json'):
        shutil.copyfile(root/'data/reputation/tranco_20240701_uts46'/name,bundle/'reputation'/name)
    for name in ('experiment_plan.json','frozen_policies.json'):
        shutil.copyfile(models/name,bundle/name)
    model,imputer=fitted
    model.save_model(str(bundle/'model.txt'));joblib.dump(imputer,bundle/'imputer.joblib')
    (bundle/'runtime_requirements.txt').write_text(''.join(f'{p}=={v}\n' for p,v in versions.items()),encoding='utf-8')
    manifest=dict(schema_version=1,status='experimental_not_deployment_qualified',columns=COLUMNS,threshold=threshold,
                  max_html_bytes=262144,software=versions,plan_sha256=plan_sha,policy_sha256=policy_sha,
                  ranking_source=lookup.metadata['permalink'],files={})
    manifest['files']={p.relative_to(bundle).as_posix():checksum(p) for p in bundle.rglob('*')
                       if p.is_file() and p.name!='manifest.json' and '__pycache__' not in p.parts}
    write_json(bundle/'manifest.json',manifest)
    return bundle


def write_charts(root,report,importance):
    table=pd.DataFrame(report['development_metrics'])
    fig,axes=plt.subplots(1,2,figsize=(13,5.8))
    labels=['Base / 0.5','Base / OOF','+ reputation / 0.5','+ reputation / OOF']
    x=np.arange(4)
    axes[0].bar(x-.18,table.precision*100,.36,label='Precision',color='#247991')
    axes[0].bar(x+.18,table.recall*100,.36,label='Recall',color='#d26a38')
    axes[0].set(xticks=x,xticklabels=labels,ylabel='Percent',ylim=(0,105),title='Same inspected development rows; not new test evidence')
    axes[0].tick_params(axis='x',rotation=20);axes[0].legend(frameon=False)
    axes[1].bar(x,table.fp,color='#ba4c5a')
    for i,r in table.iterrows():axes[1].text(i,r.fp+1,f'FP {r.fp}\nFN {r.fn}',ha='center',fontsize=9)
    axes[1].set(xticks=x,xticklabels=labels,ylabel='False positives',ylim=(0,max(table.fp)*1.3+1),title='Recall budget still applies')
    axes[1].tick_params(axis='x',rotation=20)
    save_chart(fig,root/'artifacts/charts','23_domain_reputation_development','Fixed LightGBM preset; thresholds selected only on grouped training OOF scores')
    fig,axes=plt.subplots(1,2,figsize=(13,5.8))
    cov=pd.DataFrame(report['coverage'])
    axes[0].bar([r.partition+' / '+r.label for r in cov.itertuples()],cov.ranked_fraction*100,color=['#247991','#d26a38']*2)
    axes[0].set(ylabel='Percent with popularity support',ylim=(0,105),title='Coverage is strongly class-dependent in this pilot')
    axes[0].tick_params(axis='x',rotation=20)
    top=importance[importance.variant.eq('reputation')].nlargest(10,'gain_share').sort_values('gain_share')
    axes[1].barh(top.feature,top.gain_share*100,color=['#398452' if c.startswith('rep_') else '#9aa5af' for c in top.feature])
    axes[1].set(xlabel='Training gain share (%)',title='Learned importance; correlated features share gain')
    save_chart(fig,root/'artifacts/charts','24_domain_reputation_coverage','Popularity is a proxy, not proof of safety; shared content does not inherit provider rank')


def export_aggregates(root):
    root=Path(root)
    paths=list((root/'artifacts/reports').glob('domain_reputation*'))
    paths += list((root/'artifacts/charts').glob('23_domain_reputation*'))
    paths += list((root/'artifacts/charts').glob('24_domain_reputation*'))
    for relative in ('notebooks/06_domain_reputation.ipynb','artifacts/06_domain_reputation_executed.ipynb'):
        if (root/relative).exists():paths.append(root/relative)
    target=root/'artifacts/domain_reputation_artifacts.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(paths):archive.write(path,path.relative_to(root).as_posix())
    return target
