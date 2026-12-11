"""Evaluate frozen classifiers/policies once on the full official test split."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve

from analysis import component_groups, plot_style
from boosting_benchmark import BENCHMARK_COLORS
from dataio import sha_file
from features import FEATURES
from heldout_data import prepare_test_features
from precision_experiment import group_intervals


def metrics_at_threshold(y, score, threshold):
    predicted = score >= threshold
    tp = int(np.sum(predicted & (y == 1)))
    fp = int(np.sum(predicted & (y == 0)))
    fn = int(np.sum(~predicted & (y == 1)))
    tn = int(np.sum(~predicted & (y == 0)))
    return dict(rows=len(y), phishing_rows=int(np.sum(y)), benign_rows=int(np.sum(y == 0)),
                phishing_prevalence=float(np.mean(y)) if len(y) else None,
                tp=tp, fp=fp, tn=tn, fn=fn,
                precision=float(tp/(tp+fp)) if tp+fp else None,
                recall=float(tp/(tp+fn)) if tp+fn else None,
                specificity=float(tn/(tn+fp)) if tn+fp else None,
                false_positive_rate=float(fp/(fp+tn)) if fp+tn else None,
                accuracy=float((tp+tn)/len(y)) if len(y) else None,
                f1=float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else None,
                average_precision=float(average_precision_score(y, score)) if len(np.unique(y)) == 2 else None,
                roc_auc=float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None)


def assert_frozen(root, plan, expected_plan_sha):
    root = Path(root)
    assert sha_file(root/'artifacts/reports/heldout_test_plan.json') == expected_plan_sha
    assert sha_file(root/'src/features.py') == plan['feature_extractor_sha256']
    assert sha_file(root/'data/derived/pilot_features.parquet') == plan['development_feature_table_sha256']
    for relative, expected in plan['source_code_sha256'].items():
        assert sha_file(root/'src'/relative) == expected, 'Frozen extraction/scoring helper changed: '+relative
    for package, version in plan['software'].items():
        assert importlib.metadata.version(package) == version, 'Software differs from frozen model environment'
    for descriptor in plan['model_artifacts'].values():
        for path, expected in descriptor['sha256'].items():
            assert sha_file(root/path) == expected, 'Frozen model changed: '+path


def audit_test_identity(development, test):
    identity_columns = ['domain_group', 'url_group', 'html_group', 'html_prefix_group']
    direct = {}
    for column in identity_columns:
        known = set(development.loc[development[column].ne(''), column])
        mask = test[column].ne('') & test[column].isin(known)
        direct[column] = dict(test_rows_linked=int(mask.sum()), overlapping_unique_identities=int(test.loc[mask, column].nunique()))
    combined = pd.concat([development[identity_columns], test[identity_columns]], ignore_index=True)
    groups = component_groups(combined)
    dev_groups, test_groups = groups[:len(development)], groups[len(development):]
    novel = ~np.isin(test_groups, np.unique(dev_groups))
    duplicates = test.duplicated(['url_group', 'html_group'], keep=False)
    conflicts = test.groupby(['url_group', 'html_group'])['y'].transform('nunique') > 1
    audit = dict(development_rows=len(development), test_rows=len(test), direct_overlap=direct,
                 test_rows_connected_to_any_development_identity=int(np.sum(~novel)),
                 novel_connected_group_test_rows=int(np.sum(novel)),
                 test_connected_components=int(len(np.unique(test_groups))),
                 rows_in_repeated_test_url_html_pairs=int(duplicates.sum()),
                 test_url_html_duplicate_rows_after_first=int(test.duplicated(['url_group', 'html_group']).sum()),
                 rows_in_contradictory_test_url_html_pairs=int(conflicts.sum()),
                 primary_test_rows_filtered_or_deduplicated=False,
                 near_duplicate_phishing_kit_audit_complete=False)
    return audit, novel, test_groups


def evaluate_frozen_test(root, download_workers=2):
    root = Path(root)
    reports = root/'artifacts/reports'
    plan_path = reports/'heldout_test_plan.json'
    if not plan_path.exists():
        raise FileNotFoundError('Freeze the development-selected versions with scripts/freeze_heldout_plan.py first')
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    plan_sha = sha_file(plan_path)
    assert_frozen(root, plan, plan_sha)
    test, source_manifest = prepare_test_features(root, plan_path, workers=download_workers)
    assert len(test) == source_manifest['total_rows']
    assert len(test) == 168060, 'Unexpected full-split row count at pinned revision; investigate'
    development = pd.read_parquet(root/'data/derived/pilot_features.parquet')
    identity_audit, novel, groups = audit_test_identity(development, test)
    feature_path = root/'data/derived/official_test_features.parquet'
    test.to_parquet(feature_path, index=False)
    x, y = test[FEATURES].to_numpy(dtype=float), test.y.to_numpy(dtype=int)
    assert set(np.unique(y)) == {0, 1}
    inputs = root/'data/derived/official_test_prediction_inputs.npz'
    # Prediction workers receive only X and feature schema, never test labels.
    np.savez(inputs, x_test=x, columns=np.array(FEATURES, dtype='U'))
    matrix_hash = hashlib.sha256(x.tobytes()).hexdigest()
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    env['PYTHONPATH'] = os.pathsep.join(str(p) for p in sys.path if p and Path(p).exists())
    score_root = root/'artifacts/models/heldout_test'
    score_root.mkdir(parents=True, exist_ok=True)
    score_sources, score_arrays, timing = {}, {}, {}
    equivalent = {}
    for model_id, descriptor in plan['model_artifacts'].items():
        signature = (descriptor['family'], descriptor['sha256'][descriptor['native_model']], descriptor['sha256'][descriptor['preprocessor']])
        if signature in equivalent:
            original = equivalent[signature]
            score_sources[model_id] = score_sources[original]
            score_arrays[model_id] = score_arrays[original]
            timing[model_id] = dict(timing[original], identical_artifact_prediction_reused_from=original)
            print('Identical classifier/imputer hashes: reused predictions for '+model_id, flush=True)
            continue
        equivalent[signature] = model_id
        directory = score_root/model_id.replace('/', '_')
        directory.mkdir(parents=True, exist_ok=True)
        identity = dict(plan_sha256=plan_sha, feature_matrix_sha256=matrix_hash, model_id=model_id,
                        worker_sha256=sha_file(root/'src/heldout_worker.py'), software=plan['software'])
        receipt_path = directory/'score_receipt.json'
        identity_path = directory/'prediction_identity.json'
        cached = False
        if receipt_path.exists() and identity_path.exists():
            old = json.loads(identity_path.read_text(encoding='utf-8'))
            receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
            cached = old == identity and sha_file(directory/'test_scores.npy') == receipt['score_sha256']
        if not cached:
            with (directory/'process.log').open('w', encoding='utf-8') as log:
                process = subprocess.run([sys.executable, '-u', '-B', str(root/'src/heldout_worker.py'), '--mode', 'score',
                    '--root', str(root), '--model-id', model_id, '--inputs', str(inputs), '--output', str(directory),
                    '--plan', str(plan_path)], env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1200,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            if process.returncode:
                raise RuntimeError('Frozen-model prediction failed; inspect '+str(directory/'process.log'))
            identity_path.write_text(json.dumps(identity, indent=2), encoding='utf-8')
        receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        assert not receipt['classifier_fitted'] and not receipt['label_access']
        probability = np.load(directory/'test_scores.npy', allow_pickle=False)
        assert len(probability) == len(test) and np.isfinite(probability).all()
        assert_frozen(root, plan, plan_sha)
        score_arrays[model_id] = probability
        score_sources[model_id] = (directory/'test_scores.npy').relative_to(root).as_posix()
        timing[model_id] = receipt
        print('Frozen scores ready: '+model_id, flush=True)
    subsets = {'full_official_test': np.ones(len(test), dtype=bool), 'novel_identity_components': novel,
               'complete_html': (test.html_truncated.eq(0) & test.html_missing.eq(0) & test.html_parse_failed.eq(0)).to_numpy(),
               'truncated_html': test.html_truncated.eq(1).to_numpy(),
               'missing_or_failed_html': (test.html_missing.eq(1) | test.html_parse_failed.eq(1)).to_numpy()}
    records = []
    for subset, mask in subsets.items():
        if not mask.any():
            continue
        for policy in plan['policies']:
            if subset != 'full_official_test' and not policy['primary']:
                continue
            probability = score_arrays[policy['model_id']]
            row = dict(policy, subset=subset, **metrics_at_threshold(y[mask], probability[mask], policy['threshold']))
            if subset == 'full_official_test' and policy['primary']:
                if row['precision'] is not None:
                    row.update(group_intervals(y, probability, policy['threshold'], groups))
                else:
                    row.update({metric+'_group_bootstrap_95_'+side:None for metric in ('precision','recall','fpr') for side in ('low','high')})
            records.append(row)
    for row in records:
        if row['variant'] == 'precision_selected':
            reference = next(r for r in records if r['model'] == row['model'] and r['variant'] == 'original' and r['subset'] == row['subset'])
            row.update(recall_delta_pp_vs_original=100*(row['recall']-reference['recall']) if row['recall'] is not None and reference['recall'] is not None else None,
                       precision_delta_pp_vs_original=100*(row['precision']-reference['precision']) if row['precision'] is not None and reference['precision'] is not None else None,
                       within_5pp_recall_loss_on_same_test=bool(row['recall'] >= reference['recall']-.05-1e-12) if row['recall'] is not None and reference['recall'] is not None else None)
    table = pd.DataFrame(records)
    table.to_csv(reports/'heldout_test_metrics.csv', index=False)
    timing_rows = []
    for model_id, receipt in timing.items():
        descriptor = plan['model_artifacts'][model_id]
        timing_rows.append(dict(model_id=model_id, **receipt['timing'],
                           full_test_prediction_seconds=receipt['full_test_prediction_seconds'],
                           inference_bundle_zip_bytes=(root/descriptor['bundle']).stat().st_size,
                           native_model_bytes=(root/descriptor['native_model']).stat().st_size,
                           resident_rss_mib=receipt['resident_rss_mib'],
                           reused_predictions_from=receipt.get('identical_artifact_prediction_reused_from')))
    pd.DataFrame(timing_rows).to_csv(reports/'heldout_test_latency_footprint.csv', index=False)
    slice_rows = []
    months = pd.to_datetime(test.collection_date, utc=True, errors='coerce').dt.strftime('%Y-%m').fillna('unknown')
    for policy in [p for p in plan['policies'] if p['primary'] and p['variant'] != 'original' or p['model_id'] == 'random_forest/original']:
        for value in sorted(months.unique()):
            mask = months.eq(value).to_numpy()
            slice_rows.append(dict(model=policy['model'], variant=policy['variant'], month=value,
                                  **metrics_at_threshold(y[mask], score_arrays[policy['model_id']][mask], policy['threshold'])))
    pd.DataFrame(slice_rows).to_csv(reports/'heldout_test_month_slices.csv', index=False)
    quality = dict(rows=len(test), phishing_rows=int(y.sum()), benign_rows=int(np.sum(y == 0)),
                   phishing_prevalence=float(np.mean(y)), files=len(source_manifest['files']),
                   html_truncated_rows=int(test.html_truncated.sum()), html_missing_rows=int(test.html_missing.sum()),
                   html_parse_failed_rows=int(test.html_parse_failed.sum()), invalid_url_rows=int(test.url_invalid.sum()),
                   by_label=test.groupby('label')[['html_truncated','html_missing','html_parse_failed','url_invalid']].mean().to_dict(),
                   language_counts={str(k):int(v) for k,v in test.language.value_counts().items()},
                   collection_date_min=str(test.collection_date.min()), collection_date_max=str(test.collection_date.max()))
    assert_frozen(root, plan, plan_sha)
    result = dict(protocol=1, dataset=plan['dataset'], revision=plan['revision'], full_official_test=True,
                  official_test_split_accessed=True, frozen_plan_sha256=plan_sha, feature_matrix_sha256=matrix_hash,
                  frozen_before_test_content_access=True, classifiers_refitted=False, thresholds_retuned=False,
                  test_rows_removed_from_primary_metrics=0, frozen_policies=plan['policies'], quality=quality,
                  source_manifest=source_manifest, identity_audit=identity_audit, metrics=records,
                  latency_footprint=timing_rows, score_sources=score_sources,
                  score_sha256={path:sha_file(root/path) for path in set(score_sources.values())},
                  evaluation_code_sha256={name:sha_file(root/'src'/name) for name in ('heldout_test.py','heldout_data.py','heldout_worker.py')},
                  development_selection_bias='Versions selected on inspected development data; this official test was first used after freezing them.',
                  limitations=['Full official test uses all source rows, including duplicates/invalid URLs; novelty subset is supplementary.',
                               'Identity audit covers exact domains/URLs/full/prefix HTML connectivity, not all near-duplicate phishing kits.',
                               'Bootstrap resamples connected identity components, 1000 repetitions; it does not establish future-time/adversarial robustness.',
                               'Warm CPU feature-matrix latency excludes URL/HTML parsing, HTTP/network, queues, concurrency and cold starts.',
                               'Batch latency uses a seeded 10000-row timing subset; full-test prediction elapsed time is a separate single measurement.',
                               'RSS is a resident worker snapshot including libraries/data, not peak or model-only serving memory.',
                               'The test is now inspected: further changes must use training/development data and require a new independent assessment.'])
    (reports/'heldout_test_results.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    return result


def save_test_chart(fig,directory,name,title):
    """Official-test figures must not inherit the historical development footer."""
    fig.suptitle(title,fontsize=17,fontweight='bold',x=.06,ha='left',y=.99,color='#173549')
    fig.text(.06,.015,'Full official test: 168,060 rows; frozen classifiers and thresholds; no refitting or test tuning',
             fontsize=8,color='#687680')
    fig.tight_layout(rect=(.02,.045,1,.94))
    path=Path(directory)
    path.mkdir(parents=True,exist_ok=True)
    fig.savefig(path/(name+'.png'),dpi=160,bbox_inches='tight')
    fig.savefig(path/(name+'.svg'),bbox_inches='tight')


def heldout_charts(result, root):
    root = Path(root)
    table = pd.DataFrame(result['metrics'])
    primary = table[table.subset.eq('full_official_test') & table.primary]
    names = ['Random forest','XGBoost','LightGBM','CatBoost']
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    x = np.arange(4)
    for ax, metric, title in [(axes[0],'precision','Precision on full official test'),(axes[1],'recall','Recall on full official test')]:
        original = primary[primary.variant.eq('original')].set_index('model')[metric].reindex(names)
        selected = primary[primary.variant.eq('precision_selected')].set_index('model')[metric].reindex(names)
        selected.loc['Random forest'] = original.loc['Random forest']
        for offset, values, label, color in [(-.18,original,'Original threshold 0.5','#9aa5af'),(.18,selected,'Frozen precision version','#247991')]:
            bars = ax.bar(x+offset, values*100, .36, color=color, label=label)
            ax.bar_label(bars, fmt='%.1f', fontsize=9, padding=3)
        ax.set_xticks(x,names,rotation=12)
        ax.set(title=title,ylabel='Percent',ylim=(0,106))
        ax.legend(frameon=False,fontsize=9,loc='lower left')
    save_test_chart(fig,root/'artifacts/charts','17_official_test_precision_recall',
               'Full official test: frozen models and thresholds; random forest remains unchanged')
    previous=json.loads((root/'artifacts/reports/boosting_benchmark.json').read_text(encoding='utf-8'))
    prior={r['model']:r for r in previous['metrics']}
    chosen=primary[primary.variant.eq('precision_selected') | primary.model.eq('Random forest')]
    fig,axes=plt.subplots(1,2,figsize=(13,6))
    for row in chosen.to_dict('records'):
        for ax,metric in zip(axes,['precision','recall']):
            if row[metric] is None or pd.isna(row[metric]):continue
            dev=row.get('development_'+metric)
            if dev is None or pd.isna(dev):dev=prior[row['model']][metric]
            lower=row[metric+'_group_bootstrap_95_low'];upper=row[metric+'_group_bootstrap_95_high']
            color=BENCHMARK_COLORS[row['model']]
            ax.scatter(dev*100,row[metric]*100,color=color,label=row['model'],s=64,zorder=3)
            if lower is not None and upper is not None and not pd.isna(lower) and not pd.isna(upper):
                ax.vlines(dev*100,lower*100,upper*100,color=color,linewidth=1.5)
                ax.hlines([lower*100,upper*100],dev*100-.6,dev*100+.6,color=color,linewidth=1.5)
    for ax,metric in zip(axes,['precision','recall']):
        ax.plot([0,100],[0,100],'--',color='#9aa5af',linewidth=1)
        ax.set(xlabel='Inspected development '+metric+' (%)',ylabel='Official test '+metric+' (%)',
               title=metric.capitalize()+' transfer',xlim=(0,101),ylim=(0,101))
        ax.legend(frameon=False,fontsize=9,loc='lower right')
    save_test_chart(fig,root/'artifacts/charts','18_official_test_generalization',
               'Development to test transfer; vertical intervals use connected-group bootstrap')
    selected=primary[primary.variant.eq('precision_selected')]
    fig,axes=plt.subplots(1,2,figsize=(14,6))
    values=selected.recall_delta_pp_vs_original
    axes[0].bar(selected.model,values,color=['#398452' if r else '#ba4c5a' for r in selected.within_5pp_recall_loss_on_same_test])
    axes[0].axhline(-5,color='#ba4c5a',linestyle='--',label='Maximum allowed loss: 5 points')
    axes[0].axhline(0,color='#9aa5af',linewidth=1)
    axes[0].set(title='Recall change versus original on SAME test rows',ylabel='Percentage points')
    axes[0].legend(frameon=False,fontsize=8)
    costs=pd.DataFrame(result['latency_footprint']).set_index('model_id')
    ids=['random_forest/original','xgboost/selected','lightgbm/selected','catboost/selected']
    milliseconds=costs.loc[ids,'single_feature_row_ms_p50']
    axes[1].barh(names,milliseconds,color=[BENCHMARK_COLORS[n] for n in names])
    axes[1].set(xscale='log',xlabel='Warm feature-row p50 milliseconds (log scale)',title='One CPU thread; parsing and service overhead excluded')
    axes[1].invert_yaxis()
    for i,value in enumerate(milliseconds):axes[1].text(value*1.05,i,f'{value:.2f}',va='center',fontsize=9)
    axes[1].set_xlim(milliseconds.min()*.7,milliseconds.max()*1.7)
    save_test_chart(fig,root/'artifacts/charts','19_official_test_recall_latency',
               'Frozen precision policy: empirical recall guard and CPU inference tradeoff')


def export_heldout_artifacts(root):
    import zipfile
    root=Path(root)
    target=root/'artifacts/heldout_test_artifacts.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((root/'artifacts/reports').glob('heldout_test_*')):
            if path.suffix in ('.json','.csv'):archive.write(path,'reports/'+path.name)
        for prefix in ('17_','18_','19_'):
            for path in sorted((root/'artifacts/charts').glob(prefix+'*')):
                if path.suffix in ('.png','.svg'):archive.write(path,'charts/'+path.name)
    return target
