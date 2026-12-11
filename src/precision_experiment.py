"""Precision-focused grouped training search; frozen development assessment."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold

from analysis import component_groups, save_chart
from boosting_benchmark import benchmark_split, BENCHMARK_COLORS
from features import FEATURES
from precision_core import FAMILIES, LABELS, candidates, decision_metrics


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def group_intervals(y, score, threshold, groups, repeats=1000):
    # Descriptive group-bootstrap uncertainty on the inspected assessment set.
    predicted = score >= threshold
    codes = np.unique(groups, return_inverse=True)[1]
    counts = np.zeros((codes.max()+1, 4), dtype=int)
    for column, mask in enumerate((predicted & (y == 1), predicted & (y == 0),
                                   ~predicted & (y == 1), ~predicted & (y == 0))):
        counts[:, column] = np.bincount(codes, weights=mask, minlength=len(counts)).astype(int)
    rng = np.random.default_rng(42)
    values = []
    for _ in range(repeats):
        tp, fp, fn, tn = counts[rng.integers(len(counts), size=len(counts))].sum(axis=0)
        if tp+fp and tp+fn and fp+tn:
            values.append((tp/(tp+fp), tp/(tp+fn), fp/(fp+tn)))
    limits = np.percentile(values, [2.5, 97.5], axis=0)
    return {metric+'_group_bootstrap_95_'+side: float(limits[i, j])
            for j, metric in enumerate(('precision', 'recall', 'fpr'))
            for i, side in enumerate(('low', 'high'))}


def run_precision_experiment(frame, root, reuse_cached=True):
    root = Path(root)
    reports = root/'artifacts/reports'
    models = root/'artifacts/models/precision_experiment'
    reports.mkdir(parents=True, exist_ok=True)
    train, val, split = benchmark_split(frame)
    reference = json.loads((reports/'boosting_benchmark.json').read_text(encoding='utf-8'))
    assert split == reference['split'], 'Do not replace the original assessment membership'
    prior = {r['model']: r for r in reference['metrics']}
    versions = {p: importlib.metadata.version(p) for p in ('numpy', 'scikit-learn', 'xgboost', 'lightgbm', 'catboost')}
    identity = dict(protocol=1, user_max_recall_loss_pp=5, safety_margin_pp=2, folds=3, seed=42,
                    candidates=candidates(), split=split, software=versions, platform=platform.platform(),
                    python=platform.python_version(), feature_cache_sha256=digest(root/'data/derived/pilot_features.parquet'),
                    reference_report_sha256=digest(reports/'boosting_benchmark.json'),
                    source_sha256={name: digest(root/'src'/name) for name in
                                   ('precision_core.py', 'precision_worker.py', 'precision_experiment.py')})
    cache_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    report_path = reports/'precision_experiment.json'
    if reuse_cached and report_path.exists():
        saved = json.loads(report_path.read_text(encoding='utf-8'))
        if saved['cache_key'] == cache_key:
            for name, expected in saved['private_asset_sha256'].items():
                path = root/name
                assert path.resolve().is_relative_to(models.resolve())
                assert digest(path) == expected, f'Private artifact changed: {name}'
            print('Verified precision experiment cache; historical search/measurements reused.', flush=True)
            return saved
    groups = component_groups(train)
    fold_id = np.full(len(train), -1, dtype=int)
    audits = []
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    for fold, (ti, ci) in enumerate(cv.split(train, train.y, groups)):
        fit, calibration = train.iloc[ti], train.iloc[ci]
        overlaps = {c: len(set(fit[c][fit[c].ne('')]) & set(calibration[c][calibration[c].ne('')]))
                    for c in ('domain_group', 'url_group', 'html_group', 'html_prefix_group')}
        assert not any(overlaps.values()) and set(groups[ti]).isdisjoint(groups[ci])
        assert fit.y.nunique() == calibration.y.nunique() == 2
        assert (fold_id[ci] == -1).all()
        fold_id[ci] = fold
        audits.append(dict(fold=fold, fit_rows=len(ti), calibration_rows=len(ci),
                           calibration_positive_rows=int(calibration.y.sum()), overlap=overlaps))
    assert (fold_id >= 0).all()
    derived = root/'data/derived'
    search_inputs = derived/'precision_training_only.npz'
    np.savez(search_inputs, x_train=train[FEATURES].to_numpy(dtype=float), y_train=train.y.to_numpy(),
             fold_id=fold_id, columns=np.array(FEATURES, dtype='U'))
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    env['PYTHONPATH'] = os.pathsep.join(str(p) for p in sys.path if p and Path(p).exists())
    worker = root/'src/precision_worker.py'
    def launch(mode, key, directory, inputs, extra=()):
        directory.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-u', '-B', str(worker), '--mode', mode, '--model', key,
                   '--inputs', str(inputs), '--output', str(directory), *map(str, extra)]
        with (directory/'process.log').open('w', encoding='utf-8') as log:
            process = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1200,
                                     creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        if process.returncode:
            raise RuntimeError(f'{mode} {key} failed; inspect {directory}/process.log')
        print((directory/'process.log').read_text(encoding='utf-8').strip(), flush=True)
    choices = {}
    for key in FAMILIES:
        directory = models/'search'/key
        launch('search', key, directory, search_inputs, ('--prior-recall', prior[LABELS[key]]['recall']))
        choices[key] = json.loads((directory/'search.json').read_text(encoding='utf-8'))
    # This file is frozen BEFORE assessment features/labels are supplied to any new worker.
    frozen = dict(choices=choices, cache_key=cache_key, selection_uses_assessment_scores=False,
                  policy='Maximize 95% Wilson precision lower bound on grouped training OOF scores; 5pp loss, 2pp safety margin.',
                  recall_target_relative_to_training_oof_reference=True)
    selections = models/'frozen_selections.json'
    selections.write_text(json.dumps(frozen, indent=2), encoding='utf-8')
    frozen_sha = digest(selections)
    assessment_inputs = derived/'precision_assessment.npz'
    np.savez(assessment_inputs, x_train=train[FEATURES].to_numpy(dtype=float), y_train=train.y.to_numpy(),
             x_val=val[FEATURES].to_numpy(dtype=float), y_val=val.y.to_numpy(), columns=np.array(FEATURES, dtype='U'))
    assessments, rows, timing = {}, [], []
    y = val.y.to_numpy()
    for key in ['random_forest', *FAMILIES]:
        for variant in (['reference'] if key == 'random_forest' else ['reference', 'optimized']):
            directory = models/variant/key
            extra = ('--reference-dir', root/'artifacts/models/boosting_benchmark'/key) if variant == 'reference' else ('--selections', selections)
            launch('assess', key, directory, assessment_inputs, extra)
            details = json.loads((directory/'assessment.json').read_text(encoding='utf-8'))
            assessments[key+'/'+variant] = details
            timing.append(dict(model=LABELS[key], variant=variant, **details['timing'],
                               inference_bundle_zip_bytes=details['inference_bundle_zip_bytes'],
                               native_model_bytes=details['native_model_bytes'], fit_seconds=details['fit_seconds'],
                               resident_rss_mib=details['resident_rss_mib']))
            score = np.load(directory/'validation_scores.npy')
            if variant == 'reference':
                rows.append(dict(model=LABELS[key], variant='reference', allowed_loss_pp=0, threshold=.5,
                                 **decision_metrics(y, score, .5)))
                policies = choices[key]['reference_policies'] if key in FAMILIES else {}
                label = 'threshold_only'
            else:
                policies = choices[key]['selected_policies']
                label = 'optimized'
            for loss, p in policies.items():
                record = dict(model=LABELS[key], variant=label, allowed_loss_pp=int(loss), threshold=p['threshold'],
                              **decision_metrics(y, score, p['threshold']))
                baseline = prior[LABELS[key]]
                record.update(recall_floor=baseline['recall']-int(loss)/100,
                              recall_delta_pp=100*(record['recall']-baseline['recall']),
                              precision_delta_pp=100*(record['precision']-baseline['precision']),
                              recall_guard_passed=bool(record['recall'] >= baseline['recall']-int(loss)/100-1e-12),
                              oof_precision=p['precision'], oof_recall=p['recall'])
                if loss == '5' and variant == 'optimized':
                    record.update(group_intervals(y, score, p['threshold'], component_groups(val)))
                rows.append(record)
    assert digest(selections) == frozen_sha, 'Selections changed during assessment'
    candidates_table = []
    for key, choice in choices.items():
        for c in choice['candidates']:
            candidates_table.append(dict(model=LABELS[key], candidate=c['candidate'], **c['config'],
                                         selected=c['candidate'] == choice['selected_candidate'],
                                         cv_fit_seconds=c['cv_fit_seconds'], oof_average_precision=c['oof_average_precision'],
                                         **c['policies']['5']))
    table = pd.DataFrame(rows)
    pd.DataFrame(candidates_table).to_csv(reports/'precision_search_candidates.csv', index=False)
    table.to_csv(reports/'precision_operating_points.csv', index=False)
    pd.DataFrame(timing).to_csv(reports/'precision_latency_footprint.csv', index=False)
    prevalence = []
    for row in rows:
        if row['variant'] == 'reference' and row['model'] == 'Random forest' or row['variant'] == 'optimized' and row['allowed_loss_pp'] == 5:
            for rate in (.001, .01, .1, float(y.mean())):
                tpr, fpr = row['recall'], row['false_positive_rate']
                ppv = rate*tpr/(rate*tpr+(1-rate)*fpr)
                prevalence.append(dict(model=row['model'], prevalence=rate, implied_precision=ppv,
                                       false_positives_per_10000=(1-rate)*fpr*10000,
                                       missed_phishing_per_10000=rate*(1-tpr)*10000,
                                       assumption='Illustration: validation TPR/FPR transfer unchanged; not measured deployment precision'))
    pd.DataFrame(prevalence).to_csv(reports/'precision_prevalence_scenarios.csv', index=False)
    report = dict(cache_key=cache_key, cache_identity=identity, split=split, folds=audits,
                  user_max_recall_loss_pp=5, oof_recall_safety_margin_pp=2, grouped_cv_fits=54,
                  official_test_split_accessed=False, validation_used_for_selection=False,
                  prior_validation_recalls_used_only_for_assessment_guard=True, selections_frozen_before_assessment=True,
                  frozen_selections_sha256=frozen_sha, choices=choices, operating_points=rows,
                  latency_footprint=timing, prevalence_scenarios=prevalence,
                  selection_has_hard_latency_constraint=False,
                  limitations=['Inspected convenience-pilot development set, not a fresh final test.',
                               'Recall floors constrain OOF selection, not guaranteed unseen-data recall; failed validation guards are reported.',
                               'OOF threshold and candidate results are selection statistics, not unbiased performance estimates.',
                               'Wilson bounds rank candidates; they do not adjust for grouped dependence or multiple comparisons.',
                               'Group-bootstrap intervals are descriptive and do not account for prior inspection/selection.',
                               'One-thread warm feature-matrix latency excludes extraction/network/queues and is not service RPS.',
                               'RSS includes runtime/libraries/data and is a resident snapshot, not peak or model-only RAM.',
                               'Reference and optimized models use the same new timing harness; old notebook timings remain historical.',
                               'Probability scores are not calibrated deployment probabilities; precision depends on prevalence.'])
    assets = [selections]
    for path in models.rglob('*'):
        if path.is_file() and path.suffix in ('.json', '.npy', '.npz', '.ubj', '.txt', '.cbm', '.joblib', '.zip'):
            assets.append(path)
    report['private_asset_sha256'] = {p.relative_to(root).as_posix(): digest(p) for p in assets}
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    return report


def precision_charts(report, root):
    root = Path(root)
    directory = root/'artifacts/charts'
    table = pd.DataFrame(report['operating_points'])
    primary = table[(table.variant == 'optimized') & table.allowed_loss_pp.eq(5)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for row in primary.to_dict('records'):
        key = next(k for k, v in LABELS.items() if v == row['model'])
        score = np.load(root/'artifacts/models/precision_experiment/optimized'/key/'validation_scores.npy')
        y = np.load(root/'data/derived/precision_assessment.npz')['y_val']
        p, r, _ = precision_recall_curve(y, score)
        color = BENCHMARK_COLORS[row['model']]
        axes[0].step(r, p, where='post', color=color, label=row['model'])
        axes[0].scatter(row['recall'], row['precision'], color=color, s=65, edgecolor='black', zorder=4)
    axes[0].set(xlabel='Phishing recall', ylabel='Phishing precision', xlim=(.75, 1), ylim=(.85, 1.005),
                title='Locked 5-point policy on inspected validation')
    axes[0].legend(frameon=False)
    for i, name in enumerate(primary.model):
        subset = table[table.model.eq(name) & (table.variant.eq('reference') | (table.variant.isin(['threshold_only', 'optimized']) & table.allowed_loss_pp.eq(5)))]
        axes[1].plot(subset.recall, subset.precision, 'o-', color=BENCHMARK_COLORS[name], label=name)
        for row in subset.to_dict('records'):
            axes[1].annotate(row['variant'].replace('_', ' '), (row['recall'], row['precision']),
                             xytext=(5, 4 if i % 2 == 0 else -13), textcoords='offset points', fontsize=8)
    axes[1].set(xlabel='Recall', ylabel='Precision', title='Threshold-only versus model search', xlim=(.78, .94), ylim=(.91, 1.005))
    save_chart(fig, directory, '14_precision_operating_points', 'Training-only grouped search; assessment is inspected development data')
    costs = pd.DataFrame(report['latency_footprint'])
    labels = costs.model+' / '+costs.variant
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    for ax, column, title, scale in [(axes[0], 'single_feature_row_ms_p50', 'Warm single-row p50 (ms)', 1),
                                      (axes[1], 'single_feature_row_ms_p95', 'Warm single-row p95 (ms)', 1),
                                      (axes[2], 'inference_bundle_zip_bytes', 'Compressed inference bundle (KiB)', 1024)]:
        values = costs[column]/scale
        ax.barh(labels, values, color=[BENCHMARK_COLORS[n] for n in costs.model])
        ax.invert_yaxis()
        ax.set(xlabel=title, xscale='log')
        for i, value in enumerate(values):
            ax.text(value*1.04, i, f'{value:.2f}', va='center', fontsize=8)
        ax.set_xlim(values.min()*.65, values.max()*2)
        if ax != axes[0]: ax.set_yticklabels([])
    save_chart(fig, directory, '15_precision_latency_footprint', 'Same-run, one-thread native CPU measurements; extraction and service overhead excluded')
    scenario = pd.DataFrame(report['prevalence_scenarios'])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    for name, group in scenario.groupby('model', sort=False):
        axes[0].plot(group.prevalence*100, group.implied_precision*100, 'o-', label=name, color=BENCHMARK_COLORS[name])
    axes[0].set(xscale='log', xlabel='Assumed phishing prevalence (%)', ylabel='Implied precision (%)', ylim=(0, 101),
                title='Illustration if measured TPR/FPR transfer')
    axes[0].legend(frameon=False, fontsize=9)
    comparison = table[(table.variant.eq('reference') & table.model.eq('Random forest')) | (table.variant.eq('optimized') & table.allowed_loss_pp.eq(5))]
    x = np.arange(len(comparison))
    axes[1].bar(x-.18, comparison.fp, .36, label='False alarms', color='#ba4c5a')
    axes[1].bar(x+.18, comparison.fn, .36, label='Missed phishing', color='#247991')
    axes[1].set_xticks(x, comparison.model, rotation=15)
    axes[1].set(ylabel='Count', title='Same 623 benign / 544 phishing pages')
    axes[1].legend(frameon=False)
    save_chart(fig, directory, '16_precision_production_tradeoffs', 'Prevalence scenarios are calculations, not deployment measurements')


def export_precision_artifacts(root):
    import zipfile
    root = Path(root)
    path = root/'artifacts/precision_experiment_artifacts.zip'
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as archive:
        for p in sorted((root/'artifacts/reports').glob('precision_*')):
            if p.suffix in ('.json', '.csv'): archive.write(p, 'reports/'+p.name)
        for prefix in ('14_', '15_', '16_'):
            for p in sorted((root/'artifacts/charts').glob(prefix+'*')):
                if p.suffix in ('.png', '.svg'): archive.write(p, 'charts/'+p.name)
    return path
