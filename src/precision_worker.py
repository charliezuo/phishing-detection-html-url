"""Training-only grouped search or isolated final assessment worker."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import joblib
import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from precision_core import (candidates, fit_native, predict_native, save_native, load_native,
                            decision_metrics, choose_threshold, measure_prediction, LABELS)


def search(key, inputs, output, prior_recall):
    data = np.load(inputs, allow_pickle=False)
    assert set(data.files) == {'x_train', 'y_train', 'fold_id', 'columns'}  # No assessment data available.
    x, y, fold = data['x_train'], data['y_train'], data['fold_id']
    rows, oof_scores = [], []
    started = time.perf_counter()
    for config in candidates():
        score = np.full(len(y), np.nan)
        fit_seconds = 0.
        for f in range(3):
            ti, vi = fold != f, fold == f
            start = time.perf_counter()
            model, imputer, _ = fit_native(key, config, x[ti], y[ti])
            fit_seconds += time.perf_counter()-start
            score[vi] = predict_native(key, model, imputer, x[vi])
            del model, imputer
        assert np.isfinite(score).all()
        oof_scores.append(score)
        rows.append(dict(candidate=config['name'], config=config, cv_fit_seconds=fit_seconds,
                         oof_average_precision=float(average_precision_score(y, score)),
                         oof_at_0_5=decision_metrics(y, score, .5)))
        print(f"{key}: {config['name']} completed 3 grouped training folds ({fit_seconds:.1f}s fit)", flush=True)
    baseline_recall = rows[0]['oof_at_0_5']['recall']
    anchor = baseline_recall
    # A predeclared 2-pp OOF margin leaves room for development-set shift.
    floors = {str(loss): min(1., anchor-loss/100+(0.02 if loss else 0.)) for loss in (0, 2, 5)}
    for row, score in zip(rows, oof_scores):
        row['policies'] = {loss: choose_threshold(y, score, floor) for loss, floor in floors.items()}
    winner = max(range(len(rows)), key=lambda i: (
        rows[i]['policies']['5']['precision_wilson_lower'], rows[i]['policies']['5']['precision'],
        -rows[i]['config']['rounds']*2**rows[i]['config']['depth']))
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(directory/'training_oof_scores.npz', scores=np.array(oof_scores), y=y, fold_id=fold)
    result = dict(model_key=key, prior_validation_recall=prior_recall, baseline_oof_recall=baseline_recall,
                  recall_anchor=anchor, recall_safety_margin_pp=2, candidates=rows,
                  selected_candidate=rows[winner]['candidate'], selected_index=winner,
                  selected_config=rows[winner]['config'], selected_policies=rows[winner]['policies'],
                  reference_policies=rows[0]['policies'], search_seconds=time.perf_counter()-started,
                  assessment_inputs_available=False)
    result['oof_sha256'] = hashlib.sha256((directory/'training_oof_scores.npz').read_bytes()).hexdigest()
    (directory/'search.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


def assess(key, inputs, output, selections, reference_dir=None):
    import psutil
    data = np.load(inputs, allow_pickle=False)
    x, y, val = data['x_train'], data['y_train'], data['x_val']
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    fit_seconds = None
    if reference_dir:
        reference = Path(reference_dir)
        info = json.loads((reference/'worker_report.json').read_text(encoding='utf-8'))
        for filename, digest in info['artifact_sha256'].items():
            assert hashlib.sha256((reference/filename).read_bytes()).hexdigest() == digest
        path = next(reference.glob('model.*'))
        started = time.perf_counter()
        model = load_native(key, path)
        imputer = joblib.load(reference/'preprocessor.joblib')
        load_seconds = time.perf_counter()-started
        size = info['inference_bundle_zip_bytes']
        threshold = .5
        policies = {'reference': {'threshold': .5}}
    else:
        choice = json.loads(Path(selections).read_text(encoding='utf-8'))['choices'][key]
        policies = choice['selected_policies']
        started = time.perf_counter()
        model, imputer, params = fit_native(key, choice['selected_config'], x, y)
        fit_seconds = time.perf_counter()-started
        path = save_native(key, model, directory)
        joblib.dump(imputer, directory/'preprocessor.joblib', compress=0)
        schema = dict(columns=data['columns'].tolist(), input_dtype='float64', model_key=key, parameters=params,
                      threshold=policies['5']['threshold'], alternative_policies=policies,
                      selection_sha256=hashlib.sha256(Path(selections).read_bytes()).hexdigest(),
                      score_is_calibrated_probability=False)
        (directory/'feature_schema.json').write_text(json.dumps(schema, indent=2), encoding='utf-8')
        with zipfile.ZipFile(directory/'inference_bundle.zip', 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for p in (path, directory/'preprocessor.joblib', directory/'feature_schema.json'):
                archive.write(p, p.name)
        size = (directory/'inference_bundle.zip').stat().st_size
        started = time.perf_counter()
        restored = load_native(key, path)
        restored_imputer = joblib.load(directory/'preprocessor.joblib')
        load_seconds = time.perf_counter()-started
        a = predict_native(key, model, imputer, val)
        b = predict_native(key, restored, restored_imputer, val)
        assert np.array_equal(a, b), 'Reload changed probabilities'
        del restored, restored_imputer
        threshold = policies['5']['threshold']
    score = predict_native(key, model, imputer, val)
    if reference_dir:
        assert np.array_equal(score, np.load(Path(reference_dir)/'validation_scores.npy'))
    np.save(directory/'validation_scores.npy', score, allow_pickle=False)
    result = dict(model=LABELS[key], model_key=key, reference=bool(reference_dir), fit_seconds=fit_seconds,
                  load_seconds_including_library_import=load_seconds, native_model_bytes=path.stat().st_size,
                  inference_bundle_zip_bytes=size, resident_rss_mib=psutil.Process().memory_info().rss/1024**2,
                  timing=measure_prediction(key, model, imputer, val, threshold), reload_verified=True,
                  policies={loss: dict(threshold=p['threshold'], **decision_metrics(data['y_val'], score, p['threshold']))
                            for loss, p in policies.items()})
    result['artifact_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in directory.iterdir() if p.is_file() and p.suffix != '.log' and p.name != 'assessment.json'}
    (directory/'assessment.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(dict(model=LABELS[key], reference=bool(reference_dir), timing=result['timing'])), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['search', 'assess'], required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prior-recall', type=float)
    parser.add_argument('--selections', type=Path)
    parser.add_argument('--reference-dir', type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.mode == 'search':
            search(args.model, args.inputs, args.output, args.prior_recall)
        else:
            assess(args.model, args.inputs, args.output, args.selections, args.reference_dir)
