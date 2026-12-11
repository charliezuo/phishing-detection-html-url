"""Offline URL/HTML extraction plus model timing on 32 private validation pages."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import numpy as np
import pandas as pd
from features import FEATURES, url_features, html_features
from precision_core import FAMILIES, LABELS, load_native, predict_native


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_worker(root, key, input_path, output):
    import joblib
    from threadpoolctl import threadpool_limits
    root = Path(root)
    data = json.loads(Path(input_path).read_text(encoding='utf-8'))
    reference = key == 'random_forest'
    directory = root/('artifacts/models/boosting_benchmark' if reference else 'artifacts/models/precision_experiment/optimized')/key
    schema = json.loads((directory/'feature_schema.json').read_text(encoding='utf-8'))
    model = load_native(key, next(directory.glob('model.*')))
    imputer = joblib.load(directory/'preprocessor.joblib')
    threshold = schema['threshold']
    timings, extraction, scoring, observed_bytes = [], [], [], []
    with threadpool_limits(limits=1):
        predict_native(key, model, imputer, np.array([data['rows'][0]['expected_features']]))
        for _ in range(2):
            for row in data['rows']:
                start = time.perf_counter_ns()
                f = {**url_features(row['url']), **html_features(row['html'], row['url'], max_html_bytes=262144)}
                x = np.array([[f[c] for c in FEATURES]], dtype=float)
                extracted = time.perf_counter_ns()
                probability = predict_native(key, model, imputer, x)[0]
                decision = probability >= threshold
                finish = time.perf_counter_ns()
                np.testing.assert_allclose(x[0], row['expected_features'], rtol=1e-12, atol=1e-12)
                timings.append((finish-start)/1e6)
                extraction.append((extracted-start)/1e6)
                scoring.append((finish-extracted)/1e6)
                observed_bytes.append(f['html_bytes'])
    result = dict(model=LABELS[key], pages=32, passes=2, calls=len(timings),
                  offline_pipeline_ms_p50=float(np.median(timings)), offline_pipeline_ms_p95=float(np.percentile(timings, 95)),
                  extraction_ms_p50=float(np.median(extraction)), classifier_ms_p50=float(np.median(scoring)),
                  source_html_bytes_p50=float(np.median(observed_bytes)), source_html_bytes_max=max(observed_bytes),
                  cached_feature_values_reproduced=True, includes_static_extraction=True,
                  excludes_network_queue_http_and_cold_start=True)
    Path(output).write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(LABELS[key]+': offline pipeline p50 '+str(round(result['offline_pipeline_ms_p50'], 2))+'ms', flush=True)


def measure_pipeline(frame, root, reuse_cached=True):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from boosting_benchmark import benchmark_split
    root = Path(root)
    reports = root/'artifacts/reports'
    identity = dict(protocol=1, feature_table_sha256=sha(root/'data/derived/pilot_features.parquet'),
                    code_sha256=sha(root/'src/precision_pipeline.py'), extractor_sha256=sha(root/'src/features.py'),
                    platform=platform.platform(), software={p: importlib.metadata.version(p) for p in
                      ('numpy', 'scikit-learn', 'xgboost', 'lightgbm', 'catboost', 'tldextract')},
                    model_sha256={k: sha(root/'artifacts/models/precision_experiment/optimized'/k/'inference_bundle.zip') for k in FAMILIES})
    identity['model_sha256']['random_forest'] = sha(root/'artifacts/models/boosting_benchmark/random_forest/inference_bundle.zip')
    cache_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    report_path = reports/'precision_pipeline.json'
    if reuse_cached and report_path.exists():
        saved = json.loads(report_path.read_text(encoding='utf-8'))
        if saved['cache_key'] == cache_key:
            print('Verified offline pipeline timing cache; earlier timings reused.', flush=True)
            return saved
    _, val, _ = benchmark_split(frame)
    sample = pd.concat([part.sample(n=16, random_state=42) for _, part in val.groupby('y')])
    expected = {(r.source_shard, int(r.source_row)): r for _, r in sample.iterrows()}
    rows = []
    for shard, subset in sample.groupby('source_shard'):
        wanted = set(subset.source_row.astype(int))
        path = root/'data/raw'/shard
        if not path.exists():
            raise FileNotFoundError('Pipeline timing needs the private raw source cache; run the pinned notebook setup first.')
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=['url', 'html']):
            indices = [i for i in range(len(batch)) if offset+i in wanted]
            if indices:
                selected = batch.take(pa.array(indices, type=pa.int64())).to_pylist()
                for i, row in zip(indices, selected):
                    rows.append(dict(url=str(row['url'] or ''), html=str(row['html'] or ''),
                                     expected_features=expected[(shard, offset+i)][FEATURES].to_numpy(dtype=float).tolist()))
            offset += len(batch)
    assert len(rows) == 32
    input_path = root/'work/precision_pipeline_inputs.json'
    input_path.write_text(json.dumps(dict(rows=rows)), encoding='utf-8')
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join(str(p) for p in sys.path if p and Path(p).exists())
    results = []
    for key in ['random_forest', *FAMILIES]:
        output = root/'work'/('pipeline_'+key+'.json')
        process = subprocess.run([sys.executable, '-u', '-B', str(root/'src/precision_pipeline.py'),
                  '--root', str(root), '--model', key, '--inputs', str(input_path), '--output', str(output)],
                  env=env, capture_output=True, text=True, timeout=600,
                  creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        if process.returncode:
            (root/'work/pipeline_error.log').write_text(process.stdout+'\n'+process.stderr, encoding='utf-8')
            raise RuntimeError('Pipeline timing failed; inspect work/pipeline_error.log')
        print(process.stdout.strip(), flush=True)
        results.append(json.loads(output.read_text(encoding='utf-8')))
    report = dict(cache_key=cache_key, cache_identity=identity, results=results,
                  sample='Seed 42: 16 benign and 16 phishing pages from existing validation; two passes per model, 256KiB parser cap.',
                  sample_is_representative=False, official_test_split_accessed=False,
                  note='Offline URL+HTML bytes already in RAM, feature extraction, numeric row assembly, imputation and threshold. No network, HTTP, queues, concurrency or cold starts. Not service p95/RPS.')
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    pd.DataFrame(results).to_csv(reports/'precision_pipeline.csv', index=False)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('root', 'model', 'inputs', 'output'):
        parser.add_argument('--'+arg, required=True)
    args = parser.parse_args()
    run_worker(args.root, args.model, args.inputs, args.output)
