"""Isolated, one-thread offline test extraction or frozen-model prediction."""
import argparse
import json
import os
from pathlib import Path
import time

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''


def extract(source, output, plan_path):
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from features import extract_features
    source, output = Path(source), Path(output)
    plan = json.loads(Path(plan_path).read_text(encoding='utf-8'))
    temporary = output.with_suffix('.parquet.partial')
    count = 0
    started = time.perf_counter()
    writer = None
    try:
        for batch in pq.ParquetFile(source).iter_batches(batch_size=16):
            records = [extract_features(row, source.name, count+i, plan['max_html_bytes'])
                       for i, row in enumerate(batch.to_pylist())]
            frame = pd.DataFrame(records)
            # Keep a stable Arrow schema even when a batch has all-missing metadata.
            frame['collection_date'] = pd.to_datetime(frame['collection_date'], errors='coerce', utc=True)
            frame['language_score'] = pd.to_numeric(frame['language_score'], errors='coerce').astype(float)
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(temporary, table.schema, compression='zstd')
            writer.write_table(table)
            count += len(frame)
            if count % 1008 == 0:
                print(f'{source.name}: {count:,} rows extracted; {time.perf_counter()-started:.1f}s', flush=True)
    finally:
        if writer is not None:
            writer.close()
    assert count == pq.ParquetFile(source).metadata.num_rows
    temporary.replace(output)
    print(json.dumps(dict(shard=source.name, rows=count, extraction_seconds=time.perf_counter()-started)), flush=True)


def score(root, model_id, inputs, output, plan_path):
    import joblib
    import numpy as np
    import psutil
    from threadpoolctl import threadpool_limits
    from dataio import sha_file
    from precision_core import load_native, predict_native, measure_prediction
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    plan = json.loads(Path(plan_path).read_text(encoding='utf-8'))
    descriptor = plan['model_artifacts'][model_id]
    for path, digest in descriptor['sha256'].items():
        assert sha_file(root/path) == digest, 'Frozen model artifact changed'
    data = np.load(inputs, allow_pickle=False)
    assert set(data.files) == {'x_test', 'columns'}, 'Prediction workers must not receive labels'
    schema = json.loads((root/descriptor['schema']).read_text(encoding='utf-8'))
    assert schema['columns'] == data['columns'].tolist()
    with threadpool_limits(limits=1):
        start = time.perf_counter()
        model = load_native(descriptor['family'], root/descriptor['native_model'])
        imputer = joblib.load(root/descriptor['preprocessor'])
        load_seconds = time.perf_counter()-start
        x = data['x_test']
        start = time.perf_counter()
        probability = predict_native(descriptor['family'], model, imputer, x)
        full_seconds = time.perf_counter()-start
        assert probability.shape == (len(x),) and np.isfinite(probability).all()
        assert (probability >= 0).all() and (probability <= 1).all()
        np.save(output/'test_scores.npy', probability, allow_pickle=False)
        subset = x[np.random.default_rng(42).choice(len(x), min(10000, len(x)), replace=False)]
        timing = measure_prediction(descriptor['family'], model, imputer, subset, .5)
    report = dict(model_id=model_id, rows=len(x), full_test_prediction_seconds=full_seconds,
                  model_load_seconds_including_family_import=load_seconds, timing_subset_rows=len(subset), timing=timing,
                  score_sha256=sha_file(output/'test_scores.npy'), classifier_fitted=False, label_access=False,
                  native_model_bytes=(root/descriptor['native_model']).stat().st_size,
                  inference_bundle_zip_bytes=(root/descriptor['bundle']).stat().st_size,
                  resident_rss_mib=psutil.Process().memory_info().rss/1024**2)
    (output/'score_receipt.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(dict(model_id=model_id, test_rows=len(x), full_test_prediction_seconds=round(full_seconds, 3))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['extract', 'score'], required=True)
    for name in ('root', 'output', 'plan'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--source')
    parser.add_argument('--model-id')
    parser.add_argument('--inputs')
    args = parser.parse_args()
    if args.mode == 'extract':
        extract(args.source, args.output, args.plan)
    else:
        score(args.root, args.model_id, args.inputs, args.output, args.plan)
