"""Verified full official test download and resumable offline feature extraction."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import httpx
import pandas as pd
import pyarrow.parquet as pq

from dataio import DATASET, REVISION, sha_file, tls_context


def prepare_test_features(root, plan_path, workers=2):
    root, plan_path = Path(root), Path(plan_path)
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    plan_sha = sha_file(plan_path)
    assert plan['dataset'] == DATASET and plan['revision'] == REVISION
    assert sha_file(root/'src/features.py') == plan['feature_extractor_sha256']
    files = plan['test_files']
    assert all(re.fullmatch(r'data/test-\d+\.parquet', f['path']) for f in files)
    total = sum(f['size'] for f in files)
    assert total <= plan['download_budget_bytes']
    raw = root/'data/raw/official_test'
    derived = root/'data/derived/official_test'
    raw.mkdir(parents=True, exist_ok=True)
    derived.mkdir(parents=True, exist_ok=True)
    required = sum(f['size'] for f in files if not (raw/Path(f['path']).name).exists())
    if shutil.disk_usage(root).free < required+2*1024**3:
        raise OSError('Insufficient free space for verified full test sources and feature caches')
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    env['PYTHONPATH'] = os.pathsep.join(str(p) for p in sys.path if p and Path(p).exists())

    def prepare_one(item):
        source = raw/Path(item['path']).name
        expected = item['lfs']['oid']
        assert re.fullmatch('[a-f0-9]{64}', expected)
        verified = source.exists() and source.stat().st_size == item['size'] and sha_file(source) == expected
        if not verified:
            temporary = source.with_suffix('.parquet.partial')
            for attempt in range(4):
                try:
                    # A completed file is used only after exact upstream SHA-256/size verification.
                    digest = hashlib.sha256()
                    length = 0
                    with httpx.Client(verify=tls_context(), timeout=httpx.Timeout(180, connect=30), follow_redirects=True) as client:
                        with client.stream('GET', f'https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{item["path"]}') as response:
                            response.raise_for_status()
                            with temporary.open('wb') as output:
                                for block in response.iter_bytes(1024*1024):
                                    length += len(block)
                                    if length > item['size']:
                                        raise ValueError('Test download exceeded pinned file size')
                                    digest.update(block)
                                    output.write(block)
                    if length != item['size'] or digest.hexdigest() != expected:
                        raise ValueError('Official test file failed upstream checksum/size verification')
                    temporary.replace(source)
                    break
                except (httpx.HTTPError, OSError):
                    if attempt == 3:
                        raise
                    time.sleep(min(2**attempt, 8))
        count = pq.ParquetFile(source).metadata.num_rows
        print(f'Verified {source.name}: {count:,} rows; {item["size"]/1024**2:.1f} MiB', flush=True)
        features = derived/(source.stem+'_features.parquet')
        receipt_path = features.with_suffix('.json')
        identity = dict(source_sha256=expected, feature_extractor_sha256=plan['feature_extractor_sha256'],
                        max_html_bytes=plan['max_html_bytes'], source_rows=count, split='official_test')
        if features.exists() and receipt_path.exists():
            receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
            if receipt.get('identity') == identity and receipt['features_sha256'] == sha_file(features):
                print('Verified feature cache: '+source.name, flush=True)
                return receipt
        log_path = root/'work'/('heldout_extract_'+source.stem+'.log')
        with log_path.open('w', encoding='utf-8') as log:
            process = subprocess.run([sys.executable, '-u', '-B', str(root/'src/heldout_worker.py'),
                       '--mode', 'extract', '--root', str(root), '--source', str(source), '--output', str(features),
                       '--plan', str(plan_path)], env=env, stdout=log, stderr=subprocess.STDOUT,
                       timeout=7200, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        if process.returncode:
            raise RuntimeError('Feature extraction failed; inspect '+str(log_path))
        assert sha_file(plan_path) == plan_sha
        receipt = dict(identity=identity, features_sha256=sha_file(features), feature_rows=pq.ParquetFile(features).metadata.num_rows)
        assert receipt['feature_rows'] == count
        receipt_path.write_text(json.dumps(receipt, indent=2), encoding='utf-8')
        print('Extracted all rows: '+source.name, flush=True)
        return receipt

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(prepare_one, item): item['path'] for item in files}
        receipts = {futures[f]: f.result() for f in as_completed(futures)}
    assert sha_file(plan_path) == plan_sha
    manifest = dict(dataset=DATASET, revision=REVISION, split='test', full_split=True, total_compressed_bytes=total,
                    files=receipts, total_rows=sum(r['feature_rows'] for r in receipts.values()), frozen_plan_sha256=plan_sha,
                    official_test_split_accessed=True, parser_executes_html_or_visits_urls=False)
    (derived/'test_source_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    frames = [pd.read_parquet(derived/(Path(item['path']).stem+'_features.parquet')) for item in files]
    frame = pd.concat(frames, ignore_index=True)
    assert len(frame) == manifest['total_rows'] and not frame.duplicated(['source_shard', 'source_row']).any()
    return frame, manifest
