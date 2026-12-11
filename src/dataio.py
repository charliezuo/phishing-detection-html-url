"""Pinned, byte-budgeted training-only downloads and row sampling."""
import hashlib
import json
from pathlib import Path
import re
import ssl
import time

import httpx
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DATASET='phreshphish/phreshphish'
REVISION='eca603e0ecd4f698f8d4d226c088659e72681239'


def tls_context():
    # Windows uses OS trust roots in managed environments. Never disable TLS.
    import os
    if os.name=='nt':
        try:
            from pip._vendor import truststore
            return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        except ImportError:pass
    return ssl.create_default_context()


def sha_file(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda:source.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def train_manifest(revision=REVISION):
    if not re.fullmatch('[a-f0-9]{40}',revision):raise ValueError('Use an immutable dataset revision')
    url=f'https://huggingface.co/api/datasets/{DATASET}/tree/{revision}/data?limit=1000'
    with httpx.Client(verify=tls_context(),timeout=60,follow_redirects=True) as client:
        response=client.get(url);response.raise_for_status();files=response.json()
    return [r for r in files if re.fullmatch(r'data/train-\d+\.parquet',r['path'])]


def download_train_files(root,revision=REVISION,n_shards=3,max_download_bytes=420*1024**2,shard_paths=None):
    files=train_manifest(revision)
    if shard_paths is None:
        chosen=sorted(files,key=lambda r:(r['size'],r['path']))[:n_shards]
        selection='smallest training shards under a fixed pilot budget; convenience sample, not population-representative'
    else:
        by_name={r['path']:r for r in files}
        if not set(shard_paths)<=set(by_name):raise ValueError('Only existing training Parquet shards are permitted')
        chosen=[by_name[p] for p in shard_paths]
        selection='explicitly configured training shard list; inspect coverage before generalizing'
    if not chosen or sum(r['size'] for r in chosen)>max_download_bytes:
        raise ValueError('Selected sources exceed the download budget; change the shard list or budget explicitly')
    directory=Path(root)/'data/raw';directory.mkdir(parents=True,exist_ok=True)
    records=[]
    with httpx.Client(verify=tls_context(),timeout=httpx.Timeout(120,connect=30),follow_redirects=True) as client:
        for item in chosen:
            path=directory/Path(item['path']).name
            expected=item.get('lfs',{}).get('oid')
            if not expected or not re.fullmatch('[a-f0-9]{64}',expected):raise ValueError('Missing trusted file SHA-256')
            cached=path.is_file() and path.stat().st_size==item['size'] and sha_file(path)==expected
            if not cached:
                temporary=path.with_suffix('.parquet.partial')
                for attempt in range(3):
                    try:
                        digest=hashlib.sha256();total=0
                        with client.stream('GET',f'https://huggingface.co/datasets/{DATASET}/resolve/{revision}/{item["path"]}') as response:
                            response.raise_for_status()
                            with temporary.open('wb') as dest:
                                for block in response.iter_bytes(1024*1024):
                                    total+=len(block)
                                    if total>item['size']:raise ValueError('Download exceeded the manifest size')
                                    digest.update(block);dest.write(block)
                        if total!=item['size'] or digest.hexdigest()!=expected:raise ValueError('Dataset checksum mismatch')
                        temporary.replace(path);break
                    except (httpx.HTTPError,OSError):
                        temporary.unlink(missing_ok=True)
                        if attempt==2:raise
                        time.sleep(2**attempt)
            print(f'Verified {path.name}: {item["size"]/1024**2:.1f} MiB',flush=True)
            records.append({'path':item['path'],'bytes':item['size'],'sha256':expected,
                            'rows':pq.ParquetFile(path).metadata.num_rows})
    return {'dataset':DATASET,'revision':revision,'selection':selection,'training_shards_total':len(files),
            'files':records,'official_test_split_accessed':False,'source_bytes':sum(r['bytes'] for r in records)}


def sample_features(root,manifest,n_rows=5000,seed=42,max_html_bytes=262144):
    total=sum(f['rows'] for f in manifest['files'])
    selected=np.sort(np.random.default_rng(seed).choice(total,min(n_rows,total),replace=False))
    records=[];offset=0
    for item in manifest['files']:
        wanted=set((selected[(selected>=offset)&(selected<offset+item['rows'])]-offset).tolist())
        parquet=pq.ParquetFile(Path(root)/'data/raw'/Path(item['path']).name)
        start=0
        for batch in parquet.iter_batches(batch_size=16):
            positions=[j for j in range(batch.num_rows) if start+j in wanted]
            if positions:
                # Only selected rows become Python strings/dictionaries.
                import pyarrow as pa
                subset=batch.take(pa.array(positions,type=pa.int64())).to_pylist()
                for position,row in zip(positions,subset):
                    records.append(extract_features(row,Path(item['path']).name,start+position,max_html_bytes))
            start+=batch.num_rows
        offset+=item['rows']
        print(f'Extracted {len(records):,} rows so far',flush=True)
    frame=pd.DataFrame(records)
    frame['collection_date']=pd.to_datetime(frame['collection_date'],errors='coerce',utc=True)
    frame['language_score']=pd.to_numeric(frame['language_score'],errors='coerce')
    return frame


# In the notebook these definitions share one namespace; the package/CLI imports explicitly.
if __name__!='__main__':
    from features import extract_features
