"""Pinned broader TRAIN sampling and strict quarantine of inspected development identities."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time

import httpx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from dataio import DATASET, REVISION, tls_context, sha_file

SEED=20261209
EXTRA_BUDGET=2*1024**3
ROWS_PER_EXTRA=6000
OLD_SHARDS={'train-000.parquet','train-001.parquet','train-055.parquet'}
IDENTITIES=['domain_group','url_group','html_group','html_prefix_group','ctx_site_group','ctx_normalized_text_group']


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')


def source_plan(root):
    root=Path(root);directory=root/'data/derived/context_v2';directory.mkdir(parents=True,exist_ok=True)
    target=directory/'source_plan.json'
    if target.exists():
        plan=json.loads(target.read_text(encoding='utf-8'))
        validate_source_plan(plan)
        return plan
    manifest_path=root/'work/dataset_probe.json'
    if not manifest_path.exists():
        from dataio import train_manifest
        manifest_path=directory/'pinned_train_manifest.json'
        write_json(manifest_path,dict(dataset=DATASET,revision=REVISION,train_files=train_manifest()))
    metadata=json.loads(manifest_path.read_text(encoding='utf-8'))
    if metadata['dataset']!=DATASET or metadata['revision']!=REVISION:raise ValueError('Pinned source manifest differs')
    files=metadata['train_files']
    available=sorted((a for a in files if Path(a['path']).name not in OLD_SHARDS),key=lambda a:a['path'])
    random.Random(SEED).shuffle(available)
    extras=available[:4]
    if sum(a['size'] for a in extras)>EXTRA_BUDGET:raise ValueError('Four preselected training files exceed the 2 GiB bound')
    chosen=[a for a in files if Path(a['path']).name in OLD_SHARDS]+extras
    for a in chosen:
        if not re.fullmatch(r'data/train-\d+\.parquet',a['path']) or not re.fullmatch('[a-f0-9]{64}',a['lfs']['oid']):
            raise ValueError('Expected immutable training sources with SHA-256')
    plan=dict(schema_version=1,dataset=DATASET,revision=REVISION,seed=SEED,
              source_manifest_sha256=sha_file(manifest_path),extra_download_budget_bytes=EXTRA_BUDGET,
              additional_source_bytes=sum(a['size'] for a in extras),extra_shards=[a['path'] for a in extras],
              source_files=chosen,rows_per_extra_shard=ROWS_PER_EXTRA,original_shards_use_all_rows=True,
              selection='Four extra TRAIN shards selected by fixed seeded shuffle before reading labels; up to 6,000 uniformly sampled rows per extra shard. All original-shard rows retained as candidates. No official test access.',
              official_test_accessed=False)
    write_json(target,plan)
    return plan


def validate_source_plan(plan):
    if plan.get('schema_version')!=1 or plan.get('dataset')!=DATASET or plan.get('revision')!=REVISION:
        raise ValueError('Source plan schema or pinned dataset differs')
    if not isinstance(plan.get('seed'),int) or not 1<=plan.get('rows_per_extra_shard',0)<=100000:
        raise ValueError('Invalid training sampling parameters')
    files=plan.get('source_files',[]);names=[]
    for a in files:
        if not re.fullmatch(r'data/train-\d+\.parquet',a.get('path','')) or not re.fullmatch('[a-f0-9]{64}',a.get('lfs',{}).get('oid','')):
            raise ValueError('Only pinned TRAIN files with SHA-256 are allowed')
        if not isinstance(a.get('size'),int) or a['size']<=0:raise ValueError('Invalid source byte count')
        names.append(a['path'])
    if len(names)!=len(set(names)) or not OLD_SHARDS<=set(Path(n).name for n in names):
        raise ValueError('Training source files duplicate or omit original shards')
    extras=[a for a in files if Path(a['path']).name not in OLD_SHARDS]
    if len(extras)!=4 or set(plan.get('extra_shards',[]))!=set(a['path'] for a in extras):raise ValueError('Extra training shard plan differs')
    if not 0<plan.get('extra_download_budget_bytes',0)<=EXTRA_BUDGET or sum(a['size'] for a in extras)>plan['extra_download_budget_bytes']:
        raise ValueError('Additional TRAIN source bytes exceed the 2 GiB bound')


def identity_components(frame,columns=IDENTITIES):
    """Connect all nonempty identities, including bridges through unsampled roles."""
    parent=list(range(len(frame)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(i,j):
        a,b=find(i),find(j)
        if a!=b:parent[b]=a
    for column in columns:
        seen={}
        for i,value in enumerate(frame[column]):
            if pd.notna(value) and value!='':
                if value in seen:union(i,seen[value])
                else:seen[value]=i
    return np.array([find(i) for i in range(len(frame))])


def download_sources(root,plan,workers=2):
    root=Path(root)
    missing=sum(a['size'] for a in plan['source_files'] if not (root/'data/raw'/Path(a['path']).name).exists())
    if shutil.disk_usage(root).free<missing+2*1024**3:raise OSError('Insufficient free disk for bounded source download')
    def one(item):
        path=root/'data/raw'/Path(item['path']).name;expected=item['lfs']['oid']
        if path.exists() and path.stat().st_size==item['size'] and sha_file(path)==expected:
            print('Verified cached TRAIN:',path.name,flush=True);return
        temporary=path.with_suffix('.parquet.partial')
        for attempt in range(3):
            try:
                total=0;digest=hashlib.sha256()
                with httpx.Client(verify=tls_context(),timeout=httpx.Timeout(180,connect=30),follow_redirects=True) as client:
                    with client.stream('GET',f'https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{item["path"]}') as response:
                        response.raise_for_status()
                        with temporary.open('wb') as output:
                            for block in response.iter_bytes(1024*1024):
                                total+=len(block)
                                if total>item['size']:raise ValueError('Training source exceeded pinned size')
                                digest.update(block);output.write(block)
                if total!=item['size'] or digest.hexdigest()!=expected:raise ValueError('Training source checksum differs')
                temporary.replace(path)
                print('Downloaded/verified TRAIN:',path.name,f'{total/1024**2:.1f} MiB',flush=True);return
            except (httpx.HTTPError,OSError):
                temporary.unlink(missing_ok=True)
                if attempt==2:raise
                time.sleep(2**attempt)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(one,a) for a in plan['source_files']]):future.result()


def extract_one(root,shard):
    from context_features import extract_features,FEATURES,FEATURE_VERSION
    from domain_reputation import DomainReputation
    root=Path(root);plan=source_plan(root)
    item=next(a for a in plan['source_files'] if Path(a['path']).name==shard)
    source=root/'data/raw'/shard
    if source.stat().st_size!=item['size'] or sha_file(source)!=item['lfs']['oid']:raise ValueError('Unverified TRAIN source')
    directory=root/'data/derived/context_v2/extracted';directory.mkdir(parents=True,exist_ok=True)
    destination=directory/shard;receipt_path=directory/(shard+'.json')
    identity=dict(source_sha256=item['lfs']['oid'],source_plan_sha256=sha_file(root/'data/derived/context_v2/source_plan.json'),
                  feature_version=FEATURE_VERSION,feature_sources={n:sha_file(root/'src'/n) for n in
                    ('context_features.py','features.py','domain_reputation.py')},extractor_driver_sha256=sha_file(Path(__file__)),
                  reputation_snapshot_sha256=sha_file(root/'data/reputation/tranco_20240701_uts46/snapshot_manifest.json'),
                  reputation_index_sha256=sha_file(root/'data/reputation/tranco_20240701_uts46/ranks.sqlite'),
                  software={p:importlib.metadata.version(p) for p in ('tldextract','idna','numpy','pyarrow')},
                  max_html_bytes=262144)
    if destination.exists() and receipt_path.exists():
        previous=json.loads(receipt_path.read_text(encoding='utf-8'))
        if previous['identity']==identity and previous['feature_sha256']==sha_file(destination):
            print('Verified context feature cache:',shard,flush=True);return previous
    parquet=pq.ParquetFile(source);count=parquet.metadata.num_rows
    number=count if shard in OLD_SHARDS else min(count,plan['rows_per_extra_shard'])
    rng=np.random.default_rng(plan['seed']+int(re.search(r'\d+',shard).group()))
    wanted=set(range(count)) if number==count else set(rng.choice(count,number,replace=False).tolist())
    lookup=DomainReputation.from_snapshot(root/'data/reputation/tranco_20240701_uts46')
    records=[];start=0
    for batch in parquet.iter_batches(batch_size=8):
        positions=[i for i in range(batch.num_rows) if start+i in wanted]
        if positions:
            rows=batch.take(pa.array(positions,type=pa.int64())).to_pylist()
            for position,row in zip(positions,rows):
                record=extract_features(row,shard,start+position)
                info=lookup.features(row.get('url'))
                capture=pd.to_datetime(row.get('date'),utc=True)
                time_valid=not pd.isna(capture) and capture>lookup.generated_at
                record.update(diag_ranked=info['rep_listed'] if time_valid else -1,
                              diag_reputation_time_valid=int(time_valid),diag_shared_content=info['rep_shared_content_surface'])
                records.append(record)
        start+=batch.num_rows
        if len(records) and len(records)%1000<8:print(shard,':',len(records),'/',number,flush=True)
    if len(records)!=number:raise ValueError('Selected training rows missing')
    frame=pd.DataFrame(records)
    frame['collection_date']=pd.to_datetime(frame.collection_date,errors='raise',utc=True)
    if not np.isfinite(frame[FEATURES].to_numpy(dtype=float)).all():raise ValueError('Nonfinite context measurements')
    temporary=destination.with_suffix('.partial');frame.to_parquet(temporary,index=False);temporary.replace(destination)
    receipt=dict(identity=identity,source_rows=count,selected_rows=number,feature_sha256=sha_file(destination),
                 labels={str(k):int(v) for k,v in frame.label.value_counts().items()},official_test_accessed=False)
    write_json(receipt_path,receipt)
    print('Completed context extraction:',shard,len(frame),flush=True)
    return receipt


def extract_sources(root,plan,workers=2):
    root=Path(root)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    env['PYTHONPATH']=os.pathsep.join(str(p) for p in sys.path if p and Path(p).exists())
    def one(item):
        shard=Path(item['path']).name;log=root/'work'/('context_extract_'+shard+'.log')
        with log.open('w',encoding='utf-8') as output:
            process=subprocess.run([sys.executable,'-u','-B',str(root/'scripts/prepare_context_data.py'),'--extract-shard',shard],
                        env=env,stdout=output,stderr=subprocess.STDOUT,timeout=7200,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        if process.returncode:raise RuntimeError('Context extraction failed: '+str(log))
        print('Feature worker complete:',shard,flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(one,a) for a in plan['source_files']]):future.result()
    verify_extracted_sources(root,plan)


def verify_extracted_sources(root,plan):
    root=Path(root);validate_source_plan(plan)
    source_hashes={n:sha_file(root/'src'/n) for n in ('context_features.py','features.py','domain_reputation.py')}
    plan_hash=sha_file(root/'data/derived/context_v2/source_plan.json')
    directory=root/'data/derived/context_v2/extracted'
    for item in plan['source_files']:
        name=Path(item['path']).name
        receipt=json.loads((directory/(name+'.json')).read_text(encoding='utf-8'))
        identity=receipt['identity']
        if (identity['source_sha256']!=item['lfs']['oid'] or identity['source_plan_sha256']!=plan_hash
                or identity['feature_sources']!=source_hashes
                or identity['extractor_driver_sha256']!=sha_file(Path(__file__))
                or receipt['feature_sha256']!=sha_file(directory/name)):
            raise ValueError('Mixed or changed extracted training artifacts: '+name)


def quarantined_split(root):
    from boosting_benchmark import benchmark_split
    from analysis import component_groups
    root=Path(root);plan=source_plan(root)
    original=pd.read_parquet(root/'data/derived/pilot_features.parquet')
    old_train,old_dev,split=benchmark_split(original)
    frames=[pd.read_parquet(root/'data/derived/context_v2/extracted'/Path(a['path']).name) for a in plan['source_files']]
    all_rows=pd.concat(frames,ignore_index=True)
    key=lambda frame:set(zip(frame.source_shard,frame.source_row))
    train_keys=key(old_train);dev_keys=key(old_dev);pilot_keys=key(original)
    all_keys=list(zip(all_rows.source_shard,all_rows.source_row))
    if not train_keys.union(dev_keys)<=set(all_keys):raise ValueError('Original development/train rows lost')
    all_rows['pool_role']=['dev' if k in dev_keys else 'core' if k in train_keys else 'extra' if k not in pilot_keys else 'excluded_original_duplicate' for k in all_keys]
    all_rows=all_rows.loc[all_rows.pool_role.ne('excluded_original_duplicate')].reset_index(drop=True)
    conflicts=all_rows.groupby(['url_group','html_group']).y.transform('nunique').gt(1)
    identities=IDENTITIES
    components=identity_components(all_rows)
    dev_flag=all_rows.pool_role.eq('dev').to_numpy()
    forbidden=set(components[dev_flag])
    quarantine=np.array([g in forbidden for g in components]) & ~dev_flag
    eligible=~dev_flag & ~quarantine & ~conflicts.to_numpy() & all_rows.url_invalid.eq(0).to_numpy()
    training=all_rows.loc[eligible].copy()
    old_order={k:i for i,k in enumerate(zip(old_train.source_shard,old_train.source_row))}
    training['_priority']=training.pool_role.map({'core':0,'extra':1})
    training['_old_order']=[old_order.get((r.source_shard,r.source_row),len(old_order)+i) for i,r in enumerate(training.itertuples())]
    training=training.sort_values(['_priority','_old_order'],kind='stable').drop_duplicates(['url_group','html_group','y']).drop(columns=['_priority','_old_order'])
    core=training.loc[training.pool_role.eq('core')].copy()
    # Keep the established dev ordering for paired predictions with all saved v1 controls.
    lookup=all_rows.set_index(['source_shard','source_row'])
    dev=lookup.loc[list(zip(old_dev.source_shard,old_dev.source_row))].reset_index()
    overlap={column:len(set(training[column][training[column].notna() & training[column].ne('')]) & set(dev[column][dev[column].notna() & dev[column].ne('')])) for column in identities}
    if any(overlap.values()):raise ValueError('Expanded training overlaps development identities')
    if len(dev)!=len(old_dev) or set(zip(dev.source_shard,dev.source_row))!=dev_keys:raise ValueError('Development membership changed')
    def counts(part):
        return dict(rows=len(part),benign=int(part.y.eq(0).sum()),phishing=int(part.y.eq(1).sum()),
                    ranked_phishing=int((part.y.eq(1)&part.diag_ranked.eq(1)).sum()),
                    shared_phishing=int((part.y.eq(1)&part.diag_shared_content.eq(1)).sum()),
                    shared_benign=int((part.y.eq(0)&part.diag_shared_content.eq(1)).sum()),
                    query_benign=int((part.y.eq(0)&part.query_parameter_count.gt(0)).sum()),
                    historical_rank_unavailable_rows=int(part.diag_ranked.eq(-1).sum()),
                    private_tenant_phishing=int((part.y.eq(1)&part.ctx_private_suffix.eq(1)).sum()),
                    compact_benign=int((part.y.eq(0)&part.path_log_chars.le(np.log1p(5))&part.link_count.le(5)&part.html_bytes.le(65536)).sum()))
    report=dict(source_plan=plan,old_split=split,pool_rows=len(all_rows),quarantined_rows=int(quarantine.sum()),
                quarantined_old_train_rows=int((quarantine&all_rows.pool_role.eq('core')).sum()),
                conflicting_rows=int(conflicts.sum()),core=counts(core),expanded=counts(training),development=counts(dev),
                identity_overlap=overlap,group_identity_columns=identities,
                policy='No additional row or old-core row connected to dev by URL/domain/full HTML/prefix HTML/canonical site/normalized text enters any new fit. Dev membership and order preserved.',
                official_test_accessed=False)
    directory=root/'data/derived/context_v2'
    core.to_parquet(directory/'core.parquet',index=False);training.to_parquet(directory/'expanded.parquet',index=False)
    dev.to_parquet(directory/'development.parquet',index=False)
    write_json(root/'artifacts/reports/context_v2_data.json',report)
    print('Quarantined expanded TRAIN:',report['expanded'],'core',report['core'],flush=True)
    return core,training,dev,report
