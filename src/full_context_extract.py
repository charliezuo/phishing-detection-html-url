"""Pinned59-feature re-extraction of every original official-test observation."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from context_runtime import ContextPhishingModel
from dataio import DATASET,REVISION,sha_file
from diverse_extract import cohort_flags,dump

STAGE='full_official_v6'
MODEL_PATHS={'targeted_v5':'artifacts/models/targeted_benign_v5/selected/bundle',
             'expanded_v4':'artifacts/models/benign_learning_v4/full_augmented/bundle'}
PLAN='artifacts/reports/full_official_v6_plan.json'
CHUNK=500

def freeze(root):
    root=Path(root);old=json.loads((root/'artifacts/reports/heldout_test_plan.json').read_text(encoding='utf-8'))
    if old['dataset']!=DATASET or old['revision']!=REVISION:raise ValueError('Original test revision differs')
    manifests={name:json.loads((root/path/'manifest.json').read_text(encoding='utf-8')) for name,path in MODEL_PATHS.items()}
    columns=manifests['targeted_v5']['columns']
    if len(columns)!=59 or any(m['columns']!=columns or m['threshold']!=.5 for m in manifests.values()):raise ValueError('Models do not share fixed59 inputs and threshold0.5')
    for name in ['runtime/features.py','runtime/domain_reputation.py','runtime/context_features.py']:
        if len({m['files'][name] for m in manifests.values()})!=1:raise ValueError('Model extractors differ')
    plan=dict(version=6,dataset=DATASET,revision=REVISION,expected_rows=168060,expected_benign=91260,expected_phishing=76800,
        test_files=old['test_files'],columns=columns,threshold=.5,max_html_bytes=262144,
        models={name:dict(bundle=path,manifest_sha256=sha_file(root/path/'manifest.json')) for name,path in MODEL_PATHS.items()},
        extractor_driver_sha256=sha_file(Path(__file__)),cohort_driver_sha256=sha_file(root/'src/diverse_extract.py'),
        original_cache_sha256=sha_file(root/'data/derived/official_test_features.parquet'),
        policy='All168060 source rows retained in primary metrics; no fitting, threshold selection, calibration or test-driven changes. Compare saved v5 with saved v4 at0.5 on identical59-feature rows. Original test was previously inspected: this is a historical regression assessment.',
        overlap_policy='Secondary population excludes components connected to either model training or validation selection. Private-PSL tenant-aware and conservative ICANN-domain identity audits are both reported. Test-to-test bridges retained; current training/validation membership hashes audited. No fresh-test or adversarial-robustness claim.',
        offline_only=True,classifiers_refitted=False,thresholds_retuned=False)
    path=root/PLAN
    if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=plan:raise ValueError('Frozen full-test plan changed')
    dump(path,plan);return plan

def load_plan(root):
    root=Path(root);plan=json.loads((root/PLAN).read_text(encoding='utf-8'))
    if plan['extractor_driver_sha256']!=sha_file(Path(__file__)) or plan['cohort_driver_sha256']!=sha_file(root/'src/diverse_extract.py'):raise ValueError('Extraction driver changed')
    for descriptor in plan['models'].values():
        if sha_file(root/descriptor['bundle']/'manifest.json')!=descriptor['manifest_sha256']:raise ValueError('Frozen model changed')
    return plan

def extract_shard(root,shard):
    root=Path(root);plan=load_plan(root)
    item=next(i for i in plan['test_files'] if Path(i['path']).name==shard)
    source=root/'data/raw/official_test'/shard
    if source.stat().st_size!=item['size'] or sha_file(source)!=item['lfs']['oid']:raise ValueError('Original test source fails pinned SHA256/size')
    parquet=pq.ParquetFile(source);count=parquet.metadata.num_rows
    runtime=ContextPhishingModel(root/plan['models']['targeted_v5']['bundle'])
    directory=root/'data/derived'/STAGE/'extracted'/source.stem;directory.mkdir(parents=True,exist_ok=True)
    identity=dict(source_sha256=item['lfs']['oid'],plan_sha256=sha_file(root/PLAN),source_rows=count)
    cached=set()
    for chunk in range((count+CHUNK-1)//CHUNK):
        path=directory/f'chunk_{chunk:03d}.parquet';receipt=path.with_suffix('.json')
        if path.exists() and receipt.exists():
            pin=json.loads(receipt.read_text(encoding='utf-8'))
            if pin['identity']!=identity or pin['sha256']!=sha_file(path) or pin['rows']!=min(CHUNK,count-chunk*CHUNK):raise ValueError('Full-test context checkpoint differs')
            cached.add(chunk)
    if len(cached)==(count+CHUNK-1)//CHUNK:print('Verified all context checkpoints',shard,count,flush=True);return
    records=[];index=0;started=time.perf_counter()
    def save(rows,chunk):
        path=directory/f'chunk_{chunk:03d}.parquet';frame=pd.DataFrame(rows)
        if not np.isfinite(frame[plan['columns']].to_numpy(float)).all():raise ValueError('Nonfinite frozen features')
        frame.to_parquet(path,index=False);dump(path.with_suffix('.json'),dict(identity=identity,rows=len(frame),sha256=sha_file(path)))
        print(shard,'rows',index,'/',count,'seconds',round(time.perf_counter()-started,1),flush=True)
    for batch in parquet.iter_batches(batch_size=8,columns=['url','html','label','sha256','date','lang']):
        if all((index+i)//CHUNK in cached for i in range(batch.num_rows)):
            index+=batch.num_rows;continue
        for row in batch.to_pylist():
            chunk=index//CHUNK
            if chunk not in cached:
                label=str(row['label']).strip().lower()
                if label not in ['phish','benign']:raise ValueError('Unexpected original test label')
                url=str(row['url'] or '');measured=runtime.extract_page(url,row['html'])
                records.append(dict(**measured,**cohort_flags(url,measured),y=int(label=='phish'),sample_id=str(row['sha256'] or ''),
                    source_shard=shard,source_row=index,collection_date=str(row['date'] or ''),language=str(row['lang'] or 'unknown'),
                    sample_key=f'phresh-test:{shard}:{index}'))
            index+=1
            if index%CHUNK==0 and records:save(records,chunk);records=[]
    if records:save(records,(index-1)//CHUNK)
    if index!=count:raise ValueError('Original test row coverage differs')
    print('Completed full-context extraction',shard,count,flush=True)

def extract_all(root,workers=3):
    root=Path(root);plan=freeze(root)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    env['PYTHONPATH']=os.pathsep.join([str(root/'work/runtime'),str(root/'src')])
    def one(item):
        shard=Path(item['path']).name;logpath=root/'work'/('full_context_'+Path(shard).stem+'.log')
        with logpath.open('w',encoding='utf-8') as log:
            result=subprocess.run([sys.executable,'-u','-B',str(root/'scripts/extract_full_context.py'),'--shard',shard],
                stdout=log,stderr=subprocess.STDOUT,env=env,timeout=14400,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        if result.returncode:raise RuntimeError('Context extraction failed; see '+str(logpath))
        print('Shard ready',shard,flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(one,i) for i in plan['test_files']]):future.result()
    print('All original-test context features ready',flush=True)

def load_features(root):
    root=Path(root);plan=load_plan(root);parts=[]
    for item in plan['test_files']:
        shard=Path(item['path']).name;count=pq.ParquetFile(root/'data/raw/official_test'/shard).metadata.num_rows
        for chunk in range((count+CHUNK-1)//CHUNK):
            path=root/'data/derived'/STAGE/'extracted'/Path(shard).stem/f'chunk_{chunk:03d}.parquet'
            pin=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
            if pin['identity']['plan_sha256']!=sha_file(root/PLAN) or pin['sha256']!=sha_file(path):raise ValueError('Extraction receipt changed')
            parts.append(pd.read_parquet(path))
    frame=pd.concat(parts,ignore_index=True).sort_values(['source_shard','source_row']).reset_index(drop=True)
    if len(frame)!=plan['expected_rows'] or frame.sample_key.nunique()!=len(frame):raise ValueError('Full-test coverage incomplete')
    if int(frame.y.sum())!=plan['expected_phishing'] or int(frame.y.eq(0).sum())!=plan['expected_benign']:raise ValueError('Published test class counts differ')
    old=pd.read_parquet(root/'data/derived/official_test_features.parquet').sort_values(['source_shard','source_row']).reset_index(drop=True)
    for col in ['source_shard','source_row','sample_id','y','url_group','domain_group','html_group','html_prefix_group']:
        if not frame[col].equals(old[col]):raise AssertionError('Original source/cache alignment differs: '+col)
    output=root/'data/derived'/STAGE/'features.parquet';frame.to_parquet(output,index=False)
    return frame
