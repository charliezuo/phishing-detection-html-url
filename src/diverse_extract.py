"""Pinned Phish360 static extraction only; no predictions or training."""
import json
from pathlib import Path
import re
from urllib.parse import parse_qsl,urlsplit

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from context_runtime import ContextPhishingModel
from dataio import sha_file
from domain_reputation import PRIVATE,SHARED_HOSTS,SHARED_ROOTS,parsed_host

BUNDLE='artifacts/models/normalized_context_v2/context_expanded/lightgbm/bundle'
SOURCES={'Phish360_legit.parquet':(0,'legit',6416),'Phish360_phish.parquet':(1,'phish',4332)}
SSO_KEYS={'client_id','redirect_uri','response_type','scope','state','nonce','samlrequest','samlresponse','relaystate','code_challenge'}


def dump(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')


def cohort_flags(url,measured):
    p,host=parsed_host(url)
    shared=bool(host and (host in SHARED_HOSTS or any(host==r or host.endswith('.'+r) for r in SHARED_ROOTS)))
    keys=set()
    if p and p.query.count('&')<10000:keys={k.lower() for k,v in parse_qsl(p.query,keep_blank_values=True,max_num_fields=10000)}
    sso=len(keys&SSO_KEYS)>=2
    login=bool(re.search(r'(?i)(?:^|[/_.-])(?:login|log-in|signin|sign-in|signon|oauth|sso|saml|authenticate)(?:$|[/_.?-])',p.path if p else ''))
    return dict(cohort_query=int(measured['query_parameter_count']>0),
                cohort_login_sso=int(sso or login or measured['ctx_active_password_input_count']>0),
                cohort_sso_url=int(sso),cohort_hosted_tenant=int(bool(measured['ctx_private_suffix'] or shared)))


def extract_file(root,name):
    root=Path(root);y,label,count=SOURCES[name];source=root/'data/raw/phish360'/name
    pin=json.loads(source.with_suffix('.json').read_text(encoding='utf-8'))
    if sha_file(source)!=pin['sha256']:raise ValueError('New training source hash differs')
    directory=root/'data/derived/benign_learning_v4/extracted';directory.mkdir(parents=True,exist_ok=True)
    bundle=root/BUNDLE;model=ContextPhishingModel(bundle)
    identity=dict(source_sha256=pin['sha256'],extractor_sha256=sha_file(Path(__file__)),bundle_manifest_sha256=sha_file(bundle/'manifest.json'))
    parquet=pq.ParquetFile(source)
    if parquet.metadata.num_rows!=count:raise ValueError('Published source row count differs')
    rows=[];index=0;chunk=0
    def save(records,chunk):
        target=directory/(name.removesuffix('.parquet')+f'_{chunk:03d}.parquet');receipt=target.with_suffix('.json')
        if target.exists() and receipt.exists():
            old=json.loads(receipt.read_text(encoding='utf-8'))
            if old['identity']!=identity or old['sha256']!=sha_file(target):raise ValueError('Extraction cache differs')
            return
        pd.DataFrame(records).to_parquet(target,index=False)
        dump(receipt,dict(identity=identity,rows=len(records),sha256=sha_file(target)))
        print('Extracted',name,'chunk',chunk,'rows',len(records),flush=True)
    for batch in parquet.iter_batches(batch_size=8,columns=['URL','full_html','Class','image_path']):
        for row in batch.to_pylist():
            if row['Class']!=label:raise ValueError('Source label differs from published file class')
            path=str(row['image_path']).replace('\\','/');match=re.search(r'/(trainval|test)/',path)
            if not match:raise ValueError('Official split missing from captured path')
            url=str(row['URL'] or '');html=str(row['full_html'] or '')
            measured=model.extract_page(url,html)
            if not np.isfinite([measured[c] for c in model.columns]).all():raise ValueError('Nonfinite frozen features')
            rows.append(dict(**measured,**cohort_flags(url,measured),y=y,url=url,dataset_source='phish360',
                source_shard=name,source_row=index,sample_key=f'p360:{name}:{index}',official_split=match[1]))
            index+=1
            if len(rows)==500:save(rows,chunk);rows=[];chunk+=1
    if rows:save(rows,chunk)
    print('Completed new source extraction',name,index,flush=True)
