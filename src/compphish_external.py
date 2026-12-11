"""Frozen offline CompPhish v4 external assessment; no model fitting or threshold search."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import os
from pathlib import Path,PurePosixPath
import re
import subprocess
import sys
import time
import zipfile

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
import matplotlib.pyplot as plt

from analysis import save_chart
from context_data import identity_components,IDENTITIES
from context_runtime import ContextPhishingModel
from dataio import sha_file

PLAN='artifacts/models/compphish_external_v1/evaluation_plan.json'
RAW='data/raw/compphish_v4'
DERIVED='data/derived/compphish_v4'


def dump(path,value):
    def native(x):
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False,default=native),encoding='utf-8')


def load_plan(root):
    root=Path(root);plan=json.loads((root/PLAN).read_text(encoding='utf-8'))
    if plan['dataset']!='CompPhish' or plan['version']!=4 or plan['threshold']!=.5 or plan['predictor_count']!=59:
        raise ValueError('External protocol differs from the approved frozen assessment')
    bundle=root/plan['bundle']
    if sha_file(bundle/'manifest.json')!=plan['bundle_manifest_sha256']:raise ValueError('Frozen model manifest changed')
    return plan


def verify_sources(root,plan):
    for item in plan['files']:
        path=Path(root)/RAW/item['name']
        if not path.exists():raise FileNotFoundError('Download CompPhish v4 '+item['name']+' to '+str(path.parent))
        if path.stat().st_size!=item['bytes'] or sha_file(path)!=item['sha256']:raise ValueError('CompPhish source bytes/hash differ: '+item['name'])


def read_mapping(path,plan):
    import openpyxl
    book=openpyxl.load_workbook(path,read_only=True,data_only=True)
    try:
        rows=book.active.iter_rows(values_only=True)
        header=next(rows)
        if tuple(header)!=('serial_number','url','label'):raise ValueError('Unexpected mapping columns')
        records=[]
        for position,(serial,url,label) in enumerate(rows):
            if isinstance(serial,bool) or not isinstance(serial,(int,float)) or int(serial)!=serial or serial<0:
                raise ValueError('Invalid mapping serial')
            if label not in (0,1) or isinstance(label,bool):raise ValueError('Unexpected label')
            if not isinstance(url,str) or not url.strip():raise ValueError('Missing mapped URL')
            records.append(dict(mapping_row=position,serial=str(int(serial)),url=url,y=int(label)))
    finally:book.close()
    frame=pd.DataFrame(records)
    if len(frame)!=plan['expected_rows'] or frame.serial.nunique()!=len(frame):raise ValueError('Mapping count or serial uniqueness differs')
    if frame.y.eq(0).sum()!=plan['expected_benign'] or frame.y.eq(1).sum()!=plan['expected_phishing']:
        raise ValueError('Mapping label counts differ from published data')
    return frame


def html_index(archive,plan):
    result={};total=0
    for info in archive.infolist():
        total+=info.file_size
        path=PurePosixPath(info.filename.replace('\\','/'))
        if path.is_absolute() or '..' in path.parts:raise ValueError('Unsafe archive member path')
        if info.is_dir() or path.suffix.lower()!='.txt':continue
        serial=path.stem
        if not serial.isdecimal():continue
        serial=str(int(serial))
        if serial in result:raise ValueError('Ambiguous HTML serial in archive')
        if info.file_size>plan['html_file_max_bytes']:raise ValueError('HTML exceeds frozen per-file bound')
        result[serial]=info.filename
    if total>plan['archive_max_uncompressed_bytes']:raise ValueError('Archive expands beyond frozen bound')
    return result,total


def decode_html(content):
    try:return content.decode('utf-8-sig'),False
    except UnicodeDecodeError:return content.decode('cp1252',errors='replace'),True


def extract_chunk(root,chunk,chunk_size=500):
    root=Path(root);plan=load_plan(root);directory=root/DERIVED;directory.mkdir(parents=True,exist_ok=True)
    frame=read_mapping(root/RAW/'Mapping_File.xlsx',plan)
    start=chunk*chunk_size;part=frame.iloc[start:start+chunk_size]
    if part.empty:raise ValueError('Invalid extraction chunk')
    target=directory/f'chunk_{chunk:03d}.parquet';receipt=target.with_suffix('.json')
    identity=dict(plan_sha256=sha_file(root/PLAN),worker_sha256=sha_file(Path(__file__)),chunk=chunk,chunk_size=chunk_size,
                  source_sha256={a['name']:a['sha256'] for a in plan['files']},bundle_manifest_sha256=plan['bundle_manifest_sha256'])
    if target.exists() and receipt.exists():
        old=json.loads(receipt.read_text(encoding='utf-8'))
        if old['identity']==identity and old['sha256']==sha_file(target):return
        raise ValueError('External extraction cache differs; investigate before rebuilding')
    model=ContextPhishingModel(root/plan['bundle'])
    if len(model.columns)!=59:raise ValueError('Frozen model schema differs')
    records=[]
    with zipfile.ZipFile(root/RAW/'All_HTML.zip') as archive:
        index,_=html_index(archive,plan)
        for row in part.itertuples(index=False):
            base=dict(mapping_row=row.mapping_row,serial=row.serial,url=row.url,y=row.y)
            name=index.get(row.serial)
            if name is None:
                records.append(dict(**base,scorable=False,unscorable_reason='missing_archived_HTML'));continue
            content=archive.read(name);html,fallback=decode_html(content)
            tick=time.perf_counter_ns();measured=model.extract_page(row.url,html)
            score,_=model.predict_features([measured[c] for c in model.columns]);ms=(time.perf_counter_ns()-tick)/1e6
            records.append(dict(**base,**{k:v for k,v in measured.items() if k not in ('url',)},scorable=True,
                unscorable_reason='',score=float(score[0]),prediction=bool(score[0]>=plan['threshold']),
                decode_fallback=fallback,replacement_chars=html.count('\ufffd'),source_html_bytes=len(content),
                html_has_markup=bool(re.search(r'<(?:!doctype|html|head|body|form)\b',html[:262144],re.I)),extract_predict_ms=ms))
    result=pd.DataFrame(records)
    temporary=target.with_suffix('.partial');result.to_parquet(temporary,index=False);temporary.replace(target)
    dump(receipt,dict(identity=identity,rows=len(result),sha256=sha_file(target)))


def identity_audit(external,references):
    """Graph all external rows too: overlap can propagate through external bridges."""
    frames=[]
    for role,part in references:
        part=part.copy()
        for col in IDENTITIES:
            if col not in part:part[col]=''
        part=part[IDENTITIES].fillna('');part['_role']=role;frames.append(part)
    reference=pd.concat(frames,ignore_index=True)
    tests=external[IDENTITIES].fillna('').copy();tests['_role']='external'
    all_rows=pd.concat([reference,tests],ignore_index=True)
    components=identity_components(all_rows)
    flags={}
    for role in sorted(reference._role.unique()):
        seen=set(components[all_rows._role.eq(role).to_numpy()])
        flags[role]=np.array([g in seen for g in components[len(reference):]])
    any_seen=np.zeros(len(external),dtype=bool)
    for mask in flags.values():any_seen|=mask
    direct={col:int(external[col].fillna('').isin(set(reference[col][reference[col].ne('')])).sum()) for col in IDENTITIES}
    return ~any_seen,components[len(reference):],flags,direct


def metrics(y,score,threshold):
    y=np.asarray(y);score=np.asarray(score);positive=score>=threshold
    tp=int(((y==1)&positive).sum());fp=int(((y==0)&positive).sum());fn=int(((y==1)&~positive).sum());tn=int(((y==0)&~positive).sum())
    return dict(rows=len(y),phishing_rows=tp+fn,benign_rows=fp+tn,tp=tp,fp=fp,fn=fn,tn=tn,
        precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
        f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,false_positive_rate=fp/(fp+tn) if fp+tn else None,
        accuracy=(tp+tn)/len(y) if len(y) else None,
        average_precision=float(average_precision_score(y,score)) if len(np.unique(y))==2 else None,
        roc_auc=float(roc_auc_score(y,score)) if len(np.unique(y))==2 else None)


def group_intervals(y,score,groups,threshold,repeats=1000):
    if not len(y):return dict(repeats=0,groups=0,intervals={})
    codes=np.unique(groups,return_inverse=True)[1];counts=np.zeros((codes.max()+1,4),dtype=int);pred=score>=threshold
    for i,mask in enumerate((pred&(y==1),pred&(y==0),~pred&(y==1),~pred&(y==0))):
        counts[:,i]=np.bincount(codes,weights=mask,minlength=len(counts)).astype(int)
    rng=np.random.default_rng(20261210);values={k:[] for k in ('precision','recall','false_positive_rate')}
    for _ in range(repeats):
        tp,fp,fn,tn=counts[rng.integers(0,len(counts),len(counts))].sum(axis=0)
        for name,n,d in [('precision',tp,tp+fp),('recall',tp,tp+fn),('false_positive_rate',fp,fp+tn)]:
            if d:values[name].append(float(n/d))
    return dict(repeats=repeats,groups=len(counts),largest_external_group=int(np.bincount(codes).max()),
        intervals={name:dict(lower=float(np.percentile(v,2.5)),upper=float(np.percentile(v,97.5)),valid_repeats=len(v)) if v else None for name,v in values.items()})


def summarize(root):
    root=Path(root);plan=load_plan(root);directory=root/DERIVED
    parts=[]
    for chunk in range((plan['expected_rows']+499)//500):
        path=directory/f'chunk_{chunk:03d}.parquet';receipt=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        if receipt['sha256']!=sha_file(path) or receipt['identity']['plan_sha256']!=sha_file(root/PLAN) or receipt['identity']['worker_sha256']!=sha_file(Path(__file__)):
            raise ValueError('Mixed/changed external extraction chunks')
        parts.append(pd.read_parquet(path))
    frame=pd.concat(parts,ignore_index=True).sort_values('mapping_row').reset_index(drop=True)
    if len(frame)!=plan['expected_rows'] or frame.mapping_row.nunique()!=len(frame):raise ValueError('Incomplete external assessment')
    valid=frame.scorable.eq(True);tested=frame.loc[valid].copy().reset_index(drop=True)
    references=[];reference_hashes={}
    for path in sorted((root/'data/derived/context_v2/extracted').glob('*.parquet')):
        references.append(('prior_train_dev',pd.read_parquet(path,columns=IDENTITIES)))
        reference_hashes[str(path.relative_to(root))]=sha_file(path)
    old=root/'data/derived/official_test_features.parquet'
    references.append(('previously_inspected_test',pd.read_parquet(old,columns=IDENTITIES[:4])))
    reference_hashes[str(old.relative_to(root))]=sha_file(old)
    novel,groups,flags,direct=identity_audit(tested,references)
    tested['novel_connected_component']=novel;tested['connected_group']=groups
    for name,mask in flags.items():tested['overlap_'+name]=mask
    threshold=plan['threshold'];y=tested.y.to_numpy();score=tested.score.to_numpy()
    primary=metrics(y,score,threshold);novel_metrics=metrics(y[novel],score[novel],threshold)
    duplicate=tested.duplicated(['url_group','html_group','y']).to_numpy()
    masks={'all_scorable':np.ones(len(tested),dtype=bool),'novel_connected':novel,
        'unique_URL_HTML_pairs':~duplicate,'query_present':tested.query_parameter_count.gt(0).to_numpy(),
        'active_password_page':tested.ctx_active_password_input_count.gt(0).to_numpy(),
        'private_tenant':tested.ctx_private_suffix.eq(1).to_numpy(),
        'HTML_truncated':tested.html_truncated.eq(1).to_numpy(),'body_not_in_prefix':tested.ctx_body_seen.eq(0).to_numpy(),
        'prior_domain_unseen':~tested.domain_group.isin(set(pd.concat([f for role,f in references if role=='prior_train_dev']).domain_group)).to_numpy()}
    slices=[dict(slice=name,**metrics(y[mask],score[mask],threshold)) for name,mask in masks.items()]
    quality=[]
    for label,part in tested.groupby('y'):
        quality.append(dict(label='phishing' if label else 'benign',rows=len(part),
            html_truncated=int(part.html_truncated.sum()),parse_failed=int(part.html_parse_failed.sum()),html_missing=int(part.html_missing.sum()),
            body_not_seen=int(part.ctx_body_seen.eq(0).sum()),decode_fallback=int(part.decode_fallback.sum()),
            query_present=int(part.query_parameter_count.gt(0).sum()),active_password_page=int(part.ctx_active_password_input_count.gt(0).sum()),
            median_html_bytes=float(part.source_html_bytes.median()),median_visible_chars=float(np.expm1(part.visible_log_chars).median()),
            no_markup_hint=int(part.html_has_markup.eq(False).sum())))
    # Row ledger stays private and is not included in aggregate/source exports.
    tested.to_parquet(directory/'private_predictions.parquet',index=False)
    frame.loc[~valid,['mapping_row','serial','url','y','unscorable_reason']].to_parquet(directory/'unscorable.parquet',index=False)
    report=dict(schema_version=1,dataset='CompPhish v4',source=plan['source'],doi=plan['doi'],threshold=threshold,
        plan_sha256=sha_file(root/PLAN),frozen_model_manifest_sha256=plan['bundle_manifest_sha256'],plan=plan,
        mapped_rows=len(frame),scorable_rows=len(tested),unscorable_rows=int((~valid).sum()),
        unscorable_reasons={str(k):int(v) for k,v in frame.loc[~valid].unscorable_reason.value_counts().items()},
        primary=primary,novel_connected=novel_metrics,
        group_bootstrap95=dict(primary=group_intervals(y,score,groups,threshold),novel_connected=group_intervals(y[novel],score[novel],groups[novel],threshold)),
        overlap=dict(reference_rows=sum(len(f) for _,f in references),external_rows_connected_to_prior=int((~novel).sum()),novel_rows=int(novel.sum()),
                     per_reference_source={name:int(mask.sum()) for name,mask in flags.items()},direct_identity_matches=direct,
                     prior_identity_cache_sha256=reference_hashes,caveat=plan['overlap_caveat']),
        quality_by_label=quality,slices=slices,duplicate_URL_HTML_observations=int(duplicate.sum()),
        ingestion_timing=dict(mean_extract_predict_ms=float(tested.extract_predict_ms.mean()),median_extract_predict_ms=float(tested.extract_predict_ms.median()),
                             p95_extract_predict_ms=float(tested.extract_predict_ms.quantile(.95)),note='Per-page extraction/prediction inside two concurrent CPU ingestion workers; excludes ZIP read/decode. Not a service benchmark.'),
        classifier_refitted=False,threshold_retuned=False,upstream70_features_used=False,live_targets_visited=False,
        prior_official_test_identity_cache_read=True,prior_test_labels_or_predictions_used=False,
        limitations=['Independent corpus, not a forward-time test: captured Sep2024–Aug2025.',
            'Published labels are not independently reverified. Capture failures and source-specific collection artifacts may affect scores.',
            'Reference overlap is audited using preserved exact/canonical identities; approximate phishing-kit overlap is not eliminated.',
            'Primary and novel-subset prevalence differ and neither establishes production precision.',
            'Static256KiB prefix extraction and frozen decoding are unchanged; no outcome-dependent filtering or retuning.'])
    reports=root/'artifacts/reports';dump(reports/'compphish_external_v1.json',report)
    pd.DataFrame(slices).to_csv(reports/'compphish_external_v1_slices.csv',index=False)
    pd.DataFrame(quality).to_csv(reports/'compphish_external_v1_quality.csv',index=False)
    pd.DataFrame([dict(population='all_scorable',**primary),dict(population='novel_connected',**novel_metrics)]).to_csv(reports/'compphish_external_v1_metrics.csv',index=False)
    charts(root,report);export(root)
    return report


def charts(root,report):
    fig,axes=plt.subplots(1,2,figsize=(12,6))
    for ax,name,data in [(axes[0],'All scorable',report['primary']),(axes[1],'Novel connected components',report['novel_connected'])]:
        a=np.array([[data['tn'],data['fp']],[data['fn'],data['tp']]])
        ax.imshow(a,cmap='Blues')
        for i in range(2):
            for j in range(2):ax.text(j,i,f'{a[i,j]:,}',ha='center',va='center',color='black',fontsize=15)
        ax.set(xticks=[0,1],xticklabels=['Benign','Phishing'],yticks=[0,1],yticklabels=['Benign','Phishing'],xlabel='Predicted',ylabel='Published label',title=f'{name}: n={data["rows"]:,}')
    save_chart(fig,root/'artifacts/charts','31_compphish_external_confusion','Frozen59-feature LightGBM; threshold0.5; external corpus, no retuning')
    table=pd.DataFrame(report['slices']).set_index('slice')
    fig,axes=plt.subplots(1,2,figsize=(14,7))
    for ax,metric,label in [(axes[0],'recall','Phishing recall'),(axes[1],'false_positive_rate','Benign false-positive rate')]:
        values=table[metric]*100
        ax.barh(table.index,values,color='#247991' if metric=='recall' else '#ba4c5a');ax.invert_yaxis()
        ax.set(xlabel=label+' (%)',xlim=(0,105),title='Heuristic page cohorts; overlapping populations')
    save_chart(fig,root/'artifacts/charts','32_compphish_external_cohorts','Read every cohort with support counts in the report; empty class metrics remain undefined')
    fig,axes=plt.subplots(1,2,figsize=(13,6))
    o=report['overlap'];axes[0].bar(['Prior-connected','Novel'],[o['external_rows_connected_to_prior'],o['novel_rows']],color=['#9aa5af','#398452'])
    axes[0].set(ylabel='External observations',title='Transitive overlap with previously inspected identities')
    q=pd.DataFrame(report['quality_by_label']).set_index('label')
    q[['html_truncated','body_not_seen','decode_fallback']].plot.bar(ax=axes[1],rot=0,color=['#247991','#d26a38','#9aa5af'])
    axes[1].set(ylabel='Observations',xlabel='',title='Archived capture and decoding diagnostics');axes[1].legend(frameon=False,fontsize=8)
    save_chart(fig,root/'artifacts/charts','33_compphish_overlap_quality','Primary scores retain prior-connected observations; novel results reported separately')


def export(root):
    root=Path(root);paths=list((root/'artifacts/reports').glob('compphish_external_v1*'))
    for prefix in ('31_','32_','33_'):paths+=list((root/'artifacts/charts').glob(prefix+'*'))
    for name in ('notebooks/09_compphish_external.ipynb','artifacts/09_compphish_external_executed.ipynb'):
        if (root/name).exists():paths.append(root/name)
    with zipfile.ZipFile(root/'artifacts/compphish_external_artifacts.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(paths):z.write(p,p.relative_to(root).as_posix())


def run(root,workers=2):
    root=Path(root);plan=load_plan(root);verify_sources(root,plan)
    directory=root/DERIVED;directory.mkdir(parents=True,exist_ok=True)
    mapping=read_mapping(root/RAW/'Mapping_File.xlsx',plan);mapping.to_parquet(directory/'mapping.parquet',index=False)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLCONFIGDIR=str(root/'work/matplotlib'))
    env['PYTHONPATH']=os.pathsep.join(str(p) for p in sys.path if p and Path(p).exists())
    def one(worker):
        log=root/'work'/f'compphish_worker_{worker}.log'
        with log.open('w',encoding='utf-8') as output:
            proc=subprocess.run([sys.executable,'-u','-B',str(root/'scripts/run_compphish_external.py'),'--worker',str(worker),'--workers',str(workers)],
                env=env,stdout=output,stderr=subprocess.STDOUT,timeout=7200,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        if proc.returncode:raise RuntimeError('External worker failed: '+str(log))
        print('External worker finished:',worker,flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(one,w) for w in range(workers)]):future.result()
    result=summarize(root)
    print('CompPhish external assessment complete; no fits or policy changes.',flush=True)
    return result
