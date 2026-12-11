"""Random-forest-referenced external boosting benchmark on the frozen EDA split."""
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score,average_precision_score,balanced_accuracy_score,brier_score_loss,
    confusion_matrix,f1_score,precision_score,recall_score,roc_auc_score,precision_recall_curve)
from sklearn.model_selection import GroupShuffleSplit

BENCHMARK_MODELS=['random_forest','xgboost','lightgbm','catboost']
BENCHMARK_COLORS={'Random forest':'#ba4c5a','XGBoost':'#247991','LightGBM':'#398452','CatBoost':'#86529b'}


def benchmark_split(frame,seed=42):
    conflicts=frame.groupby(['url_group','html_group'])['y'].transform('nunique')>1
    usable=frame.loc[~conflicts & frame.url_invalid.eq(0)].drop_duplicates(['url_group','html_group','y']).reset_index(drop=True)
    groups=component_groups(usable)
    ti,vi=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed).split(usable,usable.y,groups))
    train,val=usable.iloc[ti],usable.iloc[vi]
    assert train.y.nunique()==val.y.nunique()==2
    overlaps={c:len(set(train[c][train[c].ne('')]) & set(val[c][val[c].ne('')]))
              for c in ['domain_group','url_group','html_group','html_prefix_group']}
    assert not any(overlaps.values())
    def membership(part):
        return hashlib.sha256(part[['source_shard','source_row','url_group','html_group','y']].to_csv(index=False).encode()).hexdigest()
    return train,val,{'train_rows':len(train),'validation_rows':len(val),'group_overlap':overlaps,
        'train_membership_sha256':membership(train),'validation_membership_sha256':membership(val)}


def evaluate_boosting_benchmark(frame,root,worker_path,seed=42,reuse_cached=True):
    root=Path(root)
    train,val,split=benchmark_split(frame,seed)
    report_dir=root/'artifacts/reports';report_dir.mkdir(parents=True,exist_ok=True)
    reference_path=report_dir/'ensemble_comparison_validation.json'
    if reference_path.exists():
        reference=json.loads(reference_path.read_text(encoding='utf-8'))
        for key in ('train_membership_sha256','validation_membership_sha256'):
            assert reference[key]==split[key],'EDA reference split differs; investigate rather than silently replacing it'
    software={p:importlib.metadata.version(p) for p in ['numpy','scikit-learn','xgboost','lightgbm','catboost','psutil']}
    matrix_hash=hashlib.sha256()
    for part in (train,val):
        matrix_hash.update(part[FEATURES].to_numpy(dtype=np.float64).tobytes())
        matrix_hash.update(part.y.to_numpy(dtype=np.int64).tobytes())
    identity={'protocol':1,'matrix_sha256':matrix_hash.hexdigest(),'split':split,'software':software,
        'worker_sha256':hashlib.sha256(Path(worker_path).read_text(encoding='utf-8').encode()).hexdigest(),
        'platform':platform.platform(),'python':platform.python_version()}
    cache_key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    report_path=report_dir/'boosting_benchmark.json'
    if reuse_cached and report_path.exists():
        previous=json.loads(report_path.read_text(encoding='utf-8'))
        if previous.get('cache_key')==cache_key:
            scores={}
            for name,details in previous['workers'].items():
                directory=root/'artifacts/models/boosting_benchmark'/details['model_key']
                for filename,expected in details['artifact_sha256'].items():
                    if Path(filename).name!=filename or not (directory/filename).is_file():raise ValueError('Invalid saved model artifact')
                    assert hashlib.sha256((directory/filename).read_bytes()).hexdigest()==expected,'Model artifact checksum differs'
                scores[name]=np.load(directory/'validation_scores.npy',allow_pickle=False)
            print('Verified benchmark cache: unchanged worker, data, split, software, platform and saved files.')
            return {'metrics':pd.DataFrame(previous['metrics']),'scores':scores,'validation_y':val.y.to_numpy(),
                    'report':previous,'deltas':pd.read_csv(report_dir/'boosting_deltas_vs_random_forest.csv',index_col=0)}
    inputs=root/'data/derived/boosting_benchmark_inputs.npz'
    inputs.parent.mkdir(parents=True,exist_ok=True)
    np.savez(inputs,x_train=train[FEATURES].to_numpy(dtype=np.float64),x_val=val[FEATURES].to_numpy(dtype=np.float64),
             y_train=train.y.to_numpy(dtype=np.int64),y_val=val.y.to_numpy(dtype=np.int64),columns=np.array(FEATURES,dtype='U'))
    records=[];scores={};worker_reports={}
    env=dict(os.environ)
    env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',
               MPLCONFIGDIR=str(root/'work/matplotlib'))
    # In a private target install, propagate the active import paths to fresh workers.
    env['PYTHONPATH']=os.pathsep.join(str(p) for p in sys.path if p and Path(p).exists())
    for key in BENCHMARK_MODELS:
        directory=root/'artifacts/models/boosting_benchmark'/key
        directory.mkdir(parents=True,exist_ok=True)
        run=subprocess.run([sys.executable,'-u','-B',str(worker_path),'--model',key,'--inputs',str(inputs),'--output',str(directory)],
            env=env,capture_output=True,text=True,encoding='utf-8',timeout=600,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        if run.returncode:
            log_dir=root/'work';log_dir.mkdir(exist_ok=True)
            (log_dir/(key+'_benchmark_error.log')).write_text(run.stdout+'\n'+run.stderr,encoding='utf-8')
            raise RuntimeError(f'{key} worker failed; inspect the project work log')
        print(run.stdout.strip(),flush=True)
        details=json.loads((directory/'worker_report.json').read_text(encoding='utf-8'))
        p=np.load(directory/'validation_scores.npy',allow_pickle=False)
        assert p.shape==(len(val),) and np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
        predicted=p>=.5
        tn,fp,fn,tp=confusion_matrix(val.y,predicted,labels=[0,1]).ravel()
        metrics={'model':details['model'],'accuracy':float(accuracy_score(val.y,predicted)),
            'balanced_accuracy':float(balanced_accuracy_score(val.y,predicted)),
            'average_precision':float(average_precision_score(val.y,p)),
            'roc_auc':float(roc_auc_score(val.y,p)),'precision':float(precision_score(val.y,predicted,zero_division=0)),
            'recall':float(recall_score(val.y,predicted,zero_division=0)),'f1':float(f1_score(val.y,predicted,zero_division=0)),
            'false_positive_rate':float(fp/(fp+tn)),'brier_score':float(brier_score_loss(val.y,p)),
            'tp':int(tp),'fp':int(fp),'tn':int(tn),'fn':int(fn)}
        fields=['fit_seconds','batch_predict_ms_median','batch_predict_ms_per_row_median',
            'single_feature_row_predict_ms_median','native_model_bytes','inference_bundle_uncompressed_bytes',
            'inference_bundle_zip_bytes','rss_after_imports_mib','rss_after_fit_mib','peak_training_scoring_sampled_rss_mib',
            'peak_sampled_rss_mib','roundtrip_max_abs_probability_difference']
        metrics.update({k:details[k] for k in fields})
        records.append(metrics);scores[details['model']]=p;worker_reports[details['model']]=details
        # Save only aggregate progress, never validation rows/scores, in the reports folder.
        pd.DataFrame(records).to_csv(report_dir/'boosting_benchmark_metrics.csv',index=False)
    metrics=pd.DataFrame(records)
    reference_metrics=root/'artifacts/reports/baseline_metrics.csv'
    rf_reproduced=None
    if reference_metrics.exists():
        old=pd.read_csv(reference_metrics).set_index('model').loc['Random forest']
        rf=metrics.set_index('model').loc['Random forest']
        for old_key,new_key in [('average_precision','average_precision'),('roc_auc','roc_auc'),
                ('precision_at_0_5','precision'),('recall_at_0_5','recall'),('f1_at_0_5','f1'),
                ('false_positive_rate_at_0_5','false_positive_rate'),('brier_score','brier_score'),
                ('tp','tp'),('fp','fp'),('tn','tn'),('fn','fn')]:
            assert np.isclose(old[old_key],rf[new_key],rtol=1e-12,atol=1e-12),(old_key,new_key)
        rf_reproduced=True
    rf=metrics.set_index('model').loc['Random forest']
    delta_columns=['accuracy','average_precision','f1','false_positive_rate','fit_seconds',
        'single_feature_row_predict_ms_median','inference_bundle_zip_bytes','peak_training_scoring_sampled_rss_mib']
    deltas=metrics.set_index('model')[delta_columns].subtract(rf[delta_columns],axis='columns')
    deltas.columns=[c+'_delta_vs_random_forest' for c in deltas.columns]
    deltas.to_csv(report_dir/'boosting_deltas_vs_random_forest.csv')
    report={'scope':'Fixed-preset CPU comparison on inspected training-only convenience-pilot validation; not official test performance.',
        'benchmark':'Random forest, original 200-tree configuration','split':split,'features':list(FEATURES),
        'seed':seed,'fixed_threshold':.5,'iterations_or_trees':200,'hyperparameter_search':False,
        'early_stopping_or_validation_model_selection':False,'official_test_split_accessed':False,
        'random_forest_reference_reproduced':rf_reproduced,'metrics':records,'workers':worker_reports,
        'software_versions':software,'cache_key':cache_key,'cache_identity':identity,
        'measurement_notes':[
            'Each model ran sequentially in a fresh CPU process, one thread; timings include training-only imputation.',
            'Prediction times use pre-extracted feature rows and exclude URL/HTML extraction, downloads, queues and networking.',
            'Batch median uses seven repeats; single-row median uses thirty repeats after warm-up. This is not a service benchmark.',
            'Native serialization formats differ; common ZIP bundles include model, imputer and feature schema, excluding runtime packages.',
            'RSS includes interpreter, imported libraries, data and models; sampled peaks are not model-only serving RAM.',
            'The whole-run RSS peak includes save/reload verification and potentially two live model copies.',
            'All features are numeric; CatBoost categorical handling is not exercised.',
            'All boosters use balanced training sample weights; RF retains balanced_subsample weighting. No validation weights enter training.',
            'Two hundred trees/iterations is a fixed starting budget, not matched capacity or a tuning-budget study.',
            'Point estimates from this pilot have no significance claim, unseen-time or adversarial robustness guarantee.']}
    (report_dir/'boosting_benchmark.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    return {'metrics':metrics,'scores':scores,'validation_y':val.y.to_numpy(),'report':report,'deltas':deltas}


def boosting_benchmark_charts(result,directory):
    table=result['metrics'].set_index('model')
    fig,axes=plt.subplots(1,2,figsize=(13,5.8))
    for name,p in result['scores'].items():
        precision,recall,_=precision_recall_curve(result['validation_y'],p)
        axes[0].step(recall,precision,where='post',color=BENCHMARK_COLORS[name],
            label=f'{name}: AP {table.loc[name,"average_precision"]:.3f}')
    axes[0].set(xlabel='Phishing recall',ylabel='Phishing precision',ylim=(0,1.02),xlim=(0,1),title='Same grouped validation rows')
    axes[0].legend(frameon=False,fontsize=9,loc='lower left')
    table[['accuracy','f1','false_positive_rate']].plot.bar(ax=axes[1],rot=15,color=['#247991','#398452','#ba4c5a'])
    axes[1].set(title='Fixed score threshold 0.5; no tuning',xlabel='',ylabel='Rate',ylim=(0,1.02))
    axes[1].legend(['Accuracy','F1','False positive rate'],frameon=False,fontsize=8,ncol=3,loc='upper center')
    save_chart(fig,directory,'11_boosting_vs_random_forest','XGBoost, LightGBM and CatBoost against random forest')
    fig,axes=plt.subplots(1,3,figsize=(15,5.5))
    for ax,col,label in [(axes[0],'fit_seconds','Fit seconds'),
        (axes[1],'single_feature_row_predict_ms_median','Median ms / single feature row'),
        (axes[2],'inference_bundle_zip_bytes','Compressed inference bundle (KiB)')]:
        values=table[col]/1024 if col.endswith('_bytes') else table[col]
        ax.barh(table.index,values,color=[BENCHMARK_COLORS[n] for n in table.index]);ax.invert_yaxis()
        maximum=float(values.max())
        for i,value in enumerate(values):ax.text(value+maximum*.02,i,f'{value:,.1f}',va='center',fontsize=9)
        ax.set_xlim(0,maximum*1.25)
        ax.set(xlabel=label,ylabel='')
    save_chart(fig,directory,'12_boosting_cost_and_disk','CPU timing and saved model footprint; runtime packages excluded')
    fig,axes=plt.subplots(1,2,figsize=(13,5.5))
    table[['rss_after_imports_mib','rss_after_fit_mib']].plot.bar(ax=axes[0],rot=15,color=['#9aa5af','#247991'])
    axes[0].set(title='Worker RSS: libraries, data and model',xlabel='',ylabel='MiB')
    axes[0].legend(['After imports','After fit'],frameon=False,fontsize=9)
    axes[1].bar(table.index,table.peak_training_scoring_sampled_rss_mib,color=[BENCHMARK_COLORS[n] for n in table.index])
    axes[1].tick_params(axis='x',rotation=15)
    axes[1].set(title='Sampled peak through training/scoring, before reload',ylabel='MiB')
    save_chart(fig,directory,'13_boosting_memory','Isolated process memory; sampled RSS is not model-only RAM')
    return result['metrics']


if __name__!='__main__':
    from analysis import component_groups,save_chart
    from features import FEATURES
