"""Fixed-preset CPU training and frozen-policy assessment, in separate processes."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import threading
import time
import zipfile

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from precision_core import fit_native, load_native, measure_prediction, predict_native

FAMILIES = ('random_forest', 'xgboost', 'lightgbm', 'catboost')
EXTENSIONS = dict(random_forest='joblib', xgboost='ubj', lightgbm='txt', catboost='cbm')
CONFIGS = {
    'xgboost': dict(name='reference', rounds=200, depth=4, l2=None, weighted=True),
    'lightgbm': dict(name='reference', rounds=200, depth=4, l2=None, weighted=True),
    'catboost': dict(name='shallow_longer', rounds=400, depth=3, l2=5., weighted=True),
}
RF_PARAMS = dict(n_estimators=200, max_features='sqrt', min_samples_leaf=2,
                 bootstrap=True, class_weight='balanced_subsample', n_jobs=1, random_state=42)


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda:source.read(1024*1024), b''): digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def software(key):
    package = {'random_forest':'scikit-learn', 'xgboost':'xgboost',
               'lightgbm':'lightgbm', 'catboost':'catboost'}[key]
    return {p:importlib.metadata.version(p) for p in
            sorted({'numpy','scikit-learn','joblib','threadpoolctl',package})}


def read_inputs(path, training):
    expected = {'x_train','y_train','fold_id','columns'} if training else {'x_dev','y_dev','columns'}
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != expected:
            raise ValueError('Worker input fields must be exactly '+str(sorted(expected)))
        values = {name:archive[name] for name in archive.files}
    x = np.asarray(values['x_train' if training else 'x_dev'], dtype=float)
    y = np.asarray(values['y_train' if training else 'y_dev'])
    columns = values['columns'].tolist()
    if (not isinstance(columns,list) or not columns or any(not isinstance(c,str) or not c for c in columns)
            or len(set(columns)) != len(columns)):
        raise ValueError('Feature names must be a nonempty unique string list')
    if y.ndim != 1 or not np.isin(y,[0,1]).all():
        raise ValueError('Labels must be binary zero/one')
    if x.ndim != 2 or x.shape != (len(y),len(columns)) or not len(y) or np.isinf(x).any():
        raise ValueError('Invalid numeric feature matrix')
    y = y.astype(np.int64)
    if training:
        fold = values['fold_id']
        if (fold.shape != y.shape or not np.issubdtype(fold.dtype,np.integer)
                or set(fold.tolist()) != {0,1,2} or set(y.tolist()) != {0,1}):
            raise ValueError('Training requires both labels and exactly three integer fold IDs')
        for f in range(3):
            if set(y[fold!=f].tolist()) != {0,1} or set(y[fold==f].tolist()) != {0,1}:
                raise ValueError('Each fit/calibration fold needs both labels')
        return x,y,fold,columns
    return x,y,columns


def fit(key, x, y):
    if np.isnan(x).all(axis=0).any():
        raise ValueError('A fitting partition has an entirely missing feature; broaden its support')
    if key != 'random_forest': return fit_native(key,CONFIGS[key],x,y)
    from sklearn.ensemble import RandomForestClassifier
    imputer = SimpleImputer(strategy='median')
    model = RandomForestClassifier(**RF_PARAMS)
    model.fit(imputer.fit_transform(x),y)
    return model,imputer,RF_PARAMS.copy()


def metrics(y, score, threshold):
    predicted = score >= threshold
    tp = int(((y==1)&predicted).sum());fp = int(((y==0)&predicted).sum())
    tn = int(((y==0)&~predicted).sum());fn = int(((y==1)&~predicted).sum())
    return dict(precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn) if tp+fn else None,
                accuracy=(tp+tn)/len(y), f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                false_positive_rate=fp/(fp+tn) if fp+tn else None,tp=tp,fp=fp,tn=tn,fn=fn)


def validate_scores(score, rows):
    if score.shape != (rows,) or not np.isfinite(score).all() or (score<0).any() or (score>1).any():
        raise ValueError('Invalid model scores')


def train(key, inputs, output):
    directory = Path(output);directory.mkdir(parents=True,exist_ok=True)
    x,y,fold,columns = read_inputs(inputs,training=True)
    oof = np.full(len(y),np.nan);cv_fit_seconds = 0.;audits=[]
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        for f in range(3):
            ti,ci = fold!=f,fold==f
            tick = time.perf_counter();model,imputer,_ = fit(key,x[ti],y[ti])
            seconds = time.perf_counter()-tick;cv_fit_seconds += seconds
            oof[ci] = predict_native(key,model,imputer,x[ci])
            audits.append(dict(fold=f,fit_rows=int(ti.sum()),calibration_rows=int(ci.sum()),
                               fit_seconds=seconds,fit_positive_rows=int(y[ti].sum()),
                               calibration_positive_rows=int(y[ci].sum())))
            del model,imputer
        validate_scores(oof,len(y))
        tick = time.perf_counter();model,imputer,params = fit(key,x,y)
        full_fit_seconds = time.perf_counter()-tick
        model_path = directory/('model.'+EXTENSIONS[key])
        if key == 'random_forest': joblib.dump(model,model_path,compress=0)
        else: model.save_model(str(model_path))
        joblib.dump(imputer,directory/'imputer.joblib',compress=0)
        write_json(directory/'feature_schema.json',dict(schema_version=1,model_family=key,columns=columns,
                   input_dtype='float64',parameters=params,config=CONFIGS.get(key),software=software(key),
                   score_is_calibrated_probability=False))
        np.save(directory/'training_oof_scores.npy',oof,allow_pickle=False)
        # Check serialization before assessment data is made available.
        restored = load_native(key,model_path);restored_imputer = joblib.load(directory/'imputer.joblib')
        sample = x[:min(200,len(x))]
        a = predict_native(key,model,imputer,sample);b = predict_native(key,restored,restored_imputer,sample)
        delta = float(np.max(np.abs(a-b)))
        if delta>1e-12:raise ValueError('Training payload reload changed scores')
    payload = [model_path,directory/'imputer.joblib',directory/'feature_schema.json']
    with zipfile.ZipFile(directory/'numeric_bundle.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in payload:archive.write(path,path.name)
    saved = [*payload,directory/'training_oof_scores.npy',directory/'numeric_bundle.zip']
    report = dict(schema_version=1,model_family=key,columns=columns,rows=len(y),feature_count=len(columns),
                  inputs_sha256=checksum(inputs),source_sha256=checksum(__file__),software=software(key),
                  parameters=params,config=CONFIGS.get(key),fold_audit=audits,cv_fit_seconds=cv_fit_seconds,
                  full_fit_seconds=full_fit_seconds,fit_4_models_seconds=cv_fit_seconds+full_fit_seconds,
                  train_stage_wall_seconds=time.perf_counter()-started,
                  oof_at_0_5=metrics(y,oof,.5),oof_average_precision=float(average_precision_score(y,oof)),
                  threshold_selected=False,assessment_inputs_available=False,
                  native_model_bytes=model_path.stat().st_size,
                  numeric_bundle_uncompressed_bytes=sum(p.stat().st_size for p in payload),
                  numeric_bundle_zip_bytes=(directory/'numeric_bundle.zip').stat().st_size,
                  reload_max_abs_score_difference=delta,
                  artifact_sha256={p.name:checksum(p) for p in saved})
    return report


def load_policies(path,key,training_report_path):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    if value.get('schema_version') != 1 or value.get('model_family') != key:
        raise ValueError('Frozen policy schema/family differs')
    if value.get('training_report_sha256') != checksum(training_report_path):
        raise ValueError('Frozen policies do not match this training report')
    supplied = value.get('policies')
    if not isinstance(supplied,dict) or not supplied:
        raise ValueError('Frozen policy file must supply at least one policy')
    policies = {'fixed_0_5':dict(threshold=.5)}
    for name,policy in supplied.items():
        if not isinstance(name,str) or not name or not isinstance(policy,dict):
            raise ValueError('Invalid policy identifier or metadata')
        number = policy.get('threshold')
        if isinstance(number,bool) or not isinstance(number,(int,float)) or not math.isfinite(number) or not 0<=number<=1:
            raise ValueError('Invalid frozen threshold')
        if name == 'fixed_0_5' and number != .5:
            raise ValueError('Cannot replace the fixed reference policy')
        policies[name] = dict(threshold=float(number))
    return policies


def assess(key, inputs, output, policy_path):
    directory = Path(output)
    report_path = directory/'training_report.json'
    training = json.loads(report_path.read_text(encoding='utf-8'))
    if training.get('schema_version') != 1 or training.get('model_family') != key:
        raise ValueError('Training payload family/schema differs')
    required={'model.'+EXTENSIONS[key],'imputer.joblib','feature_schema.json','training_oof_scores.npy','numeric_bundle.zip'}
    if not isinstance(training.get('artifact_sha256'),dict) or not required.issubset(training['artifact_sha256']):
        raise ValueError('Training report omits required artifacts')
    for name,digest in training['artifact_sha256'].items():
        if Path(name).name != name or checksum(directory/name) != digest:
            raise ValueError('Training artifact differs: '+name)
    if training['software'] != software(key):raise ValueError('Training/inference software differs')
    x,y,columns = read_inputs(inputs,training=False)
    if columns != training['columns']:raise ValueError('Assessment feature order differs')
    policies = load_policies(policy_path,key,report_path)
    policy_digest = checksum(policy_path)
    tick = time.perf_counter()
    model = load_native(key,directory/('model.'+EXTENSIONS[key]));imputer=joblib.load(directory/'imputer.joblib')
    load_seconds = time.perf_counter()-tick
    with threadpool_limits(limits=1):
        score = predict_native(key,model,imputer,x);validate_scores(score,len(y))
        restored = load_native(key,directory/('model.'+EXTENSIONS[key]))
        restored_imputer = joblib.load(directory/'imputer.joblib')
        delta = float(np.max(np.abs(score-predict_native(key,restored,restored_imputer,x))))
        if delta>1e-12:raise ValueError('Assessment reload changed scores')
        del restored,restored_imputer
        threshold = next(p['threshold'] for n,p in policies.items() if n!='fixed_0_5') if len(policies)>1 else .5
        timing = measure_prediction(key,model,imputer,x,threshold)
    if checksum(policy_path) != policy_digest:raise ValueError('Policies changed during assessment')
    np.save(directory/'development_scores.npy',score,allow_pickle=False)
    rows = [dict(policy=name,threshold=p['threshold'],**metrics(y,score,p['threshold'])) for name,p in policies.items()]
    return dict(schema_version=1,model_family=key,rows=len(y),feature_count=len(columns),columns=columns,
                inputs_sha256=checksum(inputs),training_report_sha256=checksum(report_path),
                frozen_policies_sha256=policy_digest,software=software(key),
                policies={r['policy']:r for r in rows},metrics=rows,
                average_precision=float(average_precision_score(y,score)) if len(np.unique(y))==2 else None,
                timing=timing,load_seconds_including_family_import=load_seconds,
                native_model_bytes=training['native_model_bytes'],
                numeric_bundle_uncompressed_bytes=training['numeric_bundle_uncompressed_bytes'],
                numeric_bundle_zip_bytes=training['numeric_bundle_zip_bytes'],
                reload_max_abs_score_difference=delta,reload_verified=True,
                assessment_refitted_model=False,assessment_retuned_threshold=False,
                score_sha256=checksum(directory/'development_scores.npy'),
                timing_notes='One CPU thread; imputation + native prediction + threshold on already extracted feature rows. Warmups and 200 distinct seeded rows (or all if fewer), seven full-batch repeats; extraction/network/queue excluded. RSS includes process/libraries/data, not model-only serving RAM.')


def run(mode,key,inputs,output,policies=None):
    if key not in FAMILIES:raise ValueError('Unknown model family')
    if mode not in ('train','assess'):raise ValueError('Unknown worker mode')
    if mode=='train' and policies is not None:raise ValueError('Training cannot receive assessment policies')
    if mode=='assess' and policies is None:raise ValueError('Assessment requires frozen policies')
    import psutil
    process = psutil.Process();initial=process.memory_info().rss;peak=[initial];stopped=threading.Event()
    def monitor():
        while not stopped.wait(.01):peak[0]=max(peak[0],process.memory_info().rss)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    try:
        result = train(key,inputs,output) if mode=='train' else assess(key,inputs,output,policies)
    finally:
        peak[0]=max(peak[0],process.memory_info().rss);stopped.set();thread.join(timeout=2)
    result.update(rss_worker_start_mib=initial/1024**2,resident_rss_mib=process.memory_info().rss/1024**2,
                  peak_sampled_rss_mib=peak[0]/1024**2,rss_sample_interval_seconds=.01)
    write_json(Path(output)/('training_report.json' if mode=='train' else 'assessment_report.json'),result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['train','assess'],required=True)
    parser.add_argument('--model',choices=FAMILIES,required=True)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--policies',type=Path)
    args=parser.parse_args()
    result=run(args.mode,args.model,args.inputs,args.output,args.policies)
    print(json.dumps(dict(mode=args.mode,model=args.model,rows=result['rows'],features=result['feature_count'],
                          report='training_report.json' if args.mode=='train' else 'assessment_report.json')),flush=True)
