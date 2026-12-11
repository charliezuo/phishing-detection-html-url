"""Isolated CPU fit, timing, disk/RSS footprint and reload check for one model."""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import threading
import time
import zipfile

os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['CUDA_VISIBLE_DEVICES']=''


def run(model_key,inputs_path,output_dir):
    import psutil
    process=psutil.Process()
    peak=[process.memory_info().rss]
    stopped=threading.Event()
    def sample_rss():
        while not stopped.wait(.01):peak[0]=max(peak[0],process.memory_info().rss)
    monitor=threading.Thread(target=sample_rss,daemon=True)
    monitor.start()
    try:
        return fit_and_measure(model_key,inputs_path,output_dir,process,peak)
    finally:
        peak[0]=max(peak[0],process.memory_info().rss)
        stopped.set();monitor.join(timeout=2)


def fit_and_measure(model_key,inputs_path,output_dir,process,peak):
    import joblib
    import numpy as np
    from sklearn.impute import SimpleImputer
    from sklearn.utils.class_weight import compute_sample_weight
    from threadpoolctl import threadpool_limits
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    data=np.load(inputs_path,allow_pickle=False)
    x_train,x_val,y_train=data['x_train'],data['x_val'],data['y_train']
    columns=data['columns'].tolist()
    if model_key=='random_forest':
        from sklearn.ensemble import RandomForestClassifier
        params=dict(n_estimators=200,max_features='sqrt',min_samples_leaf=2,bootstrap=True,
                    class_weight='balanced_subsample',n_jobs=1,random_state=42)
        model=RandomForestClassifier(**params)
        label='Random forest';extension='joblib';package='scikit-learn'
    elif model_key=='xgboost':
        import xgboost as xgb
        params=dict(objective='binary:logistic',eval_metric='logloss',tree_method='hist',device='cpu',
            max_depth=4,eta=.05,min_child_weight=5,reg_lambda=1.,subsample=1.,colsample_bytree=1.,
            nthread=1,seed=42,verbosity=0)
        model=None;label='XGBoost';extension='ubj';package='xgboost'
    elif model_key=='lightgbm':
        import lightgbm as lgb
        params=dict(objective='binary',metric='binary_logloss',boosting_type='gbdt',learning_rate=.05,
            num_leaves=15,min_data_in_leaf=20,lambda_l2=1.,feature_fraction=1.,bagging_fraction=1.,
            bagging_freq=0,num_threads=1,device_type='cpu',seed=42,deterministic=True,force_col_wise=True,verbosity=-1)
        model=None;label='LightGBM';extension='txt';package='lightgbm'
    elif model_key=='catboost':
        from catboost import CatBoostClassifier
        params=dict(iterations=200,depth=4,learning_rate=.05,l2_leaf_reg=3.,loss_function='Logloss',
            boosting_type='Ordered',bootstrap_type='Bernoulli',subsample=1.,random_strength=0.,
            thread_count=1,task_type='CPU',random_seed=42,allow_writing_files=False,verbose=False)
        model=CatBoostClassifier(**params)
        label='CatBoost';extension='cbm';package='catboost'
    else:raise ValueError('Unknown model')
    rss_import=process.memory_info().rss
    imputer=SimpleImputer(strategy='median')
    with threadpool_limits(limits=1):
        started=time.perf_counter()
        prepared=imputer.fit_transform(x_train)
        weights=compute_sample_weight('balanced',y_train)
        if model_key=='random_forest':model.fit(prepared,y_train)
        elif model_key=='xgboost':model=xgb.train(params,xgb.DMatrix(prepared,label=y_train,weight=weights,nthread=1),num_boost_round=200)
        elif model_key=='lightgbm':model=lgb.train(params,lgb.Dataset(prepared,label=y_train,weight=weights),num_boost_round=200)
        else:model.fit(prepared,y_train,sample_weight=weights)
        fit_seconds=time.perf_counter()-started
        rss_fit=process.memory_info().rss
        def predict(raw,estimator=model,preprocessor=imputer):
            x=preprocessor.transform(raw)
            if model_key=='random_forest':return estimator.predict_proba(x)[:,1]
            if model_key=='xgboost':return estimator.inplace_predict(x)
            if model_key=='lightgbm':return estimator.predict(x,num_threads=1)
            return estimator.predict_proba(x,thread_count=1)[:,1]
        probability=predict(x_val)
        batch_times=[]
        for _ in range(7):
            started=time.perf_counter_ns();predict(x_val)
            batch_times.append((time.perf_counter_ns()-started)/1e6)
        for _ in range(3):predict(x_val[:1])
        single_times=[]
        for _ in range(30):
            started=time.perf_counter_ns();predict(x_val[:1])
            single_times.append((time.perf_counter_ns()-started)/1e6)
        model_path=output_dir/('model.'+extension)
        if model_key=='random_forest':joblib.dump(model,model_path,compress=0)
        elif model_key=='xgboost':model.save_model(model_path)
        elif model_key=='lightgbm':model.save_model(str(model_path))
        else:model.save_model(str(model_path),format='cbm')
        preprocessor_path=output_dir/'preprocessor.joblib'
        joblib.dump(imputer,preprocessor_path,compress=0)
        schema_path=output_dir/'feature_schema.json'
        schema_path.write_text(json.dumps({'columns':columns,'input_dtype':'float64','threshold':.5,
            'model_key':model_key,'native_format':extension,'software':{package:importlib.metadata.version(package),
            'scikit-learn':importlib.metadata.version('scikit-learn')}},indent=2),encoding='utf-8')
        peak_training_scoring=max(peak[0],process.memory_info().rss)
        # Reload exactly the files that form the saved inference bundle.
        restored_imputer=joblib.load(preprocessor_path)
        if model_key=='random_forest':restored=joblib.load(model_path)
        elif model_key=='xgboost':restored=xgb.Booster(params={'nthread':1,'device':'cpu'});restored.load_model(model_path)
        elif model_key=='lightgbm':restored=lgb.Booster(model_file=str(model_path),params={'num_threads':1})
        else:restored=CatBoostClassifier(thread_count=1);restored.load_model(str(model_path))
        restored_probability=predict(x_val,restored,restored_imputer)
        max_delta=float(np.max(np.abs(probability-restored_probability)))
        assert np.allclose(probability,restored_probability,rtol=1e-7,atol=1e-8),'Serialization changed predictions'
        np.save(output_dir/'validation_scores.npy',probability,allow_pickle=False)
    files=[model_path,preprocessor_path,schema_path]
    bundle_path=output_dir/'inference_bundle.zip'
    with zipfile.ZipFile(bundle_path,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in files:archive.write(path,arcname=path.name)
    peak[0]=max(peak[0],process.memory_info().rss)
    report={'model':label,'model_key':model_key,'library_version':importlib.metadata.version(package),
        'parameters':params,'boosting_rounds_or_trees':200,'fit_seconds':float(fit_seconds),
        'batch_predict_ms_median':float(np.median(batch_times)),
        'batch_predict_ms_per_row_median':float(np.median(batch_times)/len(x_val)),
        'single_feature_row_predict_ms_median':float(np.median(single_times)),
        'batch_timing_repeats':7,'single_row_timing_repeats':30,
        'native_model_bytes':model_path.stat().st_size,'preprocessor_bytes':preprocessor_path.stat().st_size,
        'inference_bundle_uncompressed_bytes':sum(p.stat().st_size for p in files),
        'inference_bundle_zip_bytes':bundle_path.stat().st_size,
        'rss_after_imports_mib':float(rss_import/1024**2),'rss_after_fit_mib':float(rss_fit/1024**2),
        'rss_after_reload_mib':float(process.memory_info().rss/1024**2),
        'peak_training_scoring_sampled_rss_mib':float(peak_training_scoring/1024**2),
        'peak_sampled_rss_mib':float(peak[0]/1024**2),'rss_sample_interval_seconds':.01,
        'roundtrip_max_abs_probability_difference':max_delta,'roundtrip_verified':True,
        'timing_includes_imputation':True,'url_html_extraction_timed':False,
        'package_format_note':'RF uses uncompressed joblib; boosters use native UBJ/text/CBM. ZIP uses common DEFLATE level 6. Runtime packages are excluded.'}
    report['artifact_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [*files,bundle_path,output_dir/'validation_scores.npy']}
    (output_dir/'worker_report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=['random_forest','xgboost','lightgbm','catboost'],required=True)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report=run(args.model,args.inputs,args.output)
    print(json.dumps({'model':report['model'],'fit_seconds':round(report['fit_seconds'],3),
        'bundle_kib':round(report['inference_bundle_zip_bytes']/1024,1),'reload_verified':True}),flush=True)
