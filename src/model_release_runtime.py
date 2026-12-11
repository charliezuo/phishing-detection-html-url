"""Load versioned phishing artifacts and apply their saved policies; never fit."""
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path

for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(variable,'1')


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda:source.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def verify_release(directory):
    directory=Path(directory).resolve()
    manifest=json.loads((directory/'release_manifest.json').read_text(encoding='utf-8'))
    for relative,details in manifest['files'].items():
        path=(directory/relative).resolve()
        if not path.is_relative_to(directory):raise ValueError('Release path escapes its directory')
        if path.stat().st_size!=details['bytes'] or sha256(path)!=details['sha256']:
            raise ValueError('Release file checksum differs: '+relative)
    return manifest


class FrozenPhishingModel:
    def __init__(self,directory,model_id='lightgbm/selected',policy_id=None):
        self.directory=Path(directory).resolve()
        manifest=verify_release(self.directory)
        descriptor=manifest['models'][model_id]
        config=json.loads((self.directory/descriptor['config']).read_text(encoding='utf-8'))
        self.model_id=model_id
        self.family=descriptor['family']
        self.columns=config['columns']
        self.policy_id=policy_id or config['default_policy_id']
        policy=next((p for p in config['policies'] if p['policy_id']==self.policy_id),None)
        if policy is None:raise ValueError('Policy does not belong to this model: '+self.policy_id)
        self.threshold=float(policy['threshold'])
        self.max_html_bytes=manifest['max_html_bytes']
        package={'random_forest':'scikit-learn','xgboost':'xgboost','lightgbm':'lightgbm','catboost':'catboost'}[self.family]
        for name in {'numpy','scikit-learn','joblib',package}:
            actual=importlib.metadata.version(name)
            expected=manifest['software'][name]
            if actual!=expected:raise RuntimeError(f'{name} version {actual} differs from saved {expected}; use runtime_requirements.txt')
        path=self.directory/descriptor['native_model']
        import joblib
        self.imputer=joblib.load(self.directory/descriptor['preprocessor'])
        if self.family=='xgboost':
            import xgboost as xgb
            self.model=xgb.Booster(params={'nthread':1,'device':'cpu'})
            self.model.load_model(path)
        elif self.family=='lightgbm':
            import lightgbm as lgb
            self.model=lgb.Booster(model_file=str(path),params={'num_threads':1})
        elif self.family=='catboost':
            from catboost import CatBoostClassifier
            self.model=CatBoostClassifier(thread_count=1)
            self.model.load_model(str(path))
        else:self.model=joblib.load(path)
        feature_path=self.directory/'runtime/features.py'
        spec=importlib.util.spec_from_file_location('_frozen_phishing_features_'+sha256(feature_path)[:12],feature_path)
        self.extractor=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.extractor)
        if list(self.extractor.FEATURES)!=self.columns:raise ValueError('Feature order differs from saved model')

    def predict_features(self,values):
        import numpy as np
        from threadpoolctl import threadpool_limits
        raw=np.asarray(values,dtype=float)
        if raw.ndim==1:raw=raw.reshape(1,-1)
        if raw.ndim!=2 or raw.shape[1]!=len(self.columns):raise ValueError('Expected ordered 35-column numeric feature rows')
        if np.isinf(raw).any():raise ValueError('Infinite feature values are invalid')
        with threadpool_limits(limits=1):
            prepared=self.imputer.transform(raw)
            if self.family=='xgboost':score=self.model.inplace_predict(prepared)
            elif self.family=='lightgbm':score=self.model.predict(prepared,num_threads=1)
            elif self.family=='catboost':score=self.model.predict_proba(prepared,thread_count=1)[:,1]
            else:score=self.model.predict_proba(prepared)[:,1]
        return score,score>=self.threshold

    def predict_page(self,url,html):
        # Static string processing only: never fetch the URL or execute HTML/JS.
        measured={**self.extractor.url_features(url),
                  **self.extractor.html_features(html,url,max_html_bytes=self.max_html_bytes)}
        score,predicted=self.predict_features([measured[c] for c in self.columns])
        return dict(model_id=self.model_id,policy_id=self.policy_id,score=float(score[0]),
                    is_phishing=bool(predicted[0]),threshold=self.threshold,score_is_calibrated_probability=False,
                    html_truncated=bool(measured['html_truncated']),html_missing=bool(measured['html_missing']))


def load_model(directory,model_id='lightgbm/selected',policy_id=None):
    return FrozenPhishingModel(directory,model_id,policy_id)
