"""Load frozen tabular context bundles and score static strings without networking."""
import hashlib
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path
import sys
import types

EXTENSIONS = dict(random_forest='joblib', xgboost='ubj', lightgbm='txt', catboost='cbm')
PACKAGES = dict(random_forest='scikit-learn', xgboost='xgboost', lightgbm='lightgbm', catboost='catboost')


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda:source.read(1024*1024), b''):digest.update(block)
    return digest.hexdigest()


def _read_manifest(directory):
    path = directory/'manifest.json'
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value,dict) or type(value.get('schema_version')) is not int or value['schema_version'] != 1:
        raise ValueError('Unsupported context model manifest schema')
    family = value.get('model_family')
    if not isinstance(family,str) or family not in EXTENSIONS:raise ValueError('Unknown context model family')
    if value.get('feature_mode') not in ('legacy','normalized','context','subset'):
        raise ValueError('Unknown context feature mode')
    version = value.get('extractor_version')
    if not isinstance(version,str) or not version:raise ValueError('Missing extractor version')
    threshold = value.get('threshold')
    if isinstance(threshold,bool) or not isinstance(threshold,(int,float)) or not math.isfinite(threshold) or not 0<=threshold<=1:
        raise ValueError('Invalid context decision threshold')
    cap = value.get('max_html_bytes')
    if isinstance(cap,bool) or not isinstance(cap,int) or not 1<=cap<=262144:
        raise ValueError('Invalid context parsing cap; maximum is 262144 UTF-8 bytes')
    columns = value.get('columns')
    if (not isinstance(columns,list) or not columns or any(not isinstance(c,str) or not c for c in columns)
            or len(set(columns))!=len(columns)):
        raise ValueError('Invalid context feature names')
    required = {'model.'+EXTENSIONS[family],'imputer.joblib','runtime/features.py',
                'runtime/domain_reputation.py','runtime/context_features.py','runtime/context_runtime.py',
                'experiment_plan.json','frozen_policies.json','runtime_requirements.txt'}
    files = value.get('files')
    if not isinstance(files,dict) or not required.issubset(files):
        raise ValueError('Context manifest omits required payload files')
    for relative,expected in files.items():
        if not isinstance(relative,str) or not isinstance(expected,str) or len(expected)!=64:
            raise ValueError('Invalid context payload checksum entry')
        item = (directory/relative).resolve()
        if not item.is_relative_to(directory) or not item.is_file() or checksum(item)!=expected:
            raise ValueError('Context bundle file differs: '+relative)
    for filename,field in [('experiment_plan.json','plan_sha256'),('frozen_policies.json','policy_sha256')]:
        if field in value and value[field] != files[filename]:
            raise ValueError('Context frozen provenance differs: '+filename)
    if 'stage' in value or 'policy_name' in value:
        stage=value.get('stage');policy_name=value.get('policy_name')
        if not isinstance(stage,str) or not isinstance(policy_name,str):
            raise ValueError('Missing context stage/policy identifier')
        frozen=json.loads((directory/'frozen_policies.json').read_text(encoding='utf-8'))
        try:expected=frozen['policies'][stage+'/'+family]['policies'][policy_name]['threshold']
        except (KeyError,TypeError) as error:raise ValueError('Context policy is absent from frozen provenance') from error
        if threshold!=expected:raise ValueError('Context threshold differs from its frozen policy')
    versions = value.get('software')
    required_versions = {'numpy','scikit-learn','joblib','threadpoolctl','tldextract','idna',PACKAGES[family]}
    if not isinstance(versions,dict) or not required_versions.issubset(versions):
        raise ValueError('Context manifest omits required software versions')
    for package,expected in versions.items():
        if not isinstance(package,str) or not isinstance(expected,str) or not expected:
            raise ValueError('Invalid context software version entry')
        try:actual = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as error:
            raise RuntimeError('Use the saved runtime_requirements.txt: '+package) from error
        if actual!=expected:raise RuntimeError('Use the saved runtime_requirements.txt: '+package)
    return value


def _isolated_extractor(directory):
    # A real package namespace permits relative imports without replacing the
    # caller's global `features` module or modifying sys.path. Every dependency
    # has already passed manifest checks before execution.
    identity = hashlib.sha256((str(directory)+'\0'+checksum(directory/'manifest.json')).encode()).hexdigest()[:20]
    package_name = '_frozen_context_'+identity
    if package_name+'.context_features' in sys.modules:
        return sys.modules[package_name+'.context_features']
    package = types.ModuleType(package_name)
    package.__path__ = [str(directory/'runtime')]
    package.__package__ = package_name
    sys.modules[package_name] = package
    loaded = []
    try:
        for name in ('features','domain_reputation','context_features'):
            qualified = package_name+'.'+name
            spec = importlib.util.spec_from_file_location(qualified,directory/'runtime'/(name+'.py'))
            module = importlib.util.module_from_spec(spec)
            sys.modules[qualified] = module;loaded.append(qualified)
            setattr(package,name,module)
            spec.loader.exec_module(module)
        return package.context_features
    except Exception:
        for name in loaded:sys.modules.pop(name,None)
        sys.modules.pop(package_name,None)
        raise


class ContextPhishingModel:
    """Inference only. Load trusted local bundles because joblib can execute code."""
    def __init__(self,directory):
        self.directory = Path(directory).resolve()
        self.manifest = _read_manifest(self.directory)
        self.family = self.manifest['model_family']
        self.columns = self.manifest['columns']
        self.feature_mode = self.manifest['feature_mode']
        self.threshold = float(self.manifest['threshold'])
        self.max_html_bytes = self.manifest['max_html_bytes']
        self.extractor = _isolated_extractor(self.directory)
        if self.extractor.FEATURE_VERSION != self.manifest['extractor_version']:
            raise ValueError('Context extractor version differs')
        expected = self.extractor.FEATURES if self.feature_mode in ('context','subset') else self.extractor.legacy.FEATURES
        if self.feature_mode=='subset':expected=[c for c in expected if c in self.columns]
        if self.columns != expected:raise ValueError('Context feature order differs from the frozen extractor')
        import joblib
        self.imputer = joblib.load(self.directory/'imputer.joblib')
        if getattr(self.imputer,'n_features_in_',None) != len(self.columns):
            raise ValueError('Context imputer input width differs')
        path = self.directory/('model.'+EXTENSIONS[self.family])
        if self.family=='xgboost':
            import xgboost as xgb
            self.model = xgb.Booster(params={'nthread':1,'device':'cpu'})
            self.model.load_model(path);width=self.model.num_features()
        elif self.family=='lightgbm':
            import lightgbm as lgb
            self.model = lgb.Booster(model_file=str(path),params={'num_threads':1});width=self.model.num_feature()
        elif self.family=='catboost':
            from catboost import CatBoostClassifier
            self.model=CatBoostClassifier(thread_count=1)
            self.model.load_model(str(path));width=len(self.model.feature_names_)
        else:
            self.model=joblib.load(path);width=getattr(self.model,'n_features_in_',None)
        if width != len(self.columns):raise ValueError('Context model input width differs')
        if self.family in ('random_forest','catboost'):
            if self.model.classes_.tolist() != [0,1]:raise ValueError('Context model class order differs')

    def extract_page(self,url,html):
        measured = self.extractor.extract_page_features(url,html,self.max_html_bytes)
        if self.feature_mode=='legacy':
            for name in self.extractor.NORMALIZED_FEATURES:
                measured[name]=measured['legacy_'+name]
        return measured

    def predict_features(self,values):
        import numpy as np
        from threadpoolctl import threadpool_limits
        raw = np.asarray(values,dtype=float)
        if raw.ndim==1:raw=raw.reshape(1,-1)
        if raw.ndim!=2 or raw.shape[1]!=len(self.columns) or not len(raw) or np.isinf(raw).any():
            raise ValueError('Expected nonempty finite-or-missing ordered context feature rows')
        with threadpool_limits(limits=1):
            prepared = self.imputer.transform(raw)
            if prepared.shape!=raw.shape:raise ValueError('Context preprocessing dropped a feature')
            if self.family=='xgboost':scores=self.model.inplace_predict(prepared)
            elif self.family=='lightgbm':scores=self.model.predict(prepared,num_threads=1)
            elif self.family=='catboost':scores=self.model.predict_proba(prepared,thread_count=1)[:,1]
            else:scores=self.model.predict_proba(prepared)[:,1]
        if scores.shape!=(len(raw),) or not np.isfinite(scores).all() or (scores<0).any() or (scores>1).any():
            raise ValueError('Invalid context model scores')
        return scores,scores>=self.threshold

    def predict_page(self,url,html):
        # Static parsing only: never fetch the URL, request DNS, execute scripts
        # or make a domain-popularity/reputation lookup.
        measured = self.extract_page(url,html)
        score,decision = self.predict_features([measured[c] for c in self.columns])
        return dict(model_family=self.family,feature_mode=self.feature_mode,
                    extractor_version=self.manifest['extractor_version'],score=float(score[0]),
                    is_phishing=bool(decision[0]),threshold=self.threshold,score_is_calibrated_probability=False,
                    status=self.manifest.get('status','experimental_not_deployment_qualified'),
                    html_truncated=bool(measured['html_truncated']),html_missing=bool(measured['html_missing']),
                    html_parse_failed=bool(measured['html_parse_failed']),
                    body_seen=bool(measured['ctx_body_seen']),capture_fraction=float(measured['ctx_capture_fraction']))


def load_model(directory):
    return ContextPhishingModel(directory)
