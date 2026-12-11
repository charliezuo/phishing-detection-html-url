"""Static CPU inference for the separately versioned, experimental reputation model."""
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path

from domain_reputation import checksum


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name+'_'+checksum(path)[:12], path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class ReputationPhishingModel:
    """Load a trusted local bundle. Joblib artifacts must not come from strangers."""
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.manifest = json.loads((self.directory/'manifest.json').read_text(encoding='utf-8'))
        if self.manifest['schema_version'] != 1:
            raise ValueError('Unsupported reputation model schema')
        required={'model.txt','imputer.joblib','runtime/features.py','runtime/domain_reputation.py',
                  'runtime/reputation_runtime.py','reputation/ranks.sqlite','reputation/snapshot_manifest.json',
                  'experiment_plan.json','frozen_policies.json','runtime_requirements.txt'}
        if not required.issubset(self.manifest['files']):
            raise ValueError('Model manifest omits required files')
        for relative, expected in self.manifest['files'].items():
            path = (self.directory/relative).resolve()
            if not path.is_relative_to(self.directory) or checksum(path) != expected:
                raise ValueError('Experimental model file differs: '+relative)
        for filename,field in [('experiment_plan.json','plan_sha256'),('frozen_policies.json','policy_sha256')]:
            if checksum(self.directory/filename)!=self.manifest[field]:
                raise ValueError('Frozen experiment provenance differs')
        threshold=float(self.manifest['threshold'])
        cap=self.manifest['max_html_bytes']
        if not math.isfinite(threshold) or not 0<=threshold<=1:
            raise ValueError('Invalid decision threshold')
        if isinstance(cap,bool) or not isinstance(cap,int) or not 1<=cap<=16*1024**2:
            raise ValueError('Invalid static HTML parsing cap')
        for package, expected in self.manifest['software'].items():
            if importlib.metadata.version(package) != expected:
                raise RuntimeError('Use the saved runtime_requirements.txt: '+package)
        self.extractor = _module(self.directory/'runtime/features.py', '_reputation_base_features')
        reputation = _module(self.directory/'runtime/domain_reputation.py', '_reputation_lookup')
        self.lookup = reputation.DomainReputation.from_snapshot(self.directory/'reputation')
        self.columns = self.manifest['columns']
        if self.columns != self.extractor.FEATURES+reputation.REPUTATION_FEATURES:
            raise ValueError('Experimental feature schema differs')
        import joblib
        import lightgbm as lgb
        self.imputer = joblib.load(self.directory/'imputer.joblib')
        self.model = lgb.Booster(model_file=str(self.directory/'model.txt'), params={'num_threads':1})
        self.threshold = threshold
        if self.model.num_feature() != len(self.columns):
            raise ValueError('Experimental model input width differs')

    def predict_features(self, values):
        import numpy as np
        from threadpoolctl import threadpool_limits
        raw = np.asarray(values, dtype=float)
        if raw.ndim == 1: raw = raw.reshape(1, -1)
        if raw.ndim != 2 or raw.shape[1] != len(self.columns) or np.isinf(raw).any():
            raise ValueError('Expected finite or missing ordered 42-column feature rows')
        with threadpool_limits(limits=1):
            scores = self.model.predict(self.imputer.transform(raw), num_threads=1)
        return scores, scores >= self.threshold

    def predict_page(self, url, html):
        # No URL visit, DNS request, reputation API request, HTML rendering or JS execution.
        measured = {**self.extractor.url_features(url),
                    **self.extractor.html_features(html, url, self.manifest['max_html_bytes'])}
        context = self.lookup.describe(url)
        measured.update(context['features'])
        score, decision = self.predict_features([measured[c] for c in self.columns])
        return dict(score=float(score[0]), is_phishing=bool(decision[0]), threshold=self.threshold,
                    score_is_calibrated_probability=False, status=self.manifest['status'],
                    html_truncated=bool(measured['html_truncated']), html_missing=bool(measured['html_missing']),
                    popularity_rank=context['rank'], reputation_match_scope=context['match_scope'],
                    reputation_exclusion_reason=context['exclusion_reason'],
                    reputation_snapshot_date=self.lookup.metadata['date'],
                    reputation_is_security_verdict=False)
