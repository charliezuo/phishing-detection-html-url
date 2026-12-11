"""Native, single-threaded CPU helpers for the precision experiment."""
import json
import time
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, precision_recall_curve
from sklearn.utils.class_weight import compute_sample_weight

FAMILIES = ['xgboost', 'lightgbm', 'catboost']
LABELS = {'xgboost': 'XGBoost', 'lightgbm': 'LightGBM', 'catboost': 'CatBoost', 'random_forest': 'Random forest'}


def candidates():
    # A bounded engineering search, fixed before accessing assessment outcomes.
    return [
        dict(name='reference', rounds=200, depth=4, l2=None, weighted=True),
        dict(name='compact', rounds=100, depth=3, l2=3., weighted=True),
        dict(name='regularized', rounds=300, depth=4, l2=10., weighted=True),
        dict(name='unweighted', rounds=200, depth=4, l2=None, weighted=False),
        dict(name='deeper_regularized', rounds=250, depth=6, l2=10., weighted=True),
        dict(name='shallow_longer', rounds=400, depth=3, l2=5., weighted=True),
    ]


def fit_native(key, config, x, y):
    imputer = SimpleImputer(strategy='median')
    prepared = imputer.fit_transform(x)
    weights = compute_sample_weight('balanced', y) if config['weighted'] else None
    depth, rounds = config['depth'], config['rounds']
    l2 = config['l2'] if config['l2'] is not None else (3. if key == 'catboost' else 1.)
    if key == 'xgboost':
        import xgboost as xgb
        params = dict(objective='binary:logistic', eval_metric='logloss', tree_method='hist', device='cpu',
                      max_depth=depth, eta=.05, min_child_weight=5, reg_lambda=l2, subsample=1.,
                      colsample_bytree=1., nthread=1, seed=42, verbosity=0)
        model = xgb.train(params, xgb.DMatrix(prepared, label=y, weight=weights, nthread=1), num_boost_round=rounds)
    elif key == 'lightgbm':
        import lightgbm as lgb
        params = dict(objective='binary', metric='binary_logloss', boosting_type='gbdt', learning_rate=.05,
                      num_leaves=2**depth-1, min_data_in_leaf=20, lambda_l2=l2, feature_fraction=1.,
                      bagging_fraction=1., bagging_freq=0, num_threads=1, device_type='cpu', seed=42,
                      deterministic=True, force_col_wise=True, verbosity=-1)
        model = lgb.train(params, lgb.Dataset(prepared, label=y, weight=weights), num_boost_round=rounds)
    elif key == 'catboost':
        from catboost import CatBoostClassifier
        params = dict(iterations=rounds, depth=depth, learning_rate=.05, l2_leaf_reg=l2, loss_function='Logloss',
                      boosting_type='Ordered', bootstrap_type='Bernoulli', subsample=1., random_strength=0.,
                      thread_count=1, task_type='CPU', random_seed=42, allow_writing_files=False, verbose=False)
        model = CatBoostClassifier(**params)
        model.fit(prepared, y, sample_weight=weights)
    else:
        raise ValueError(key)
    return model, imputer, params


def predict_native(key, model, imputer, raw):
    x = imputer.transform(raw)
    if key == 'xgboost':
        return model.inplace_predict(x)
    if key == 'lightgbm':
        return model.predict(x, num_threads=1)
    if key == 'catboost':
        return model.predict_proba(x, thread_count=1)[:, 1]
    return model.predict_proba(x)[:, 1]


def save_native(key, model, directory):
    extension = {'xgboost': 'ubj', 'lightgbm': 'txt', 'catboost': 'cbm'}[key]
    path = Path(directory)/('model.'+extension)
    model.save_model(str(path))
    return path


def load_native(key, path):
    if key == 'xgboost':
        import xgboost as xgb
        model = xgb.Booster(params={'nthread': 1, 'device': 'cpu'})
        model.load_model(path)
    elif key == 'lightgbm':
        import lightgbm as lgb
        model = lgb.Booster(model_file=str(path), params={'num_threads': 1})
    elif key == 'catboost':
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(thread_count=1)
        model.load_model(str(path))
    else:
        import joblib
        model = joblib.load(path)
    return model


def decision_metrics(y, score, threshold):
    tn, fp, fn, tp = confusion_matrix(y, score >= threshold, labels=[0, 1]).ravel()
    return dict(precision=float(tp/(tp+fp)) if tp+fp else 0., recall=float(tp/(tp+fn)),
                accuracy=float((tp+tn)/len(y)), f1=float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.,
                false_positive_rate=float(fp/(fp+tn)), tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn))


def wilson_lower(precision, count, z=1.96):
    return (precision+z*z/(2*count)-z*np.sqrt(precision*(1-precision)/count+z*z/(4*count*count)))/(1+z*z/count)


def choose_threshold(y, score, recall_floor):
    """Use OOF labels only; handle tied scores with >=, never truncate a PR array blindly."""
    precision, recall, thresholds = precision_recall_curve(y, score)
    counts = np.searchsorted(np.sort(score), thresholds, side='left')
    counts = len(score)-counts
    valid = np.flatnonzero(recall[:-1] >= recall_floor-1e-12)
    if not len(valid):
        raise ValueError('No threshold meets the recall requirement')
    lower = wilson_lower(precision[:-1], counts)
    # Maximize a precision lower bound, then precision, then recall; deterministic.
    index = max(valid, key=lambda i: (lower[i], precision[i], recall[i], -thresholds[i]))
    threshold = float(thresholds[index])
    result = decision_metrics(y, score, threshold)
    result.update(threshold=threshold, required_oof_recall=float(recall_floor),
                  precision_wilson_lower=float(lower[index]))
    return result


def measure_prediction(key, model, imputer, x, threshold):
    # Same fresh-process harness for reference and optimized models. Includes decisions.
    def predict(raw):
        score = predict_native(key, model, imputer, raw)
        return score, score >= threshold
    for _ in range(10):
        predict(x[:1])
    order = np.random.default_rng(42).permutation(len(x))[:200]
    single = []
    for i in order:
        raw = x[i:i+1]
        start = time.perf_counter_ns()
        predict(raw)
        single.append((time.perf_counter_ns()-start)/1e6)
    batch = []
    for _ in range(7):
        start = time.perf_counter_ns()
        predict(x)
        batch.append((time.perf_counter_ns()-start)/1e6)
    return dict(single_feature_row_ms_p50=float(np.median(single)),
                single_feature_row_ms_p95=float(np.percentile(single, 95)),
                batch_ms_median=float(np.median(batch)), batch_ms_per_row=float(np.median(batch)/len(x)),
                single_repeats=len(single), batch_repeats=7, timing_includes_imputation_and_threshold=True,
                extraction_network_queue_excluded=True)
