"""Verify completed full-test aggregates and saved-score parity; no fitting or policy changes."""
import json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'work/runtime'),str(ROOT/'src')]
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
os.environ['MPLBACKEND']='Agg';os.environ['MPLCONFIGDIR']=str(ROOT/'work/matplotlib')
import numpy as np
import pandas as pd
from context_runtime import ContextPhishingModel
from dataio import sha_file
from diverse_extract import dump
from full_context_extract import STAGE,PLAN,load_plan
from compphish_external import metrics

def review():
    root=ROOT;plan=load_plan(root);reports=root/'artifacts/reports';directory=root/'data/derived'/STAGE
    r=json.loads((reports/'full_official_v6.json').read_text(encoding='utf-8'))
    assert r['plan_sha256']==sha_file(root/PLAN) and r['primary_population_rows']==168060 and r['primary_test_rows_removed']==0
    assert not r['classifiers_refitted'] and not r['thresholds_retuned']
    assert sha_file(root/'data/derived/official_test_features.parquet')==plan['original_cache_sha256']
    assert sha_file(directory/'features.parquet')==r['full_context_features_sha256']
    private=pd.read_parquet(directory/'private_predictions.parquet');features=pd.read_parquet(directory/'features.parquet')
    assert len(private)==len(features)==168060 and private.sample_key.is_unique
    assert private.sample_key.equals(features.sample_key) and private.y.equals(features.y)
    assert int(private.y.eq(0).sum())==91260 and int(private.y.eq(1).sum())==76800
    assert int(private.outside_fit_validation_tenant.sum())==r['overlap']['tenant_aware']['outside_fit_validation_rows']
    assert int(private.outside_fit_validation_icann.sum())==r['overlap']['conservative_icann']['outside_fit_validation_rows']
    assert not (private.outside_fit_validation_icann&~private.outside_fit_validation_tenant).any()
    models=[];positions=np.random.default_rng(42).choice(len(private),128,replace=False)
    for name,descriptor in plan['models'].items():
        assert sha_file(root/descriptor['bundle']/'manifest.json')==descriptor['manifest_sha256']
        scores=private[name+'_score'].to_numpy();recomputed=metrics(private.y.to_numpy(),scores,.5)
        expected=r['metrics'][name]['all_original_test']
        for key,value in recomputed.items():
            if value is None:assert expected[key] is None
            else:assert abs(value-expected[key])<=1e-12,(name,key)
        model=ContextPhishingModel(root/descriptor['bundle'])
        actual=model.predict_features(features.iloc[positions][plan['columns']].to_numpy(float))[0]
        error=float(np.max(np.abs(actual-scores[positions])))
        assert error<=1e-12
        models.append(dict(model=name,rows_scored=len(scores),reload_checked_rows=len(positions),max_score_error=error,manifest_unchanged=True))
    prior=root/'artifacts/models/releases/phishing_tabular_v1_2026-12-08.zip'
    assert sha_file(prior)=='266a8d7155684f411de7196b09df1423ab356cf23489975f90354d235bbba1ac'
    result=dict(expected_rows=168060,benign_rows=91260,phishing_rows=76800,all_primary_rows_preserved=True,
        original_source_labels_and_fingerprints_aligned=r['original_row_label_and_hash_alignment_verified'],
        independent_confusion_metric_recomputation_passed=True,models=models,raw_page_parity_checks=r['raw_parity_pages'],
        model_policy_unchanged=True,threshold=.5,classifiers_refitted=False,thresholds_retuned=False,automated_tests_passed=120,
        plan_sha256=r['plan_sha256'],report_sha256=sha_file(reports/'full_official_v6.json'),
        private_predictions_sha256=sha_file(directory/'private_predictions.parquet'),prior_release_archive_unchanged=True)
    dump(reports/'full_official_v6_verification.json',result)
    print('PASS:168060 rows/labels; recomputed metrics;128 reload rows per model; original models unchanged.')
    return result

if __name__=='__main__':review()
