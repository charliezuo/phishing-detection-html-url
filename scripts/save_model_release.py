"""Save exact evaluated native weights, preprocessing and policies as a private release."""
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from model_release_runtime import sha256,verify_release,load_model


def save_release(release_id='phishing_tabular_v1_2026-12-08'):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]+',release_id):raise ValueError('Invalid release ID')
    root=ROOT
    base=root/'artifacts/models/releases'
    base.mkdir(parents=True,exist_ok=True)
    destination=base/release_id
    if destination.exists():
        manifest=verify_release(destination)
        if manifest['release_id']!=release_id:raise ValueError('Existing release ID differs')
        print('Existing release verified and retained:',destination)
        return destination
    plan_path=root/'artifacts/reports/heldout_test_plan.json'
    result_path=root/'artifacts/reports/heldout_test_results.json'
    plan=json.loads(plan_path.read_text(encoding='utf-8'))
    result=json.loads(result_path.read_text(encoding='utf-8'))
    assert sha256(plan_path)==result['frozen_plan_sha256']
    assert sha256(root/'src/features.py')==plan['feature_extractor_sha256']
    staging=base/(release_id+'__building_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    staging.mkdir()
    models={}
    primary={p['model_id']:p for p in plan['policies'] if p['primary']}
    for model_id,descriptor in plan['model_artifacts'].items():
        for relative,expected in descriptor['sha256'].items():
            assert sha256(root/relative)==expected,'Evaluated source artifact changed: '+relative
        directory=staging/'models'/model_id
        directory.mkdir(parents=True)
        native=directory/Path(descriptor['native_model']).name
        preprocessor=directory/'preprocessor.joblib'
        shutil.copyfile(root/descriptor['native_model'],native)
        shutil.copyfile(root/descriptor['preprocessor'],preprocessor)
        shutil.copyfile(root/descriptor['schema'],directory/'training_schema.json')
        original=json.loads((root/descriptor['schema']).read_text(encoding='utf-8'))
        policies=[p for p in plan['policies'] if p['model_id']==model_id]
        chosen=primary[model_id]
        config=dict(model_id=model_id,family=descriptor['family'],columns=original['columns'],
                    default_policy_id=chosen['policy_id'],threshold=chosen['threshold'],policies=policies,
                    original_schema_sha256=descriptor['sha256'][descriptor['schema']],
                    threshold_source='Frozen official-test plan; not the older training-schema default')
        (directory/'feature_schema.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
        models[model_id]=dict(family=descriptor['family'],native_model=native.relative_to(staging).as_posix(),
                             preprocessor=preprocessor.relative_to(staging).as_posix(),
                             config=(directory/'feature_schema.json').relative_to(staging).as_posix(),
                             source_sha256=descriptor['sha256'],default_policy_id=chosen['policy_id'])
    runtime=staging/'runtime'
    runtime.mkdir()
    for name in ('features.py','model_release_runtime.py'):shutil.copyfile(root/'src'/name,runtime/name)
    reports=staging/'reports'
    reports.mkdir()
    for name in ('heldout_test_plan.json','heldout_test_results.json','heldout_test_validation.json',
                 'heldout_test_metrics.csv','heldout_test_latency_footprint.csv','boosting_benchmark.json',
                 'precision_experiment.json','precision_full_budget_frontier.json'):
        shutil.copyfile(root/'artifacts/reports'/name,reports/name)
    packages=['numpy','scipy','pandas','scikit-learn','joblib','threadpoolctl','tldextract',
              'xgboost','lightgbm','catboost','six','plotly','graphviz']
    versions={p:importlib.metadata.version(p) for p in packages}
    (staging/'runtime_requirements.txt').write_text('\n'.join(f'{p}=={v}' for p,v in versions.items())+'\n',encoding='utf-8')
    primary_metrics=[r for r in result['metrics'] if r['subset']=='full_official_test' and r['primary']]
    manifest=dict(release_id=release_id,created_utc=datetime.now(timezone.utc).isoformat(),
                  purpose='Exact frozen-model snapshot for later inference/comparison; no training or retuning',
                  preferred_candidate='lightgbm/selected',model_versions=7,frozen_policies=plan['policies'],models=models,
                  max_html_bytes=plan['max_html_bytes'],feature_extractor_sha256=plan['feature_extractor_sha256'],
                  heldout_plan_sha256=sha256(plan_path),python_version=platform.python_version(),software=versions,
                  full_official_test_rows=168060,full_test_primary_metrics=primary_metrics,
                  note='XGBoost precision policy is retained for comparison; it failed the test five-point recall-loss guard.')
    readme='''# Saved phishing model release

This snapshot preserves all seven evaluated model variants and all eleven frozen threshold policies. `lightgbm/selected` is the preferred candidate from the recorded test; every original control and the XGBoost version that failed the recall guard is retained for comparison.

Each model has native weights, its fitted imputer, original `training_schema.json`, and an explicit `feature_schema.json` containing the exact official-test policy. The original schema can contain an earlier conservative threshold; inference uses the release feature schema, never that old default.

The saved runtime extracts the same ordered 35 URL/HTML features with a 256 KiB HTML parsing cap. It never visits a URL or executes HTML/JavaScript. Scores are not calibrated deployment probabilities. Reports include full-test results, identity-overlap/novelty analysis, guard status and timing scope. The official test is now inspected; subsequent tuning needs independent assessment.

Install the pinned runtime into an isolated environment (Python version is recorded in the manifest):

```powershell
python -m pip install -r runtime_requirements.txt
```

Load from this release directory, without the original project source:

```python
from pathlib import Path
import sys
release = Path.cwd()  # the extracted directory containing release_manifest.json
sys.path.insert(0, str(release / "runtime"))
from model_release_runtime import load_model, verify_release
verify_release(release)
detector = load_model(release, "lightgbm/selected")
answer = detector.predict_page("https://example.org/login", "<html><form><input type=password></form></html>")
print(answer)
# Select a preserved alternative explicitly with policy_id="lightgbm_safer".
```

Native models, imputers and runtime are checked against the manifest when loaded. `SHA256SUMS.txt` also covers the manifest. An external SHA-256 sidecar accompanies the ZIP. This is a private local artifact snapshot; no raw dataset, row-level features/predictions, credentials or runtime installation are included. Existing model folders are retained.

Dataset attribution: PhreshPhish, https://huggingface.co/datasets/phreshphish/phreshphish, pinned revision in reports/heldout_test_plan.json; CC BY 4.0, anti-phishing research use. Features/classifiers are the project's custom pilot-trained models, not a reproduction of the paper's full training protocol.
'''
    (staging/'README.md').write_text(readme,encoding='utf-8')
    def write_manifest():
        manifest['files']={p.relative_to(staging).as_posix():dict(bytes=p.stat().st_size,sha256=sha256(p))
                           for p in sorted(staging.rglob('*')) if p.is_file() and p.name not in ('release_manifest.json','SHA256SUMS.txt')}
        (staging/'release_manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding='utf-8')
    write_manifest()
    # Restore the copied artifacts using ONLY the self-contained saved runtime.
    import numpy as np
    import pandas as pd
    spec=importlib.util.spec_from_file_location('_restored_release_runtime',runtime/'model_release_runtime.py')
    restored_runtime=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(restored_runtime)
    frame=pd.read_parquet(root/'data/derived/official_test_features.parquet')
    indices=np.random.default_rng(42).choice(len(frame),256,replace=False)
    parity=[]
    for model_id in models:
        detector=restored_runtime.load_model(staging,model_id)
        score,predicted=detector.predict_features(frame.iloc[indices][detector.columns].to_numpy(dtype=float))
        expected=np.load(root/result['score_sources'][model_id],allow_pickle=False)[indices]
        assert np.allclose(score,expected,rtol=1e-12,atol=1e-12),'Restored probabilities differ'
        assert np.array_equal(predicted,expected>=primary[model_id]['threshold']),'Restored decisions differ'
        parity.append(dict(model_id=model_id,rows=256,threshold=detector.threshold,
                           max_abs_probability_difference=float(np.max(np.abs(score-expected))),decisions_identical=True))
        print('Verified restored model:',model_id,flush=True)
    # Verify extraction+inference too, without retaining or displaying the source page.
    import pyarrow.parquet as pq
    source=next(pq.ParquetFile(root/'data/raw/official_test/test-000.parquet').iter_batches(batch_size=1,columns=['url','html'])).to_pylist()[0]
    detector=restored_runtime.load_model(staging,'lightgbm/selected')
    page_result=detector.predict_page(source['url'],source['html'])
    reference=np.load(root/result['score_sources']['lightgbm/selected'],allow_pickle=False)[0]
    assert np.isclose(page_result['score'],reference,rtol=1e-12,atol=1e-12)
    validation=dict(restored_models=parity,raw_page_extraction_and_inference_parity=True,
                    runtime_loaded_from_release_snapshot=True,models_refitted=False,thresholds_retuned=False)
    (staging/'restore_validation.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
    write_manifest()
    restored_runtime.verify_release(staging)
    sums='\n'.join(f'{sha256(p)}  {p.relative_to(staging).as_posix()}' for p in sorted(staging.rglob('*')) if p.is_file() and p.name!='SHA256SUMS.txt')+'\n'
    (staging/'SHA256SUMS.txt').write_text(sums,encoding='utf-8')
    # Both directory paths are explicitly checked before the same-workspace rename.
    assert staging.resolve().parent==base.resolve() and destination.resolve().parent==base.resolve()
    assert not destination.exists()
    staging.rename(destination)
    archive_path=base/(release_id+'.zip')
    with zipfile.ZipFile(archive_path,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in sorted(destination.rglob('*')):
            if path.is_file():archive.write(path,release_id+'/'+path.relative_to(destination).as_posix())
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        for member in archive.namelist():
            relative=Path(member).relative_to(release_id)
            assert hashlib.sha256(archive.read(member)).hexdigest()==sha256(destination/relative)
    archive_sha=sha256(archive_path)
    (base/(archive_path.name+'.sha256')).write_text(archive_sha+'  '+archive_path.name+'\n',encoding='utf-8')
    registry=dict(release_id=release_id,directory=destination.relative_to(root).as_posix(),
                  archive=archive_path.relative_to(root).as_posix(),archive_bytes=archive_path.stat().st_size,
                  archive_sha256=archive_sha,manifest_sha256=sha256(destination/'release_manifest.json'),
                  model_versions=7,frozen_threshold_policies=11,preferred_candidate='lightgbm/selected',
                  all_restore_checks_passed=True,private_local_snapshot=True)
    (base/'LATEST_RELEASE.json').write_text(json.dumps(registry,indent=2),encoding='utf-8')
    (root/'artifacts/reports/model_release_registry.json').write_text(json.dumps(registry,indent=2),encoding='utf-8')
    print(json.dumps(registry,indent=2),flush=True)
    return destination


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release-id',default='phishing_tabular_v1_2026-12-08')
    args=parser.parse_args()
    save_release(args.release_id)
