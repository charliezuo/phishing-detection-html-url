"""Freeze previously selected versions and controls before viewing official test content."""
import importlib.metadata
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from dataio import DATASET, REVISION, sha_file


def freeze(root=ROOT):
    root = Path(root)
    target = root/'artifacts/reports/heldout_test_plan.json'
    if target.exists():
        print('Retained existing frozen plan:', sha_file(target))
        return target
    source = root/'artifacts/reports/precision_full_budget_frontier.json'
    frontier = json.loads(source.read_text(encoding='utf-8'))
    precision = json.loads((root/'artifacts/reports/precision_experiment.json').read_text(encoding='utf-8'))
    inventory = json.loads((root/'work/official_test_file_inventory.json').read_text(encoding='utf-8'))
    assert len(inventory) == 21
    artifacts = {}
    policies = []
    families = ['random_forest', 'xgboost', 'lightgbm', 'catboost']
    labels = dict(random_forest='Random forest', xgboost='XGBoost', lightgbm='LightGBM', catboost='CatBoost')
    for family in families:
        for variant in (['original'] if family == 'random_forest' else ['original', 'selected']):
            directory = root/('artifacts/models/boosting_benchmark' if variant == 'original' else 'artifacts/models/precision_experiment/optimized')/family
            model = next(directory.glob('model.*'))
            paths = dict(native_model=model, preprocessor=directory/'preprocessor.joblib',
                         schema=directory/'feature_schema.json', bundle=directory/'inference_bundle.zip')
            model_id = family+'/'+variant
            artifacts[model_id] = dict(family=family, variant=variant,
                **{k:p.relative_to(root).as_posix() for k,p in paths.items()},
                sha256={p.relative_to(root).as_posix():sha_file(p) for p in paths.values()})
            if variant == 'original':
                policies.append(dict(policy_id=family+'_original', model_id=model_id, model=labels[family],
                                     variant='original', threshold=.5, primary=True))
            else:
                choice = next(r for r in frontier['best_observed_within_user_budget'] if r['model'] == labels[family])
                policies.append(dict(policy_id=family+'_precision', model_id=model_id, model=labels[family],
                                     variant='precision_selected', threshold=choice['threshold'], primary=True,
                                     development_precision=choice['precision'], development_recall=choice['recall']))
                safer = precision['choices'][family]['selected_policies']['5']
                policies.append(dict(policy_id=family+'_safer', model_id=model_id, model=labels[family],
                                     variant='safer_diagnostic', threshold=safer['threshold'], primary=False))
                if family == 'catboost':
                    policies.append(dict(policy_id='catboost_selected_at_0_5', model_id=model_id, model=labels[family],
                                         variant='selected_model_control', threshold=.5, primary=False))
    plan = dict(protocol=1, created_utc=datetime.now(timezone.utc).isoformat(), dataset=DATASET, revision=REVISION,
                test_files=inventory, scope='Full official test split, every source row; no deduplication or filtering in primary metrics.',
                download_budget_bytes=10*1024**3, max_html_bytes=262144, model_artifacts=artifacts, policies=policies,
                feature_extractor_sha256=sha_file(root/'src/features.py'),
                development_selection_report_sha256=sha_file(source),
                development_feature_table_sha256=sha_file(root/'data/derived/pilot_features.parquet'),
                software={p:importlib.metadata.version(p) for p in ('numpy','pandas','scikit-learn','xgboost','lightgbm','catboost','pyarrow','tldextract')},
                selection='Previously reported best development point per family within user five-point limit; frozen before test content access.',
                test_retuning_permitted=False, retraining_permitted=False, maximum_recall_loss_pp=5,
                recall_guard='Compare each precision policy with its original model on the SAME official test rows.',
                novelty_audit='Also report test rows in connected identity groups not linked to any of the 5,000 development pilot rows.',
                uncertainty='1000 connected-group bootstrap repetitions on primary full-split metrics; descriptive dependence-aware intervals.',
                source_code_sha256={p:sha_file(root/'src'/p) for p in ('heldout_data.py','heldout_worker.py','precision_core.py')})
    target.write_text(json.dumps(plan, indent=2), encoding='utf-8')
    print('Frozen plan SHA-256:', sha_file(target))
    print('Full compressed bytes:',sum(r['size'] for r in inventory),'policies:',len(policies))
    return target


if __name__ == '__main__':
    freeze()
