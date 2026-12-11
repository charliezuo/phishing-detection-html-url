"""Training-chosen operating frontier: use the full zero-to-five-point recall budget."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from precision_core import FAMILIES, LABELS, choose_threshold, decision_metrics
from precision_experiment import digest


def evaluate_recall_budget(root):
    root = Path(root)
    models = root/'artifacts/models/precision_experiment'
    selections = models/'frozen_selections.json'
    frozen = json.loads(selections.read_text(encoding='utf-8'))
    # Compute EVERY threshold before loading ANY assessment scores/labels.
    plans = []
    for key in FAMILIES:
        choice = frozen['choices'][key]
        source = models/'search'/key/'training_oof_scores.npz'
        assert digest(source) == choice['oof_sha256']
        data = np.load(source, allow_pickle=False)
        selected_scores = data['scores'][choice['selected_index']]
        for loss in range(6):
            threshold = choose_threshold(data['y'], selected_scores, choice['baseline_oof_recall']-loss/100)
            plans.append(dict(model_key=key, model=LABELS[key], allowed_loss_pp=loss,
                              oof_policy=threshold, threshold=threshold['threshold'],
                              source_selection_sha256=digest(selections)))
    plan_path = models/'full_budget_thresholds.json'
    plan_path.write_text(json.dumps(dict(plans=plans, safety_margin_pp=0, selection_uses_validation=False), indent=2), encoding='utf-8')
    locked_sha = digest(plan_path)
    reference = json.loads((root/'artifacts/reports/boosting_benchmark.json').read_text(encoding='utf-8'))
    prior = {r['model']: r for r in reference['metrics']}
    y = np.load(root/'data/derived/precision_assessment.npz', allow_pickle=False)['y_val']
    rows = []
    for plan in plans:
        p = np.load(models/'optimized'/plan['model_key']/'validation_scores.npy', allow_pickle=False)
        metrics = decision_metrics(y, p, plan['threshold'])
        old = prior[plan['model']]
        rows.append(dict(model=plan['model'], allowed_loss_pp=plan['allowed_loss_pp'], threshold=plan['threshold'],
                         **metrics, recall_delta_pp=100*(metrics['recall']-old['recall']),
                         precision_delta_pp=100*(metrics['precision']-old['precision']),
                         recall_guard_passed=bool(metrics['recall'] >= old['recall']-plan['allowed_loss_pp']/100-1e-12),
                         within_user_5pp_budget=bool(metrics['recall'] >= old['recall']-.05-1e-12),
                         oof_precision=plan['oof_policy']['precision'], oof_recall=plan['oof_policy']['recall']))
    assert digest(plan_path) == locked_sha
    table = pd.DataFrame(rows)
    best_observed=table[table.within_user_5pp_budget].sort_values(['precision','recall'],ascending=False).groupby('model',sort=False).head(1)
    table.to_csv(root/'artifacts/reports/precision_full_budget_frontier.csv', index=False)
    report = dict(thresholds_selected_from_training_oof_only=True, validation_threshold_sweep=False,
                  threshold_plan_sha256=locked_sha, official_test_split_accessed=False, safety_margin_pp=0,
                  frozen_model_configurations=True, operating_points=rows,
                  best_observed_within_user_budget=best_observed.to_dict('records'),
                  best_observed_is_post_assessment_development_summary=True,
                  interpretation='Predeclared zero-to-five-point training-budget diagnostic on inspected development data. No guarantee of equal recall changes on validation.')
    (root/'artifacts/reports/precision_full_budget_frontier.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return table
