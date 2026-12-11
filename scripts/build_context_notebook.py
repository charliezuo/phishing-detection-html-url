"""Build the report-only reference notebook for normalization/context ablations."""
import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def notebook():
    md = nbf.v4.new_markdown_cell
    code = nbf.v4.new_code_cell
    cells = [
        md('''# Normalize text, add static context, broaden TRAIN coverage

This notebook reads the aggregate evidence for a **four-stage, four-family CPU experiment**. It compares the original 35 inputs, normalized versions of those 35, 59 inputs with static hostname/page/form context, and the same 59 inputs with broader training coverage. It does not download data, train models, open individual cases or visit recorded URLs.

**Evaluation boundary:** the established 1,167 development pages have already informed feature design. They are retained in the same order for paired comparisons, not treated as a fresh test. This experiment does not load the official test. The exact saved v1 release remains unchanged and is shown as a separate control.

This is a project reference notebook. Run it from the project checkout after the preparation and experiment scripts have produced the aggregate reports.'''),
        code('''from pathlib import Path
import json
import sys

ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents]
             if (p / "src/context_features.py").is_file()
             and (p / "artifacts/reports").is_dir()), None)
if ROOT is None:
    raise FileNotFoundError("Open this notebook from phishing-adversarial-lab.")
if (ROOT / "work/runtime").is_dir():
    sys.path.insert(0, str(ROOT / "work/runtime"))
import pandas as pd
from IPython.display import Image, display

paths = [ROOT / "artifacts/reports/context_v2_data.json",
         ROOT / "artifacts/reports/context_v2_experiment.json"]
if not all(path.is_file() for path in paths):
    raise FileNotFoundError("Run scripts/prepare_context_data.py and scripts/run_context_experiment.py first.")
data, report = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
assert data["official_test_accessed"] is False
assert report["official_test_accessed"] is False
assert report["saved_v1_unchanged"] is True
assert report["context_features"] == 59
assert report["development_rows"] == 1167
assert not any(data["identity_overlap"].values())
print(report["scope"])
print("Candidate status:", report["status"])'''),
        md('''## Pinned source expansion and actual coverage

The original three file-size-selected training sources are retained. Four additional TRAIN files (`027`, `026`, `021`, `007`) were chosen by a fixed seeded shuffle before inspecting their labels. Their combined download is **2,039,136,924 bytes**, below the two-GiB additional-source budget. The candidate pool uses all 7,141 rows from the original sources and up to 6,000 uniformly sampled rows from each extra source: **31,141 candidate rows** before exclusions.

This broadens a bounded training sample; it is not the full dataset or an explicitly balanced hard-negative collection. Coverage counts below show what was actually obtained after quarantine and deduplication. “Ranked” is a historical popularity cohort used only for diagnostics and calibration constraints. Popularity/rank are **not model inputs**. A capture that predates the ranking snapshot is marked historically unavailable rather than given future popularity.'''),
        code('''source = data["source_plan"]
display(pd.Series({
    "Dataset": source["dataset"], "Revision": source["revision"],
    "Sampling seed": source["seed"],
    "Additional source bytes": source["additional_source_bytes"],
    "Additional byte budget": source["extra_download_budget_bytes"],
    "Rows per extra source": source["rows_per_extra_shard"],
    "Candidate pool rows in quarantine audit": data["pool_rows"],
    "Quarantined rows": data["quarantined_rows"],
    "Quarantined old-core rows": data["quarantined_old_train_rows"],
    "Conflicting rows": data["conflicting_rows"],
}, name="Source and exclusion audit").to_frame())
display(pd.DataFrame({name: data[name] for name in ["core", "expanded", "development"]}).T)
print("Extra sources:", ", ".join(source["extra_shards"]))'''),
        md('''## Preserve development membership and quarantine stronger identities

Six identity types connect the sampled candidate pool: original registered-domain grouping, canonical URL, full HTML, bounded HTML prefix, UTS46/private-aware canonical site, and normalized readable text when at least 100 characters long. Every connected component touching a development row is withheld from new fitting, including connections through other candidate rows.

This can remove **old training rows as well as additions**. The first three ablations therefore use exactly the same purged core, preventing changed training membership from being attributed to normalization or new features. The expanded stage adds only eligible training candidates. All fitting/calibration folds also keep the six identity types separate. Exact/text grouping does not establish that all near-duplicate phishing kits have been separated.'''),
        code('''display(pd.Series(data["identity_overlap"], name="Training/development overlap").to_frame())
display(pd.Series({
    "Original train membership SHA-256": data["old_split"]["train_membership_sha256"],
    "Development membership SHA-256": data["old_split"]["validation_membership_sha256"],
    "Experiment plan SHA-256": report["plan_sha256"],
    "Frozen policies SHA-256": report["frozen_policies_sha256"],
    "Legacy cache maximum absolute difference": report["legacy_cache_max_abs_difference"],
    "Saved v1 unchanged": report["saved_v1_unchanged"],
}, name="Identity and representation checks").to_frame())'''),
        md('''## Four stages and fixed model families

| Stage | Inputs | Fitting rows |
|---|---|---|
| `original` | Original 35 values, with the three legacy text measurements restored | Purged core |
| `normalized` | Same 35 names; visible-text length, title length and login-term density use collapsed whitespace | Same purged core |
| `context` | Normalized 35 plus 24 static context measurements | Same purged core |
| `context_expanded` | Same 59 inputs | Broader quarantined training sample |

The 24 additions include total hostname labels, ICANN-relative subdomains and private-tenant label structure; normalized word count/density; missing/truncated/failed capture and body coverage; static app/challenge hints; and search/contact/password form context. Active, hidden, disabled, formless and cross-site password collection are distinguished. These are measurements, not automatic safety rules. The HTML prefix cap remains **256 KiB UTF-8**. External CSS, JavaScript-created controls and actual browser submission behavior are outside static coverage.

Each stage uses four frozen v1-family presets: original 200-tree random forest; 200-round XGBoost and LightGBM reference configurations; and selected 400-iteration, depth-3, L2=5 CatBoost. There is no hyperparameter search. Sixteen training jobs each perform three grouped OOF fits and one full refit: **64 fits**, followed by assessment jobs that do not refit. Imputation and class balancing use each fitting partition only.'''),
        code('''metrics = pd.DataFrame(report["metrics"])
fixed = metrics.loc[metrics.policy.eq("fixed_0_5")]
display(fixed[["stage", "model", "precision", "recall", "average_precision", "fp", "fn",
               "recall_delta_pp_vs_original_core_fixed", "within_5pp_recall_budget",
               "ranked_phishing_recall", "within_2pp_ranked_recall_budget"]])
display(Image(filename=str(ROOT / "artifacts/charts/25_context_feature_ablation.png")))'''),
        md('''## Freeze operating policies using training OOF scores only

For each family, original-core OOF recall at 0.5 supplies the common anchor across all four stages. The `selected` policy maximizes a Wilson lower bound on precision subject to global recall at least that anchor minus three percentage points, and ranked-phishing recall at least its original-core OOF anchor minus two points. The global three-point allowance leaves a two-point margin inside the requested five-point development recall budget.

`recall_preserving` requires the original-core **OOF** global recall, with the same ranked constraint. Its name is not a promise of zero loss on development or future data. Both policies are frozen before assessment workers receive development labels. The tables retain fixed 0.5 results and check both development guards against the newly fitted original-core 0.5 control: at most five points of global recall loss and at most two points of ranked-phishing recall loss. Development outcomes are not used to retune thresholds.'''),
        code('''display(pd.DataFrame(report["threshold_floors"]).T)
expanded = metrics.loc[metrics.stage.eq("context_expanded")]
display(expanded[["model", "policy", "threshold", "precision", "recall", "fp", "fn",
                  "recall_delta_pp_vs_original_core_fixed", "within_5pp_recall_budget",
                  "ranked_phishing_recall", "within_2pp_ranked_recall_budget"]])
display(Image(filename=str(ROOT / "artifacts/charts/26_context_operating_policies.png")))'''),
        md('''## Inspect ranked phishing, compact pages and hosted content

The slices include ranked/unknown domains, private tenants, shared content and compact page shape. They overlap; empty or one-class slices leave undefined metrics empty. Ranked phishing recall must be read with its support. A small or zero shared-content benign count cannot establish a reliable false-positive rate for that category. Compact shape is a diagnostic cohort, not a benign override.'''),
        code('''slices = pd.DataFrame(report["slices"])
chosen = slices.loc[slices.stage.isin(["original", "context_expanded"])
                    & slices.policy.isin(["fixed_0_5", "selected"])
                    & slices["slice"].isin(["ranked", "compact_benign_shape", "shared_content"])]
display(chosen[["stage", "model", "policy", "slice", "rows", "phishing_rows", "benign_rows",
                "precision", "recall", "false_positive_rate", "fp"]])
display(Image(filename=str(ROOT / "artifacts/charts/27_context_phishing_coverage.png")))'''),
        md('''## Exact saved v1 control

These predictions load the original release and its saved primary operating policies. That control retains its original training and thresholds. It is separate from the newly refitted original-representation core model, whose membership may have shrunk under the stronger quarantine. Comparing normalization/context on a common core is the cleaner feature ablation; comparing the saved v1 control also reflects fitting membership and threshold differences.'''),
        code('''display(pd.DataFrame(report["saved_v1_control_metrics"])[
    ["model", "policy", "threshold", "precision", "recall", "average_precision", "fp", "fn"]])'''),
        md('''## CPU costs, footprint and raw-page parity

Each model runs in a separate CPU worker with one native thread. Feature-row prediction timing includes imputation, model prediction and the threshold; it excludes extraction, networking and service queues. It uses warmups, up to 200 seeded distinct rows and seven batch repeats. Numeric bundle bytes include weights, imputer and schema, but exclude runtime packages and frozen-source provenance.

The expanded bundles also undergo full-development numeric reload parity and raw URL/HTML parity on 32 existing development captures. Raw-page p50/p95 uses one warmup and one timed call per page, including extraction and prediction. Bundle loading occurs in an already-imported process. These measurements are not cold-start, production RPS or independent service load tests.'''),
        code('''costs = []
for key, assessment in report["assessments"].items():
    stage, family = key.split("/")
    training = report["training"][key]
    costs.append({"stage": stage, "family": family,
                  "four_fit_seconds": training["fit_4_models_seconds"],
                  "full_fit_seconds": training["full_fit_seconds"],
                  "feature_row_ms_p50": assessment["timing"]["single_feature_row_ms_p50"],
                  "feature_row_ms_p95": assessment["timing"]["single_feature_row_ms_p95"],
                  "native_model_bytes": assessment["native_model_bytes"],
                  "numeric_bundle_zip_bytes": assessment["numeric_bundle_zip_bytes"],
                  "assessment_RSS_MiB": assessment["resident_rss_mib"],
                  "sampled_assessment_peak_RSS_MiB": assessment["peak_sampled_rss_mib"],
                  "numeric_reload_max_abs_difference": assessment["reload_max_abs_score_difference"]})
display(pd.DataFrame(costs))
display(pd.DataFrame(report["runtime_checks"]).T)'''),
        md('''## Reproduce and load the private experimental bundles

Install `requirements-boosting.txt` into an isolated Python environment. The original pilot caches from notebook 01 and the historical Tranco UTS46 diagnostic index from notebook 06 are prerequisites. Although popularity is not a predictor here, that index supports ranked-phishing coverage and OOF guard cohorts. Pinned source sizes and SHA-256 values are verified. If the private source-plan cache is absent, preparation obtains the pinned TRAIN manifest and recreates the seeded plan.

```powershell
.\\.venv\\Scripts\\python scripts/prepare_context_data.py
.\\.venv\\Scripts\\python scripts/run_context_experiment.py
.\\.venv\\Scripts\\python -m unittest discover -s tests -v
```

Preparation downloads the four bounded sources and extracts sampled static records; the experiment performs the 64 fixed CPU fits and frozen-policy assessment. No GPU is needed. Notebook 07 itself reads the completed aggregate reports and three charts only.

The expanded candidates are stored under `artifacts/models/normalized_context_v2/context_expanded/<family>/bundle`, with native weights, a fitted imputer, frozen extractor sources, requirements, plan and policies. The loader validates checksums, schema, feature order and exact package versions, and imports the frozen extractor in an isolated namespace. Load only trusted local bundles.

```python
import sys
sys.path.insert(0, "src")
from context_runtime import ContextPhishingModel

model = ContextPhishingModel(
    "artifacts/models/normalized_context_v2/context_expanded/lightgbm/bundle")
result = model.predict_page("https://example.net/", "<html><body>Example</body></html>")
```

All candidates remain experimental pending a **new independent domain/time assessment**. Scores are uncalibrated; the inspected development data cannot establish a fresh generalization gain. The saved v1 release is not overwritten. Raw pages, individual scores, row caches, ranking data and model weights remain private and are excluded from the source/aggregate ZIP.

Dataset: [PhreshPhish](https://huggingface.co/datasets/phreshphish/phreshphish), pinned revision `eca603e0ecd4f698f8d4d226c088659e72681239`. Source terms and historical popularity provenance are documented in the earlier notebooks.'''),
    ]
    result = nbf.v4.new_notebook(cells=cells)
    result.metadata = dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                           language_info=dict(name='python', version='3.12'))
    for i, cell in enumerate(result.cells):cell.id=f'context-{i:02d}'
    nbf.validate(result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');args=parser.parse_args()
    target=ROOT/'notebooks/07_normalized_context.ipynb'
    text=nbf.writes(notebook())+'\n'
    if args.check:
        if not target.is_file() or target.read_text(encoding='utf-8')!=text:
            raise ValueError('Context notebook differs from its builder')
        print('PASS: clean context reference notebook matches builder.')
    else:
        target.write_text(text,encoding='utf-8')
        print('Built:',target)
