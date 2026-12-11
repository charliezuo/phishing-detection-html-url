"""Build the clean reference notebook for the offline reputation experiment."""
import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def notebook():
    md = nbf.v4.new_markdown_cell
    code = nbf.v4.new_code_cell
    cells = [
        md('''# Domain popularity as phishing context

This reference notebook presents the separately versioned **42-feature LightGBM experiment**: the original 35 URL/HTML measurements plus seven offline domain-context measurements. It reads aggregate reports and figures produced by the project scripts. It does not download data, retrain models, load individual cases or visit websites when run.

**Evaluation boundary:** these features were proposed after inspecting official-test errors. The experiment therefore uses training-only grouped folds and the already-inspected development split. Its results are development evidence, not a new independent test result. The saved v1 release remains unchanged.

Run this notebook from a complete project checkout with the aggregate artifacts. It is a project reference, rather than a standalone Colab training notebook.'''),
        code('''from pathlib import Path
import json
import sys

ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents]
             if (p / "src/domain_reputation.py").is_file()
             and (p / "artifacts/reports").is_dir()), None)
if ROOT is None:
    raise FileNotFoundError("Open this notebook from the phishing-adversarial-lab project.")
if (ROOT / "work/runtime").is_dir():
    sys.path.insert(0, str(ROOT / "work/runtime"))
import pandas as pd
from IPython.display import Image, display

path = ROOT / "artifacts/reports/domain_reputation_experiment.json"
if not path.is_file():
    raise FileNotFoundError("Run scripts/prepare_domain_reputation.py and scripts/run_reputation_experiment.py first.")
report = json.loads(path.read_text(encoding="utf-8"))
assert report["feature_count"] == 42
assert report["official_test_accessed_this_experiment"] is False
assert report["saved_v1_unchanged"] is True
print(report["scope"])
print("Status:", report["status"])'''),
        md('''## What the seven new inputs mean

| Input | Measurement |
|---|---|
| `rep_listed` | An eligible exact hostname or private-aware registrable site is present in the pinned popularity list. |
| `rep_popularity` | `clip(1 - log10(rank) / 6, 0, 1)`; interpreted together with the listed flag. |
| `rep_exact_host_match` | Popularity matched the exact canonical hostname. |
| `rep_site_domain_match` | Popularity matched its eligible registrable site instead. |
| `rep_private_suffix` | The hostname belongs under a PSL private suffix; this is hosting context, not a risk verdict. |
| `rep_shared_content_surface` | The URL uses a seeded shared-content surface for which provider popularity is withheld. |
| `rep_external_redirect_hint` | A recognized URL query key contains an HTTP(S) destination on a different private-aware site. |

The model learns the weight of these measurements. There is no manually forced feature importance or automatic benign allowlist. An unlisted domain is **unknown**, not automatically malicious. Ranked domains can be compromised.

Matching uses canonical hostnames, UTS46 nontransitional IDNA and private-aware public-suffix boundaries. A private tenant does not inherit its hosting provider's rank. The initial shared-content exclusions include Google Docs, Drive, Sites, Forms, storage endpoints and googleusercontent hosts. This list is conservative and incomplete; a shared-content flag does not mean a page is malicious. Ambiguous URLs with raw backslashes do not receive positive popularity support.'''),
        md('''## Historical source and leakage control

The local lookup uses **Tranco list `58JNN`, dated 2024-07-01**, preceding the earliest pilot capture on 2024-07-02. Tranco measures popularity; it is not a verified security reputation feed. The archived list ID, timestamps, provider configuration and SHA-256 checksums are recorded in the manifest. Evaluation rejects snapshots that do not strictly predate the capture cutoff.

The historical date avoids importing future popularity into this experiment. It is stale for a current production system, which would need a separately versioned source/update policy. The current `_uts46` local derivative preserves the archived CSV and its provenance while rebuilding hostname normalization. The raw ranking and SQLite index remain private and are omitted from the public source/aggregate package. Consult upstream and provider terms before redistribution or commercial deployment.'''),
        code('''snapshot = report["snapshot"]
display(pd.Series({
    "Tranco list": snapshot["list_id"],
    "List date": snapshot["date"],
    "Generated UTC": snapshot["snapshot_generated_at"],
    "Earliest pilot capture": report["earliest_pilot_capture"],
    "Usable indexed domains": snapshot["usable_domain_rows"],
    "SQLite bytes": snapshot["sqlite_bytes"],
    "Plan SHA-256": report["plan_sha256"],
    "Frozen policy SHA-256": report["frozen_policy_sha256"],
    "v1 unchanged": report["saved_v1_unchanged"],
}, name="Provenance").to_frame())
display(pd.DataFrame(report["fold_audit"]))'''),
        md('''## Matched LightGBM comparison

Both variants use the same fixed LightGBM preset, training rows and development membership. Each variant has three training-only group folds and a full training refit. Imputation and class weights use the fitting partition only. Threshold selection maximizes a Wilson lower bound on training OOF precision at a common recall floor: original-model OOF recall at 0.5 minus three percentage points, preserving a two-point margin inside the requested five-point budget.

The policies are saved before development scoring. Results below show both the fixed 0.5 threshold and each training-OOF-selected policy. They are not a development threshold search, and the existing official test is not rerun. Scores are uncalibrated.

**Completed-run decision:** retain this as an experiment. At 0.5, added domain context did not reduce false positives and missed additional phishing pages. Its OOF-selected policy increased precision while exceeding the requested five-point recall-loss budget. The saved v1 release remains the current release. These matched controls use the reference preset; they do not re-evaluate the saved optimized v1 on official test.'''),
        code('''metrics = pd.DataFrame(report["development_metrics"])
columns = ["variant", "policy", "threshold", "precision", "recall", "f1",
           "false_positive_rate", "tp", "fp", "tn", "fn",
           "recall_loss_pp_vs_base_fixed", "within_5pp_recall_loss_vs_base_fixed"]
display(metrics[columns])
selected = metrics.loc[metrics.variant.eq("reputation") & metrics.policy.eq("oof_precision")].iloc[0]
print("Reputation candidate passes development five-point recall guard:",
      bool(selected.within_5pp_recall_loss_vs_base_fixed))'''),
        code('''display(Image(filename=str(ROOT / "artifacts/charts/23_domain_reputation_development.png")))'''),
        md('''## Check the behavior that reputation could harm

Inspect recall on **ranked phishing pages**, with their support count, as well as unknown domains, shared content and private-suffix pages. A better overall precision number can conceal missed compromised or hosted phishing pages. These strata are small, overlap and are descriptive. Undefined metrics are left empty rather than replaced with invented values.

In this completed run, ranked-domain recall worsened substantially despite fewer false positives. At 0.5, ranked-domain FPs fell from 13 to 5, while unknown/shared-domain FPs rose from 14 to 22, leaving the total unchanged. There are no development examples matching the seeded shared-content exclusions, so this pilot cannot validate generalization on that category.'''),
        code('''slices = pd.DataFrame(report["development_slices"])
display(slices[["slice", "variant", "policy", "rows", "phishing_rows", "benign_rows",
                "tp", "fp", "precision", "recall", "false_positive_rate"]])'''),
        md('''## Coverage and learned importance

The pilot comes from the three smallest training files. Label-dependent ranking coverage can make popularity a collection proxy. A high gain share therefore does not establish a stable production reputation signal. Gain importance is also shared among correlated features; no minimum importance was imposed.

The model did learn a strong reputation weight: `rep_listed` has its second-largest training gain share (18.16%) and `rep_popularity` adds 6.24%. Training coverage is 82.93% for benign versus 28.21% for phishing pages. Training has 106 shared-content phishing examples and none benign. The weak operating tradeoff therefore calls for better counterexample coverage and independent validation, rather than forcing a higher feature weight.'''),
        code('''display(pd.DataFrame(report["coverage"]))
importance = pd.read_csv(ROOT / "artifacts/reports/domain_reputation_feature_importance.csv")
display(importance.loc[importance.variant.eq("reputation")]
        .sort_values("gain_share", ascending=False).head(15))
display(Image(filename=str(ROOT / "artifacts/charts/24_domain_reputation_coverage.png")))'''),
        md('''## CPU cost and saved candidate

The lookup uses a local read-only SQLite index and a bounded in-process cache. It does not make network requests during inference. The index adds roughly 22.7 MB of disk footprint; this cost is much larger than the native tree model alone. Timings are local diagnostics, not a request-rate or service-latency guarantee. Pre-extracted feature timing excludes URL/HTML extraction, downloads and queues. The fixed 32-page sample measures one warm-cache pass through static extraction and model inference, excluding networking. Bundle loading occurs in a warm process with libraries already imported; this is not a cold-start measurement or a direct comparison to the older pipeline harness. Runtime packages are excluded from bundle disk totals.'''),
        code('''timing_fields = ["native_model_bytes", "rank_index_bytes", "bundle_bytes", "warm_process_bundle_load_ms",
                 "lookup_first_pass_ms_p50", "lookup_first_pass_ms_p95",
                 "lookup_warm_ms_p50", "lookup_warm_ms_p95", "raw_page_sample_rows",
                 "raw_page_pipeline_ms_p50", "raw_page_pipeline_ms_p95",
                 "max_reload_score_difference", "max_raw_page_score_difference",
                 "max_original_feature_extraction_difference"]
display(pd.Series({key: report.get(key) for key in timing_fields}, name="Local measurement").to_frame())
display(pd.DataFrame(report["feature_timing"]).T)
print(report["timing_notes"])
print("Saved experimental candidate: artifacts/models/domain_reputation_v2/bundle")
print("This candidate is not deployment-qualified.")'''),
        md('''## Reproduce or use locally

Install `requirements-boosting.txt` into an isolated Python environment. The pilot source/feature caches from notebook 01 must already exist. The first command downloads the archived ranking once; subsequent verified use is offline. The second command runs only this small CPU training/development experiment.

```powershell
.\\.venv\\Scripts\\python scripts/prepare_domain_reputation.py --date 20240701
.\\.venv\\Scripts\\python scripts/prepare_domain_reputation.py --date 20240701 --reindex-from-csv
.\\.venv\\Scripts\\python scripts/run_reputation_experiment.py
.\\.venv\\Scripts\\python -m unittest discover -s tests -v
```

Load only trusted local model files. The bundle contains native LightGBM weights, its fitted imputer, frozen feature sources, requirements, a threshold and the private rank index. Its manifest checks file hashes and runtime versions. The existing v1 release and its default pointer are not replaced.

```python
from pathlib import Path
import sys
sys.path.insert(0, str(Path("src").resolve()))
from reputation_runtime import ReputationPhishingModel

model = ReputationPhishingModel("artifacts/models/domain_reputation_v2/bundle")
result = model.predict_page("https://example.net/", "<html><body>Example</body></html>")
```

Before promoting this candidate, broaden verified hard-benign training examples, examine ranked/compromised-domain phishing behavior, and freeze a **new independent domain/time assessment**. The already-inspected official test cannot establish an unbiased improvement after it informed feature design.

Sources: [Tranco methodology and terms](https://tranco-list.eu/), [archived list 58JNN](https://tranco-list.eu/list/58JNN), [Tranco API](https://tranco-list.eu/api_documentation), [Public Suffix List](https://publicsuffix.org/learn/), [Google Storage endpoint formats](https://docs.cloud.google.com/storage/docs/request-endpoints).'''),
    ]
    result = nbf.v4.new_notebook(cells=cells)
    result.metadata = dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                           language_info=dict(name='python', version='3.12'))
    # Stable IDs make rebuilding produce a meaningful diff.
    for i, cell in enumerate(result.cells): cell.id = f'reputation-{i:02d}'
    nbf.validate(result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--check', action='store_true'); args = parser.parse_args()
    target = ROOT/'notebooks/06_domain_reputation.ipynb'
    text = nbf.writes(notebook())+'\n'
    if args.check:
        if not target.is_file() or target.read_text(encoding='utf-8') != text:
            raise ValueError('Reputation notebook differs from its builder')
        print('PASS: clean reputation reference notebook matches builder.')
    else:
        target.write_text(text, encoding='utf-8')
        print('Built:', target)
