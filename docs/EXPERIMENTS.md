# Research experiment history

This is the historical lab narrative. Public notebook links point to clean sources; executed copies and individual diagnostics remain local. Public charts and aggregate reports retain the measured results. References to private caches and older bundles describe local reproduction requirements.

V4 is the selected serving model; see the repository front page. Historical reproduction paths can require private local datasets and earlier model bundles, which are excluded from this repository.

# Adversarial phishing detection: dataset exploration

**Official-test status:** all 168,060 official test rows have been evaluated. The original v1 models and policies were frozen before the first test-content access. Later model iterations, including the current v5 comparison, use this previously inspected benchmark as a historical regression assessment. Earlier untouched-test statements describe historical development stages.

**Current evaluation:** notebook12 tests the saved targeted v5 model on all 168,060 original PhreshPhish test pages. At threshold 0.5 it reaches precision 94.98%, recall 85.02% and benign FPR 3.78%. Both saved v5/v4 models are compared without fitting or retuning. This previously inspected test is a historical regression assessment.

**Previous data expansion:** notebook10 expands benign diversity with Phish360 and runs fixed-preset LightGBM learning curves. Its results and original model remain available. The newer targeted experiment evaluates a separate model and keeps historical results intact.

**Previous external evaluation:** notebook09 tests the frozen59-feature LightGBM at0.5 on CompPhishv4. Its historical results are retained; the new model is not fitted or retuned on CompPhish.

**Completed feature selection:** notebook08 compares original35/full59 on identical expanded data, then tests LightGBM feature-group pruning using training OOF selection. See the expanded-data feature-selection section.

**Previous context experiment:** [notebook 07](../notebooks/07_normalized_context.ipynb) compares text normalization, static hostname/page/form context and broader TRAIN coverage across the four v1 model families. Popularity is diagnostic metadata rather than a model input in this stage. Assessment uses inspected development data; the saved v1 release remains unchanged. The earlier popularity experiment is documented separately in notebook 06.

Start with [the clean notebook](../notebooks/01_phreshphish_eda.ipynb), or inspect [source reference](../notebooks/01_phreshphish_eda.ipynb) with its saved tables and charts. The notebook is self-contained and works in a Colab CPU runtime; no GPU or account token is required.

This first experiment explores [PhreshPhish](https://huggingface.co/datasets/phreshphish/phreshphish), identifies candidate URL/HTML measurements, audits leakage and compares simple classifiers. It does not visit recorded URLs, execute page scripts or render raw HTML. It leaves the official test split untouched.

## Pilot and provenance

- Dataset revision: `eca603e0ecd4f698f8d4d226c088659e72681239`.
- Three smallest training shards: `train-055`, `train-000`, `train-001`; 7,141 source rows, approximately 374 MiB downloaded. Upstream SHA-256 hashes and sizes are checked.
- Seeded uniform sample of **5,000 rows within those selected files**: 2,796 benign and 2,204 phishing pages. This is a convenience pilot, not a representative sample of the complete corpus.
- HTML parsing cap: **256 KiB UTF-8 prefix**. 1,591 pages (31.82%) exceeded it; no HTML was missing or failed parsing in this pilot.
- Raw data and row-level feature caches remain private under `data/`. The feature table retains numeric measurements and hashed grouping identities, without raw URLs/HTML.

The source card specifies **CC BY 4.0** and anti-phishing research use. See the [dataset card](https://huggingface.co/datasets/phreshphish/phreshphish/blob/main/README.md) and [Dalton et al., PhreshPhish](https://arxiv.org/abs/2507.10854) for provenance, terms and citation. Dataset labels are evidence with potential errors, not ground truth guarantees.

## What is in the EDA notebook

1. Pinned, byte-budgeted training downloads and reproducible row sampling.
2. Eighteen URL measurements and seventeen static HTML measurements.
3. Label balance, source/time/language coverage and HTML-quality audits.
4. Ten figures exported in PNG and SVG: sample quality, URL/HTML distributions, indicator rates, leakage, correlations, seven-model comparison, logistic/ensemble permutation importance and observed compute costs.
5. A prior-only dummy model, URL-only logistic regression, URL+HTML logistic regression, histogram gradient boosting, AdaBoost, bagged decision trees and random forest.
6. Aggregate-only report and chart ZIP export for Colab.

The helper implementations are included in readable notebook cells, with matching standalone modules under `src/`. Source notebook cells have no stored outputs; the public charts and aggregate reports contain the pilot results. Executed copies are kept locally.

## Observed feature candidates

URL path length/depth, hostname entropy/length, subdomains, query structure, page size, tag/link counts and script structure showed separation between labels in this pilot. Training-only univariate ranking and validation permutation importance are saved under `artifacts/reports/`. These are associations, not causal or independently verified phishing evidence.

Several findings need care:

- **Label metadata leaks the answer:** target-brand metadata was present for 100% of phishing pages and only about 0.11% of benign pages. Target availability, dates, shard names, language metadata and identities are excluded from model predictors.
- **Capture truncation differs by label:** 48.71% of benign pages versus 10.39% of phishing pages hit the parsing cap. Prefix counts and page-size signals may reflect collection/capture artifacts.
- **Collection-month coverage differs sharply by label.** Excluding the date column does not remove all possible time-related proxies. A future-time assessment is still needed.
- **English keyword measurements have limited language coverage.** Inspect the notebook's language table before building an English-only model; this pilot includes multiple languages.
- Static parsing does not establish rendered content or JavaScript-driven destinations. Near-duplicate phishing-kit leakage is not ruled out by exact hashes.

## Exploratory baseline results

Identical URL/HTML duplicates are deduplicated; contradictory identical pairs would be removed. The internal split keeps connected registrable domains, normalized URLs and exact full/prefix HTML together. There is **zero overlap** on those identities. It produced 3,832 training rows and 1,167 inspected validation rows after deduplication.

| Model | Average precision | Precision at 0.5 | Recall at 0.5 | F1 at 0.5 | False positive rate at 0.5 |
|---|---:|---:|---:|---:|---:|
| Logistic: URL only | 0.904 | 85.60% | 80.88% | 83.18% | 11.88% |
| Logistic: URL + HTML | 0.939 | 84.19% | 87.13% | 85.64% | 14.29% |
| Histogram gradient boosting | 0.977 | 94.80% | 87.13% | 90.80% | 4.17% |
| AdaBoost | 0.963 | 90.24% | 88.42% | 89.32% | 8.35% |
| Bagged decision trees | 0.972 | 94.70% | 88.60% | 91.55% | 4.33% |
| Random forest | 0.975 | 95.86% | 89.34% | 92.48% | 3.37% |

The original logistic comparison showed improved ranking/recall from HTML with increased false alarms at the fixed threshold. All four ensembles had higher average precision/F1 and a lower false positive rate than combined logistic regression in this inspected validation. Histogram boosting had the highest average precision; random forest had the highest F1 and lowest false positive rate among the learned models. These are nominal point estimates from one pilot, without uncertainty estimates or a claim of a statistically significant ranking.

Random forest produced **21 false positives and 58 misses**, compared with **89 false positives and 70 misses** for combined logistic regression, on the same 623 benign and 544 phishing validation pages. The previous three baseline metrics reproduced to numerical tolerance `1e-12`; no sample or group split was changed. Membership hashes, hyperparameters and checks are in [the experiment audit](../artifacts/reports/ensemble_comparison_validation.json) and [aggregate report](../artifacts/reports/eda_summary.json).

Ensembles all use the same 35 URL+HTML predictors. Presets were fixed before evaluation: histogram boosting has 200 iterations, learning rate 0.05, 15 leaves, leaf minimum 20 and L2=1; AdaBoost has 200 depth-2 trees, leaf minimum 10 and learning rate 0.1; bagging has 200 trees, 80% bootstrap samples and leaf minimum 3; random forest has 200 trees, sqrt feature subsampling and leaf minimum 2. Class balancing uses training labels only. Histogram boosting's internal random early-stopping validation is disabled. All runs use one Python job and one native CPU thread, without worker-pool IPC. No validation hyperparameter or threshold search was performed.

The notebook compares performance on the complete-HTML validation subset and provides three-repeat permutation importance for logistic regression, histogram boosting and random forest. Training and batch-scoring timings are from one local CPU run, not service latency or throughput benchmarks. Batch scoring uses pre-extracted feature rows and includes imputation/scaling, but excludes URL/HTML feature extraction, downloads, queues and networking. Delta metrics against the combined logistic baseline are saved in `artifacts/reports/ensemble_deltas_vs_logistic.csv`. Class-balanced model scores remain uncalibrated, and precision at a lower real-world phishing prevalence could be substantially different.

These results are **exploratory development evidence** from inspected, budget-selected training data. They are not official PhreshPhish benchmark results, a future-time evaluation, or adversarial robustness measurements. No decision threshold was optimized on this validation, and no neural fine-tuning was performed.

## XGBoost, LightGBM and CatBoost benchmark

Use [notebook 02](../notebooks/02_boosting_benchmark.ipynb) or its [source reference](../notebooks/02_boosting_benchmark.ipynb). Random forest retains its original 200-tree preset and reproduced every previous detection metric to tolerance `1e-12`. All four models used the same 35 numeric features, 3,832 training rows and 1,167 inspected validation rows. Split membership hashes match the original experiment, with zero domain/URL/full-HTML/prefix-HTML overlap. The official test split remains untouched.

| Model | Accuracy | Average precision | Precision | Recall | F1 | False positive rate |
|---|---:|---:|---:|---:|---:|---:|
| Random forest | 93.23% | 0.9749 | 95.86% | 89.34% | 92.48% | 3.37% |
| XGBoost | 91.86% | 0.9717 | 94.63% | 87.50% | 90.93% | 4.33% |
| LightGBM | 91.86% | 0.9766 | 94.63% | 87.50% | 90.93% | 4.33% |
| CatBoost | 92.37% | 0.9694 | 93.83% | 89.52% | 91.63% | 5.14% |

Every score threshold is 0.5. **Random forest had the highest accuracy/F1 and lowest false positive rate in this run.** LightGBM had the highest average precision among these four; that small ranking difference has no statistical significance claim. CatBoost found one additional positive compared with RF (487 versus 486 TP), with 11 additional false positives (32 versus 21 FP). These results do not establish that one library is generally better.

### CPU performance

Each model ran in a separate fresh CPU process with one native thread. Fit includes training-only imputation. Prediction timing includes matrix imputation and model prediction on already-extracted features; it excludes URL/HTML extraction, downloads, network and queues. Batch medians use seven repeats; single-row medians use thirty repeats after warm-up. These are local CPU diagnostics, not HTTP request latency, load-test results or production RPS.

| Model | Fit seconds | Median single feature-row ms | Median batch ms / row |
|---|---:|---:|---:|
| Random forest | 2.904 | 38.785 | 0.0581 |
| XGBoost | 0.841 | 1.244 | 0.0079 |
| LightGBM | 0.730 | 0.727 | 0.0403 |
| CatBoost | 8.962 | 1.508 | 0.0027 |

### Saved footprint and process memory

| Model | Native model KiB | Compressed numeric-feature bundle KiB | Sampled peak worker RSS MiB, training/scoring |
|---|---:|---:|---:|
| Random forest | 7663.8 | 2319.4 | 166.2 |
| XGBoost | 263.5 | 57.5 | 162.8 |
| LightGBM | 344.3 | 129.7 | 159.5 |
| CatBoost | 72.1 | 42.5 | 180.5 |

The bundle contains the native model, fitted imputer and ordered feature schema. RF uses joblib, XGBoost UBJ, LightGBM text and CatBoost CBM; native formats differ. All compressed bundles use ZIP DEFLATE level 6. Runtime packages, the URL/HTML feature extractor and the Python environment are excluded from disk sizes. All bundles were reloaded and produced identical validation probabilities in this run (maximum absolute difference zero).

RSS includes Python, native libraries, data and models, not just learned weights. Peaks are sampled every 10 ms and can miss brief allocations. Training/scoring peaks exclude reload; the separate whole-run peak includes save/reload verification and can include two live model copies. **A small model file does not imply proportionally small runtime RAM.** The three boosters had much smaller disk bundles than RF, while process RSS remained in a similar range; CatBoost's measured peak was higher.

### Fixed presets and reproducibility

- RF: 200 trees, sqrt feature subsampling, minimum leaf 2, balanced-subsample weights, seed 42.
- XGBoost: CPU `hist`, 200 rounds, depth 4, learning rate 0.05, minimum child weight 5, L2=1, full row/column sampling.
- LightGBM: CPU GBDT, 200 rounds, 15 leaves, minimum leaf 20, learning rate 0.05, L2=1, deterministic column-wise construction, full sampling.
- CatBoost: CPU Ordered boosting, 200 rounds, depth 4, learning rate 0.05, L2=3, full Bernoulli sampling and zero random-strength perturbation. All predictors are numeric; its categorical-processing capabilities are not tested here.

Boosters use balanced sample weights computed from training labels only. RF preserves its original balanced-subsample policy. No validation data, early stopping, hyperparameter search or threshold search enters fitting. Two hundred trees/rounds does **not** equate tree capacity, elapsed time or tuning budget; RF's trees can have substantially more leaves. This is a fixed-configuration comparison, not an intrinsic library ranking.

The notebook supports verified cache reuse keyed to the worker implementation, feature matrix, split, software versions, Python/platform and saved-file hashes. Set `REUSE_BENCHMARK=False` for fresh timing. Trained bundles and validation vectors stay private in `artifacts/models/boosting_benchmark/` and are excluded from the aggregate/source ZIPs and version control.

Reports: [metrics](../artifacts/reports/boosting_benchmark_metrics.csv), [RF-relative deltas](../artifacts/reports/boosting_deltas_vs_random_forest.csv), [full measurement/provenance](../artifacts/reports/boosting_benchmark.json), and [verification](../artifacts/reports/boosting_validation.json). Three additional PNG/SVG charts cover detection, cost/disk and RSS. This benchmark adds three figures (13 through this stage). No neural training or official test evaluation was performed.

To reproduce locally after the feature cache exists:

```powershell
.\.venv\Scripts\python -m pip install -r requirements-boosting.txt
.\.venv\Scripts\python scripts/run_boosting_benchmark.py
```

Or upload notebook 02 alone to Colab CPU; its helper/worker code is included. The aggregate export `artifacts/boosting_benchmark_artifacts.zip` contains reports/charts, without model binaries or row-level data. Source documentation: [XGBoost parameters](https://xgboost.readthedocs.io/en/stable/parameter.html), [LightGBM parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html), [CatBoost](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier).

## Precision-focused optimization: five-point recall budget

[Notebook 03](../notebooks/03_precision_optimization.ipynb) is self-contained for Colab CPU; [source reference](../notebooks/03_precision_optimization.ipynb) contains actual measured tables/charts. The user permits **at most five percentage points of recall loss** versus each original booster. Random forest stays fixed. Existing baseline notebooks, scores and models are preserved.

### Selection and assessment protocol

- Use three stratified connected-group folds **inside the original 3,832 training rows**. Domain, URL, exact full HTML and prefix HTML groups have zero overlap within every fold. Imputation and balanced weights are fitted per training fold. No official test data is accessed.
- Six predefined candidates per library, 54 CV fits total: original 200-round depth-4 preset; compact 100/depth 3/L2=3; regularized 300/depth 4/L2=10; unweighted original; deeper 250/depth 6/L2=10; shallow longer 400/depth 3/L2=5. LightGBM uses 2^depth−1 leaves, not a separate maximum-depth cap. Learning rate 0.05, seed 42, one CPU thread, no early stopping.
- Compute out-of-fold (OOF) scores. For each policy, maximize the Wilson precision lower bound subject to the OOF recall target. Choose the five-point candidate by that objective; ties favor precision then smaller tree budgets. This bound is a ranking heuristic: it does not correct for grouped dependence or searching many candidates/thresholds.
- The **safer five-point policy** retains a two-point OOF margin: reference OOF recall minus three points. Zero/two-point alternatives are also saved; the two-point margin makes the two-point alternative target the reference OOF recall. A separate **full-budget diagnostic** uses reference OOF recall minus 0–5 points without the margin, keeping model settings frozen. All its thresholds are computed and written before it loads assessment vectors.
- Training folds proved harder than the previous validation (e.g. original XGBoost OOF recall 80.47%, versus validation 87.50%). Targets therefore track each reference's OOF recall. The final guard checks the actual development recall drop against the original validation recall; it can fail. A training target cannot guarantee an equal unseen-data drop.
- Freeze and hash configurations/thresholds, refit selected models on all training rows, then assess the same **already inspected 1,167 development rows**. No validation threshold sweep or validation-based hyperparameter search is performed. Previous development results motivated this experiment; this is not an untouched final test or a production reliability claim.

### Observed precision/recall tradeoffs

The guard compares recall to each model's original result. Random forest is shown as a fixed benchmark rather than optimized. False alarms/misses refer to the same 623 benign / 544 phishing pages.

| Model | Policy | Precision | Recall | Recall change, points | False alarms | Misses | Within recall budget |
|---|---|---:|---:|---:|---:|---:|---|
| Random forest | Fixed benchmark | 95.86% | 89.34% | +0.00 | 21 | 58 | True |
| XGBoost | Safer 5-point | 95.62% | 84.19% | -3.31 | 21 | 86 | True |
| LightGBM | Safer 5-point | 95.43% | 84.38% | -3.12 | 22 | 85 | True |
| CatBoost | Safer 5-point | 95.42% | 84.19% | -5.33 | 22 | 86 | False |
| XGBoost | Full-budget 5-point | 95.97% | 83.09% | -4.41 | 19 | 92 | True |
| LightGBM | Full-budget 5-point | 96.96% | 82.17% | -5.33 | 14 | 97 | False |
| CatBoost | Full-budget 5-point | 95.29% | 81.80% | -7.72 | 22 | 99 | False |

Among all predeclared 0–5-point OOF policies, the strongest *observed development* point within the user overall five-point limit was:

| Model | Training recall-budget label | Precision | Recall | Actual recall change, points |
|---|---:|---:|---:|---:|
| XGBoost | 5 | 95.97% | 83.09% | -4.41 |
| LightGBM | 4 | 95.95% | 82.72% | -4.78 |
| CatBoost | 2 | 94.70% | 85.48% | -4.04 |

This maximum is a **post-assessment descriptive shortlist**, not an unbiased final-test estimate or a claim that the policy was selected without development feedback. All thresholds came from training OOF scores; no thresholds were swept on validation. The frontier separates each training-budget guard from the overall user five-point guard. A fresh domain/time assessment is needed to qualify a deployment policy.

Training-only selections: xgboost = `reference`, lightgbm = `reference`, catboost = `shallow_longer`. The search retained the original XGBoost/LightGBM presets, so their precision change comes from the decision threshold. More trees/depth did not win the selection objective. CatBoost selected a 400-round depth-3 model. Threshold-only comparisons and all candidate OOF results are retained, including settings that did not win.

Selected research bundles retain the **safer policy** in `feature_schema.json`; the full-budget table is an additional diagnostic. **The selected CatBoost safer policy fails the recall guard (5.33-point loss) and is not deployment-qualified.** Its original-model threshold-only alternative passes. Validation-pass status is reported rather than used to repair thresholds. Descriptive 1,000-repeat connected-group bootstrap intervals are in the operating-points report; they do not remove prior inspection, collection bias or selection uncertainty.

### CPU latency and footprint

Reference and selected models were measured with the same new harness, in separate sequential CPU processes, one thread. Warm single-row p50/p95 uses 200 calls across different rows; seven full-batch repeats are also saved. Timing includes numeric imputation and the threshold comparison. It excludes extraction, HTTP/network, queues, cold starts and concurrency. These are local measurements, **not service p95 or production requests per second**; prior notebook timings remain historical measurements.

| Model/policy | Feature-row p50 ms | Feature-row p95 ms | ZIP inference bundle KiB |
|---|---:|---:|---:|
| Random forest / reference | 46.427 | 82.675 | 2319.4 |
| XGBoost / reference | 1.410 | 2.381 | 57.5 |
| XGBoost / optimized | 1.488 | 3.159 | 58.0 |
| LightGBM / reference | 0.690 | 1.266 | 129.7 |
| LightGBM / optimized | 0.714 | 1.839 | 130.3 |
| CatBoost / reference | 1.657 | 4.529 | 42.5 |
| CatBoost / optimized | 1.497 | 6.996 | 46.4 |

Bundles contain the native classifier, fitted imputer and ordered schema/thresholds. The optimized schema includes policy metadata, so even an unchanged classifier has a slightly different bundle size. Runtime packages and extractor are excluded. Every selected model was saved, reloaded and reproduced its probabilities exactly. Worker RSS is also saved as a resident snapshot including libraries/data; it is neither peak nor model-only serving RAM. Latency was assessed alongside quality, with no invented production SLA imposed during selection.

**Static parsing plus classification:** 32 private development pages (16 benign / 16 phishing, seed 42), two passes per model, same 256 KiB parser cap. URL/HTML bytes are already in RAM. Every reconstructed numeric feature row matched the original cache. This small balanced sample is not representative production traffic; source size and page structure affect results.

| Model | Offline pipeline p50 ms | Offline pipeline p95 ms | Extraction p50 ms | Classifier p50 ms |
|---|---:|---:|---:|---:|
| Random forest | 60.56 | 155.95 | 6.72 | 50.35 |
| XGBoost | 10.73 | 111.32 | 8.52 | 1.72 |
| LightGBM | 7.49 | 89.37 | 6.23 | 0.94 |
| CatBoost | 8.22 | 79.53 | 6.40 | 1.60 |

Pipeline timings exclude network, HTTP, queues, concurrency and cold starts. Component medians need not sum to the pipeline median. The extractor hashes complete HTML as well as parsing its bounded prefix, so complete input size can still affect latency. No recorded URL was visited and no page script was executed.

### Precision at deployment prevalence

The validation phishing prevalence is 46.62%, much higher than many production streams. Scores are not calibrated phishing probabilities. Assuming measured TPR/FPR transfer unchanged, the safer policies imply the following precision at **1% phishing prevalence** (illustrations, not deployment measurements):

| Model | Implied precision at 1% phishing | False alarms per 10,000 pages |
|---|---:|---:|
| Random forest | 21.1% | 334 |
| XGBoost | 20.1% | 334 |
| LightGBM | 19.4% | 350 |
| CatBoost | 19.4% | 350 |

Before choosing deployment thresholds, assess a frozen unseen domain/time sample at realistic prevalence, audit benign SSO/login false alarms and measure the deployed pipeline under load. Near-duplicate phishing kits, capture/time proxies and missing JavaScript-rendered behavior remain unresolved.

Reports: [all operating points](../artifacts/reports/precision_operating_points.csv), [training candidate search](../artifacts/reports/precision_search_candidates.csv), [full-budget frontier](../artifacts/reports/precision_full_budget_frontier.csv), [latency/footprint](../artifacts/reports/precision_latency_footprint.csv), [offline pipeline](../artifacts/reports/precision_pipeline.csv), [full protocol](../artifacts/reports/precision_experiment.json), [audit](../artifacts/reports/precision_validation.json). Charts 14–16 cover precision/recall, latency/size and production tradeoffs; this stage contains 16 figures.

To reproduce once the private feature/raw cache is present:

```powershell
.\.venv\Scripts\python -m pip install -r requirements-boosting.txt
.\.venv\Scripts\python scripts/run_precision_experiment.py
```

Or upload notebook 03 alone to Colab CPU. It prepares the same pinned pilot, creates the reference benchmark if absent, then runs the search and assessment. `REUSE_PRECISION=False` forces a fresh search/assessment; timing cache reuse is explicitly labeled. `artifacts/precision_experiment_artifacts.zip` includes aggregate reports/charts. Trained bundles, per-row scores, raw URLs/HTML and temporary pipeline inputs remain private and are excluded from source/aggregate exports.

## Full official-test assessment

[Notebook 04](../notebooks/04_official_test_evaluation.ipynb) and [source reference](../notebooks/04_official_test_evaluation.ipynb) evaluate the previously reported versions on the **complete official PhreshPhish test split**. This notebook uses the project source checkout and matching private model artifacts; it does not train models and is not a standalone Colab upload.

The exact native classifiers, imputers, feature schemas, bundles and development-selected thresholds were frozen and hashed **before test content access**, in [the assessment plan](../artifacts/reports/heldout_test_plan.json). Original boosters at threshold 0.5 and the unchanged random forest are controls. Three safer-threshold policies and the selected CatBoost model at 0.5 are additional fixed diagnostics. No classifier was refitted and no threshold was tuned on this test.

### Sources and coverage

All **168,060 rows across 21 files** were evaluated, with every upstream SHA-256 and byte size verified at pinned revision `eca603e0ecd4f698f8d4d226c088659e72681239`. Downloads total 8.55 GiB compressed. The observed class balance is **76,800 phishing / 91,260 benign**, or **45.70% phishing**.

The original 35-feature extractor and 256 KiB static parser cap are unchanged. 52,019 pages were truncated for parsing; 0 had missing HTML, 4 had a parser-failure flag, and 0 had an invalid-URL flag. **Primary metrics retain all official rows**, without deduplication or filtering. No recorded URL was visited and no HTML/JavaScript was executed.

Raw sources and numeric row caches stay private under `data/`; test prediction vectors stay private under `artifacts/models/heldout_test/`. Neither is included in source/aggregate exports. Prediction workers receive only numeric features and the ordered schema, without test labels. Models score sequentially with one native CPU thread; source files are parsed by two independent workers.

### Full-test results

Precision uses the observed official-test prevalence, which can differ sharply from development. Group-bootstrap intervals are available in the report and notebook. These are measurements of the frozen policies, not an invitation to choose a different policy from test results.

| Model | Version | Precision | Recall | F1 | Average precision | FPR | False alarms | Misses |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Random forest | original | 93.80% | 81.31% | 87.11% | 0.9629 | 4.52% | 4,124 | 14,356 |
| XGBoost | original | 93.29% | 86.68% | 89.86% | 0.9709 | 5.25% | 4,787 | 10,232 |
| XGBoost | precision_selected | 95.36% | 81.27% | 87.76% | 0.9709 | 3.33% | 3,037 | 14,382 |
| LightGBM | original | 94.31% | 87.64% | 90.85% | 0.9752 | 4.45% | 4,061 | 9,494 |
| LightGBM | precision_selected | 95.64% | 84.76% | 89.88% | 0.9752 | 3.25% | 2,965 | 11,701 |
| CatBoost | original | 92.61% | 88.23% | 90.36% | 0.9707 | 5.93% | 5,408 | 9,042 |
| CatBoost | precision_selected | 94.03% | 85.87% | 89.76% | 0.9695 | 4.58% | 4,184 | 10,855 |

The user recall budget allows at most five percentage points of loss. This guard is checked against each original model **on the same official test rows**, rather than comparing test recall to development recall.

| Frozen precision version | Precision change, points | Recall change, points | Within 5-point recall budget |
|---|---:|---:|---|
| XGBoost | +2.07 | -5.40 | False |
| LightGBM | +1.33 | -2.87 | True |
| CatBoost | +1.43 | -2.36 | True |

LightGBM has the highest observed precision among the frozen versions that pass the recall guard. Compared with random forest on this same full test, it detects **2,655 additional phishing pages** and produces **1,159 fewer false alarms**. These point estimates do not establish a statistically significant or universal library ranking. XGBoost's frozen precision version exceeds the recall-loss limit; its threshold is retained unchanged and its failure remains visible.

The official test contains 45.70% phishing pages. Precision at a lower deployment prevalence can differ sharply: at **1% phishing**, the LightGBM test TPR/FPR imply approximately **20.9% precision**, assuming those rates transfer unchanged. This is a prevalence calculation, not a measured production result.

### Identity and capture audits

The audit links registrable domains, normalized URLs, exact full HTML and exact parsed-prefix HTML across **all 5,000 development pilot rows plus the official test**, including transitive links through other test pages. This goes beyond checking only direct train/test matches; it still does not cover every near-duplicate phishing kit.

47,614 test rows belong to components connected to development identities; 120,446 rows remain in the supplementary novelty subset. The test contains 54 repeated URL/full-HTML rows beyond the first and 0 rows in contradictory exact pairs. These rows remain in the full-split primary results.

On the **120,446-row novel-identity subset**, the frozen LightGBM precision version records **94.28% precision / 82.39% recall**. The full official split is therefore not described as a wholly unseen-domain assessment. Direct URL/full-HTML/prefix-HTML overlap with the pilot was zero; development domain links and their transitive test connections account for the linked components.

Supplementary reports cover novel identity components, complete/truncated HTML and collection-month slices. Exact novelty filtering is diagnostic; it does not redefine the official test. Confidence intervals use 1,000 resamples of connected identity components, reflecting some within-domain/duplicate dependence. They do not prove future-time or adversarial robustness.

### Inference cost

Fresh one-thread score workers measure 200 warm single-row calls and seven batch repeats on a seeded **10,000-row test-feature subset**. A separate single elapsed measurement covers prediction on all 168,060 rows. Imputation is included. HTML extraction, HTTP/network, queues, concurrency and cold starts are excluded from inference timing; this is not service p95 or production RPS. Resident worker RSS includes libraries/data and is neither peak nor model-only memory.

Exactly identical native-model and imputer SHA-256 pairs reuse predictions and timing explicitly; threshold policies still have separately recounted decisions. Bundle sizes include native model, imputer and schema/policy metadata, but exclude runtime libraries and the extractor.

| Model artifact | Full-test prediction seconds | Feature-row p50 ms | Feature-row p95 ms | Inference ZIP KiB |
|---|---:|---:|---:|---:|
| random_forest/original | 5.849 | 43.749 | 61.014 | 2319.4 |
| xgboost/original | 1.099 | 1.123 | 1.531 | 57.5 |
| xgboost/selected | 1.099 | 1.123 | 1.531 | 58.0 |
| lightgbm/original | 5.776 | 0.730 | 1.036 | 129.7 |
| lightgbm/selected | 5.776 | 0.730 | 1.036 | 130.3 |
| catboost/original | 0.228 | 0.776 | 1.182 | 42.5 |
| catboost/selected | 0.197 | 0.800 | 1.507 | 46.4 |

LightGBM has the lowest measured single-row median in this run; CatBoost has the fastest measured batch scoring. Request latency and bulk throughput are separate workload choices. Full-test elapsed times are single measurements; the separate 10,000-row batch timings use seven repeats.

### Reproduce and interpret

With the matching private models and source checkout present:

```powershell
.\.venv\Scripts\python -m pip install -r requirements-boosting.txt
.\.venv\Scripts\python scripts/run_heldout_test.py
```

The runner verifies the existing frozen plan, resumes verified per-file downloads/features and reuses prediction caches only when the plan, feature matrix, worker and software identities match. It never retrains or selects thresholds. Notebook 04 defaults to inspecting completed reports with model/prediction-hash verification, so opening the reference does not repeat the long extraction or rerun timings.

Reports: [full protocol/results](../artifacts/reports/heldout_test_results.json), [all policy/subset metrics](../artifacts/reports/heldout_test_metrics.csv), [latency/footprint](../artifacts/reports/heldout_test_latency_footprint.csv), [month slices](../artifacts/reports/heldout_test_month_slices.csv), [independent audit](../artifacts/reports/heldout_test_validation.json). Charts 17–19 cover test detection, development-to-test transfer and recall/latency tradeoffs. This stage brings the project to 19 figures. `artifacts/heldout_test_artifacts.zip` contains only aggregate reports/charts and the frozen plan.

**The official test is now inspected.** Earlier notebooks/reports describing an untouched test are historical development experiments. Subsequent model or threshold changes should use training/development data and require a new independent domain/time assessment. Failed recall guards and distribution shifts remain reported findings; they are not repaired by tuning on this test.

## Saved model release

The evaluated versions are preserved locally as **`phishing_tabular_v1_2026-12-08`**:

- Directory: `artifacts/models/releases/phishing_tabular_v1_2026-12-08/`.
- Backup ZIP: `artifacts/models/releases/phishing_tabular_v1_2026-12-08.zip`, with an external `.sha256` sidecar.
- Latest-release pointer: `artifacts/models/releases/LATEST_RELEASE.json`; [aggregate registry](../artifacts/reports/model_release_registry.json).

The snapshot contains all **seven model variants and eleven frozen policies**, fitted imputers, ordered feature schemas, the exact static feature extractor, pinned runtime dependencies, self-contained loading code, and development/test reports. Original model folders remain available. Binary artifacts stay private under the ignored `artifacts/models/` directory; they are excluded from the source-sharing ZIP.

The release loader defaults to `lightgbm/selected`, using the actual test threshold **0.6127130978498845**. Other primary settings are `catboost/selected` at **0.5744883650376708**, `xgboost/selected` at **0.637117326259613**, and original controls at **0.5**. The XGBoost precision version is retained for comparison, with its failed test recall guard recorded. These are the recorded settings, with no refitting or threshold changes.

Each saved model retains its original `training_schema.json` for provenance. The release's `feature_schema.json` explicitly records the primary official-test threshold and all named alternatives, so an earlier conservative training-schema default is not accidentally substituted.

To load later from the project root:

```python
from pathlib import Path
import sys
release = Path("artifacts/models/releases/phishing_tabular_v1_2026-12-08").resolve()
sys.path.insert(0, str(release / "runtime"))
from model_release_runtime import load_model
detector = load_model(release, "lightgbm/selected")
result = detector.predict_page("https://example.org/login", "<html><form><input type=password></form></html>")
```

The runtime uses the snapshot's extractor and verifies file checksums before loading. Every copied model matched its recorded probabilities (tolerance `1e-12`) and exact decisions on 256 held-out feature rows; the saved extractor plus LightGBM inference also reproduced a complete raw-page result. See the release's `restore_validation.json` and `README.md` for validation and standalone setup. No raw pages, row-level features/predictions, credentials or installed runtime are included in the snapshot.

To create a separate future release without replacing this version, use `scripts/save_model_release.py --release-id NEW_VERSION_ID` in the pinned environment. The default command preserves an existing version rather than overwriting it.

## LightGBM false-positive diagnosis

[Notebook 05](../notebooks/05_lightgbm_false_positive_audit.ipynb) and [source reference](../notebooks/05_lightgbm_false_positive_audit.ipynb) analyze **every one of the 2,965 false positives** from the frozen LightGBM test policy. This is post-test diagnostic work; it does not fit a model, retune thresholds or establish a feature-engineering precision gain. The saved release is unchanged.

All FP raw pages were processed offline, with their URL/full-HTML hashes checked against the original feature cache. Controls comprise 2,000 random TN, 1,500 near-boundary TN, 2,000 random TP and 1,000 random FN rows (seed 20261209): **9,465 raw cases total**. Controls are samples; the original-feature comparisons use complete test cohorts. Native TreeSHAP contributions reconstruct saved model scores, with maximum raw-margin additivity error below `1e-7`.

In addition to the complete automated static audit, **32 representative captured-text summaries** were inspected, including all 19 FP scores at least 0.99. This was not live-site verification or a manual review of every complete HTML document. Dataset benign labels were not reassigned. Some account/activation-lure-like captures on unrelated hosted domains merit independent label review; their appearance is not proof of mislabeling.

### What stands out

| Existing measurement | All false positives | All true negatives |
|---|---:|---:|
| Median URL path characters | 4 | 29 |
| Median links | 4 | 70 |
| Median full HTML bytes | 52,613 | 266,068 |
| Median original raw-text-node characters | 1,181 | 7,087 |

The most prominent positive TreeSHAP drivers are path length, subdomain count, link count, path depth and hostname/external-link properties. The model often flags compact, low-link, shallow-path pages. Benign URLs with paths at most five characters had **16.97% FPR** versus **3.25% overall**; they account for **52.34% of all false positives**. The compact intersection (path ≤5 characters, links ≤5, HTML ≤64 KiB) contains 574 benign pages, of which 356 were flagged. These are descriptive buckets selected during diagnosis, not new production rules.

False positives span **2,530 registered domains**. The largest domain accounts for 87 cases, under 3% of all FPs, so a small domain allowlist would not address the broad pattern. **593 FPs score at least 0.90**, and 19 at least 0.99; scores are uncalibrated. The problem is not limited to marginal decisions just above the threshold.

### Concrete representation limitations

1. **“Visible text” includes formatting whitespace.** The frozen extractor joins raw non-script/style text nodes without whitespace normalization. Its text-length feature and login-word density therefore depend on HTML formatting. Among FPs, median raw count is 1,181 versus **425 normalized readable characters**. The random TN control has 3,600 normalized characters. Normalization does not remove the real content-length gap, but avoids counting indentation as content.
2. **Tenant boundaries and hostname structure are conflated.** Private suffixes correctly keep hosted tenants separate during grouping, but can yield `subdomain_count=0` for a long hosted-app hostname. Preserve that grouping logic while testing total label count, ICANN-level subdomain count, private-suffix/tenant context and tenant-label properties separately. Do not automatically trust a hosting provider: the same platforms appear frequently in phishing controls.
3. **The parsing prefix can miss the body.** The body begins beyond the 256 KiB cap for **264 FPs (8.90%)**. Other captured false positives include JavaScript application shells and challenge/redirect pages. Add capture/coverage diagnostics or bounded body-aware extraction, rather than interpreting every zero form/text count as complete evidence. These conditions also appear in correctly classified and phishing pages; they are not benign overrides.
4. **Form counts lack task context.** Separate active password collection from search/contact/newsletter forms; associate fields with each form's action, method, autocomplete and CSRF-like names, and account for `<base href>`. This is a secondary opportunity: only three FPs had a detected active cross-site password form. Static attributes do not validate an identity provider, token or actual JavaScript submission behavior.

A controlled synthetic check kept total HTML length and normalized readable content identical while moving whitespace into a comment. The **only changed original predictor was `visible_log_chars`**, and the paired model score differed by up to **0.0206**. All examples remained above the existing threshold; this is evidence of representation sensitivity, not a measured accuracy improvement.

### Training support matters as much as adding features

The actual 3,832-row training split contains:

| Pattern | Benign examples | Phishing examples |
|---|---:|---:|
| Compact landing shape | 11 | 402 |
| Private-tenant / zero relative-subdomain pattern | 4 | 451 |
| Query parameters present | 0 | 130 |
| HTTP only | 16 | 203 |

All **52** benign test URLs with query parameters were flagged. These groups are small and their structure is genuinely associated with phishing in this corpus; the finding is a shortage of legitimate counterexamples and context, not proof that structural features are useless. More counters derived from the same lengths are unlikely to teach exceptions that the training data barely represents.

The next run should pair the feature changes with **more verified benign examples** of compact homepages, real account/SSO flows, hosted apps, service/redirect/challenge pages and legacy HTTP pages, sampled or mined from training/development sources. Do not move inspected official-test errors into training and continue presenting this test as independent.

### What not to turn into a rule

**82.29% of FPs have no detected password field, but so do 92.66% of true positives.** Password absence is therefore not a safe benign override. Error/challenge hints occurred in 5.94% of FPs versus 16.4% of the random TP sample; app-shell hints occurred in 8.20% versus 7.70%. These cues overlap and are English-centric heuristics, not verified page categories. Likewise, SSO-looking keys, same-site forms, familiar platforms and visible brand text can be copied by phishing pages.

### Prioritized next experiment

1. Increase hard-benign training coverage and review ambiguous labels using a documented protocol.
2. Test a separately versioned extractor with normalized text/word counts and local content densities, plus capture coverage. Do not retrofit changed features into the saved v1 classifier.
3. Ablate hostname/provider/tenant context and compact title/body or form-task context, using grouped training-only development.
4. Keep the five-point recall budget and benchmark feature extraction plus prediction p50/p95, model size and memory. Integrate useful extraction into one pass; this diagnostic scanner's file-reading times are not serving latency measurements.
5. Freeze a new candidate and use a **new independent domain/time assessment**. This inspected official test cannot establish an unbiased gain after designing features from its errors.

### Case-by-case files and reproduction

Private local files (excluded from version control and source/aggregate exports):

- `artifacts/private/lightgbm_fp_audit_2026-12-09/review.html`: searchable, paginated viewer for every FP, with titles/text excerpts, redacted/defanged URLs, static hints and top positive model contributions. No original HTML/scripts are rendered and no website is fetched.
- `artifacts/private/lightgbm_fp_audit_2026-12-09/all_2965_false_positives.csv` and `.parquet`: complete per-case ledger. CSV text is protected against spreadsheet-formula interpretation.
- Private comparison/probe tables, native TreeSHAP arrays and representative-summary sample are stored alongside them.

Aggregate evidence: [summary](../artifacts/reports/lightgbm_fp_audit_summary.json), [existing-feature contrasts](../artifacts/reports/lightgbm_fp_audit_existing_features.csv), [TreeSHAP](../artifacts/reports/lightgbm_fp_audit_shap.csv), [candidate probes](../artifacts/reports/lightgbm_fp_audit_candidate_probes.csv), [training coverage](../artifacts/reports/lightgbm_fp_audit_training_coverage.csv), [normalization](../artifacts/reports/lightgbm_fp_audit_text_normalization.csv), [manual-summary notes](../artifacts/reports/lightgbm_fp_audit_manual_notes.json), [validation](../artifacts/reports/lightgbm_fp_audit_validation.json). Charts 20–22 and `artifacts/lightgbm_fp_audit_artifacts.zip` contain aggregate diagnostics only. That diagnostic stage brought the project to 22 figures; the domain-context experiment below adds figures 23–24.

```powershell
.\.venv\Scripts\python scripts/run_fp_audit.py
# Or regenerate summaries/viewer/figures from the completed private probe cache:
.\.venv\Scripts\python scripts/run_fp_audit.py --summarize-only
```

Full reproduction requires the private local test/raw/model caches. This audit proposed hypotheses without fitting a replacement model. The separate domain-context experiment below evaluates one of those hypotheses on inspected development data.

## Offline domain reputation experiment

[Notebook 06](../notebooks/06_domain_reputation.ipynb) and its [source reference](../notebooks/06_domain_reputation.ipynb) document a separately versioned **42-feature LightGBM candidate**. It adds domain context to the original 35 URL/HTML measurements so the classifier can distinguish an unfamiliar hostname from a familiar site's legitimate landing or account page. Feature weights are learned during training; there is no forced importance or automatic benign allowlist.

The first source is **dated popularity**, rather than a verified security reputation feed: [Tranco list 58JNN](https://tranco-list.eu/list/58JNN), dated **2024-07-01**, generated before the earliest pilot capture on **2024-07-02**. Using a historical snapshot avoids importing future popularity into this experiment. Tranco supports permanent archived lists and documents its combined ranking sources. The current `_uts46` local derivative preserves the archived CSV and provenance while rebuilding hostname normalization. See the [methodology and terms](https://tranco-list.eu/) and [API reference](https://tranco-list.eu/api_documentation).

### Added inputs and matching policy

| Input | Meaning |
|---|---|
| `rep_listed` | An eligible canonical hostname or private-aware registrable site is in the pinned list. |
| `rep_popularity` | `clip(1 - log10(rank) / 6, 0, 1)`, interpreted with the listed flag. |
| `rep_exact_host_match` | Popularity came from the exact hostname. |
| `rep_site_domain_match` | Popularity came from its eligible registrable site. |
| `rep_private_suffix` | Private public-suffix context, including hosted tenants; not a negative verdict. |
| `rep_shared_content_surface` | A seeded shared-content surface where provider popularity is withheld. |
| `rep_external_redirect_hint` | A recognized query key contains an HTTP(S) destination on another private-aware site. |

An unlisted domain supplies **no positive popularity support**; it is not automatically malicious. A ranked domain can still be compromised, and a malicious page may use a shared service. A hostname containing a famous brand in its path, query or attacker-controlled suffix does not match that brand's domain. Matching uses canonical hostnames and UTS46 nontransitional IDNA; raw-backslash URL ambiguity does not receive popularity support.

Private tenants do not inherit their hosting provider's rank. The initial shared-content exclusions cover Google Docs, Drive, Sites, Forms, storage endpoints and googleusercontent hosts, including bucket subdomains of `storage.googleapis.com`. This is a conservative starter policy, not a complete hosting taxonomy or a claim that those services are malicious. [Google's endpoint documentation](https://docs.cloud.google.com/storage/docs/request-endpoints) illustrates how user objects can be served under shared provider names. [Public Suffix List boundaries](https://publicsuffix.org/learn/) help identify site ownership scope; private-suffix membership alone does not establish risk.

### Evaluation protocol and results

The original and augmented models use the same LightGBM preset, 3,832 training rows and 1,167 development rows with unchanged connected-group membership. Each has three training-only grouped folds, per-fold imputation and balanced fitting weights, followed by a full training refit. The experiment compares 0.5 thresholds and precision policies selected from training out-of-fold predictions only. Both policies use a common recall floor: original-model OOF recall at 0.5 minus three percentage points, leaving a two-point margin inside the requested five-point recall-loss budget. Policies are frozen before development scoring.

**These features were motivated by inspected official-test errors.** No official-test data is loaded by this experiment. Its already-inspected development results cannot establish a fresh independent improvement or production performance. The reports include ranked-domain phishing recall and support counts, plus unknown/shared/private-suffix slices, so overall precision cannot conceal missed compromised or hosted phishing pages. Undefined slice metrics remain empty.

<!-- REPUTATION_RESULTS_START -->
The completed run **does not justify promoting the reputation candidate**:

| Inputs / policy | Precision | Recall | FP | FN | Recall loss vs. original 0.5 | Within 5-point budget? |
|---|---:|---:|---:|---:|---:|---|
| Original 35 / 0.5 | 94.63% | 87.50% | 27 | 68 | 0.00 pp | Yes |
| Original 35 / OOF precision | 95.43% | 84.38% | 22 | 85 | 3.13 pp | Yes |
| Added domain context / 0.5 | 94.58% | 86.58% | 27 | 73 | 0.92 pp | Yes |
| Added domain context / OOF precision | 95.90% | 81.62% | 19 | 100 | **5.88 pp** | **No** |

At 0.5, the new features leave false positives unchanged and miss five additional phishing pages. At the training-selected precision policy they reduce false positives, but breach the five-point recall budget. These controls use the same fixed reference preset; they are not a new test evaluation of the saved optimized v1 release.

The ranked-domain slice shows why an automatic trust rule would be unsafe. It contains **175 phishing and 503 benign development pages**. At 0.5, domain context reduces its false positives from 13 to 5, but phishing recall falls from **78.29% to 65.14%**; the new precision policy reaches only **54.29%** recall there. Meanwhile unknown/shared-domain false positives rise from 14 to 22, leaving the overall count unchanged. No development rows match the seeded shared-content surfaces, so this pilot does not measure generalization on that category.

The classifier did learn a strong weight: `rep_listed` is its second-largest gain feature (**18.16%**), with another **6.24%** from `rep_popularity`. The issue is the learned tradeoff, not failure to use the features. Training popularity coverage differs sharply by label: **82.93% of benign versus 28.21% of phishing pages**. The training sample also has 106 shared-content phishing pages and no shared-content benign pages. These imbalances call for broader counterexamples and an independent assessment before increasing reliance on popularity.

Warm cached lookup measured **0.130 ms p50 / 0.264 ms p95** locally. The experimental bundle occupies **23.08 MB**, including the **22.69 MB** rank index, before runtime libraries. A single warm pass over 32 existing development pages measured **26.9 ms p50 / 115.8 ms p95** for static extraction plus prediction. Bundle loading took about **467 ms in an already-imported process**. These are diagnostics, not cold-start or service-throughput measurements, and are not directly matched to the older pipeline harness.
<!-- REPUTATION_RESULTS_END -->

The three-file convenience sample has label-dependent popularity coverage. Popularity may therefore become a collection proxy; high gain importance is not proof of a stable security signal. Scores remain uncalibrated. Before promoting this candidate, broaden verified hard-benign training coverage, assess ranked/compromised-domain phishing behavior and freeze a **new independent domain/time assessment**. The already-inspected official test cannot provide an unbiased confirmation after it informed feature design.

### CPU runtime, files and reproduction

Inference performs a local read-only SQLite lookup with a bounded cache. It makes no reputation API requests, DNS lookups or URL visits. The rank index adds approximately **22.7 MB** of disk footprint, much more than the native tree model alone. This historical index is stale for a current deployment; a live product needs a separately versioned refresh policy and revalidation.

The experimental bundle is saved privately at `artifacts/models/domain_reputation_v2/bundle`, with native weights, a fitted imputer, frozen feature sources, runtime requirements, threshold and index. It is marked `experimental_not_deployment_qualified`. Its loader checks file hashes and software versions. Load only trusted local artifacts. The v1 model files, release archive and default pointer remain unchanged.

```python
import sys
sys.path.insert(0, "src")
from reputation_runtime import ReputationPhishingModel

model = ReputationPhishingModel("artifacts/models/domain_reputation_v2/bundle")
result = model.predict_page("https://example.net/", "<html><body>Example</body></html>")
```

Install `requirements-boosting.txt` in an isolated environment and prepare the existing pilot caches from notebook 01. The following commands prepare the historical list and run the small CPU ablation; notebook 06 then reads the resulting aggregate artifacts without downloading or training:

```powershell
.\.venv\Scripts\python scripts/prepare_domain_reputation.py --date 20240701
.\.venv\Scripts\python scripts/prepare_domain_reputation.py --date 20240701 --reindex-from-csv
.\.venv\Scripts\python scripts/run_reputation_experiment.py
.\.venv\Scripts\python -m unittest discover -s tests -v
```

The raw ranking and derived index stay private under `data/reputation/` and the private model directory. Source/aggregate exports omit both. Upstream provider terms include attribution, share-alike or non-commercial components; no blanket redistribution or commercial-use permission is asserted. Consult [Tranco and its source terms](https://tranco-list.eu/) before redistribution or commercial deployment.

Aggregate evidence: [experiment report](../artifacts/reports/domain_reputation_experiment.json), [development metrics](../artifacts/reports/domain_reputation_development_metrics.csv), [subgroup metrics](../artifacts/reports/domain_reputation_development_slices.csv), [coverage](../artifacts/reports/domain_reputation_coverage.csv), [learned importance](../artifacts/reports/domain_reputation_feature_importance.csv) and [snapshot provenance](../artifacts/reports/domain_reputation_snapshot.json). Figures 23–24 show the matched comparison and class-dependent coverage/importance. This stage brought the project to 24 figures; the normalization/context experiment adds figures 25–27.

## Normalized text, static context and broader TRAIN coverage

[Notebook 07](../notebooks/07_normalized_context.ipynb) and its [source reference](../notebooks/07_normalized_context.ipynb) present a four-stage experiment across random forest, XGBoost, LightGBM and CatBoost. It tests representation changes separately from a broader fitting sample. **Popularity/rank is not a model input here**: historical ranking is used only to audit coverage and constrain training-OOF phishing recall on ranked domains.

| Stage | Inputs | Fitting sample |
|---|---|---|
| `original` | Original 35 measurements, restoring the three legacy text values | Common purged core |
| `normalized` | Same 35 names; visible/title text and login-term density use collapsed whitespace | Same purged core |
| `context` | Normalized 35 plus 24 static context measurements | Same purged core |
| `context_expanded` | Same 59 inputs | Broader quarantined TRAIN sample |

The added context describes total hostname labels, ICANN subdomains and private-tenant label structure; normalized word count and density; capture/body coverage; static app/challenge hints; and search/contact/password form tasks. Active, hidden, disabled, formless and cross-site password inputs are distinguished. These are model measurements, not safe-page overrides. The parser remains bounded to a **256 KiB UTF-8 prefix** and cannot observe external CSS, JavaScript-created controls or actual browser submission behavior. The extractor returns the exact old text values as metadata, permitting the original and normalized views from one parse.

### Broader sources and stronger quarantine

Four additional TRAIN sources (`027`, `026`, `021`, `007`) were selected with a fixed seeded shuffle before label inspection. Their combined size is **2,039,136,924 bytes**, below the **2 GiB** additional-download bound. The candidate pool uses all **7,141** original-source rows and **6,000** uniformly sampled rows per extra shard: **31,141 candidates** before exclusions. This is a broader bounded sample, not all training shards or a manually verified hard-negative collection.

The established **1,167 development rows retain their membership and order**. Quarantine now connects six identities: original registered domains, canonical URLs, full HTML, HTML prefixes, UTS46/private-aware canonical sites and normalized readable text of at least 100 characters. No sampled training candidate in a connected component touching development may enter a fit. This also removes old-core bridges, so the first three ablations share the same purged core. Training-only calibration folds separate the same six identities. Exact and normalized-text grouping do not eliminate all possible near-duplicate kit leakage.

<!-- CONTEXT_DATA_RESULTS_START -->
Actual retained fitting counts, cohort support and zero-overlap checks are saved in the data report below.
<!-- CONTEXT_DATA_RESULTS_END -->

### Frozen presets, calibration and development evidence

Each stage keeps the v1-family presets: original **200-tree random forest**; selected **200-round XGBoost and LightGBM** reference configurations; and selected **400-iteration, depth-3, L2=5 CatBoost**. There is no hyperparameter search. Sixteen training jobs each perform three grouped OOF fits plus a full refit, for **64 fixed CPU fits**. Imputation and class balancing use fitting partitions only. Separate assessment workers load the models without refitting.

For each family, original-core OOF recall at 0.5 supplies the common anchor across all four stages. A precision policy maximizes the Wilson precision lower bound while requiring global OOF recall at least that anchor minus three points and ranked-phishing OOF recall at least its original-core anchor minus two points. The global margin leaves two points inside the user's five-point recall-loss budget. A second, `recall_preserving` policy requires the original-core **OOF** global recall; it does not guarantee equal recall on development or future traffic. Policies are frozen before assessment workers receive development labels. Fixed-0.5, selected and OOF recall-preserving results are all reported. Development guards check at most five points of global recall loss and at most two points of ranked-phishing recall loss against each family's new original-core 0.5 control; outcomes do not retune the policies.

<!-- CONTEXT_RESULTS_START -->
Completed CPU experiment: **3,721 common-core training rows**, **27,127 expanded training rows**, and the same **1,167 inspected development rows**. Stronger quarantine removed 111 original training rows. The legacy 35-value view matched the original cache exactly (maximum difference 0.0).

Phishing training support grew from **1,548 to 11,160**; ranked-domain phishing grew from **453 to 2,749**. Compact benign support grew from 11 to 85. The expanded set still has **zero benign query URLs** and only **8 benign shared-content pages**. These are coverage counts, not performance guarantees.

Expanded-context results (all policies fixed using training OOF scores). Private bundles default to `selected`; fixed 0.5 rows are a separate operating policy:

| Model | Policy | Precision | Recall | FP | FN | Global 5pp guard | Ranked 2pp guard |
|---|---|---:|---:|---:|---:|---|---|
| Random forest | fixed_0_5 | 97.79% | 89.52% | 11 | 57 | Pass | Fail |
| Random forest | selected | 97.23% | 90.44% | 14 | 52 | Pass | Fail |
| Random forest | recall_preserving | 97.23% | 90.44% | 14 | 52 | Pass | Fail |
| XGBoost | fixed_0_5 | 96.81% | 89.34% | 16 | 58 | Pass | Pass |
| XGBoost | selected | 94.19% | 92.46% | 31 | 41 | Pass | Pass |
| XGBoost | recall_preserving | 94.19% | 92.46% | 31 | 41 | Pass | Pass |
| LightGBM | fixed_0_5 | 96.73% | 92.46% | 17 | 41 | Pass | Pass |
| LightGBM | selected | 95.16% | 93.93% | 26 | 33 | Pass | Pass |
| LightGBM | recall_preserving | 95.16% | 93.93% | 26 | 33 | Pass | Pass |
| CatBoost | fixed_0_5 | 96.13% | 91.36% | 20 | 47 | Pass | Pass |
| CatBoost | selected | 97.93% | 86.95% | 10 | 71 | Pass | Fail |
| CatBoost | recall_preserving | 97.93% | 86.95% | 10 | 71 | Pass | Fail |

Guards compare against each newly fitted original-core model at 0.5. Exact saved v1 controls have different original fitting membership and primary thresholds and are reported separately in the notebook. These are inspected development outcomes; no official-test data was read or threshold retuned. All candidates remain experimental until a new independent domain/time assessment. The saved v1 archive and manifest hashes are unchanged.
<!-- CONTEXT_RESULTS_END -->

The exact saved v1 models and their saved primary thresholds are scored separately as controls. They retain their original fitting membership, whereas the new original-representation model uses the stronger purged core. The common-core first three stages provide the cleaner feature comparison. Saved-v1 versus expanded candidates also differs in fitting membership and threshold policy.

**This development set has already informed feature design.** The experiment does not load official-test data or establish a fresh independent improvement. Candidates remain `experimental_pending_independent_assessment`; a new frozen domain/time assessment is required before promotion. Scores remain uncalibrated. Ranked phishing, compact-page, private-tenant and shared-content slices must be read with their support; small or absent benign cohorts cannot establish production false-positive rates.

### CPU costs, saved candidates and reproduction

Workers run with one native CPU thread. Pre-extracted feature-row timing includes imputation, prediction and thresholding, with up to 200 seeded distinct rows and seven batch repeats. It excludes extraction, networking and queues. Numeric bundle size includes native weights, imputer and schema; the complete expanded bundle adds frozen source, plan, policies and requirements. Runtime libraries are excluded from disk totals. RSS includes the process, libraries and data, rather than model-only serving memory.

Each expanded bundle has full-development numeric reload parity and raw URL/HTML parity checks on **32 existing development captures**. Raw-page timings use one warmup and one timed call per page, including extraction and prediction. Loading is measured in an already-imported process. These are local diagnostics, not cold-start, production request-rate or service load-test measurements.

Install `requirements-boosting.txt` in an isolated environment. Prepare the original pilot caches from notebook 01 and the historical Tranco UTS46 index from notebook 06 first; the latter supplies diagnostic ranked-domain cohorts, not prediction inputs. Preparation can recreate a missing private source plan from the pinned TRAIN manifest. Then run:

```powershell
.\.venv\Scripts\python scripts/prepare_context_data.py
.\.venv\Scripts\python scripts/run_context_experiment.py
.\.venv\Scripts\python -m unittest discover -s tests -v
```

No GPU is needed. Preparation verifies source bytes/hashes and extracts sampled static captures; the experiment runs the fixed fits and frozen-policy assessment. Notebook 07 reads the resulting aggregate reports and three charts without automatically downloading or training.

Expanded private candidates are saved at `artifacts/models/normalized_context_v2/context_expanded/<family>/bundle`. The loader checks payload hashes, schemas, exact software versions and feature order, and imports frozen extraction code in an isolated namespace. Load only trusted local bundles. The original v1 release archive, weights and default pointer are unchanged.

```python
import sys
sys.path.insert(0, "src")
from context_runtime import ContextPhishingModel

model = ContextPhishingModel(
    "artifacts/models/normalized_context_v2/context_expanded/lightgbm/bundle")
result = model.predict_page("https://example.net/", "<html><body>Example</body></html>")
```

Aggregate evidence: [source/quarantine report](../artifacts/reports/context_v2_data.json), [experiment report](../artifacts/reports/context_v2_experiment.json), [all development metrics](../artifacts/reports/context_v2_metrics.csv), [cohort slices](../artifacts/reports/context_v2_slices.csv) and [saved-v1 controls](../artifacts/reports/context_v2_saved_v1_controls.csv). Figures 25–27 compare the stages, operating policies and ranked-phishing/training coverage. `artifacts/context_v2_artifacts.zip` contains aggregate evidence and notebook references only. Raw pages, individual scores, row features, ranking data and model weights stay private. The project now has **27 figures**.

## Expanded-data feature selection

Notebook 08 (`notebooks/08_feature_selection.ipynb`) compares the original35 and full59 representations on the **same27,127 expanded training rows**, development membership, grouped folds and fixed v1 presets. It includes all four model families. LightGBM also gets a normalized35 control and a bounded group-pruning search.

The seven groups partition all59 columns: URL lexical properties, URL structure, normalized text/page size, links/scripts, forms, hostname context and capture context. Each is omitted individually. One union of individually eligible removals is tested when applicable; its performance is measured rather than assumed additive. This is a structured bounded search, not exhaustive subset optimization.

Thresholds use training OOF only, with common global and ranked-phishing recall floors based on full59 at0.5 minus1pp and2pp. Retention against full59's selected OOF policy permits at most0.5pp precision loss,1pp global recall loss,2pp ranked recall loss and0.005 AP loss. The smallest eligible candidate is frozen before development scoring. Development failures are reported without changing the frozen choice. OOF is reused for policy/subset selection; these are search scores, not nested-CV generalization estimates. The already-inspected development set also cannot provide an unbiased new test claim.

<!-- SELECTION_RESULTS_START -->
**Completed result: retain full59 as the preferred candidate.** The training-only search selected normalized35, but it failed the later development retention guards. This failed result is retained; development was not used to retry the search.

All four model families: original35 versus full59 on the identical expanded data, at fixed0.5:

| Model | Original35 precision | Original35 recall | Full59 precision | Full59 recall |
|---|---:|---:|---:|---:|
| Random forest | 97.29% | 85.85% | 97.79% | 89.52% |
| XGBoost | 95.49% | 89.52% | 96.81% | 89.34% |
| LightGBM | 95.71% | 86.21% | 96.73% | 92.46% |
| CatBoost | 96.06% | 89.71% | 96.13% | 91.36% |

LightGBM reduction results with each training-calibrated selected policy:

| Variant | Inputs | Precision | Recall | Ranked phishing recall | FP / FN | Retention guard |
|---|---:|---:|---:|---:|---|---|
| full59 | 59 | 96.71% | 91.73% | 86.86% | 17 / 45 | Pass |
| normalized35 | 35 | 96.82% | 84.01% | 68.57% | 15 / 87 | Fail |
| without_links_scripts | 52 | 96.48% | 90.81% | 91.43% | 18 / 50 | Pass |
| combined_removal | 18 | 92.49% | 83.82% | 80.00% | 37 / 88 | Fail |

The 18-feature combined omission failed both OOF retention and development. The 52-feature links/scripts omission is an **exploratory post-assessment observation**, not the preselected winner. Its calibrated precision/recall losses relative to full59 were within the prespecified tolerances, and ranked recall increased, but it needs independent confirmation. Both its diagnostic bundle and the failed frozen35 bundle are saved; neither replaces the full59 candidate or saved v1 release.

The selected35 and full59 native LightGBM weights are approximately357KB and359KB: reducing inputs did not yield a substantial footprint saving. Full59 extraction still runs before subset projection, so there is no measured extraction-speed optimization. The new paired comparison demonstrates that the context features contribute alongside broader training; more data alone did not preserve LightGBM recall with original35.
<!-- SELECTION_RESULTS_END -->

Previous full59 fits are reused only after matrix, folds, worker source, software and native-payload checksums match. New original35 fits restore all three raw legacy text measurements; normalized35 and59 retain normalization. Existing v1/context bundles remain unchanged. All new candidates and the selected inference bundle are under `artifacts/models/feature_selection_v3` (private).

**Compute scope:** selected subset inference still computes the complete59-feature extractor before projecting model inputs. Fewer inputs do not by themselves establish faster extraction, smaller weights or a production SLA. Reports include current paired feature-row timing/size and a warm32-page raw URL/HTML parity/timing check. Runtime libraries are excluded from bundle sizes.

Reproduce with completed context caches and `requirements-boosting.txt`:

```powershell
.\.venv\Scripts\python scripts/run_feature_selection.py
.\.venv\Scripts\python scripts/build_selection_notebook.py --check
.\.venv\Scripts\python -m unittest discover -s tests -v
```

The runner resumes compatible verified caches. Notebook08 reads completed aggregates only. New reports are `artifacts/reports/feature_selection_v3*.json`/`.csv`; figures28–30 and `artifacts/feature_selection_v3_artifacts.zip` contain aggregate evidence. Raw data, individual scores and model weights are excluded from public source packages. The project now has30 figures.

## Frozen CompPhish external assessment

Notebook09 (`notebooks/09_compphish_external.ipynb`) evaluates the unchanged59-feature LightGBM at **threshold0.5**, frozen before external scoring. CompPhishv4 contains15,358 published URL/HTML pairs:7,204 phishing and8,154 benign. Raw archived HTML and our own59 inputs are used; the upstream70 features are not used. Sources are pinned by file IDs, sizes and published SHA256. The official Download All route is supported; no downloaded upstream code executes and no recorded target is visited.

CompPhishv4 was published in2026 but its captures date from **September2024–August2025**. This is an independent-corpus test, not a forward-time evaluation. Data source and attribution: [Richa Goenka, CompPhishv4, DOI10.17632/fmbs4kp9wz.4](https://data.mendeley.com/datasets/fmbs4kp9wz/4), CC BY4.0; underlying third-party content may carry additional rights.

<!-- EXTERNAL_RESULTS_START -->
Completed frozen external assessment: **15,358/15,358 scorable observations**, threshold **0.5**, no classifier refitting or threshold retuning.

| Population | Rows | Benign | Phishing | Precision | Recall | FPR | FP / FN |
|---|---:|---:|---:|---:|---:|---:|---|
| All scorable | 15,358 | 8,154 | 7,204 | 71.83% | 90.19% | 31.25% | 2,548 / 707 |
| Novel connected | 9,735 | 5,589 | 4,146 | 64.94% | 90.11% | 36.09% | 2,017 / 410 |

**5,623** external observations are in components connected to prior inspected identities; **9,735** remain novel by the available identity audit. References contain 199,201 prior observations. This is an overlap diagnostic, not a claim that every novel page comes from an unseen phishing kit.

Connected-group bootstrap95% intervals, capture/decode quality, heuristic credential/query/private-host slices, and unique-pair sensitivity are retained in the reports and notebook. Primary results include prior-connected pages; neither primary nor novel results are used to change the model. Interpret cross-corpus performance with capture differences, published-label uncertainty and the class prevalence shown above.
<!-- EXTERNAL_RESULTS_END -->

**Observed transfer failure:** primary precision was71.83% with31.25% benign FPR, compared with the much stronger inspected-development result. All **324 benign query URLs** were flagged. The expanded training set contained zero benign query URLs, so this is consistent with a learned dataset shortcut; it is not proof of a single causal feature. There were zero decode fallbacks and zero parser failures, so those mechanisms do not explain this result. Capture-mode differences and published-label quality remain relevant limitations. No threshold was changed to improve these external numbers.


Primary metrics retain all scorable mapped observations. Secondary metrics use only novel connected components relative to prior training/development candidates and previously inspected official-test identities. External-to-external bridges propagate overlap. Previous-test labels/predictions are not used. Its old cache lacks two newer identity types, so near-duplicate overlap is not fully ruled out. Dataset prevalence and novel-subset prevalence are reported with support counts; precision is not a production base-rate estimate.

Missing HTML would be counted as unscorable. Parse warnings, truncated captures, sparse pages and decode fallbacks remain in scored results rather than being filtered by model outcome. Decoding is frozen (UTF8-sig, fallbackWindows1252 with flags), and the frozen256KiB extraction prefix is unchanged. Public outputs are aggregate only; raw URLs/HTML, checkpoints and individual predictions stay in private `data/raw/compphish_v4` and `data/derived/compphish_v4`.

```powershell
.\.venv\Scripts\python -m pip install -r requirements-external.txt
.\.venv\Scripts\python scripts/download_compphish.py
.\.venv\Scripts\python scripts/run_compphish_external.py
.\.venv\Scripts\python scripts/run_compphish_external.py --summarize-only
```

Reproduction requires the private frozen bundle/plan and prior identity caches. The aggregate JSON embeds the plan for audit. Current reports are `artifacts/reports/compphish_external_v1*.json`/`.csv`; figures31–33 and `artifacts/compphish_external_artifacts.zip` contain the external assessment. The project now has33 figures.

## Benign diversity and learning curves

[Notebook10](../notebooks/10_benign_learning_curves.ipynb) and [source reference](../notebooks/10_benign_learning_curves.ipynb) document the completed study. The source is [Phish360](https://web.cs.hacettepe.edu.tr/~selman/phish360-dataset/), using the author's Parquet links from [Multimodal-Phishing-Benchmarks](https://github.com/almakhamreh/Multimodal-Phishing-Benchmarks). Cite Almakhamreh & Bozkir (2026), [CrossPhire](https://doi.org/10.3390/app16020751). Raw files remain private under academic-research/attribution terms; MIT licensing of repository code is not asserted as the dataset license. File hashes are locally pinned first retrievals, not claimed as upstream published checksums. Captures date from2020–2023: this is a cross-corpus study, not a temporal-forward evaluation.

The published source contains6,416 benign and4,332 phishing pages, with7,977 official trainval and2,771 official test observations. Six-identity connected components quarantine all old/new training touching official test, then a fixed20% group validation partition quarantines old training again. This removes2,769 old rows, leaving **24,358** old training examples. Additional new-training capture matches to previously inspected test/CompPhish are excluded; duplicates are removed and contradictory training pairs would be excluded. Test/CompPhish identity caches are read without their labels or scores for quarantine only.

After quarantine/deduplication, the new training pool has **3,865 benign and1,990 phishing pages**. The final model trains on **30,213 rows**; validation has959 benign/550 phishing and official test has1,499 benign/1,272 phishing. New benign support includes **240 query URLs,323 login/SSO proxies and10 hosted-tenant proxies**; cohorts overlap. The base contained zero benign query URLs. These proxies do not independently verify page legitimacy; source labels are preserved.

All59 features,200 LightGBM rounds,15 leaves,L2=1, training-only balanced weights, CPU thread1 and **threshold0.5** remain fixed. A refitted old-only baseline uses the same purged base. Learning-curve points add all eligible new phishing, then0/25/50/75/100% of benign groups. Three predeclared subset seeds produce nested whole-group selections stratified by hosted/query/login/other coverage. Identical endpoints share one actual model; there are **12 unique fits**, about35.3 seconds total native fitting on this local run, excluding extraction, preparation, I/O and evaluation. Memberships/settings are frozen before validation predictions; no hyperparameter, threshold, seed or curve-point search is used for final test selection.

| New benign fraction | Added benign rows, mean | Validation precision | Validation recall | Benign FPR |
|---|---:|---:|---:|---:|
| 0% | 0 | 47.51% | 95.45% | 60.48% |
| 25% | 968 | 76.24% | 94.48% | 16.89% |
| 50% | 1,934 | 82.83% | 94.42% | 11.23% |
| 75% | 2,901 | 85.41% | 94.36% | 9.25% |
| 100% | 3,865 | 87.12% | 94.73% | 8.03% |

Intermediate values are means over three subsets; their standard deviations are in the CSV/figures and describe subset variability, not confidence intervals. Actual fractions can overshoot to keep groups intact. The old-only validation baseline is47.56% precision/90.18% recall. The benign-addition curve shows diminishing gains but does not fully flatten by100%.

After sealing the curves, only the predeclared old-only baseline and100% model are assessed on the official test:

| Test population / model | Precision | Recall | F1 | Benign FPR | FP / FN |
|---|---:|---:|---:|---:|---|
| Official2,771 / purged old only | 80.85% | 85.61% | 83.16% | 17.21% | 258 /183 |
| Official2,771 / full augmentation | **93.10%** | **90.17%** | **91.61%** | **5.67%** | **85 /125** |
| Novel2,119 / purged old only | 84.39% | 85.91% | 85.14% | 19.37% | 185 /164 |
| Novel2,119 / full augmentation | **94.53%** | **90.55%** | **92.50%** | **6.39%** | **61 /110** |

The novel population has955 benign/1,164 phishing pages after removing components connected to all prior inspected identities. Prior official-test caches lack private-site/normalized-text identities, and exact identities cannot rule out all similar kits. Current fit/validation/test groups are disjoint. Official-test connected-group bootstrap95% intervals for the full model are precision91.27–94.65%, recall88.39–91.82% and FPR4.44–7.02%. They describe this sampled corpus, not production base rates.

**Behavior that still matters:** benign query false alarms fall47→14 out of47, but **29.79% query FPR remains high** and phishing-query recall falls100%→95.88%. Login-proxy benign false alarms fall18→16 out of76, with phishing recall86.27%→92.01%. Hosted benign false alarms stay5/7. With only10 new benign hosted-tenant examples, zero benign hosted validation rows and zero benign strict SSO-query examples, **SSO/hosted-app generalization is not established**. This source expansion improves overall transfer and query handling but does not close those coverage gaps. These results are not an adversarial robustness or production-readiness claim.

New reports: `artifacts/reports/benign_learning_v4*.json`/`.csv`; figures34–36; aggregate ZIP `artifacts/benign_learning_v4_artifacts.zip`. The full model is retained separately at `artifacts/models/benign_learning_v4/full_augmented/bundle/`, with native classifier, imputer, frozen extractor, threshold and checked manifest. Reloaded scores match exactly and24 raw-page extraction/prediction parity checks pass. Original model releases and earlier external results remain unchanged. Source/aggregate exports exclude raw data, per-row predictions, private memberships and model weights. The project now contains36 PNG/SVG figure pairs.

Exact reproduction requires existing private training caches, exposure identities and the original59-feature bundle. Install `requirements-external.txt`, then:

```powershell
python scripts/download_phish360.py
python scripts/extract_diverse_source.py --file Phish360_legit.parquet
python scripts/extract_diverse_source.py --file Phish360_phish.parquet
python scripts/run_benign_learning.py
python scripts/build_learning_notebook.py --check
```

The clean notebook is an aggregate reference, not a standalone Colab training notebook. Captured HTML is parsed statically; no captured scripts execute and no recorded target is visited.

## Targeted hosted-app and SSO augmentation

[Notebook11](../notebooks/11_targeted_benign.ipynb) and [source reference](../notebooks/11_targeted_benign.ipynb) document the next coverage experiment. Sources are [SSO-Monitor's public archive/API](https://sso-monitor.me/) and demos explicitly linked by the official [Vercel](https://vercel.com/templates) and [Netlify](https://www.netlify.com/templates/) template catalogs. Cite Jannett et al., *SoK: SSO-Monitor—The Current State and Future Research Directions in Single Sign-On Security Measurements*, EuroS&P2024. Raw source pages and recorded traffic remain private; tool-code licensing is not asserted for third-party captured content.

The SSO source is a2023 recorded landscape scan of351 service domains. A seeded plan selects at most300 IdP HAR objects, retaining successful HTML bodies rather than cookies, headers or POST data. From472 candidate HTML captures, an exact expected authentication-host/path screen retains **296 SSO captures**. It excludes shared user content such as Google Sites; provider domains are not blanket benign allowlists. The hosted collection has **93 demos** from115 catalog-linked seeds, after recording unavailable/denied/non-HTML targets. The catalogs may return HTML or Markdown; both are parsed as inert data. No live SSO flow is replayed, form submitted, account created or captured script executed.

These are **provenance-based weak benign labels**, not independent security adjudications. A recorded official IdP response or a platform-curated demo can serve as a research benign example without implying that every OAuth application, tenant or page on that platform is harmless. Current hosted captures and historical SSO captures also differ in collection style; source shortcuts remain possible.

Two duplicate URL/HTML observations are removed, leaving **387 targeted captures**. The identity graph includes old training, new captures and prior validation/test. Private PSL tenant identity replaces coarse shared-platform ICANN roots for grouping, while URL, full/prefix HTML, site and normalized-text duplicate identities remain. This supports app-disjoint shared-host splits; ordinary IdP domains still stay together. A fixed seed splits whole SSO/hosted groups60/20/20 into training/validation/test. Unequal group sizes yield:

| New targeted population | SSO HTML | Hosted demos | Total |
|---|---:|---:|---:|
| Training | 266 | 55 | 321 |
| Validation | 7 | 18 | 25 |
| Reserved test | 23 | 18 | 41 |

Eight prior training rows touching the new assessments are purged, leaving30,205 old rows and **30,526 final training rows**. The fresh benign test has20 connected groups; its23 SSO captures occupy only **two provider-domain groups** (including QQ/WeChat and a Microsoft authentication domain). This does not establish brand-disjoint generalization across all identity providers. All fit/assessment overlaps are checked using the tenant-aware six identities.

Three models are fitted with the same59 features,200 LightGBM rounds,15 leaves,L2=1, learning rate0.05, balanced training weights, seed42 and **threshold0.5**: matched old-only baseline, new benign weight1×, and new benign weight3×. The extra multiplier applies only to the321 added benign training rows; it does not create more independent examples. Validation chooses the lower mean FPR across SSO/hosted cohorts among candidates within the user's5-percentage-point phishing-recall budget; ties favor1×. Both pass and **3× is selected** before test scoring. No test-dependent threshold, seed, feature or weight adjustment follows.

| Reserved new benign slice | Frozen v4 FP | Matched baseline FP | Selected FP | Selected FPR |
|---|---:|---:|---:|---:|
| All41 | 41 | 41 | **7** | **17.07%** |
| SSO23 | 23 | 23 | **0** | **0/23 observed** |
| Hosted18 | 18 | 18 | **7** | **38.89%** |
| Strict SSO-query17, overlapping slice | 17 | 17 | **0** | **0/17 observed** |

The new target test is **benign only**: it supports FPR estimates, not phishing recall or deployment precision. Zero SSO errors is encouraging but the small, correlated test cannot establish zero population risk. Row-level Wilson intervals are descriptive and assume independent captures; grouped bootstrap can degenerate with all-zero errors and few groups. Hosted FPR38.89% remains too high for a production-ready claim.

The historical Phish360 test is retained as a separate **regression benchmark**, with components touching training/selection removed before predictions. Its common eligible subset has2,762 pages (1,491 benign/1,271 phishing):

| Model | Precision | Recall | F1 | Benign FPR | FP / FN |
|---|---:|---:|---:|---:|---|
| Frozen v4 | 93.10% | 90.17% | 91.61% | 5.70% | 85 /125 |
| Matched old-only refit | 93.17% | 90.17% | 91.64% | 5.63% | 84 /125 |
| Selected targeted augmentation | **92.61%** | **89.77%** | **91.17%** | **6.10%** | **91 /130** |

The targeted gain therefore has a visible tradeoff:0.39 percentage points lower phishing recall and six more false positives versus frozen v4 on the prior regression population. This historical test has already been inspected and is not claimed as a fresh independent phishing benchmark. The41 new benign examples are not combined with it to manufacture an overall precision figure.

New outputs are `artifacts/reports/targeted_benign_v5*.json`/`.csv`, figures37–38, and `artifacts/targeted_benign_v5_artifacts.zip`. The selected research bundle is saved separately at `artifacts/models/targeted_benign_v5/selected/bundle/`, with a private `selected_bundle.zip`. Reloaded scores match exactly and20 original raw captures reproduce their features. Original v4/v1 releases remain unchanged. The project now contains **38 PNG/SVG figure pairs**. Raw URLs, HTML, traffic, per-row scores, memberships and model weights are excluded from source/aggregate exports.

Exact replay needs the saved private source and prior training/exposure caches. Install `requirements-external.txt`, then:

```powershell
python scripts/acquire_targeted_benign.py
python scripts/extract_targeted_benign.py
python scripts/run_targeted_benign.py
python scripts/summarize_targeted_benign.py
python scripts/build_targeted_notebook.py --check
python -m unittest discover -s tests -v
```

Completed acquisition is checksum-verified and reused without more downloads. Source payloads are pinned by locally recorded first-retrieval hashes, not claimed as published upstream checksums. Extraction/fit caches validate source/code/protocol/memberships before reuse. The aggregate review records one frozen-protocol prose erratum: the actual prior training pool was30,213 rows, despite30313 in its split-policy text; memberships and execution counts are correct and the original frozen protocol is preserved. Notebook11 reads completed aggregates only and does not run the training pipeline.

<!-- FULL_CONTEXT_TEST_START -->
## Saved v5 on the full original test

[Notebook12](../notebooks/12_full_original_test.ipynb) and [source reference](../notebooks/12_full_original_test.ipynb) compare saved targeted v5 with saved expanded-data v4 on **all168,060 original PhreshPhish test observations**:91,260 benign and76,800 phishing. Dataset revision remains `eca603e0ecd4f698f8d4d226c088659e72681239`. This test was previously inspected and its errors informed project development. It is a **historical regression benchmark**, not a new independent test.

The old35-feature test cache cannot serve the newer59-input models. The frozen extractor remeasures every locally saved URL/HTML pair with the same256KiB UTF8 cap, verifying all21 source files against pinned SHA256/size values. Checkpoints are hashed and resumable. Source row keys, sample IDs, labels and four original identity hashes are reconciled against the original cache before scoring. Primary metrics retain every observation, including duplicates and capture warnings. No downloads, fitting, calibration, threshold changes or test-based model selection occur.

Both models share59 ordered inputs and threshold **0.5**:

| Model | Precision | Recall | F1 | Benign FPR | FP /FN |
|---|---:|---:|---:|---:|---|
| Saved expanded v4 | 95.18% | 85.57% | 90.12% | 3.65% | 3,327 /11,085 |
| Saved targeted v5 | 94.98% | 85.02% | 89.73% | 3.78% | 3,449 /11,503 |

Observed changes from v4 to v5: precision **-0.20 points**, recall **-0.54 points**, benign FPR **+0.13 points**. V5 fixes427 old benign false positives and introduces549; it fixes1,204 old phishing misses and introduces1,622. The full-test recall change stays within the inherited5-point diagnostic budget relative to v4; no policy is repaired from this result.

Secondary sensitivity populations remove components connected to either model's actual training memberships or validation-selection identities. Both models use the same eligibility masks:

| Grouping /model | Rows | Benign /phishing | Precision | Recall | Benign FPR |
|---|---:|---|---:|---:|---:|
| Private-aware tenant identities /v4 | 109,588 | 63,072 /46,516 | 93.30% | 83.90% | 4.44% |
| Private-aware tenant identities /v5 | 109,588 | 63,072 /46,516 | 92.93% | 82.40% | 4.63% |
| Tenant identities plus ICANN-root links /v4 | 94,672 | 62,917 /31,755 | 90.14% | 76.60% | 4.23% |
| Tenant identities plus ICANN-root links /v5 | 94,672 | 62,917 /31,755 | 89.36% | 74.73% | 4.49% |

The legacy `domain_group` already used private suffixes; earlier project prose about replacing a coarse ICANN provider root was imprecise. The separate conservative audit explicitly adds public ICANN-root links from URL-only projections while preserving all existing private-aware/domain/URL/HTML/text edges. These overlap checks cannot make a historically inspected benchmark independent or identify every similar phishing kit. Paired connected-group bootstrap differences and cohort/month tables are retained in the reports. Interpret slice rates with their class support; missing-class metrics remain undefined rather than being presented as zero errors. Precision reflects this corpus prevalence, not a production base rate.

Outputs: `artifacts/reports/full_official_v6*.json`/`.csv`, figures39–40, notebook12 and `artifacts/full_official_v6_artifacts.zip`. Individual scores and the rebuilt numeric feature table stay private under `data/derived/full_official_v6/`. The bundles and earlier releases remain unchanged. All21 first-capture raw feature/score checks pass; the verification report separately recomputes primary confusion metrics and checks128 reloaded score rows per model. The project now contains40 PNG/SVG figure pairs.

The small lookup-cache optimization is documented separately: bounded memoization of pure immutable-string domain/site helpers produced exactly equal features/metadata on80 original captures before scoring. Early checkpoints without that optimization remain compatible. No uniform extraction benchmark is inferred from this mixed worker history. Prediction times cover pre-extracted rows only and exclude parsing, loading, networking and queues.

Reproduction requires the saved source files, trusted frozen bundles and training/validation identity caches, using the pinned `requirements-external.txt` environment:

```powershell
python scripts/extract_full_context.py --workers 3
python scripts/assess_full_context.py
python scripts/review_full_context.py
python scripts/build_full_context_notebook.py --check
```

The reference notebook reads completed aggregates only. No live target is visited, source HTML/script executed, raw capture exported or saved model changed.
<!-- FULL_CONTEXT_TEST_END -->

## Run it

**Colab:** upload `notebooks/01_phreshphish_eda.ipynb`, select CPU, run all cells, and download the final aggregate ZIP. Fresh runs download the pinned pilot sources. Increase sampling only after deliberately adjusting the byte budget and shard list. The default is a bounded pilot; it does not download the complete dataset.

**Local Python 3.12:** create an isolated environment, install `requirements.txt`, then open the notebook in VS Code/Jupyter with that environment selected.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

The notebook detects the project root from its current folder and keeps all data/artifacts inside it. To refresh features after editing the extractor, set `REBUILD_FEATURES=True`. To rebuild the clean notebook from the modules:

```powershell
.\.venv\Scripts\python scripts/build_notebook.py
.\.venv\Scripts\python scripts/build_notebook.py --check
.\.venv\Scripts\python -m unittest discover -s tests -v
```

The local executed copy was checked using IPython InteractiveShell on CPU, with installation skipped because the pinned project runtime was already installed. No external Colab execution is claimed.

## Files

```text
notebooks/01_phreshphish_eda.ipynb       clean, self-contained CPU EDA notebook
notebooks/02_boosting_benchmark.ipynb    RF-referenced accuracy/cost/footprint benchmark
notebooks/03_precision_optimization.ipynb    grouped precision/recall/latency search
notebooks/04_official_test_evaluation.ipynb frozen full official-test assessment
notebooks/05_lightgbm_false_positive_audit.ipynb post-test diagnostic reference
notebooks/06_domain_reputation.ipynb      offline popularity/context development reference
notebooks/07_normalized_context.ipynb    normalization/context/TRAIN-expansion reference
notebooks/08_feature_selection.ipynb     matched feature-group pruning reference
notebooks/09_compphish_external.ipynb    frozen cross-corpus transfer assessment
notebooks/10_benign_learning_curves.ipynb fixed benign-diversity learning curves
notebooks/11_targeted_benign.ipynb        hosted/SSO augmentation and recall regression
notebooks/12_full_original_test.ipynb    full original-test saved-model assessment
src/features.py                        offline URL/HTML extractor
src/dataio.py                          pinned downloads and bounded sampling
src/analysis.py                        grouping, baselines, plots and reports
src/boosting_benchmark.py               external boosting comparison/reporting
src/boosting_worker.py                  isolated per-model CPU measurement
src/domain_reputation.py                versioned offline popularity lookup and tenant policy
src/reputation_experiment.py            matched training/development LightGBM ablation
src/reputation_runtime.py               separately versioned experimental CPU inference
src/context_features.py                 normalized text and static hostname/page/form context
src/context_data.py                     pinned TRAIN expansion and six-identity quarantine
src/context_experiment.py               four-stage, four-family fixed-preset experiment
src/context_worker.py                   separate training-only and frozen-assessment workers
src/context_runtime.py                  frozen 35/59-input CPU bundle inference
src/diverse_extract.py                  pinned Phish360 static extraction/cohort proxies
src/diverse_data.py                     quarantine, splits and nested benign-group sampling
src/benign_learning.py                  fixed learning curves and paired final assessment
src/targeted_acquire.py                 public SSO archive / platform-demo capture provenance
src/targeted_data.py                    exact IdP screen and tenant-aware group splits
src/targeted_experiment.py              validation-only benign weighting and frozen assessment
scripts/build_notebook.py               deterministic notebook builder
tests/test_features.py                  URL/HTML and leakage-grouping checks
notebooks/01_phreshphish_eda.ipynb
artifacts/charts/                       forty PNG/SVG figure pairs
artifacts/reports/                      aggregate CSV/JSON evidence
artifacts/phreshphish_eda_artifacts.zip  aggregate-only Colab export
artifacts/delivery/                     packaged notebook/report copies for sharing
data/raw/                              private verified source cache
data/derived/                          private numeric row cache and provenance
data/reputation/                       private dated ranking and SQLite index
work/                                  private runtime and execution logs
```

The supplied `.gitignore` excludes raw/row-level data, the runtime, caches and credentials. The research workspace is maintained separately from the public serving repository.

## Next experiment

Broaden the training sampling beyond file-size-selected shards, audit labels and near-duplicate kits, and create a frozen domain/time evaluation before choosing a model or operating threshold. Compare tabular, encoder and decoder systems on that common evaluation, including benign login/SSO hard negatives, adversarial content changes, false alarms and tool/latency costs.
