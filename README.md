# Phishing detection with HTML and URL

CPU phishing detection with **LightGBM v4**, using 59 static URL, hostname, HTML and form features. V4 is the project's selected serving model. The repository includes the frozen inference bundle, training/evaluation notebooks and aggregate research results.

The detector accepts a URL and **already captured HTML**. It does not visit the URL, execute JavaScript, submit forms or perform live reputation checks.

**Try the [Hugging Face Gradio app](https://huggingface.co/spaces/mldscz/phishing_detection_html_url).** Submit a page URL and pasted HTML or a UTF-8 HTML file. Use public or synthetic captures, remove credentials and personal data, and inspect the capture warnings. Scores are uncalibrated; a negative result does not establish safety. The Space is hosted on ZeroGPU; the LightGBM model uses CPU, while its required hosting wrapper allocates a GPU and is subject to ZeroGPU queueing/quota.

## Selected model and evaluation

| Saved model | Precision | Recall | F1 | Benign false-positive rate | FP / misses |
|---|---:|---:|---:|---:|---|
| **V4 — current default** | **95.18%** | **85.57%** | **90.12%** | **3.65%** | **3,327 / 11,085** |
| V5 — targeted benign experiment | 94.98% | 85.02% | 89.73% | 3.78% | 3,449 / 11,503 |

Both were evaluated at **threshold 0.5** on the same **168,060 PhreshPhish test pages**: 91,260 benign and 76,800 phishing. V4 was selected after reviewing these results. The benchmark was inspected during project development; these are historical regression results, **not an untouched production or forward-time test**.

Outside the available training/validation identity groups, v4 reaches **93.30% precision and 83.90% recall** on 109,588 pages. A more conservative ICANN-root grouping leaves 94,672 pages, with **90.14% precision and 76.60% recall**. Support counts, overlap audits, paired bootstrap intervals and behavior slices are in [notebook 12](notebooks/12_full_original_test.ipynb) and [the full report](artifacts/reports/full_official_v6.json).

![Full original-test comparison](artifacts/charts/39_full_official_v6_quality.png)

V5 reduced false positives on certain query and hosted-page slices but regressed overall. Its experiments remain here as research history; **v5 weights are not the default or included release**.

## Run inference locally

For the interactive URL + HTML interface, install `requirements-app.txt` and run `python app.py`, then open `http://127.0.0.1:7860`. It supports pasted HTML or UTF-8 file upload, shows capture-quality warnings and server inference time, and uses the original V4 threshold. See the [Gradio and Hugging Face deployment guide](docs/DEPLOYMENT.md).

Use Python 3.12 and a virtual environment. No GPU, account token or dataset download is required for inference.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-inference.txt
python predict.py --url "https://example.org/documentation" --html-file examples/documentation.html
```

```python
from phishing_detector import PhishingDetector

detector = PhishingDetector()  # model/ is the frozen v4 bundle
result = detector.predict(
    "https://example.org/documentation",
    "<html><body><h1>Documentation</h1><p>A synthetic example.</p></body></html>",
)
print(result["is_phishing"], result["score"])
```

`score` is an **uncalibrated classifier score**, not a verified probability of fraud. The result includes the fixed threshold and capture-quality flags. The HTML parsing prefix is capped at **256 KiB of UTF-8**; quality flags identify truncation, missing HTML and parse warnings. Inspect these flags when consuming predictions.

The loader verifies all declared bundle files, feature order and pinned package versions before inference. Load only trusted bundles: the fitted imputer uses `joblib` serialization.

## Model and data provenance

V4 was trained on **30,213 examples**, combining expanded PhreshPhish training coverage with group-quarantined Phish360 examples. It uses 200 boosting rounds, 15 leaves, learning rate 0.05, L2=1 and training-only class balancing. Its original weights, imputer, extractor and threshold are preserved byte for byte under [`model/`](model/).

- [Model card](MODEL_CARD.md): feature semantics, training, evaluation, limitations and source terms.
- [Serving guide](docs/SERVING.md): input/output contract, restoration and operational boundaries.
- [Research history](docs/EXPERIMENTS.md): the full progression from the initial pilot to v4/v5 comparisons.
- [Data provenance](docs/DATA.md): source attribution and local-only data policy.

**Datasets stay local.** Raw HTML/URLs, dataset archives, row-level features, individual predictions, training memberships and credentials are excluded. Public reports contain aggregate statistics and provenance hashes. The included example HTML is synthetic, not a dataset capture.

Code authored for this project is MIT-licensed. That license **does not apply to model weights, source datasets or third-party captured content**. Model and dataset provenance/terms are documented in [MODEL_CARD.md](MODEL_CARD.md) and [NOTICE](NOTICE); this repository does not grant a separate commercial-use license for the model.

## Notebooks

| Notebook | Purpose |
|---|---|
| [01](notebooks/01_phreshphish_eda.ipynb) | Dataset exploration, feature candidates and baseline classifiers |
| [02](notebooks/02_boosting_benchmark.ipynb) | Random forest, XGBoost, LightGBM and CatBoost comparison |
| [03](notebooks/03_precision_optimization.ipynb) | Precision/recall operating points and model cost |
| [04](notebooks/04_official_test_evaluation.ipynb) | Original frozen official-test evaluation |
| [05](notebooks/05_lightgbm_false_positive_audit.ipynb) | False-positive diagnostics |
| [06](notebooks/06_domain_reputation.ipynb) | Offline reputation experiment |
| [07](notebooks/07_normalized_context.ipynb) | Normalized text and page/hostname/form context |
| [08](notebooks/08_feature_selection.ipynb) | Matched feature-group selection and ablation |
| [09](notebooks/09_compphish_external.ipynb) | Earlier model's CompPhish transfer assessment |
| **[10](notebooks/10_benign_learning_curves.ipynb)** | **V4 training-data expansion and learning curves** |
| [11](notebooks/11_targeted_benign.ipynb) | V5 hosted-app/SSO augmentation experiment |
| **[12](notebooks/12_full_original_test.ipynb)** | **Latest v4/v5 full-test comparison** |

Clean notebook sources are under `notebooks/`; charts and aggregate reports are under `artifacts/`. Executed copies and row-level diagnostics stay in the local research workspace. Most later notebooks read completed aggregates. Exact training replay requires the local dataset/identity caches and, for historical experiments, earlier model bundles. The selected v4 inference path works independently of those research assets.

## Research and tests

```bash
python -m pip install -r requirements-external.txt
python -m unittest discover -s tests -v
```

The research dependency files retain the versions used in the lab; `requirements-inference.txt` installs only the selected bundle's runtime. A GitHub Actions workflow checks the tests and model restoration without downloading datasets.

V4 is the owner's current serving choice. Static-page scores do not establish domain ownership, OAuth consent safety or legitimacy of an entire application. Known weaknesses include benign login/hosted-page false positives, capture-mode shifts, imperfect labels and weaker performance on unfamiliar groups. Use the documented results and quality flags when deciding how predictions affect users.
