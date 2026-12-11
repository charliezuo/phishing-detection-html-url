# LightGBM v4 model card

## Selected serving release

The owner selected **LightGBM v4 / full augmentation** as this repository's current serving default after comparing v4 and the later v5 experiment. This selection is separate from independent production qualification. The original bundle's research-status metadata is preserved.

- Binary target: `0 = benign`, `1 = phishing`.
- Inputs: URL string and already captured HTML string.
- Representation: 59 static numeric URL/hostname/page/form features.
- Model: 200 LightGBM boosting rounds, 15 leaves, learning rate 0.05, minimum leaf size20, L2=1, balanced training weights, seed42, CPU inference.
- Training rows: **30,213**.
- Feature extractor: `normalized_context_v2`, bundled snapshot.
- Decision rule: classifier score **>=0.5** is phishing.
- Parsing cap: 262,144 bytes of the UTF-8 HTML prefix. Full input length and quality metadata are also measured.
- Native model: **358,971 bytes**. Package/runtime memory is additional.
- [Frozen manifest](model/manifest.json) specifies every required payload hash, software version, feature order and threshold provenance.

The score is not calibrated to real-world phishing prevalence. A legitimate hostname, HTTPS or shared-host suffix is not a safe-page override. Inference does not fetch the URL, execute page scripts, authenticate, inspect external reputation or validate ownership.

## Training

V4 combines expanded PhreshPhish training coverage with Phish360 train/validation-source examples. Six-identity group quarantine, duplicate handling, fixed validation and cohort-stratified benign learning curves are documented in [notebook10](notebooks/10_benign_learning_curves.ipynb) and [its aggregate report](artifacts/reports/benign_learning_v4.json). The full augmentation was prespecified for final assessment; hyperparameters and threshold were not searched against that test.

The original35 inputs are retained, but visible text/title and login-keyword rates use normalized whitespace. Twenty-four additional features describe private-aware hostname structure, capture coverage, app/challenge hints and static form/password-control context. Labels, dates, language, source shard, target-brand metadata and grouping hashes are excluded from predictors.

## Evaluation

At threshold0.5 on all **168,060 original PhreshPhish test observations**:

| Metric | V4 |
|---|---:|
| Precision | 95.18% |
| Recall | 85.57% |
| F1 | 90.12% |
| Accuracy | 91.42% |
| Benign FPR | 3.65% |
| True positives / false positives | 65,715 /3,327 |
| True negatives / misses | 87,933 /11,085 |

The test contains91,260 benign and76,800 phishing pages. It has been inspected during development, and model iterations were informed by previous error analyses. Treat these as historical regression results. This is not a temporal-forward, untouched production, or adversarial-robustness benchmark.

On109,588 pages outside both models' available training/validation identity components, v4 reaches93.30% precision and83.90% recall. Adding conservative ICANN-root identity links leaves94,672 pages:90.14% precision and76.60% recall. The class mix also differs between populations; the full [report](artifacts/reports/full_official_v6.json) includes support, overlap, paired bootstrap differences and capture-quality slices.

On the separate Phish360 official2,771-page assessment, v4 reached93.10% precision and90.17% recall. Capture dates there are2020–2023; it is a cross-corpus assessment, not a forward-time test. Do not attribute notebook09's earlier classifier results to v4: it assessed a different, pre-augmentation model.

## Known limitations

- Benign authentication and hosted-app pages can be flagged. In the original full test, v4 flags13/52 benign query URLs and204/249 benign hosted-tenant proxies. Those cohorts have limited support and are not independent security adjudications.
- Static HTML can miss JavaScript-created controls, browser DOM repair, redirects and the behavior of a full OAuth/SSO flow. External CSS visibility is not resolved.
- Prefix truncation, challenge pages and collection differences can affect predictions. Missing/truncated/failed-parse flags remain in outputs; warnings are not removed from aggregate primary metrics.
- Dataset labels can be wrong, exact identities cannot remove every similar kit, and earlier test inspection limits generalization claims.
- Precision at a different phishing prevalence can differ substantially. This model is not a verification service for domain ownership, email safety, OAuth consent or financial transactions.

## Model rights and source attribution

- **PhreshPhish**: dataset revision `eca603e0ecd4f698f8d4d226c088659e72681239`, source card CC BY4.0; [dataset](https://huggingface.co/datasets/phreshphish/phreshphish), Dalton et al., [PhreshPhish](https://arxiv.org/abs/2507.10854).
- **Phish360**: [author dataset page](https://web.cs.hacettepe.edu.tr/~selman/phish360-dataset/) and author-provided Parquet release; academic research/attribution terms. Cite Almakhamreh & Bozkir (2026), [CrossPhire](https://doi.org/10.3390/app16020751).

Model weights are included for reproducibility. The repository's MIT license applies to project-authored code, not weights or source datasets. No separate commercial-use license for the model is granted or asserted here. Upstream dataset terms and rights in third-party captured content remain separate. Raw source captures are not redistributed.
