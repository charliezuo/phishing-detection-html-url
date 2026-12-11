# Serving the selected v4 model

`phishing_detector.PhishingDetector` is the stable entry point; `predict.py` is a local-file CLI. Both load `model/` and preserve the frozen weights, imputer,59-column feature order, extractor and0.5 threshold.

## Input contract

Pass the actual capture URL and its HTML as strings. The URL is measured as data; the detector makes no HTTP/DNS/reputation requests. UTF-8 local files are read with replacement for undecodable bytes by the CLI. In a service, choose and document a capture/decoding policy rather than silently replacing missing pages with safe labels.

Parsing uses a256KiB UTF8 prefix; this is not an application request-size limit. A server wrapper should set explicit request/body limits, timeouts and concurrency appropriate to its deployment. Keep live fetching separate from classification, particularly for untrusted destinations. This repository does not create a web crawler or deploy a service.

## Output contract

`predict()` returns `model_release`, `is_phishing`, `score`, `threshold`, `score_is_calibrated_probability` and capture-quality flags (`html_truncated`, `html_missing`, `html_parse_failed`, `body_seen`, `capture_fraction`). The original model's research-status string is retained as provenance.

The boolean uses `score >=0.5`. Uncalibrated scores are not verified fraud probabilities. Decide explicitly how your application handles capture warnings, borderline scores and cases requiring review.

## Restore and verify

Install `requirements-inference.txt`. The exact package versions are pinned in `model/runtime_requirements.txt`; the loader checks them and payload SHA256 hashes. Keep `model/**` byte-identical: `.gitattributes` prevents automatic newline rewriting. Load only a trusted release because `joblib` can execute code while restoring an imputer.

Validation before publication checks the copied bundle against the original lab bundle, verifies saved model probabilities and runs the unit suite. CI runs synthetic tests and a model-restoration smoke check without downloading datasets. No measured batch-scoring result is presented as network-service latency or request throughput.
