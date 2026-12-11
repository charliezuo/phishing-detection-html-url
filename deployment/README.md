---
title: Phishing Detection V4
emoji: 🛡️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.32.0
python_version: '3.12'
app_file: app.py
suggested_hardware: cpu-basic
pinned: false
short_description: URL and HTML phishing detection with LightGBM V4
---

# Phishing Detection V4

Gradio demo for the frozen 59-feature LightGBM V4 model. Submit a page URL together with pasted HTML or a UTF-8 HTML file. The model runs on CPU; it does not fetch the URL or execute/render submitted HTML.

This Space is hosted on ZeroGPU. Its required GPU-decorated handler allocates a GPU even though LightGBM uses CPU, so ZeroGPU queueing and user quota apply. The server inference timer excludes allocation, worker startup, queue wait and network time. Local runs use CPU directly without that wrapper.

The score is uncalibrated, and a negative decision does not establish safety. Known weaknesses include benign login/hosted-page false positives and capture-mode shifts. The 168,060-page historical benchmark was inspected during model development: precision 95.18%, recall 85.57%, threshold 0.5.

Maximum HTML submission: 2 MiB. Parsing uses the original 256 KiB UTF-8 prefix, with visible capture-quality flags. Submit public or synthetic content only; remove credentials and personal data. Uploads are temporary and periodically cleaned, and the app does not intentionally store prediction history. Hugging Face and Gradio infrastructure still process requests.

[Source and notebooks](https://github.com/charliezuo/phishing-detection-html-url) · [Model card](https://github.com/charliezuo/phishing-detection-html-url/blob/main/MODEL_CARD.md)

Project-authored code is MIT-licensed; model weights, source datasets and captured content have separate provenance and terms described in MODEL_CARD.md and NOTICE. This demo does not grant a separate commercial-use license for the model.
