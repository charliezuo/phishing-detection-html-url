# Gradio CPU app

Install Python 3.12, create a virtual environment, then run from the repository root:

```bash
python -m pip install -r requirements-app.txt
python app.py
```

Open http://127.0.0.1:7860. Supply the full page URL and choose pasted HTML or a UTF-8 file. The source selector is authoritative if both inputs contain content. The app does not visit URLs, resolve domains, execute scripts or render captured pages.

The frozen V4 bundle is loaded and verified before launch. The threshold remains 0.5. The score is uncalibrated, and “not flagged” does not mean safe. A 2 MiB submission limit bounds request work; the unchanged model parses the first 256 KiB of UTF-8 and exposes capture warnings. Server timing covers extraction, imputation and prediction, excluding upload, queue wait, startup and network time.

Inference uses one shared model, one active prediction and at most 16 queued jobs. This conservatively fits CPU Basic; it is not a measured requests-per-second guarantee. Temporary uploads are periodically cleaned. The app does not log request content or intentionally save prediction history. Hosting infrastructure still processes requests: use public or synthetic captures and remove credentials and personal data.

## Hugging Face Spaces

The deployment target is a separate public Gradio Space, `mldscz/phishing-detection-html-url`, on **cpu-basic**. This does not modify the existing PII Space. CPU Basic has no hourly hardware charge, but Hugging Face currently requires a PRO subscription for personal accounts creating a new Gradio compute Space. See the [official deployment requirements](https://huggingface.co/docs/huggingface_hub/guides/manage-spaces). The publisher does not subscribe, enable billing or select upgraded hardware.

After authenticating with the standard Hugging Face CLI on your own computer:

```bash
hf auth login
python scripts/publish_space.py          # review the explicit payload
python scripts/publish_space.py --publish
```

Never commit a token. Deployment credentials are not included in the Space; inference needs no token or external model downloads. `deployment/README.md`, `deployment/requirements.txt` and `deployment/packages.txt` become the Space's root files. Only the app, exact model bundle, dependency files and provenance documents are uploaded. Datasets, notebooks, captured HTML, row-level outputs, caches and credentials are excluded.

The Space uses Gradio 6.32.0 and Python 3.12. Linux `libgomp1` supports LightGBM's OpenMP runtime. If a Space of the same name already contains unrelated files or other hardware, the publisher stops instead of overwriting it or changing billing settings. Existing-project updates require the exact same frozen model bundle.

For API clients, call the named Gradio endpoint `/analyze` with URL, HTML text, optional file, and the HTML-source choice. Invalid inputs produce a user-facing error before model inference. See `app_backend.py` for the static input contract.
