# Data sources and local-only artifacts

No dataset captures or row-level outputs are tracked. `.gitignore` excludes `data/`, `work/`, private artifacts, Parquet/NumPy caches, dataset archives, credentials and non-release serialized models. The only allowed `joblib` artifact is the selected serving bundle's fitted imputer.

PhreshPhish's source card specifies CC BY4.0 and anti-phishing research use. Phish360's author provides academic-research/attribution terms. The selected v4 weights were trained using these two sources. Consult [MODEL_CARD.md](../MODEL_CARD.md) and [NOTICE](../NOTICE) for source links and distinctions between code, model and dataset rights.

Other experiments used CompPhish v4, SSO-Monitor recordings and platform-curated hosted demos. Their source details and limitations remain in the aggregate reports and research history; those captures and v5 weights are not part of the published serving release.

Public results contain aggregate counts/metrics, model/source hashes, software pins and reproducible protocol descriptions. They exclude raw URLs, HTML, HAR traffic, individual sample predictions, per-row features and training memberships. `examples/documentation.html` is a newly authored synthetic fixture, not a captured dataset page.

Clean notebooks, figures and aggregate CSV/JSON reports are published. Executed notebooks and per-record acquisition/screening ledgers remain local; the public v5 report retains only aggregate reason counts. Source notebooks can download upstream training data when their instructions explicitly call for it; exact replay of later stages requires local caches and older model artifacts. Those are kept in the separate research workspace rather than committed to Git.
