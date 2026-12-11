"""Build a readable, self-contained notebook for local Python or Colab CPU."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import textwrap

ROOT=Path(__file__).resolve().parents[1]


def build():
    cells=[]
    def cell(kind,text):
        source=textwrap.dedent(text).strip()+'\n'
        item={'cell_type':kind,'id':hashlib.sha256((str(len(cells))+source).encode()).hexdigest()[:12],
              'metadata':{},'source':source.splitlines(keepends=True)}
        if kind=='code':
            ast.parse(source)
            item.update(execution_count=None,outputs=[])
        cells.append(item)
    md=lambda text:cell('markdown',text)
    code=lambda text:cell('code',text)
    pins=[line for line in (ROOT/'requirements.txt').read_text().splitlines() if line and not line.startswith('#')]
    feature_source=(ROOT/'src/features.py').read_text(encoding='utf-8')
    feature_hash=hashlib.sha256(feature_source.encode()).hexdigest()
    md('''
        # PhreshPhish: exploratory features for an adversarial phishing detector

        **Goal:** understand the data, find plausible URL/HTML features, and evaluate a small tabular baseline before encoder/decoder training.

        This notebook uses the **training split only**, pinned to an immutable Hugging Face revision. The default pilot samples 5,000 rows uniformly from three budget-selected training shards. **Shard selection is a convenience sample, not a representative sample of the corpus.** All internal validation is exploratory and inspected. The official test split is left untouched.

        **Outputs:** ten figures (PNG/SVG), aggregate CSV/JSON reports, and a private local numeric feature cache. HTML and URLs are read as untrusted strings; no page scripts run and no recorded URL is visited. Raw HTML/URLs are not displayed in notebook outputs or retained in the feature table.

        Source: [PhreshPhish dataset card](https://huggingface.co/datasets/phreshphish/phreshphish), [paper](https://arxiv.org/abs/2507.10854). The card specifies CC BY 4.0 and anti-phishing research use.
    ''')
    md('''
        ## 1. CPU setup and paths

        Run on a **CPU runtime**; no GPU, token or login is required. The first execution installs packages and downloads roughly **374 MiB** of pinned training Parquet data. Plotting/extraction caches stay inside this project. On Colab, download the final aggregate ZIP before the runtime ends. Keep the private raw/feature caches out of a public repository.

        The helper functions are included below so this one notebook works when uploaded on its own. Set `INSTALL_PACKAGES=False` only if this environment already has the pinned dependencies.
    ''')
    code(textwrap.dedent('''
        import importlib.metadata
        import json
        import os
        from pathlib import Path
        import subprocess
        import sys

        INSTALL_PACKAGES = True
    ''')+'\nREQUIREMENTS = '+repr(pins)+'\n'+textwrap.dedent('''
        if INSTALL_PACKAGES:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *REQUIREMENTS])
        here=Path.cwd()
        if (here/'src/features.py').exists():
            PROJECT_ROOT=here
        elif (here.parent/'src/features.py').exists():
            PROJECT_ROOT=here.parent
        else:
            PROJECT_ROOT=here/'phishing-adversarial-lab'
        PROJECT_ROOT.mkdir(parents=True,exist_ok=True)
        for folder in ('work','data/raw','data/derived','artifacts/charts','artifacts/reports'):
            (PROJECT_ROOT/folder).mkdir(parents=True,exist_ok=True)
        os.environ['MPLCONFIGDIR']=str(PROJECT_ROOT/'work/matplotlib')
        os.environ['MPLBACKEND']='module://matplotlib_inline.backend_inline'
        print('Project folder:',PROJECT_ROOT.name)
        print('CPU workflow. No external pages are visited.')
    '''))
    code(textwrap.dedent('''
        CONFIG={
            'revision':'eca603e0ecd4f698f8d4d226c088659e72681239',
            'n_shards':3,
            'max_download_bytes':420*1024**2,
            'n_rows':5000,
            'seed':42,
            'max_html_bytes':262144,
            # Optional explicit training shards. None selects the smallest ones.
            'shard_paths':None,
        }
        REBUILD_FEATURES=False
    ''')+'\nFEATURE_EXTRACTOR_SHA256 = '+repr(feature_hash)+'\n'+textwrap.dedent('''
        VERSIONS={name:importlib.metadata.version(name) for name in
                  ['numpy','pandas','matplotlib','scikit-learn','pyarrow','tldextract','httpx']}
        display(CONFIG,VERSIONS)
    '''))
    md('''
        ## 2. URL measurements (offline)

        Candidate predictors include URL/host/path/query length, depth, subdomains, digit ratio, hostname entropy, encoded characters, HTTPS, IP/punycode/user-info indicators and credential-related terms.

        No one signal determines phishing: legitimate SSO, security articles and account pages can contain suspicious-looking terms. The public-suffix parser uses its **bundled offline snapshot**, including private suffixes such as hosted-site domains. Domains/URLs are stored only as grouping hashes.
    ''')
    before,after=feature_source.split('class StaticPage(HTMLParser):',1)
    code(before)
    md('''
        ## 3. Static HTML measurements and quality flags

        The parser counts forms, password/hidden inputs, external form destinations, external/empty links, scripts, iframes, refresh metadata, visible text and login terms. External means a different registrable domain, not simply a different subdomain.

        Parsing is limited to a **256 KiB UTF-8 prefix**; complete HTML length and full/prefix hashes are retained for audit/grouping. Missing/truncated/failed HTML is flagged and charted. These flags, target-brand metadata, dates, languages, IDs and shard names are **excluded from model predictors**. A static prefix cannot establish rendered behavior or JavaScript destinations.

        If you edit the extractor, set `REBUILD_FEATURES=True` to refresh the feature cache.
    ''')
    code('class StaticPage(HTMLParser):'+after)
    md('''
        ## 4. Verify sources and build a bounded training pilot

        Source files are pinned by repository revision, upstream SHA-256 and byte size. The budget is checked **before downloading**. Sampling is seeded and uniform across rows in the selected files; classes are not artificially balanced. This estimates relationships inside this pilot only.
    ''')
    data_source=(ROOT/'src/dataio.py').read_text(encoding='utf-8').split('# In the notebook')[0]
    code(data_source)
    code('''
        import hashlib
        feature_path=PROJECT_ROOT/'data/derived/pilot_features.parquet'
        manifest_path=PROJECT_ROOT/'data/derived/source_manifest.json'
        cache_key=hashlib.sha256(json.dumps({'config':CONFIG,'extractor':FEATURE_EXTRACTOR_SHA256},sort_keys=True).encode()).hexdigest()
        cached=json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}
        cache_ok=(not REBUILD_FEATURES and feature_path.exists() and cached.get('cache_key')==cache_key
                  and sha_file(feature_path)==cached.get('feature_table_sha256'))
        if cache_ok:
            manifest=cached
            df=pd.read_parquet(feature_path)
            print('Verified private feature cache reused.')
        else:
            manifest=download_train_files(PROJECT_ROOT,revision=CONFIG['revision'],n_shards=CONFIG['n_shards'],
                max_download_bytes=CONFIG['max_download_bytes'],shard_paths=CONFIG['shard_paths'])
            df=sample_features(PROJECT_ROOT,manifest,n_rows=CONFIG['n_rows'],seed=CONFIG['seed'],max_html_bytes=CONFIG['max_html_bytes'])
            df.to_parquet(feature_path,index=False)
            manifest.update(cache_key=cache_key,feature_extractor_sha256=FEATURE_EXTRACTOR_SHA256,
                feature_table_sha256=sha_file(feature_path),sampling_config=CONFIG)
            manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        assert manifest['official_test_split_accessed'] is False
        assert not set(FEATURES)&{'y','label','target_available','collection_date','source_shard','sample_id'}
        display(pd.DataFrame(manifest['files'])[['path','bytes','rows']],df['label'].value_counts().rename('sampled_pages'))
        display(df[['label','source_shard',*URL_FEATURES[:4],*HTML_FEATURES[:4]]].head())
    ''')
    analysis=(ROOT/'src/analysis.py').read_text(encoding='utf-8').split("\nif __name__!='__main__':")[0]
    first,plot=analysis.split('def plot_style():',1)
    code(first)
    md('''
        ## 5. Sample quality, time coverage and class balance

        Look for label imbalances, shard-specific distributions, missing HTML, truncation and collection-month differences. A convenient pilot can confound class with source/time. These are reasons to expand sampling before claiming generalization. The login-keyword features use English terms; inspect language coverage before using this pilot for an English-only model.
    ''')
    code('def plot_style():'+plot)
    code('''
        plot_style()
        CHARTS=PROJECT_ROOT/'artifacts/charts'
        display(pd.Series(audit(df),name='pilot_audit'))
        display(summarize_quality(df))
        display(pd.crosstab(df.language,df.label).assign(total=lambda t:t.sum(axis=1)).sort_values('total',ascending=False).head(10))
        quality_chart(df,CHARTS)
        plt.show()
    ''')
    md('''
        ## 6. URL feature distributions

        ECDF curves compare the *fraction within each class* at or below a value. Length features are `log(1 + characters)`; ratios are in `[0,1]`. Separation is an association in this sample, not proof of maliciousness. HTTPS is not a safe-page certificate.
    ''')
    code('''
        distribution_chart(df,['url_log_chars','host_log_chars','path_depth','url_digit_ratio','host_entropy','query_parameter_count'],
                           CHARTS,'02_url_features','URL features: where do the label distributions differ?')
        plt.show()
    ''')
    md('''
        ## 7. HTML feature distributions and indicator rates

        Check whether external form destinations and credential inputs contribute beyond simple page size. Missing/capped HTML, benign login pages and JavaScript-heavy sites can produce misleading differences.
    ''')
    code('''
        distribution_chart(df,['html_log_chars','visible_log_chars','form_count','password_input_count','external_form_ratio','script_char_ratio'],
                           CHARTS,'03_html_features','HTML features: structural cues and capture artifacts')
        plt.show()
        binary_chart(df,CHARTS)
        plt.show()
    ''')
    md('''
        ## 8. Leakage and correlated measurements

        `target` describes the phishing brand and can leak the answer through its availability. It must never enter a baseline classifier. Shards/dates/IDs are provenance, not predictors. Components connect registrable domains, normalized URLs and exact complete/prefix HTML, preventing these identities from crossing the internal split.

        This still does not detect all near-duplicate phishing kits or prove a future-time split. Correlated length/count features can share apparent importance.
    ''')
    code('''
        leakage_chart(df,CHARTS)
        plt.show()
        correlation_chart(df,CHARTS)
        plt.show()
    ''')
    md('''
        ## 9. Logistic baselines, boosting and bagging

        Compare a label-prior dummy model, URL-only logistic regression, URL+HTML logistic regression, histogram gradient boosting, AdaBoost, bagged decision trees and random forest. Every ensemble uses the same 35 URL+HTML features and exactly the same grouped rows as the combined logistic baseline. Imputation/scaling fits on training rows only. One fixed grouped split is used, without trying seeds for a better score. Identical URL/HTML conflicts are removed; exact duplicates are deduplicated.

        Presets are fixed before evaluation: histogram boosting uses 200 iterations, learning rate 0.05, 15 leaves and L2=1; AdaBoost uses 200 depth-2 trees at learning rate 0.1; bagging uses 200 trees with 80% bootstrap samples and leaf minimum 3; random forest uses 200 trees, sqrt feature subsampling and leaf minimum 2. Class balancing uses training labels only. Histogram boosting's internal random early-stopping split is disabled. Estimators use one Python job and one native CPU thread. No validation hyperparameter search is performed.

        This validation is inspected during EDA, so it is a development diagnostic. Threshold 0.5 is fixed, and balanced-class scores are **not calibrated production probabilities**. Do not claim low false-alarm performance from a small benign sample. If groups leave one label absent, expand the sample; do not switch to a leaky random row split.
    ''')
    code('''
        result=fit_baselines(df,seed=CONFIG['seed'])
        display(result['split_audit'])
        display(result['metrics'].round(4))
        display(result['ranking'].head(15).round(4))
        display(pd.DataFrame(result['complete_html_sensitivity']))
        baseline_charts(result,CHARTS)
        plt.show()
        ensemble_charts(result,CHARTS)
        plt.show()
    ''')
    md('''
        ## 10. Interpret the evidence and choose the next baseline

        Use these questions to guide the next experiment:

        1. Does URL+HTML improve average precision or recall **without increasing false alarms** relative to URL-only?
        2. Are the strongest signals mostly page-size/capture artifacts? Does performance change on complete HTML?
        3. Are important features stable across shards, collection periods and held-out brands/domains?
        4. Which benign login/SSO pages create false positives? Which phishing pages lack credential forms?
        5. Does a simple tabular model provide a strong cost/latency baseline before an encoder or decoder?

        Permutation importance measures validation sensitivity under shuffling, not causal security evidence. It is shown for logistic regression, histogram boosting and random forest. Negative/small values can be noise; correlated predictors can hide each other's contributions. Fit and batch-scoring times are one local CPU observation, not service request latency or a production throughput benchmark. Scoring uses already-extracted feature rows: it includes matrix imputation/scaling, but excludes URL/HTML extraction, downloads, queues and networking. All model scores remain uncalibrated. No weights or thresholds should be selected using the official test split.

        Next: broaden the training sampling; audit near duplicates, labels and time coverage; reserve a final group/time holdout; then compare tabular, encoder and decoder systems on a shared frozen evaluation. This notebook performs no neural fine-tuning or live-page scanning.
    ''')
    code('''
        summary=export_reports(df,manifest,result,PROJECT_ROOT)
        summary['software_versions']=VERSIONS
        summary['feature_extractor_sha256']=FEATURE_EXTRACTOR_SHA256
        report_path=PROJECT_ROOT/'artifacts/reports/eda_summary.json'
        report_path.write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
        print('Saved charts:',len(list(CHARTS.glob('*.png'))))
        print('Reports:',report_path.parent)
        print('Official test accessed:',summary['official_test_split_accessed'])
    ''')
    md('''
        ## 11. Export aggregate artifacts (no raw pages or row-level features)

        The ZIP includes only chart PNG/SVG files and aggregate JSON/CSV reports. The raw Parquet cache, numeric row-level cache, domains/URLs, HTML and credentials are excluded. Colab offers the ZIP as a download.
    ''')
    code('''
        import zipfile
        archive_path=PROJECT_ROOT/'artifacts/phreshphish_eda_artifacts.zip'
        with zipfile.ZipFile(archive_path,'w',zipfile.ZIP_DEFLATED) as archive:
            for directory in (PROJECT_ROOT/'artifacts/charts',PROJECT_ROOT/'artifacts/reports'):
                for path in sorted(directory.iterdir()):
                    if path.is_file() and path.suffix in {'.png','.svg','.json','.csv'} and path.name!='delivery_validation.json':
                        archive.write(path,arcname=str(path.relative_to(PROJECT_ROOT/'artifacts')))
        print('Aggregate export:',archive_path)
        if 'google.colab' in sys.modules:
            from google.colab import files
            files.download(str(archive_path))
    ''')
    return {'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python'},'colab':{'name':'01_phreshphish_eda.ipynb','provenance':[]}},'nbformat':4,'nbformat_minor':5}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');args=parser.parse_args()
    output=ROOT/'notebooks/01_phreshphish_eda.ipynb'
    content=json.dumps(build(),ensure_ascii=False,indent=1)+'\n'
    if args.check:
        assert output.read_text(encoding='utf-8')==content,'Notebook is stale'
        print('Notebook is deterministic and all Python cells parse.')
    else:
        output.parent.mkdir(parents=True,exist_ok=True);output.write_text(content,encoding='utf-8')
        print('Built notebook:',len(build()['cells']),'cells')
