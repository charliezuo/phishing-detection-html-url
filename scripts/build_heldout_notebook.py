"""Build the reference notebook for running frozen local models on official test."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import textwrap

ROOT=Path(__file__).resolve().parents[1]


def build():
    cells=[]
    def add(kind,text):
        source=textwrap.dedent(text).strip()+'\n'
        cell=dict(cell_type=kind,id=hashlib.sha256((str(len(cells))+source).encode()).hexdigest()[:12],metadata={},source=source.splitlines(keepends=True))
        if kind=='code':
            ast.parse(source)
            cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    add('markdown','''
        # Full official-test assessment of frozen phishing classifiers

        Evaluate the previously selected XGBoost, LightGBM and CatBoost versions and the unchanged random-forest benchmark on **every row of the official PhreshPhish test split**. Original boosters at threshold 0.5 are controls. Additional safer policies and the selected CatBoost model at 0.5 are diagnostics, not candidates to select using test outcomes.

        **Freeze:** the plan records exact local native-model/imputer/schema/bundle SHA-256 hashes and the development-selected thresholds before test content access. Models are loaded, never refitted. Thresholds are applied unchanged. The recall-loss guard compares each precision version with its own original model **on the same test rows**.

        **Sources:** 21 Parquet files, 8.55 GiB compressed, pinned revision `eca603e0ecd4f698f8d4d226c088659e72681239`; every upstream SHA-256/size is verified. The test has 168,060 rows. Every row remains in the primary assessment, including duplicates and invalid URL flags. A separate exact-identity novelty subset is diagnostic.

        CPU only. Downloading and static HTML extraction dominate runtime. No recorded URL is visited, and no HTML or JavaScript is executed. The parser cap remains 256 KiB; full HTML is also hashed for identity auditing.
    ''')
    add('markdown','''
        ## 1. Requirements and existing artifacts

        Open this notebook **inside the project checkout** with the pinned `requirements-boosting.txt` environment. It uses project modules and the private models produced by notebook 03. It does not embed/upload model binaries or retrain them. Unlike notebooks 01–03, this notebook is not a standalone Colab upload: the source checkout, frozen plan and matching private model artifacts must be present.

        Expected paths: `artifacts/reports/heldout_test_plan.json`, `artifacts/models/boosting_benchmark/`, and `artifacts/models/precision_experiment/optimized/`. Raw test sources and row-level caches remain private under `data/`; predictions stay private under `artifacts/models/heldout_test/`. Downloads/extraction and scoring resume only through verified caches. No access token or GPU is needed.
    ''')
    add('code','''
        import os
        from pathlib import Path
        import sys
        import json
        here=Path.cwd()
        PROJECT_ROOT=here if (here/'src/heldout_test.py').exists() else here.parent
        assert (PROJECT_ROOT/'src/heldout_test.py').exists(),'Open inside the phishing-adversarial-lab project'
        sys.path.insert(0,str(PROJECT_ROOT/'src'))
        os.environ['MPLCONFIGDIR']=str(PROJECT_ROOT/'work/matplotlib')
        import pandas as pd
        import matplotlib.pyplot as plt
        from dataio import sha_file
        from analysis import plot_style
        from heldout_test import evaluate_frozen_test,heldout_charts,export_heldout_artifacts,assert_frozen
        plan_path=PROJECT_ROOT/'artifacts/reports/heldout_test_plan.json'
        plan=json.loads(plan_path.read_text(encoding='utf-8'))
        PLAN_SHA256=sha_file(plan_path)
        assert_frozen(PROJECT_ROOT,plan,PLAN_SHA256)
        display(pd.DataFrame(plan['policies'])[['model','variant','threshold','primary']])
        print('Frozen plan SHA-256:',PLAN_SHA256)
        print('Full source download GiB:',sum(f['size'] for f in plan['test_files'])/1024**3)
    ''')
    add('markdown','''
        ## 2. Run once, or inspect verified completed results

        Set `RUN_EVALUATION=True` for the full evaluation/resume path. On an already completed project the default reads completed reports and verifies every prediction score hash and frozen model artifact. Reading a prior report does not rerun CPU timings; historical measurements are labeled as such. Running again reuses verified raw/features/predictions and does not refit or retune.

        During the initial run, two independent workers download/parse separate shards; score workers subsequently run sequentially with one native CPU thread. Prediction workers receive a numeric feature matrix without labels. Dataset metadata is excluded from the 35 predictor columns.
    ''')
    add('code','''
        RUN_EVALUATION=False
        completed=PROJECT_ROOT/'artifacts/reports/heldout_test_results.json'
        if RUN_EVALUATION:
            result=evaluate_frozen_test(PROJECT_ROOT,download_workers=2)
        else:
            assert completed.exists(),'Run scripts/run_heldout_test.py or set RUN_EVALUATION=True first'
            result=json.loads(completed.read_text(encoding='utf-8'))
            assert result['frozen_plan_sha256']==PLAN_SHA256
            assert_frozen(PROJECT_ROOT,plan,PLAN_SHA256)
            for relative,digest in result['score_sha256'].items():
                assert sha_file(PROJECT_ROOT/relative)==digest,'Saved test predictions changed'
            print('Verified completed full-test assessment. Earlier CPU timings reused; models not refitted.')
        assert result['official_test_split_accessed'] and result['full_official_test']
        assert not result['classifiers_refitted'] and not result['thresholds_retuned']
        display(pd.Series(result['quality'],name='official_test_quality'))
        display(result['identity_audit'])
    ''')
    add('markdown','''
        ## 3. Detection quality and recall guard

        Precision, recall, F1, accuracy, average precision, ROC-AUC, FPR and exact confusion counts use the observed test class balance. Precision should not be compared between development/test without considering prevalence shift. Reported confidence intervals resample connected domain/URL/exact full/prefix-HTML identity groups, 1,000 repetitions; they do not establish future or adversarial reliability.

        The primary table uses every official test row. The supplementary novelty subset excludes test components connected to any of the 5,000 development pilot identities, including transitive connections through other test pages. Completeness/truncation and month slices describe capture/time shifts; they are not used to select a threshold or model. Near-duplicate phishing kits remain incompletely audited.
    ''')
    add('code','''
        metrics=pd.DataFrame(result['metrics'])
        primary=metrics[metrics.subset.eq('full_official_test') & metrics.primary]
        display(primary[['model','variant','threshold','rows','phishing_prevalence','precision','recall',
            'f1','accuracy','average_precision','false_positive_rate','tp','fp','tn','fn',
            'recall_delta_pp_vs_original','within_5pp_recall_loss_on_same_test']].round(5))
        display(primary[['model','variant','precision_group_bootstrap_95_low','precision_group_bootstrap_95_high',
            'recall_group_bootstrap_95_low','recall_group_bootstrap_95_high']].round(5))
        display(metrics[metrics.subset.eq('novel_identity_components')][['model','variant','rows','precision','recall',
            'false_positive_rate','tp','fp','tn','fn']].round(5))
    ''')
    add('markdown','''
        ## 4. CPU performance and figures

        Models and feature extraction are unchanged. Scoring workers measure 200 warm single-row calls and seven batch repeats on a seeded 10,000-row test-feature subset. Full-test prediction time is a separate single elapsed measurement. Imputation is included; URL/HTML extraction, HTTP/network, queues, cold starts and concurrency are excluded. These are local CPU measurements, not service p95 or production RPS. RSS includes runtime/libraries/data; model ZIPs exclude the runtime and extractor.

        Exactly identical native-classifier and imputer hashes share prediction arrays/timings, explicitly recorded in the report. This avoids redundant measurement of the same learned model; different policies still have separately computed metrics.
    ''')
    add('code','''
        display(pd.DataFrame(result['latency_footprint']).round(4))
        plot_style()
        heldout_charts(result,PROJECT_ROOT)
        plt.show()
    ''')
    add('markdown','''
        ## 5. Export and interpretation

        Export aggregate reports/charts only. Raw pages, URLs, row-level features/predictions and model binaries remain excluded. The exact frozen evaluation plan is included for auditability.

        **The official test is now inspected.** Do not improve models/thresholds using these outcomes and continue calling them unbiased official-test results. Subsequent changes should use training/development data, followed by a new independent domain/time assessment. Failure of a recall guard remains a reported result rather than a reason to retune on this test.
    ''')
    add('code','''
        assert_frozen(PROJECT_ROOT,plan,PLAN_SHA256)
        output=export_heldout_artifacts(PROJECT_ROOT)
        print('Aggregate-only export:',output.name)
        print('Official test rows:',result['quality']['rows'])
        print('Models refitted:',result['classifiers_refitted'],'Thresholds retuned:',result['thresholds_retuned'])
    ''')
    return dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
                language_info=dict(name='python')),nbformat=4,nbformat_minor=5)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    target=ROOT/'notebooks/04_official_test_evaluation.ipynb'
    content=json.dumps(build(),ensure_ascii=False,indent=1)+'\n'
    if args.check:
        assert target.read_text(encoding='utf-8')==content
        print('Official-test notebook deterministic; code cells parse.')
    else:
        target.write_text(content,encoding='utf-8')
        print('Built official-test reference notebook:',len(build()['cells']),'cells')
