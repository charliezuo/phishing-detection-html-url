"""Build a standalone CPU notebook for precision/recall/cost optimization."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import textwrap

from build_boosting_notebook import build as build_boosting

ROOT = Path(__file__).resolve().parents[1]


def build():
    cells = build_boosting()['cells'][:11]
    intro = '''# Precision-focused boosting with a five-point recall budget

Optimize XGBoost, LightGBM and CatBoost for phishing precision while allowing **at most 5 percentage points of recall loss** versus each original model. Keep random forest as the fixed reference. Compare threshold-only changes with a bounded six-preset search per library, and measure inference latency and disk footprint.

**Selection:** three domain/URL/full-HTML/prefix-HTML grouped folds inside the original 3,832 training rows. Every fold fits its own imputer and training-only class weights. Thresholds maximize a Wilson precision lower bound subject to recall targets relative to the reference model's training out-of-fold recall. A two-point OOF safety margin reduces the effective five-point allowance to three points during selection. Zero/two-point alternatives are reported too; the two-point margin makes the two-point alternative target the reference OOF recall.

**Assessment:** freeze all choices, then train selected models on all training rows and evaluate the existing 1,167-row development split. Report whether its recall actually stays within five points of the original validation recall. This is an empirical guard, not an unseen-data guarantee. No validation-threshold sweep or validation-based candidate selection occurs. Previous development results motivated this experiment; this split is already inspected and is not an untouched final test. The official test remains untouched.

The pilot and static 35-feature extractor match notebooks 01/02. No recorded URL is visited, and no HTML is executed. CPU only; a GPU is unnecessary.
'''
    cells[0]['source'] = intro.splitlines(keepends=True)
    cells[0]['id'] = hashlib.sha256(intro.encode()).hexdigest()[:12]

    def add(kind, source):
        source = textwrap.dedent(source).strip()+'\n'
        item = dict(cell_type=kind, id=hashlib.sha256((str(len(cells))+source).encode()).hexdigest()[:12],
                    metadata={}, source=source.splitlines(keepends=True))
        if kind == 'code':
            ast.parse(source)
            item.update(outputs=[], execution_count=None)
        cells.append(item)

    add('markdown', '''
        ## 5. Reproducible implementation

        The following readable source cells write the same modules used locally. Existing identical files are retained. Fresh notebooks include everything required; a prior notebook upload is unnecessary. Raw features, training OOF scores, validation scores and fitted models remain private under this project.

        Fixed search: reference (200 rounds/depth 4), compact (100/depth 3), regularized (300/depth 4/L2=10), unweighted reference, deeper regularized (250/depth 6/L2=10), shallow longer (400/depth 3/L2=5). LightGBM uses 2^depth−1 leaves, without a separate depth cap. All use learning rate 0.05, seed 42, one CPU thread, and no early stopping. This is a small preset search, not an exhaustive library comparison.
    ''')
    for name in ('features.py', 'analysis.py', 'boosting_worker.py', 'boosting_benchmark.py',
                 'precision_core.py', 'precision_worker.py', 'precision_experiment.py',
                 'precision_budget.py', 'precision_pipeline.py', 'precision_presentation.py'):
        source = (ROOT/'src'/name).read_text(encoding='utf-8')
        assert "'''" not in source
        add('markdown', '### '+name)
        add('code', "MODULE_SOURCE = r'''"+source+"'''\n"+textwrap.dedent(f'''
            module_path=PROJECT_ROOT/'src/{name}'
            module_path.parent.mkdir(parents=True,exist_ok=True)
            if not module_path.exists() or module_path.read_text(encoding='utf-8') != MODULE_SOURCE:
                module_path.write_text(MODULE_SOURCE,encoding='utf-8',newline=chr(10))
            print('Ready: {name}')
        '''))
    add('markdown', '''
        ## 6. Reference results and training-only search

        On a fresh project, the original four-model comparison is generated once, using fixed presets/threshold 0.5. Existing reference artifacts are retained. The new search workers receive only training features, training labels and training-fold assignments. A frozen-selection file is hashed before assessment workers receive validation data.

        The cache verifies implementation, features, group membership, software/platform and private asset hashes. Set `REUSE_PRECISION=False` to rerun search and timing. Reusing a verified cache displays the earlier measured experiment; it does not retrain.
    ''')
    add('code', '''
        sys.path.insert(0,str(PROJECT_ROOT/'src'))
        from analysis import plot_style
        from boosting_benchmark import evaluate_boosting_benchmark
        from precision_experiment import run_precision_experiment,export_precision_artifacts
        from precision_presentation import precision_charts
        if not (PROJECT_ROOT/'artifacts/reports/boosting_benchmark.json').exists():
            reference=evaluate_boosting_benchmark(df,PROJECT_ROOT,PROJECT_ROOT/'src/boosting_worker.py')
        REUSE_PRECISION=True
        result=run_precision_experiment(df,PROJECT_ROOT,reuse_cached=REUSE_PRECISION)
        from precision_budget import evaluate_recall_budget
        frontier=evaluate_recall_budget(PROJECT_ROOT)
        display(result['split'],pd.DataFrame(result['folds']))
        display(pd.DataFrame(result['operating_points'])[['model','variant','allowed_loss_pp','threshold','precision','recall',
            'recall_delta_pp','recall_guard_passed','false_positive_rate','tp','fp','tn','fn']].round(4))
    ''')
    add('markdown', '''
        ## 7. Production tradeoffs

        Selected candidates maximize training-OOF precision evidence; latency is measured and compared afterwards, with no invented production SLA. All reference/selected models share the same new timing harness: 200 single-row calls across different feature rows, warm p50/p95, seven full-batch repeats, one CPU thread, imputation and threshold included. **Feature extraction, HTTP/network, queues, cold starts and concurrency are excluded. These measurements cannot establish production RPS.** Threshold-only changes use the original model and add only a score comparison.

        Saved ZIP bundles contain the native model, imputer and ordered feature schema/threshold policy; runtime packages and extractor are excluded. Resident worker RSS is a snapshot including libraries/data, not peak or model-only serving memory. Selected bundles reload with exact prediction parity. Scores are not calibrated phishing probabilities.

        Precision depends on phishing prevalence. The scenario chart calculates implied precision at alternative prevalences *assuming measured TPR/FPR transfer unchanged*; it is not a deployment forecast. Group-bootstrap intervals describe this inspected validation set and do not remove selection/collection bias. The Wilson bound used in selection is a conservative ranking heuristic, not a group-adjusted confidence guarantee after searching candidates/thresholds.
    ''')
    add('code', '''
        import matplotlib.pyplot as plt
        table=pd.DataFrame(result['operating_points'])
        primary=table[table.variant.eq('optimized') & table.allowed_loss_pp.eq(5)]
        display(primary[['model','precision','recall','recall_delta_pp','recall_guard_passed',
            'precision_group_bootstrap_95_low','precision_group_bootstrap_95_high','fp','fn']].round(4))
        display(pd.DataFrame(result['latency_footprint']).round(4))
        print('Full recall budget: thresholds chosen from OOF training scores, without the safety margin')
        display(frontier.round(4))
        print('Descriptive best observed within the user five-point budget; post-assessment development summary')
        display(frontier[frontier.within_user_5pp_budget].sort_values(['precision','recall'],ascending=False).groupby('model',sort=False).head(1).round(4))
        display(pd.DataFrame(result['prevalence_scenarios']).drop(columns='assumption').round(4))
        plot_style()
        precision_charts(result,PROJECT_ROOT)
        plt.show()
    ''')
    add('markdown', '''
        ### Offline parsing plus classification latency

        Also time the static extractor and classifier together on 32 private validation pages (16 per class, seed 42), two passes per model. Every reconstructed feature vector must match the feature cache. This illustrates parser cost across different page sizes. It is a small balanced convenience sample, not production traffic. URL/HTML bytes are already in RAM; HTTP, network, queues, concurrency and cold starts remain excluded. No URLs are visited.

        The full-budget table above uses frozen selected model configurations with six training-chosen policies (0–5 points, no margin). It is a predeclared operating-frontier diagnostic, not a sweep optimizing validation thresholds. Its validation recall guard can fail because training-to-validation changes do not match exactly.
    ''')
    add('code', '''
        from precision_pipeline import measure_pipeline
        RUN_PIPELINE_TIMING=True
        if RUN_PIPELINE_TIMING:
            pipeline_result=measure_pipeline(df,PROJECT_ROOT)
            display(pd.DataFrame(pipeline_result['results']).round(3))
    ''')
    add('markdown', '''
        ## 8. Export and next assessment

        A failed recall guard remains visible; do not repair it by searching thresholds on this validation. Freeze a candidate/policy and assess a larger unseen domain/time split before any deployment choice. Audit benign login/SSO false alarms and evasion examples next. The official benchmark test remains unused.

        This export contains aggregate reports/charts, without raw messages, URLs, HTML, per-row scores or model binaries. Model bundles remain private locally under `artifacts/models/precision_experiment/optimized/`.
    ''')
    add('code', '''
        output_zip=export_precision_artifacts(PROJECT_ROOT)
        print('Aggregate reports/charts:',output_zip.name)
        print('Official test accessed:',result['official_test_split_accessed'])
        if 'google.colab' in sys.modules:
            from google.colab import files
            files.download(str(output_zip))
    ''')
    return dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                language_info=dict(name='python'), colab=dict(name='03_precision_optimization.ipynb', provenance=[])),
                nbformat=4, nbformat_minor=5)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    output=ROOT/'notebooks/03_precision_optimization.ipynb'
    content=json.dumps(build(),ensure_ascii=False,indent=1)+'\n'
    if args.check:
        assert output.read_text(encoding='utf-8')==content,'Precision notebook is stale'
        print('Precision notebook is deterministic; Python cells parse.')
    else:
        output.write_text(content,encoding='utf-8')
        print('Built precision notebook:',len(build()['cells']),'cells')
