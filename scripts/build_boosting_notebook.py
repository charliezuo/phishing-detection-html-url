"""Self-contained CPU notebook for the requested RF/boosting footprint benchmark."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import textwrap
from build_notebook import build as build_eda

ROOT=Path(__file__).resolve().parents[1]


def build():
    # Reuse setup, readable feature extractor and verified training-cache cells.
    cells=build_eda()['cells'][:11]
    intro='''# XGBoost, LightGBM and CatBoost versus random forest

Compare **accuracy/detection quality, CPU performance, disk footprint and worker memory** using the exact 35-feature grouped training/validation split from notebook 01.

All models run in separate fresh CPU processes, one at a time with one native thread. Random forest retains its original preset. Each booster gets 200 rounds with fixed settings; this is not matched capacity or a tuning-budget competition. The official test split remains untouched.

Model-specific results are exploratory point estimates from a 5,000-row convenience pilot, not production or adversarial-robustness guarantees. The following setup cells prepare/reuse the same bounded training feature cache as notebook 01. No recorded URLs are visited and no HTML is executed.
'''
    cells[0]['source']=intro.splitlines(keepends=True)
    cells[0]['id']=hashlib.sha256(intro.encode()).hexdigest()[:12]
    pins=[line for line in (ROOT/'requirements.txt').read_text().splitlines() if line and not line.startswith('#')]
    pins += [line for line in (ROOT/'requirements-boosting.txt').read_text().splitlines() if line and not line.startswith(('#','-r'))]
    source=''.join(cells[2]['source'])
    lines=source.splitlines()
    lines=[('REQUIREMENTS = '+repr(pins)) if line.startswith('REQUIREMENTS = ') else line for line in lines]
    cells[2]['source']=[line+'\n' for line in lines]
    cells[2]['id']=hashlib.sha256(''.join(cells[2]['source']).encode()).hexdigest()[:12]
    def add(kind,text):
        source=textwrap.dedent(text).strip()+'\n'
        item={'cell_type':kind,'id':hashlib.sha256((str(len(cells))+source).encode()).hexdigest()[:12],
              'metadata':{},'source':source.splitlines(keepends=True)}
        if kind=='code':ast.parse(source);item.update(outputs=[],execution_count=None)
        cells.append(item)
    add('markdown','''
        ## 5. Frozen comparison and measurements

        **Reference:** random forest, 200 trees, sqrt feature subsampling, leaf minimum 2, balanced-subsample weights, seed 42.

        **Fixed booster presets:** XGBoost histogram trees, depth 4, learning rate 0.05, minimum child weight 5, L2=1; LightGBM 15 leaves, leaf minimum 20, learning rate 0.05, L2=1; CatBoost Ordered boosting, depth 4, learning rate 0.05, L2=3, no row subsampling. All use 200 rounds and balanced weights computed from training labels only. No validation data, early stopping, threshold search or tuning enters model fitting. All features are numeric, so this does not test CatBoost's categorical processing.

        **Metrics:** accuracy, balanced accuracy, precision, recall, F1, average precision, ROC-AUC, FPR, Brier score and confusion counts at threshold 0.5. Class-weighted scores are not calibrated deployment probabilities.

        **CPU timing:** fit includes imputation; seven warm batch repeats and thirty warm single-row repeats include imputation and prediction. URL/HTML extraction, network, queue and downloads are excluded. These are local feature-matrix timings, not application latency/RPS.

        **Disk:** native model size plus uncompressed/ZIP inference bundles containing the model, imputer and ordered feature schema. Formats differ: joblib, UBJ, text and CBM. All bundles use the same DEFLATE level 6. Runtime/library binaries are excluded.

        **Memory:** each model runs in a fresh worker; RSS includes Python, native libraries, data and models. Peaks are sampled every 10 ms and may miss brief allocations. The training/scoring peak excludes reload; the whole-worker peak includes reload and may include two model copies. Neither is model-only serving RAM. Save/reload probability parity is verified for every bundle.
    ''')
    analysis=(ROOT/'src/analysis.py').read_text(encoding='utf-8')
    tree=ast.parse(analysis)
    names={'component_groups','plot_style','save_chart'}
    helpers='import hashlib\nfrom pathlib import Path\nimport numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\n'
    helpers+="SUBTITLE='Training-only convenience pilot; fixed presets; not official test performance'\n\n"
    helpers+='\n\n'.join(ast.get_source_segment(analysis,n) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names)
    add('code',helpers)
    worker=(ROOT/'src/boosting_worker.py').read_text(encoding='utf-8')
    assert "'''" not in worker
    add('markdown','''
        ## 6. Isolated worker implementation

        The readable worker source below is written inside this project for subprocess execution. This prevents one library's allocations/imports from inflating another model's RSS measurements. Model bundles and validation score vectors stay local under `artifacts/models/`, which is excluded from version control and source/delivery exports.
    ''')
    add('code',"WORKER_SOURCE = r'''"+worker+"'''\n"+textwrap.dedent('''
        worker_path=PROJECT_ROOT/'src/boosting_worker.py'
        worker_path.parent.mkdir(parents=True,exist_ok=True)
        worker_path.write_text(WORKER_SOURCE,encoding='utf-8')
        print('CPU worker ready.')
    '''))
    source=(ROOT/'src/boosting_benchmark.py').read_text(encoding='utf-8').split("\nif __name__!='__main__':")[0]
    add('code',source)
    add('markdown','''
        ## 7. Run or verify cached results

        A saved benchmark is reused only when the worker source, feature matrix, split, package versions, Python/platform and all saved-file hashes match. Set `REUSE_BENCHMARK=False` for a fresh timed run. Cached timings remain historical measurements; reuse does not rerun training.

        If notebook 01 reports are present, both split fingerprints and the random-forest metrics must match them. Otherwise this notebook still creates/audits the identical deterministic split but cannot claim comparison against a local prior run.
    ''')
    add('code','''
        REUSE_BENCHMARK=True
        result=evaluate_boosting_benchmark(df,PROJECT_ROOT,worker_path,seed=CONFIG['seed'],reuse_cached=REUSE_BENCHMARK)
        display(result['report']['split'])
        display(result['metrics'][['model','accuracy','balanced_accuracy','average_precision','precision','recall','f1','false_positive_rate','tp','fp','tn','fn']].round(4))
        display(result['metrics'][['model','fit_seconds','batch_predict_ms_per_row_median','single_feature_row_predict_ms_median',
            'native_model_bytes','inference_bundle_uncompressed_bytes','inference_bundle_zip_bytes',
            'rss_after_imports_mib','rss_after_fit_mib','peak_training_scoring_sampled_rss_mib']].round(4))
        display(result['deltas'].round(4))
        plot_style()
        boosting_benchmark_charts(result,PROJECT_ROOT/'artifacts/charts')
        plt.show()
    ''')
    add('markdown','''
        ## 8. Interpret the tradeoffs

        Compare each booster against random forest for quality **and** deployment footprint. A higher AP need not produce a better fixed-threshold F1/FPR. Larger runtime RSS can coexist with a small saved model because native libraries have their own overhead. Tree/iteration budgets do not equate model capacities. Numerical differences without uncertainty estimates do not establish a meaningful ranking.

        This is still inspected development data with collection-time/capture bias and truncated HTML. Next steps are a larger, frozen domain/time assessment and training-only calibration before choosing any operating threshold. These observations do not establish reliability at rare phishing prevalence or against evasions.
    ''')
    add('code','''
        import zipfile
        output_zip=PROJECT_ROOT/'artifacts/boosting_benchmark_artifacts.zip'
        with zipfile.ZipFile(output_zip,'w',zipfile.ZIP_DEFLATED) as archive:
            for path in sorted((PROJECT_ROOT/'artifacts/reports').glob('boosting_*.json')):
                archive.write(path,arcname='reports/'+path.name)
            for path in sorted((PROJECT_ROOT/'artifacts/reports').glob('boosting_*.csv')):
                archive.write(path,arcname='reports/'+path.name)
            for number in ('11_','12_','13_'):
                for path in sorted((PROJECT_ROOT/'artifacts/charts').glob(number+'*')):
                    if path.suffix in ('.png','.svg'):archive.write(path,arcname='charts/'+path.name)
        print('Saved aggregate benchmark reports/charts:',output_zip.name)
        print('Model bundles are private local files under artifacts/models/boosting_benchmark/')
        if 'google.colab' in sys.modules:
            from google.colab import files
            files.download(str(output_zip))
    ''')
    return {'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python'},'colab':{'name':'02_boosting_benchmark.ipynb','provenance':[]}},'nbformat':4,'nbformat_minor':5}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');args=parser.parse_args()
    output=ROOT/'notebooks/02_boosting_benchmark.ipynb'
    content=json.dumps(build(),ensure_ascii=False,indent=1)+'\n'
    if args.check:
        assert output.read_text(encoding='utf-8')==content,'Boosting notebook is stale'
        print('Boosting notebook is deterministic; Python cells parse.')
    else:
        output.write_text(content,encoding='utf-8');print('Built boosting notebook:',len(build()['cells']),'cells')
