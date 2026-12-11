"""Run the requested fixed-preset CPU comparison against the saved RF baseline."""
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'work/matplotlib'))
os.environ.setdefault('MPLBACKEND','Agg')
sys.path.insert(0,str(ROOT/'src'))
import pandas as pd
from analysis import plot_style
from boosting_benchmark import evaluate_boosting_benchmark,boosting_benchmark_charts


def main():
    feature_path=ROOT/'data/derived/pilot_features.parquet'
    if not feature_path.exists():
        raise SystemExit('Run notebook 01 or notebook 02 first to prepare the pinned private feature cache.')
    frame=pd.read_parquet(feature_path)
    result=evaluate_boosting_benchmark(frame,ROOT,ROOT/'src/boosting_worker.py')
    plot_style();boosting_benchmark_charts(result,ROOT/'artifacts/charts')
    print(result['metrics'][['model','accuracy','average_precision','precision','recall','f1',
        'false_positive_rate','fit_seconds','inference_bundle_zip_bytes']].round(4).to_string(index=False))


if __name__=='__main__':main()
