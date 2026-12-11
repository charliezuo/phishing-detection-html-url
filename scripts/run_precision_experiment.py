"""Run the 5pp-recall-budget precision experiment using the private feature cache."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'work/matplotlib'))
os.environ.setdefault('MPLBACKEND', 'Agg')
sys.path.insert(0, str(ROOT/'src'))
import pandas as pd
from analysis import plot_style
from precision_experiment import run_precision_experiment, export_precision_artifacts
from precision_presentation import precision_charts
from precision_budget import evaluate_recall_budget
from precision_pipeline import measure_pipeline


def main():
    frame = pd.read_parquet(ROOT/'data/derived/pilot_features.parquet')
    result = run_precision_experiment(frame, ROOT)
    plot_style()
    precision_charts(result, ROOT)
    frontier=evaluate_recall_budget(ROOT)
    pipeline=measure_pipeline(frame,ROOT)
    export_precision_artifacts(ROOT)
    table = pd.DataFrame(result['operating_points'])
    print(table[table.variant.eq('reference') | table.allowed_loss_pp.eq(5)].to_string(index=False))
    print('Full-budget training-chosen policies:')
    print(frontier[frontier.allowed_loss_pp.eq(5)].to_string(index=False))
    print(pd.DataFrame(pipeline['results']).to_string(index=False))


if __name__ == '__main__':
    main()
