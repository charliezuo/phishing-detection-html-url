"""Run full pinned official-test evaluation using frozen local models."""
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'work/matplotlib'))
os.environ.setdefault('MPLBACKEND','Agg')
sys.path.insert(0,str(ROOT/'src'))
import pandas as pd
from analysis import plot_style
from heldout_test import evaluate_frozen_test,heldout_charts,export_heldout_artifacts


def main():
    result=evaluate_frozen_test(ROOT)
    plot_style()
    heldout_charts(result,ROOT)
    export_heldout_artifacts(ROOT)
    table=pd.DataFrame(result['metrics'])
    print(table[table.subset.eq('full_official_test') & table.primary][['model','variant','precision','recall',
          'accuracy','f1','false_positive_rate','tp','fp','tn','fn','recall_delta_pp_vs_original',
          'within_5pp_recall_loss_on_same_test']].to_string(index=False),flush=True)


if __name__=='__main__':main()
