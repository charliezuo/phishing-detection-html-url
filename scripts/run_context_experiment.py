"""Run fixed v1-model-family normalization, context and broader-training ablations on CPU."""
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(variable,'1')
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'work/matplotlib'));os.environ.setdefault('MPLBACKEND','Agg')
from context_experiment import run
if __name__=='__main__':
    report=run(ROOT)
    print('Completed four ablations across four v1 families; v1 unchanged, official test not accessed.',flush=True)
    for row in report['metrics']:
        if row['stage']=='context_expanded':print(row,flush=True)
