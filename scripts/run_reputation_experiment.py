"""Run the small, separately versioned CPU reputation ablation, never the official test."""
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(variable,'1')
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'work/matplotlib'))
os.environ.setdefault('MPLBACKEND','Agg')
from reputation_experiment import run

if __name__=='__main__':
    report=run(ROOT)
    print('Completed development-only reputation experiment; saved v1 unchanged.',flush=True)
    for row in report['development_metrics']:
        print(row,flush=True)
