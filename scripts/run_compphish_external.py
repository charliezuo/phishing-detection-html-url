"""Evaluate the frozen59 LightGBM on pinned CompPhish v4 archived URL/HTML data."""
import argparse
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(n,'1')
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'work/matplotlib'));os.environ.setdefault('MPLBACKEND','Agg')
import analysis
analysis.SUBTITLE='CompPhish v4 external assessment; frozen 59-feature LightGBM at 0.5; no retuning'
from compphish_external import run,load_plan,extract_chunk,summarize
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int);p.add_argument('--workers',type=int,default=2);p.add_argument('--summarize-only',action='store_true');a=p.parse_args()
    if a.worker is not None:
        plan=load_plan(ROOT)
        for chunk in range(a.worker,(plan['expected_rows']+499)//500,a.workers):
            extract_chunk(ROOT,chunk);print('Completed external rows through chunk',chunk,flush=True)
    elif a.summarize_only:summarize(ROOT)
    else:run(ROOT,a.workers)
