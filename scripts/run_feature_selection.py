"""Run the bounded expanded-data feature comparison and LightGBM group pruning."""
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(name,'1')
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'work/matplotlib'));os.environ.setdefault('MPLBACKEND','Agg')
from feature_selection import run
if __name__=='__main__':
    result=run(ROOT);print('Complete: frozen reduced candidate',result['selected_key'],result['selected_feature_count'],'features',flush=True)
