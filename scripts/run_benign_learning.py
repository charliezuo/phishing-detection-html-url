"""Run the prespecified CPU learning-curve experiment after source extraction."""
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
os.environ['MPLBACKEND']='Agg';os.environ['MPLCONFIGDIR']=str(ROOT/'work/matplotlib')
sys.path[:0]=[str(ROOT/'work/runtime'),str(ROOT/'src')]
from benign_learning import run
if __name__=='__main__':run(ROOT)
