import os,sys,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(key,'1')
from diverse_extract import extract_file
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--file',required=True);args=parser.parse_args();extract_file(ROOT,args.file)
