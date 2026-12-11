"""Prepare broader pinned training data, then extract and quarantine offline context features."""
import argparse
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(variable,'1')
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'work/matplotlib'))
os.environ.setdefault('MPLBACKEND','Agg')
from context_data import source_plan,download_sources,extract_one,extract_sources,quarantined_split

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--download-only',action='store_true')
    parser.add_argument('--extract-only',action='store_true');parser.add_argument('--extract-shard')
    args=parser.parse_args()
    if args.extract_shard:extract_one(ROOT,args.extract_shard)
    else:
        plan=source_plan(ROOT)
        if not args.extract_only:download_sources(ROOT,plan)
        if not args.download_only:
            extract_sources(ROOT,plan);quarantined_split(ROOT)
