import os,sys,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'work/runtime'),str(ROOT/'src')]
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from full_context_extract import extract_all,extract_shard
def cache_pure_helpers():
    # Both helpers return immutable strings from fixed offline PSL data.
    # Memoization changes repeated lookup cost, not features or model policy.
    from functools import lru_cache
    from context_runtime import ContextPhishingModel
    from full_context_extract import MODEL_PATHS
    runtime=ContextPhishingModel(ROOT/MODEL_PATHS['targeted_v5'])
    for module,name in [(runtime.extractor.legacy,'registered'),(runtime.extractor,'_site')]:
        function=getattr(module,name)
        if not hasattr(function,'cache_info'):setattr(module,name,lru_cache(maxsize=32768)(function))
    print('Using bounded memoization of pure offline domain/site string lookups',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shard');p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    if a.shard:cache_pure_helpers();extract_shard(ROOT,a.shard)
    else:extract_all(ROOT,a.workers)
