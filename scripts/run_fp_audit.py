"""Reproduce the diagnostic audit offline, without changing a saved model."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'work/matplotlib'))
os.environ.setdefault('MPLBACKEND','Agg')
from lightgbm_fp_audit import prepare_review,finish_review,write_charts,export_aggregates


def main(summarize_only=False):
    if not summarize_only:
        cases,_=prepare_review(ROOT)
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        env['PYTHONPATH']=os.pathsep.join(str(p) for p in sys.path if p and Path(p).exists())
        def run(shard):
            log_path=ROOT/'work'/('fp_probe_'+shard+'.log')
            with log_path.open('w',encoding='utf-8') as log:
                child=subprocess.run([sys.executable,'-u','-B',str(ROOT/'scripts/probe_fp_shard.py'),'--shard',shard],
                    env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1200,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            if child.returncode:raise RuntimeError('Probe failed; inspect '+str(log_path))
            print(log_path.read_text(encoding='utf-8').strip(),flush=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            for future in as_completed([pool.submit(run,s) for s in sorted(cases.source_shard.unique())]):future.result()
    finish_review(ROOT)
    write_charts(ROOT)
    print('Aggregate-only export:',export_aggregates(ROOT),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--summarize-only',action='store_true');args=parser.parse_args()
    main(args.summarize_only)
