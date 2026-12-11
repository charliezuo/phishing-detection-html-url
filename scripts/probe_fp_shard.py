"""Read selected raw rows offline; retain no complete HTML or query values."""
import argparse
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from features import fingerprint,canonical_url
from fp_html_probe import diagnostic_features


def run(shard):
    private=ROOT/'artifacts/private/lightgbm_fp_audit_2026-12-09'
    cases=pd.read_parquet(private/'selected_cases.parquet')
    selected=cases[cases.source_shard.eq(shard)]
    wanted={int(row.source_row):row for _,row in selected.iterrows()}
    rows=[];offset=0;started=time.perf_counter()
    for batch in pq.ParquetFile(ROOT/'data/raw/official_test'/shard).iter_batches(batch_size=16,columns=['url','html','label']):
        indices=[i for i in range(len(batch)) if offset+i in wanted]
        if indices:
            for i,row in zip(indices,batch.take(pa.array(indices,type=pa.int64())).to_pylist()):
                expected=wanted[offset+i]
                url=str(row['url'] or '');html=str(row['html'] or '')
                assert fingerprint(canonical_url(url))==expected.url_group
                assert fingerprint(html)==expected.html_group or not html.strip()
                assert row['label']==expected.label
                probe=diagnostic_features(url,html)
                probe.update(test_index=int(expected.test_index),cohort=expected.cohort,source_hashes_verified=True)
                rows.append(probe)
        offset+=len(batch)
    assert len(rows)==len(selected)
    output=private/'probes';output.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_parquet(output/(Path(shard).stem+'.parquet'),index=False)
    print(f'{shard}: statically reviewed {len(rows)} selected pages in {time.perf_counter()-started:.1f}s',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--shard',required=True);args=parser.parse_args()
    run(args.shard)
