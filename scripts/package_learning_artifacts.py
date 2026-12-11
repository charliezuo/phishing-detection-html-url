"""Allowlisted aggregate export; no source captures, memberships or model weights."""
import json
from pathlib import Path
import zipfile
ROOT=Path(__file__).resolve().parents[1]

def package():
    items=[ROOT/'notebooks/10_benign_learning_curves.ipynb',ROOT/'artifacts/10_benign_learning_curves_executed.ipynb']
    items+=sorted((ROOT/'artifacts/reports').glob('benign_learning_v4*.json'))
    items+=sorted((ROOT/'artifacts/reports').glob('benign_learning_v4*.csv'))
    for prefix in ['34_benign_learning','35_benign_learning','36_benign_learning']:
        items+=sorted((ROOT/'artifacts/charts').glob(prefix+'*'))
    if len(items)!=13:raise ValueError('Expected two notebooks, five reports and six figure files')
    for p in items:
        if not p.is_file() or p.suffix not in ['.json','.csv','.png','.svg','.ipynb']:raise ValueError('Unexpected export payload')
        if not p.resolve().is_relative_to(ROOT/'artifacts') and not p.resolve().is_relative_to(ROOT/'notebooks'):raise ValueError('Export outside approved paths')
    path=ROOT/'artifacts/benign_learning_v4_artifacts.zip'
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for p in items:z.write(p,p.relative_to(ROOT).as_posix())
    print('Aggregate learning export:',path,'bytes',path.stat().st_size)

if __name__=='__main__':package()
