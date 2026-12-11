"""Aggregate-only export of the completed full-original-test comparison."""
from pathlib import Path
import zipfile
ROOT=Path(__file__).resolve().parents[1]

def package():
    items=[ROOT/'notebooks/12_full_original_test.ipynb',ROOT/'artifacts/12_full_original_test_executed.ipynb']
    for suffix in ['json','csv']:items+=sorted((ROOT/'artifacts/reports').glob('full_official_v6*.'+suffix))
    for prefix in ['39_full_official_v6','40_full_official_v6']:items+=sorted((ROOT/'artifacts/charts').glob(prefix+'*'))
    if len(items)!=13:raise ValueError('Expected two notebooks, seven aggregate reports and four figure files')
    for p in items:
        if not p.is_file() or p.suffix not in ['.ipynb','.json','.csv','.png','.svg']:raise ValueError('Unexpected aggregate payload')
        if not p.resolve().is_relative_to(ROOT/'artifacts') and not p.resolve().is_relative_to(ROOT/'notebooks'):raise ValueError('Export outside approved paths')
    path=ROOT/'artifacts/full_official_v6_artifacts.zip'
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for p in items:z.write(p,p.relative_to(ROOT).as_posix())
    print('Full-test aggregate export:',path,'bytes',path.stat().st_size)

if __name__=='__main__':package()
