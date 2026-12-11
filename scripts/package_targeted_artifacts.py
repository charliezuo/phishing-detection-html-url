"""Allowlisted targeted-study aggregate export without captures or model payloads."""
from pathlib import Path
import zipfile
ROOT=Path(__file__).resolve().parents[1]

def package():
    items=[ROOT/'notebooks/11_targeted_benign.ipynb',ROOT/'artifacts/11_targeted_benign_executed.ipynb']
    for suffix in ['json','csv']:items+=sorted((ROOT/'artifacts/reports').glob('targeted_benign_v5*.'+suffix))
    for prefix in ['37_targeted_benign','38_targeted_benign']:items+=sorted((ROOT/'artifacts/charts').glob(prefix+'*'))
    if len(items)!=13:raise ValueError('Expected two notebooks, seven aggregate reports and four figure files')
    for path in items:
        if not path.is_file() or path.suffix not in ['.ipynb','.json','.csv','.png','.svg']:raise ValueError('Unexpected aggregate payload')
        if not path.resolve().is_relative_to(ROOT/'notebooks') and not path.resolve().is_relative_to(ROOT/'artifacts'):raise ValueError('Export outside approved paths')
    target=ROOT/'artifacts/targeted_benign_v5_artifacts.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for path in items:z.write(path,path.relative_to(ROOT).as_posix())
    print('Targeted aggregate export:',target,'bytes',target.stat().st_size)

if __name__=='__main__':package()
