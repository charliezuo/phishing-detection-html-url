"""Generate a clean aggregate reference for the completed benign expansion study."""
import argparse
from pathlib import Path
import nbformat as nbf
ROOT=Path(__file__).resolve().parents[1]

def notebook():
    md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
    cells=[md('''# Benign diversity and LightGBM learning curves

This reference reads completed aggregate reports and figures. It does not retrain, download captures, display source URLs or render captured HTML. Training commands are at the end.

The study adds published benign **query URLs, login/SSO pages and hosted-tenant surfaces**, together with phishing examples from the same collection. The model keeps all59 frozen static features,200 LightGBM rounds,15 leaves,L2=1, balanced training weights and decision threshold0.5. The aim is to test whether broader benign coverage reduces false positives without concealing lost phishing recall.

Source: [Phish360 author page](https://web.cs.hacettepe.edu.tr/~selman/phish360-dataset/) and [author repository](https://github.com/almakhamreh/Multimodal-Phishing-Benchmarks). Cite Almakhamreh & Bozkir (2026), [CrossPhire](https://doi.org/10.3390/app16020751). Source terms specify academic research and attribution; raw files remain private. Repository-code MIT licensing is not asserted as the dataset license. Captures date from2020–2023, so this is cross-corpus evaluation, **not a future-time benchmark**.'''),
    code('''from pathlib import Path
import json,sys
ROOT=next((p for p in [Path.cwd(),*Path.cwd().parents] if (p/'src/benign_learning.py').exists()),None)
if ROOT is None:raise FileNotFoundError('Open inside phishing-adversarial-lab.')
if (ROOT/'work/runtime').exists():sys.path.insert(0,str(ROOT/'work/runtime'))
import pandas as pd
from IPython.display import display,Image
r=json.loads((ROOT/'artifacts/reports/benign_learning_v4.json').read_text(encoding='utf-8'))
assert r['threshold']==.5 and r['features']==59 and r['old_model_manifest_unchanged']
display(pd.Series({'Unique fits':r['unique_fits'],'Protocol SHA256':r['protocol_sha256'],
 'Job plan SHA256':r['jobplan_sha256'],'Raw parity pages':r['raw_parity_pages'],
 'Reload max score error':r['numeric_reload_max_error']}).to_frame('Value'))
display(pd.DataFrame(r['source_manifest']['files']))'''),
    md('''## Partition before predictions

The official7,977 train/validation and2,771 test rows are preserved. First, connect old training and new data using domains, canonical URLs, full/prefix HTML hashes, private-aware site identities and normalized text. Test components quarantine all matching training candidates. A fixed seed selects20% of remaining new components for validation; old training connected to validation is also excluded.

New training captures matching previously inspected official-test or CompPhish URL/HTML/text identities are quarantined. Those sources supply identities only; their scores/labels do not fit this model. Domain overlap alone does not establish benignness. Duplicate URL/HTML training pairs are deduplicated with old data taking precedence, and contradictory training pairs are removed. Actual retained counts can therefore be smaller than the original27,127-row base.

Cohorts overlap and are proxies: query parameter present; login/SSO from auth paths, active password fields or at least two SSO query keys; hosted tenant from private PSL or shared hosting surfaces. No domain allowlist or reputation label is introduced.'''),
    code('''audit=r['partition']
display(pd.Series({k:v for k,v in audit.items() if not isinstance(v,(list,dict))}).to_frame('Count'))
display(pd.DataFrame(audit['populations']))
display(pd.Series(audit['prior_overlap']).to_frame('Test rows connected to prior identities'))'''),
    md('''## Learning curves on the fixed validation set

The old-only baseline refits the purged original training data. The curve anchor adds all eligible new phishing examples and zero new benign captures. Each remaining point adds25/50/75/100% of eligible new benign groups, holding base and new phishing constant. Benign groups are stratified by hosted, query, login and other coverage, with three predeclared subset seeds. Whole connected groups are retained and each seed has nested subsets. Realized row counts can overshoot nominal fractions.

All memberships and model settings are frozen before validation outcomes. Identical memberships share one fitted model, so endpoint repeats do not create fake replication. Lines show individual subset seeds; mean±SD describes subset variability, **not a confidence interval**. No hyperparameter, threshold, curve point or seed is selected for the final test.'''),
    code('''curve=pd.read_csv(ROOT/'artifacts/reports/benign_learning_v4_curves.csv')
display(curve[['kind','fraction','seed','rows','new_benign_rows','precision','recall','false_positive_rate','fp','fn','fit_seconds']])
display(Image(filename=str(ROOT/'artifacts/charts/34_benign_learning_curves.png')))'''),
    code('''slices=pd.read_csv(ROOT/'artifacts/reports/benign_learning_v4_slices.csv')
display(slices.loc[slices.kind.eq('benign_curve')&slices.fraction.eq(1)].drop_duplicates(['key','slice'])[
 ['slice','benign_rows','phishing_rows','precision','recall','false_positive_rate','fp','fn']])
display(Image(filename=str(ROOT/'artifacts/charts/35_benign_learning_cohorts.png')))'''),
    md('''**Completed finding:** validation precision increases from47.51% with new phishing but no new benign data to76.24%,82.83%,85.41% and87.12% as benign coverage rises. Recall remains around94–95%. The old-only validation baseline has47.56% precision and90.18% recall. The curve has not flattened completely at100%, although gains diminish.

Coverage is uneven:3,865 new benign training captures include240 query URLs,323 login/SSO proxies and only10 hosted-tenant proxies. There are zero benign strict SSO-query proxies, and zero benign hosted-tenant validation captures. **This study cannot establish improvement on SSO flows or hosted applications.**

## Final paired assessment

Only the predeclared old-only and100% augmented models are scored on the official test, after sealing validation results. Both use the same test pages and threshold0.5. The secondary test subset removes components connected to all previously inspected source identities. Previous official-test caches lack private-site/normalized-text identities; overlap detection remains incomplete. Component bootstrap intervals describe this sampled corpus and can be wide when a few sites dominate.

Completed result on2,771 official test pages: precision80.85%→93.10%, recall85.61%→90.17%, false positives258→85, false negatives183→125. On2,119 novel-to-prior pages the full model reaches94.53% precision and90.55% recall. Benign query false positives fall47→14 out of47, while phishing-query recall falls100%→95.88%. Hosted benign false positives remain5/7; the tiny cohort does not show a gain.

Precision is prevalence-dependent. Check benign false-positive rate and phishing recall alongside precision, including one-class or low-support slices. An undefined metric remains blank. Capture artifacts, imperfect source labels and similar kits can still limit transfer. These measurements do not establish production readiness.'''),
    code('''rows=[]
for model,populations in r['paired_test'].items():
 for population,value in populations.items():rows.append({'model':model,'population':population,**value['metrics']})
display(pd.DataFrame(rows))
display(Image(filename=str(ROOT/'artifacts/charts/36_benign_learning_test.png')))
for model,populations in r['paired_test'].items():
 for population,value in populations.items():
  print(model,population,'group bootstrap:',value['group_bootstrap95'])
display(pd.DataFrame([{'model':model,**sl} for model,v in r['paired_test'].items() for sl in v['official_test']['slices']]))'''),
    md('''## Reproduce and inspect

Install `requirements-external.txt` in the pinned CPU environment. Exact reproduction requires existing private PhreshPhish training/exposure caches and the frozen59-feature bundle. The source export excludes raw data, row-level captures/scores and model weights. The aggregate report includes the prespecified protocol and file hashes.

```powershell
python scripts/download_phish360.py
python scripts/extract_diverse_source.py --file Phish360_legit.parquet
python scripts/extract_diverse_source.py --file Phish360_phish.parquet
python scripts/run_benign_learning.py
python scripts/build_learning_notebook.py --check
```

Source files are checked against locally pinned first-retrieval SHA256 values; these are not claimed as upstream published checksums. Extraction checkpoints validate source/extractor/bundle hashes. Curve memberships, fit settings and partition files are hashed before validation predictions. Trusted local model payloads and training memberships are saved under `artifacts/models/benign_learning_v4/`; prior model releases remain unchanged. No live target is visited, and no captured script is executed.'''),
    code('''for note in r['limitations']:print('-',note)
print('Final bundle manifest SHA256:',r['full_bundle_manifest_sha256'])''')]
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python3','language':'python'},'language_info':{'name':'python','version':'3.12'}})
    for i,c in enumerate(nb.cells):c.id=f'benign-learning-{i:02d}'
    return nb

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');args=p.parse_args()
    target=ROOT/'notebooks/10_benign_learning_curves.ipynb';text=nbf.writes(notebook())+'\n'
    if args.check:
        if target.read_text(encoding='utf-8')!=text:raise ValueError('Learning notebook differs from builder')
    else:target.write_text(text,encoding='utf-8')
    print('Learning notebook builder PASS')
