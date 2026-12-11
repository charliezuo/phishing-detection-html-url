"""Aggregate reference for saved59-feature models on the full original test."""
import argparse
from pathlib import Path
import nbformat as nbf
ROOT=Path(__file__).resolve().parents[1]

def notebook():
    md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
    cells=[md('''# Saved targeted model on the full original168,060-page test

This notebook compares the saved targeted **v5** LightGBM model with the saved expanded-data **v4** model on every original PhreshPhish test observation. Both retain59 features and decision threshold0.5. There is no training, calibration, threshold retuning or test-dependent model selection.

The original test contains **91,260 benign and76,800 phishing pages**, at pinned dataset revision `eca603e0ecd4f698f8d4d226c088659e72681239`. The local source files were already downloaded and verified in the original study. Attribution: [PhreshPhish dataset](https://huggingface.co/datasets/phreshphish/phreshphish), CC BY4.0, and Dalton et al., [PhreshPhish](https://arxiv.org/abs/2507.10854).

**This test has already been inspected.** Earlier errors informed subsequent project work, so this is a historical regression assessment rather than a fresh independent benchmark. The primary result preserves all168,060 rows, including duplicates, capture warnings and identity overlaps. Secondary overlap-free populations are shown separately.

This reference reads completed aggregate artifacts only; it does not download pages, load individual scores, retrain models or execute captured content.'''),
    code('''from pathlib import Path
import json,sys
ROOT=next((p for p in [Path.cwd(),*Path.cwd().parents] if (p/'src/full_context_assessment.py').exists()),None)
if ROOT is None:raise FileNotFoundError('Open inside phishing-adversarial-lab.')
if (ROOT/'work/runtime').exists():sys.path.insert(0,str(ROOT/'work/runtime'))
import pandas as pd
from IPython.display import display,Image
r=json.loads((ROOT/'artifacts/reports/full_official_v6.json').read_text(encoding='utf-8'))
assert r['primary_population_rows']==168060 and r['primary_test_rows_removed']==0
assert not r['classifiers_refitted'] and not r['thresholds_retuned']
assert r['original_row_label_and_hash_alignment_verified'] and r['previous_model_manifests_unchanged']
display(pd.Series({'Rows':r['primary_population_rows'],'Features':len(r['plan']['columns']),
 'Threshold':r['plan']['threshold'],'Raw parity checks':r['raw_parity_pages'],
 'Plan SHA256':r['plan_sha256'],'Feature file SHA256':r['full_context_features_sha256']}).to_frame('Value'))
display(pd.DataFrame.from_dict(r['plan']['models'],orient='index'))'''),
    md('''## Rebuild the correct feature representation

The original official-test cache has35 predictors. The newer models require24 additional page/hostname/form features and different normalization for three text measurements, so directly feeding that old cache into these models would be wrong.

Every raw URL/HTML pair is remeasured with the frozen extractor shipped in v5's bundle, whose feature dependencies are identical to v4's. The256KiB UTF8 prefix cap stays fixed. Twenty-one source files are checked against pinned upstream SHA256/size values. Resume checkpoints contain500 rows plus source/plan/content checksums. The final cache is reconciled against the original row keys, sample IDs, labels and URL/domain/full-HTML/prefix-HTML identities. Nothing is silently removed or relabelled.

Some later workers memoize pure offline domain/site string lookups. An80-page probe confirmed exact equality of every feature and metadata field before scoring. Earlier compatible checkpoints are retained; extraction timing is not claimed as a uniform performance benchmark. The bundle files remain unchanged.'''),
    code('''display(pd.DataFrame(r['quality']))
print('Duplicate URL/HTML observations after the first:',r['duplicates_after_first'])
print('Rows in contradictory URL/HTML-label pairs:',r['rows_in_contradictory_URL_HTML_pairs'])
print('All remain in primary metrics.')'''),
    md('''## Full-population comparison and decision changes

Phishing is the positive class. Precision, recall, F1 and benign false-positive rate are measured on identical rows at threshold0.5. Confusion counts make the operational tradeoff visible. Paired transitions distinguish old false positives that were fixed from newly introduced false positives, and old phishing misses that were fixed from newly introduced misses.

Paired bootstrap differences resample whole connected groups, preserve model pairing and report percentage-point changes from v4 to v5. These are descriptive intervals for the sampled corpus; they do not undo repeated test inspection or development selection.'''),
    code('''table=pd.read_csv(ROOT/'artifacts/reports/full_official_v6_metrics.csv')
primary=table.loc[table.population.eq('all_original_test')]
display(primary[['model','rows','benign_rows','phishing_rows','precision','recall','f1','false_positive_rate','average_precision','fp','fn']])
display(pd.Series(r['paired']['all_original_test']['transitions']).to_frame('Changed decisions'))
print('Paired changes in percentage points:',r['paired']['all_original_test']['bootstrap_delta_points'])
display(Image(filename=str(ROOT/'artifacts/charts/39_full_official_v6_quality.png')))'''),
    md('''## Overlap sensitivity

Training identities are restored from each model's actual saved membership and source feature tables. Validation identities include the populations used to select the benign-weight candidate. These are audited jointly with test-to-test bridges across six identity types: domain/site, canonical URL, full/prefix HTML and normalized text.

The main overlap audit uses private-aware tenant identities consistently. The legacy `domain_group` already used the private PSL; earlier wording about replacing a coarse ICANN provider root was imprecise. A separate conservative sensitivity audit explicitly adds ICANN public-domain links from raw URL-column projections **without discarding any original edges**. Its novel population can only shrink.

Both secondary populations exclude components touching either model's training or validation selection, so their denominators are shared between models. They indicate nonoverlap under available identities; they do not make this previously inspected benchmark fresh or rule out all similar phishing kits.'''),
    code('''display(table.loc[table.population.isin(['outside_fit_validation_tenant','outside_fit_validation_icann'])])
for grouping in ['tenant_aware','conservative_icann']:
 print(grouping,r['overlap'][grouping])
print(r['overlap']['caveat'])
print('Paired changes outside fit/validation:',r['paired']['outside_fit_validation_tenant'])'''),
    md('''## Behavior slices, capture quality and collection month

Query presence, login/SSO patterns and hosted-tenant membership are measurement proxies, not independent legitimacy labels. Slices overlap. Inspect benign and phishing support before interpreting rates; a one-class population has undefined metrics for the missing class, and absent bars are not zero-error claims.

The monthly table describes transfer across the source collection periods. It is not used to choose thresholds or repair failing slices. Capture warnings and truncation remain part of the full primary population.'''),
    code('''slices=table.loc[~table.population.isin(['all_original_test','outside_fit_validation_tenant','outside_fit_validation_icann'])]
display(slices[['model','population','benign_rows','phishing_rows','precision','recall','false_positive_rate','fp','fn']])
display(Image(filename=str(ROOT/'artifacts/charts/40_full_official_v6_slices.png')))
display(pd.read_csv(ROOT/'artifacts/reports/full_official_v6_monthly.csv'))'''),
    md('''## Scoring cost and reproduction

Timing below covers predictions on already extracted feature rows. It excludes raw parsing, model loading, networking and service queues and is not request latency or a requests-per-second estimate. Both native models remain small CPU classifiers.

Exact reproduction needs the existing private source files, the two trusted saved model bundles and training/validation identity caches. Install the pinned `requirements-external.txt` environment and run:

```powershell
python scripts/extract_full_context.py --workers 3
python scripts/assess_full_context.py
python scripts/build_full_context_notebook.py --check
python -m unittest discover -s tests -v
```

The extraction command resumes verified checkpoints. An individual shard can be run with `--shard test-000.parquet`. The aggregate/source ZIPs exclude raw HTML/URLs, row-level predictions, installed runtime and model weights. This notebook only reads completed reports and charts.'''),
    code('''display(pd.DataFrame.from_dict(r['timing'],orient='index'))
for note in r['limitations']:print('-',note)''')]
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python3','language':'python'},'language_info':{'name':'python','version':'3.12'}})
    for i,c in enumerate(nb.cells):c.id=f'full-context-{i:02d}'
    return nb

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');a=p.parse_args();target=ROOT/'notebooks/12_full_original_test.ipynb'
    text=nbf.writes(notebook())+'\n'
    if a.check:
        if target.read_text(encoding='utf-8')!=text:raise ValueError('Full-test notebook differs from builder')
    else:target.write_text(text,encoding='utf-8')
    print('Full-test notebook builder PASS')
