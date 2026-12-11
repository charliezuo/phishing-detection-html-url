"""Refresh local README from completed frozen full-test results."""
import json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def update():
    r=json.loads((ROOT/'artifacts/reports/full_official_v6.json').read_text(encoding='utf-8'))
    old=r['metrics']['expanded_v4']['all_original_test'];new=r['metrics']['targeted_v5']['all_original_test']
    def percent(x):return f'{x*100:.2f}%'
    delta=r['paired']['all_original_test']['bootstrap_delta_points']['point'];t=r['paired']['all_original_test']['transitions']
    top=f"**Current evaluation:** notebook12 tests the saved targeted v5 model on all 168,060 original PhreshPhish test pages. At threshold 0.5 it reaches precision {percent(new['precision'])}, recall {percent(new['recall'])} and benign FPR {percent(new['false_positive_rate'])}. Both saved v5/v4 models are compared without fitting or retuning. This previously inspected test is a historical regression assessment."
    text=(ROOT/'README.md').read_text(encoding='utf-8')
    status='**Official-test status:** all 168,060 official test rows have been evaluated. The original v1 models and policies were frozen before the first test-content access. Later model iterations, including the current v5 comparison, use this previously inspected benchmark as a historical regression assessment. Earlier untouched-test statements describe historical development stages.'
    text=re.sub(r'\*\*Official-test status:\*\*.*?(?=\n\n)',status,text,count=1,flags=re.S)
    text=re.sub(r'\*\*Current experiment:\*\*.*?(?=\n\n)',top,text,count=1,flags=re.S)
    if '**Current evaluation:** notebook12' in text:
        text=re.sub(r'\*\*Current evaluation:\*\* notebook12.*?(?=\n\n)',top,text,count=1,flags=re.S)
    rows=[]
    for name,label in [('expanded_v4','Saved expanded v4'),('targeted_v5','Saved targeted v5')]:
        m=r['metrics'][name]['all_original_test']
        rows.append(f"| {label} | {percent(m['precision'])} | {percent(m['recall'])} | {percent(m['f1'])} | {percent(m['false_positive_rate'])} | {m['fp']:,} /{m['fn']:,} |")
    secondary=[]
    for population,label in [('outside_fit_validation_tenant','Private-aware tenant identities'),('outside_fit_validation_icann','Tenant identities plus ICANN-root links')]:
        for name,model in [('expanded_v4','v4'),('targeted_v5','v5')]:
            m=r['metrics'][name][population]
            secondary.append(f"| {label} /{model} | {m['rows']:,} | {m['benign_rows']:,} /{m['phishing_rows']:,} | {percent(m['precision']) if m['precision'] is not None else 'undefined'} | {percent(m['recall']) if m['recall'] is not None else 'undefined'} | {percent(m['false_positive_rate']) if m['false_positive_rate'] is not None else 'undefined'} |")
    meets=new['recall']>=old['recall']-.05-1e-12
    section='''<!-- FULL_CONTEXT_TEST_START -->
## Saved v5 on the full original test

[Notebook12](notebooks/12_full_original_test.ipynb) and [its executed copy](artifacts/12_full_original_test_executed.ipynb) compare saved targeted v5 with saved expanded-data v4 on **all168,060 original PhreshPhish test observations**:91,260 benign and76,800 phishing. Dataset revision remains `eca603e0ecd4f698f8d4d226c088659e72681239`. This test was previously inspected and its errors informed project development. It is a **historical regression benchmark**, not a new independent test.

The old35-feature test cache cannot serve the newer59-input models. The frozen extractor remeasures every locally saved URL/HTML pair with the same256KiB UTF8 cap, verifying all21 source files against pinned SHA256/size values. Checkpoints are hashed and resumable. Source row keys, sample IDs, labels and four original identity hashes are reconciled against the original cache before scoring. Primary metrics retain every observation, including duplicates and capture warnings. No downloads, fitting, calibration, threshold changes or test-based model selection occur.

Both models share59 ordered inputs and threshold **0.5**:

| Model | Precision | Recall | F1 | Benign FPR | FP /FN |
|---|---:|---:|---:|---:|---|
'''+ '\n'.join(rows)+f'''

Observed changes from v4 to v5: precision **{delta['precision']:+.2f} points**, recall **{delta['recall']:+.2f} points**, benign FPR **{delta['false_positive_rate']:+.2f} points**. V5 fixes{t['benign_false_positives_fixed']:,} old benign false positives and introduces{t['new_benign_false_positives']:,}; it fixes{t['phishing_misses_fixed']:,} old phishing misses and introduces{t['new_phishing_misses']:,}. The full-test recall change {'stays within' if meets else 'exceeds'} the inherited5-point diagnostic budget relative to v4; no policy is repaired from this result.

Secondary sensitivity populations remove components connected to either model's actual training memberships or validation-selection identities. Both models use the same eligibility masks:

| Grouping /model | Rows | Benign /phishing | Precision | Recall | Benign FPR |
|---|---:|---|---:|---:|---:|
'''+ '\n'.join(secondary)+'''

The legacy `domain_group` already used private suffixes; earlier project prose about replacing a coarse ICANN provider root was imprecise. The separate conservative audit explicitly adds public ICANN-root links from URL-only projections while preserving all existing private-aware/domain/URL/HTML/text edges. These overlap checks cannot make a historically inspected benchmark independent or identify every similar phishing kit. Paired connected-group bootstrap differences and cohort/month tables are retained in the reports. Interpret slice rates with their class support; missing-class metrics remain undefined rather than being presented as zero errors. Precision reflects this corpus prevalence, not a production base rate.

Outputs: `artifacts/reports/full_official_v6*.json`/`.csv`, figures39–40, notebook12 and `artifacts/full_official_v6_artifacts.zip`. Individual scores and the rebuilt numeric feature table stay private under `data/derived/full_official_v6/`. The bundles and earlier releases remain unchanged. All21 first-capture raw feature/score checks pass; the verification report separately recomputes primary confusion metrics and checks128 reloaded score rows per model. The project now contains40 PNG/SVG figure pairs.

The small lookup-cache optimization is documented separately: bounded memoization of pure immutable-string domain/site helpers produced exactly equal features/metadata on80 original captures before scoring. Early checkpoints without that optimization remain compatible. No uniform extraction benchmark is inferred from this mixed worker history. Prediction times cover pre-extracted rows only and exclude parsing, loading, networking and queues.

Reproduction requires the saved source files, trusted frozen bundles and training/validation identity caches, using the pinned `requirements-external.txt` environment:

```powershell
python scripts/extract_full_context.py --workers 3
python scripts/assess_full_context.py
python scripts/review_full_context.py
python scripts/build_full_context_notebook.py --check
```

The reference notebook reads completed aggregates only. No live target is visited, source HTML/script executed, raw capture exported or saved model changed.
<!-- FULL_CONTEXT_TEST_END -->

'''
    if '<!-- FULL_CONTEXT_TEST_START -->' in text:
        text=re.sub(r'<!-- FULL_CONTEXT_TEST_START -->.*?<!-- FULL_CONTEXT_TEST_END -->\n*',lambda _:section,text,count=1,flags=re.S)
    else:text=text.replace('## Run it\n',section+'## Run it\n',1)
    oldline='notebooks/11_targeted_benign.ipynb        hosted/SSO augmentation and recall regression'
    if 'notebooks/12_full_original_test.ipynb    full original-test saved-model assessment' not in text:
        text=text.replace(oldline,oldline+'\nnotebooks/12_full_original_test.ipynb    full original-test saved-model assessment')
    text=text.replace('artifacts/charts/                       thirty-eight PNG/SVG figure pairs','artifacts/charts/                       forty PNG/SVG figure pairs')
    (ROOT/'README.md').write_text(text,encoding='utf-8')
    print('README refreshed from completed full-original-test results')

if __name__=='__main__':update()
