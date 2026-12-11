"""Aggregate-only reference for targeted hosted-app and SSO augmentation."""
import argparse
from pathlib import Path
import nbformat as nbf
ROOT=Path(__file__).resolve().parents[1]

def notebook():
    md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
    cells=[md('''# Targeted hosted-app and SSO benign augmentation

The previous model still flagged legitimate query URLs, authentication pages and hosted applications. This experiment adds real HTML captured from recorded SSO flows and platform-curated hosted demos, then tests a fixed LightGBM classifier with extra emphasis on these benign training examples.

This notebook reads completed **aggregate reports only**. It does not retrain, download traffic, display capture URLs, replay SSO flows or execute captured HTML/scripts.

Sources: [SSO-Monitor](https://sso-monitor.me/) and its documented [public API](https://sso-monitor.me/openapi.json), plus the official [Vercel](https://vercel.com/templates) and [Netlify](https://www.netlify.com/templates/) template catalogs. Cite Jannett et al., *SoK: SSO-Monitor—The Current State and Future Research Directions in Single Sign-On Security Measurements*, EuroS&P2024. Source captures remain private; MIT licensing of tool code is not asserted for archived third-party pages.'''),
    code('''from pathlib import Path
import json,sys
ROOT=next((p for p in [Path.cwd(),*Path.cwd().parents] if (p/'src/targeted_experiment.py').exists()),None)
if ROOT is None:raise FileNotFoundError('Open inside phishing-adversarial-lab.')
if (ROOT/'work/runtime').exists():sys.path.insert(0,str(ROOT/'work/runtime'))
import pandas as pd
from IPython.display import display,Image
r=json.loads((ROOT/'artifacts/reports/targeted_benign_v5.json').read_text(encoding='utf-8'))
review=json.loads((ROOT/'artifacts/reports/targeted_benign_v5_review.json').read_text(encoding='utf-8'))
assert r['protocol']['threshold']==.5 and r['protocol']['features']==59
assert r['frozen_v4_manifest_unchanged'] and review['zero_fit_assessment_identity_overlap']
display(pd.Series({'Selected':r['selection']['selected'],'Protocol SHA256':r['protocol_sha256'],
 'New training rows':review['new_target_train_rows'],'Final training rows':review['final_training_rows'],
 'New test captures':review['new_test_rows'],'New test groups':review['new_test_groups'],
 'Reload max error':review['reload_max_score_error'],'Raw parity checks':review['raw_parity_pages']}).to_frame('Value'))'''),
    md('''## Source provenance and screening

SSO-Monitor's2023 ground-truth landscape scan has351 service domains. A seeded, bounded plan selects at most300 recorded IdP HAR objects. Only successful HTML response bodies are retained; headers, cookies and POST data are not model inputs. A second screen requires the exact expected identity-provider authentication host/path. This excludes shared content such as Google Sites rather than labelling everything beneath a provider domain as benign.

Hosted seeds must be explicit demo links in the platforms' own template catalogs. Catalog HTML and agent-oriented Markdown are both parsed as inert text. Expired, denied or non-HTML targets are counted as acquisition failures; no challenge is bypassed and no form is submitted.

The collection has472 candidate SSO HTML captures and93 hosted demos. Exact-provider screening retains296 SSO responses;176 candidates are rejected. Two duplicate URL/HTML observations are removed before splitting, leaving **387 targeted captures**. These are **provenance-based weak benign labels**, not independently verified security verdicts. SSO support, provider reputation and catalog inclusion are not sufficient to guarantee safety in general.'''),
    code('''display(pd.DataFrame(r['acquisition']['sources']))
display(pd.Series(r['acquisition']['by_kind']).to_frame('Candidate captures'))
display(pd.DataFrame(review['quality']))
display(pd.DataFrame(review['coverage']))
print(review['source_caveat'])'''),
    md('''## Grouping and assessment populations

The identity graph joins old training, new captures and prior validation/test identities. On private hosting suffixes, tenant-aware site identity replaces the coarse ICANN provider root; this permits different applications on one shared platform to occupy different partitions. Canonical URLs, full HTML, prefix HTML, site identities and normalized readable text still connect duplicates and bridges. Ordinary identity-provider domains stay together.

A fixed seeded shuffle reserves20% of **groups** per SSO/hosted category for validation and20% for test. Because SSO groups have unequal sizes, row fractions differ greatly:321 targeted training captures (266 SSO/55 hosted),25 validation (7/18), and41 test (23/18). The SSO test represents only **two provider-domain groups**, including QQ/WeChat and a Microsoft authentication domain; it does not establish brand-disjoint generalization across all IdPs.

Eight old training rows connected to new assessments are quarantined, leaving30,205 old rows and **30,526 total selected-model training rows**. The previous30313 textual count in the frozen protocol is a transcription error: the actual starting pool was30,213. The partition audit and memberships record the correct count; the frozen protocol file is preserved with this explicit erratum.

Prior Phish360 validation/test rows connected to current training or the wrong assessment role are excluded before predictions. All1,509 prior validation rows remain eligible;2,762 prior test rows remain (1,491 benign/1,271 phishing). The prior test has already been inspected and is a **regression benchmark**, not a fresh phishing test. The new test contains benign captures only; it supports FPR measurement, not phishing recall or deployment precision.'''),
    code('''display(pd.DataFrame(r['partition']['populations']))
display(pd.DataFrame(review['verified_fits']))
print(review['protocol_erratum'])'''),
    md('''## Validation-only choice

All59 features,200 trees,15 leaves,L2=1, learning rate0.05, training class balancing, seed42 and threshold0.5 stay fixed. We fit a matched old-only baseline and two augmentation candidates. Extra multipliers1× and3× apply only to the new benign training rows;3× is a sample-weight emphasis, not three times as many independent examples.

Candidates must retain prior-validation phishing recall within the user's5-percentage-point budget relative to the matched baseline. Among qualifying candidates, choose the lower mean FPR across SSO and hosted validation cohorts, breaking ties in favor of1×. If neither passes, fall back to the baseline. No threshold, additional feature, seed or hyperparameter search is performed.

Both candidates pass the recall guard; **3× is selected** using validation only. Prior-validation recall is94.00% for the baseline,93.64% for1× and94.36% for3×. New benign validation FPR falls100%→72%→40%. Validation selection is sealed before any new test scores are obtained.'''),
    code('''display(pd.read_csv(ROOT/'artifacts/reports/targeted_benign_v5_validation.csv'))
display(Image(filename=str(ROOT/'artifacts/charts/38_targeted_benign_coverage.png')))'''),
    md('''## Reserved benign test and prior phishing regression

On the41 new benign test captures, frozen v4 and the matched baseline each produce41 false positives. The selected augmentation produces7: **SSO23→0 out of23; hosted18→7 out of18**. Hosted FPR remains38.89%, so this gap is reduced rather than solved.

On the common2,762-page prior regression subset, frozen v4 precision93.10%→92.61%, recall90.17%→89.77%, false positives85→91 and misses125→130. Compared with the matched baseline, false positives84→91, with the same five additional misses. This makes the tradeoff visible; the targeted improvement is not a universal quality gain.

The target test is small and SSO captures are correlated within two domains. A zero-error SSO observation is not proof of zero population risk. Row-level Wilson intervals assume independent captures and are descriptive here; bootstrap intervals can degenerate with all-zero errors and very few groups. No settings or training examples are changed after seeing these outcomes.'''),
    code('''display(pd.read_csv(ROOT/'artifacts/reports/targeted_benign_v5_test_slices.csv'))
display(pd.read_csv(ROOT/'artifacts/reports/targeted_benign_v5_regression.csv'))
display(Image(filename=str(ROOT/'artifacts/charts/37_targeted_benign_results.png')))
print(review['interval_caveat'])'''),
    md('''## Reproduce and restore

Install `requirements-external.txt` in the pinned CPU environment. Exact replay requires the saved private captures, prior training/exposure caches and frozen model bundles. Public sources can change; local receipts pin the first retrieved content. Raw captures, HAR traffic, per-row scores, memberships and model weights are excluded from aggregate/source exports.

```powershell
python scripts/acquire_targeted_benign.py
python scripts/extract_targeted_benign.py
python scripts/run_targeted_benign.py
python scripts/summarize_targeted_benign.py
python scripts/build_targeted_notebook.py --check
python -m unittest discover -s tests -v
```

Completed source acquisition is checksum-verified and reused without new downloads. Extraction/fit checkpoints validate source, code, protocol and membership hashes. Source changes require a new experiment rather than silently reusing stale checkpoints. The selected trusted local inference bundle is `artifacts/models/targeted_benign_v5/selected/bundle`; its ZIP is separate from aggregate delivery. Original models remain intact.

The selected model reloads with identical test scores;20 raw captures reproduce their feature vectors. Static HTML classification does not verify OAuth consent safety, backend ownership or an entire authentication flow. A larger, newly collected domain/app test is needed before making production claims.'''),
    code('''for note in r['limitations']:print('-',note)
print('Selected bundle manifest SHA256:',r['selected_bundle_manifest_sha256'])''')]
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python3','language':'python'},'language_info':{'name':'python','version':'3.12'}})
    for i,c in enumerate(nb.cells):c.id=f'targeted-benign-{i:02d}'
    return nb

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');a=p.parse_args();target=ROOT/'notebooks/11_targeted_benign.ipynb'
    text=nbf.writes(notebook())+'\n'
    if a.check:
        if target.read_text(encoding='utf-8')!=text:raise ValueError('Targeted notebook differs from builder')
    else:target.write_text(text,encoding='utf-8')
    print('Targeted notebook builder PASS')
