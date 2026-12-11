"""Build an aggregate-only reference for the frozen CompPhish external test."""
import argparse
from pathlib import Path
import nbformat as nbf
ROOT=Path(__file__).resolve().parents[1]


def notebook():
    md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
    cells=[md('''# CompPhish v4: frozen external assessment

This notebook reads completed aggregate artifacts only. It does not download raw data, retrain models, alter thresholds, visit recorded websites or render captured HTML. The assessed model is the unchanged59-feature LightGBM, with the threshold explicitly fixed at **0.5** before the external data was scored.

[CompPhish v4](https://data.mendeley.com/datasets/fmbs4kp9wz/4), DOI10.17632/fmbs4kp9wz.4, is an independent corpus of15,358 URL/HTML pairs (7,204 phishing,8,154 benign). Although published in2026, its captures are from September2024–August2025. This is **cross-corpus evaluation, not a forward-time test**. We use its raw archived captures and our own59 inputs, not the upstream70-feature table. Attribution: Richa Goenka, CompPhish v4, CC BY4.0; underlying third-party content may carry additional rights.'''),
    code('''from pathlib import Path
import json,sys
ROOT=next((p for p in [Path.cwd(),*Path.cwd().parents] if (p/'src/compphish_external.py').exists()),None)
if ROOT is None:raise FileNotFoundError('Open from phishing-adversarial-lab.')
if (ROOT/'work/runtime').exists():sys.path.insert(0,str(ROOT/'work/runtime'))
import pandas as pd
from IPython.display import display,Image
report=json.loads((ROOT/'artifacts/reports/compphish_external_v1.json').read_text(encoding='utf-8'))
assert report['threshold']==.5 and not report['classifier_refitted'] and not report['threshold_retuned']
assert not report['upstream70_features_used'] and not report['live_targets_visited']
display(pd.Series({'Dataset':report['dataset'],'Frozen threshold':report['threshold'],
 'Plan SHA256':report['plan_sha256'],'Model manifest SHA256':report['frozen_model_manifest_sha256'],
 'Mapped':report['mapped_rows'],'Scorable':report['scorable_rows'],'Unscorable':report['unscorable_rows']}).to_frame('Value'))'''),
    md('''## Protocol and source integrity

The mapping workbook and HTML ZIP are pinned by file IDs, byte counts and published SHA-256 values. The official version-level Download All endpoint is a fallback when individual file downloads require browser challenges. Only the two required data files are unpacked and checked; no upstream scripts run.

Mapping serial IDs and binary labels are verified against published totals. ZIP entries are read as bytes without extraction or execution; path ambiguity, traversal, uncompressed bounds and per-file bounds are checked. Decode policy is frozen: UTF8-sig strict, then Windows1252 with replacements and explicit flags. No difficult rows are removed because they score badly. Missing archive entries would be reported as unscorable; parsing/capture warnings remain in the scored population. Static parsing uses the frozen256KiB UTF8 prefix.'''),
    code('''display(pd.DataFrame(report['plan']['files']))
display(pd.DataFrame(report['quality_by_label']))
print('Unscorable reasons:',report['unscorable_reasons'])'''),
    md('''## Primary and novel-component results

The primary population retains all scorable mapped observations, including detected overlaps. A secondary population removes every external connected component touching previously inspected training/development candidates or prior official-test identities. External-to-external bridges also propagate overlap. Both populations are reported, with their class counts and prevalence; novel-subset precision should not be compared without those denominators.

Identity columns are registered domains, canonical URLs, full/prefix HTML hashes, canonical private-aware sites and normalized text hashes where available. Prior official-test caches contain only the original four identities; canonical-site and normalized-text overlap there remains incompletely observable. Exact identity checks cannot eliminate all near-duplicate kit overlap.'''),
    code('''table=pd.DataFrame([{'population':'all_scorable',**report['primary']},{'population':'novel_connected',**report['novel_connected']}])
display(table)
display(pd.DataFrame([{'population':k,**v} for k,v in report['group_bootstrap95'].items()]))
display(Image(filename=str(ROOT/'artifacts/charts/31_compphish_external_confusion.png')))'''),
    md('''## Overlap and capture quality

Overlap auditing reads previously inspected test **identity columns only**, not its labels or predictions. It does not refit the classifier or retune the threshold. Domains may recur legitimately across datasets; primary results preserve them while the stricter secondary view measures unfamiliar connected components. Archived source-mode/capture differences and imperfect published labels can affect transfer performance.'''),
    code('''overlap=report['overlap']
display(pd.Series({k:v for k,v in overlap.items() if k not in ['prior_identity_cache_sha256']}).to_frame('Overlap'))
display(pd.DataFrame(report['quality_by_label']))
display(Image(filename=str(ROOT/'artifacts/charts/33_compphish_overlap_quality.png')))'''),
    md('''## Behavior slices and timing

**Completed finding:** all324 published-benign query URLs were flagged at the frozen threshold. Training contained zero benign query URLs; this is consistent with a dataset shortcut. Primary precision71.83% and novel-component precision64.94% show weaker external transfer despite about90% recall. No retuning is performed.

Slices overlap and are heuristic measurements, not independently verified semantic labels. Active-password pages are a proxy for login/credential forms; private-suffix membership does not establish risk. Undefined one-class/empty metrics remain blank. No slice is used to choose a new policy.

Timing covers extraction and prediction inside two concurrent ingestion workers, excluding ZIP read/decode. It reflects this archived page mix and is not a service-latency or throughput benchmark.'''),
    code('''display(pd.DataFrame(report['slices']))
display(pd.Series(report['ingestion_timing']).to_frame('Timing'))
display(Image(filename=str(ROOT/'artifacts/charts/32_compphish_external_cohorts.png')))
for note in report['limitations']:print('-',note)'''),
    md('''## Reproduce

Exact reproduction requires the private frozen model bundle, its evaluation plan and the prior identity caches. The public aggregate report embeds the frozen plan; raw captures, URLs, predictions and model weights are excluded from source/aggregate ZIPs. Install `requirements-external.txt` in the pinned environment.

```powershell
.\\.venv\\Scripts\\python scripts/download_compphish.py
.\\.venv\\Scripts\\python scripts/run_compphish_external.py
# Regenerate aggregates from verified completed500-row checkpoints:
.\\.venv\\Scripts\\python scripts/run_compphish_external.py --summarize-only
```

Checkpoints validate plan, worker and content hashes before reuse. A future model change belongs to a separate development exercise with a new independent test; this dataset is not a threshold-tuning set.''')]
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python3','language':'python'},'language_info':{'name':'python','version':'3.12'}})
    for i,c in enumerate(nb.cells):c.id=f'compphish-{i:02d}'
    return nb

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');a=p.parse_args();target=ROOT/'notebooks/09_compphish_external.ipynb'
    text=nbf.writes(notebook())+'\n'
    if a.check:
        if target.read_text(encoding='utf-8')!=text:raise ValueError('External notebook differs from builder')
    else:target.write_text(text,encoding='utf-8')
    print('External notebook builder PASS')
