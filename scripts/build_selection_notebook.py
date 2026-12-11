"""Build an aggregate-only feature comparison and pruning reference notebook."""
from pathlib import Path
import argparse
import nbformat as nbf
ROOT=Path(__file__).resolve().parents[1]


def notebook():
    md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
    cells=[md('''# Expanded-data feature selection

This reference reads completed aggregate reports; it does not train, download pages or open row-level data. The experiment compares original35 with normalized/context59 on identical expanded training rows for RF, XGBoost, LightGBM and CatBoost. LightGBM additionally compares normalized35 and prespecified group omissions.

**Evaluation boundary:** subset and threshold choices use training OOF only, but OOF scores are reused for search rather than nested-CV evaluation. Development has already informed this project. Neither its metrics nor search OOF metrics establish fresh independent generalization. No official test is accessed.'''),
    code('''from pathlib import Path
import json,sys
ROOT=next((p for p in [Path.cwd(),*Path.cwd().parents] if (p/'src/feature_selection.py').exists()),None)
if ROOT is None: raise FileNotFoundError('Open from phishing-adversarial-lab.')
if (ROOT/'work/runtime').exists():sys.path.insert(0,str(ROOT/'work/runtime'))
import pandas as pd
from IPython.display import display,Image
report=json.loads((ROOT/'artifacts/reports/feature_selection_v3.json').read_text(encoding='utf-8'))
assert not report['official_test_accessed'] and not report['development_used_for_selection']
assert report['prior_releases_unchanged']
print(report['scope'])
display(pd.Series({'TRAIN rows':report['plan']['training_rows'],'Development rows':report['plan']['development_rows'],
    'Frozen selected key':report['selected_key'],'Selected input count':report['selected_feature_count'],
    'Plan SHA256':report['plan_sha256'],'Frozen policy SHA256':report['frozen_policies_sha256']}).to_frame('Value'))'''),
    md('''## Matched data, presets and feature semantics

All candidates use the same 27,127 training rows, 1,167 inspected development rows and three grouped training folds. Source/matrix hashes, group memberships, fixed v1 presets and software versions are verified. Previous full59 fits are reused only after input, source, package and payload checks; new assessments share the current timing harness.

`original35` restores the three legacy raw text measurements. `normalized35` collapses whitespace in visible length, title length and login-term density. `full59` adds24 context measurements. Original35 versus59 is evaluated for all four families; normalized35 separates normalization from added context for LightGBM. No importance cutoff or model-weight reuse with incompatible columns is used.'''),
    code('''metrics=pd.DataFrame(report['metrics'])
comparison=metrics.loc[metrics.variant.isin(['original35','full59'])]
display(comparison[['model','variant','policy','feature_count','precision','recall','ranked_phishing_recall','average_precision','fp','fn']])
display(Image(filename=str(ROOT/'artifacts/charts/28_expanded_35_vs_59.png')))'''),
    md('''## Prespecified group removal

The seven groups partition all59 inputs without overlap. Each group is removed independently. If at least two removals meet the OOF retention criteria, their union is tested once. Effects are not assumed additive. The smallest eligible candidate is chosen using training scores; ties favor precision Wilson lower bound, then AP. If no reduced candidate passes,59 is retained.

Common policy floors use full59 OOF recall at0.5 minus1pp globally and minus2pp on ranked-domain phishing. Policies maximize precision Wilson lower bound under both constraints. Retention compares each selected policy with full59's selected policy: at most0.5pp precision loss,1pp recall loss,2pp ranked recall loss and0.005 AP loss. These are engineering tolerances, not confidence intervals or formal equivalence tests.'''),
    code('''groups=report['plan']['groups']
display(pd.DataFrame([{'group':g,'count':len(v),'features':', '.join(v)} for g,v in groups.items()]))
oof=pd.DataFrame(report['oof_results'])
display(oof.loc[oof.family.eq('lightgbm'),['variant','feature_count','removed_groups','precision','recall','ranked_phishing_recall','average_precision','retains_full59_oof_performance']])
display(Image(filename=str(ROOT/'artifacts/charts/29_group_feature_selection.png')))'''),
    md('''## Development after selection freeze

**Completed-run outcome:** keep full59. The preselected normalized35 failed development recall retention. The 52-feature links/scripts omission met development tolerances under its frozen calibrated policy, but this is a post-assessment observation requiring independent confirmation. It does not replace the preselected winner or justify production promotion.

Every subset and threshold is saved before assessment workers receive development inputs. Development guard results are reported without retrying selection. A development failure does not trigger a different subset. Tables include fixed0.5 and selected thresholds; compare matching policies. The four-family35/59 comparison and the bounded LightGBM subset search have different scopes.'''),
    code('''light=metrics.loc[metrics.family.eq('lightgbm')]
display(light[['variant','policy','feature_count','precision','recall','ranked_phishing_recall','average_precision','fp','fn','development_retention_guard']])
display(Image(filename=str(ROOT/'artifacts/charts/30_reduced_candidate_development.png')))
slices=pd.DataFrame(report['slices'])
display(slices.loc[slices.key.isin(['full59/lightgbm',report['selected_key']]) & slices.policy.eq('selected')])'''),
    md('''## Cost and deployment limits

Feature-row timings include imputation/native prediction/threshold but exclude URL/HTML extraction and queues. Each worker is CPU1. Saved bundle sizes exclude runtime packages. **Subset inference still computes all59 measurements before projecting selected columns.** Fewer model inputs may reduce model cost; extraction speed is not assumed to improve.

The selected bundle is experimental. It preserves ordered columns, native weights, imputer, extractor/runtime sources, frozen policies/plan and package pins. Trusted local bundles only; joblib is executable. Existing v1 and context releases are unchanged.'''),
    code('''cost=[]
for key,a in report['assessments'].items():
    cost.append({'key':key,'feature_count':len(a['columns']),
        'row_ms_p50':a['timing']['single_feature_row_ms_p50'],'row_ms_p95':a['timing']['single_feature_row_ms_p95'],
        'native_model_bytes':a['native_model_bytes'],'numeric_bundle_zip_bytes':a['numeric_bundle_zip_bytes']})
display(pd.DataFrame(cost))
display(pd.Series(report['runtime_check']).to_frame('Selected bundle'))
print('Bundle:',report['bundle'])
for note in report['limitations']:print('-',note)'''),
    md('''## Reproduce

Use the completed context experiment's private caches and pinned environment. No GPU or extra dataset download is needed.

```powershell
.\\.venv\\Scripts\\python scripts/run_feature_selection.py
.\\.venv\\Scripts\\python -m unittest discover -s tests -v
```

The runner verifies cached training inputs/software/model hashes and resumes compatible completed jobs. This notebook reads completed aggregate artifacts only. A fresh independent domain/time assessment is required before production claims.''')]
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','name':'python3','language':'python'},'language_info':{'name':'python','version':'3.12'}})
    for i,c in enumerate(nb.cells):c.id=f'selection-{i:02d}'
    return nb

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');args=parser.parse_args()
    path=ROOT/'notebooks/08_feature_selection.ipynb';text=nbf.writes(notebook())+'\n'
    if args.check:
        if path.read_text(encoding='utf-8')!=text:raise ValueError('Notebook differs from builder')
    else:path.write_text(text,encoding='utf-8')
    print('Feature-selection notebook builder PASS')
