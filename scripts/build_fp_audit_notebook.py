"""Build a read-only reference for the complete false-positive diagnostic audit."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import textwrap

ROOT=Path(__file__).resolve().parents[1]


def build():
    cells=[]
    def add(kind,text):
        source=textwrap.dedent(text).strip()+'\n'
        cell=dict(cell_type=kind,id=hashlib.sha256((str(len(cells))+source).encode()).hexdigest()[:12],metadata={},source=source.splitlines(keepends=True))
        if kind=='code':ast.parse(source);cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    add('markdown','''
        # LightGBM: case-by-case false-positive audit

        Review every one of the **2,965** official-test rows labeled benign but flagged by the frozen `lightgbm/selected` policy at threshold **0.6127130978498845**. This is **post-test diagnostic analysis**, not a new performance estimate or a new model. Dataset benign labels are not independently verified.

        Native TreeSHAP contributions are checked against the model's raw margin and saved predictions. Raw HTML/URL identity hashes are verified for all selected cases. Static diagnostic probes cover every FP plus 2,000 random TN, 1,500 near-boundary TN, 2,000 random TP and 1,000 random FN controls. Samples use seed 20261209; raw control rates are sample descriptions, not population FPR estimates.

        This notebook reads the aggregate evidence. All original models, thresholds and the saved release remain unchanged. Any feature engineering prompted by these inspected errors must use training/development data and require a new independent assessment.
    ''')
    add('code','''
        import json
        from pathlib import Path
        import sys
        import pandas as pd
        from IPython.display import Image,display
        here=Path.cwd()
        PROJECT_ROOT=here if (here/'src/lightgbm_fp_audit.py').exists() else here.parent
        assert (PROJECT_ROOT/'src/lightgbm_fp_audit.py').exists(),'Open from the project checkout'
        REPORTS=PROJECT_ROOT/'artifacts/reports'
        result=json.loads((REPORTS/'lightgbm_fp_audit_summary.json').read_text(encoding='utf-8'))
        assert result['raw_false_positive_rows_reviewed']==2965
        assert not result['models_changed'] and not result['thresholds_changed']
        display(pd.DataFrame(result['cohorts']).T)
        print('All raw FP cases audited:',result['raw_false_positive_rows_reviewed'])
        print('Comparison cases audited:',result['raw_comparison_rows_reviewed'])
        print('TreeSHAP additivity maximum error:',result['tree_shap_additivity_max_abs_error'])
    ''')
    add('markdown','''
        ## Structural cues and the actual model decision

        Compare full FP/TN/TP/FN populations using the original 35 frozen features. TreeSHAP explains score components in raw log-odds; it is not causal evidence that changing a feature will improve generalization. Near-boundary TN controls help distinguish broad class separation from what is missing around the operating threshold.
    ''')
    add('code','''
        display(pd.read_csv(REPORTS/'lightgbm_fp_audit_existing_features.csv').sort_values('standardized_mean_difference').round(4))
        display(pd.read_csv(REPORTS/'lightgbm_fp_audit_benign_buckets.csv').round(4))
        display(Image(filename=str(PROJECT_ROOT/'artifacts/charts/20_lightgbm_fp_structure.png')))
        display(Image(filename=str(PROJECT_ROOT/'artifacts/charts/21_lightgbm_fp_tree_shap.png')))
    ''')
    add('markdown','''
        ## Candidate context features, representation checks and training coverage

        Current visible-text length includes formatting whitespace. The diagnostic parser separately measures whitespace-normalized readable text, preserving the original extractor unchanged. A synthetic equal-length/equal-readable-content check moves whitespace into a comment; the only changed original predictor is `visible_log_chars`. Scores from that check are representation diagnostics, not dataset accuracy or an estimated improvement.

        Hostname probes distinguish private-suffix tenant boundaries (important for grouping) from lexical hostname labels and ICANN-level subdomains. Form probes associate password inputs with their own destinations/methods, distinguish external search/contact forms, and resolve `<base href>` consistently. Coverage probes identify bodies outside the 256 KiB prefix. Keyword page hints overlap and are English-centric; neither OAuth-looking keys, a hosting provider nor missing password fields proves a page benign.
    ''')
    add('code','''
        display(pd.read_csv(REPORTS/'lightgbm_fp_audit_text_normalization.csv').round(3))
        display(pd.read_csv(REPORTS/'lightgbm_fp_audit_training_coverage.csv').round(4))
        display(pd.read_csv(REPORTS/'lightgbm_fp_audit_synthetic_whitespace.csv').round(6))
        probes=pd.read_csv(REPORTS/'lightgbm_fp_audit_candidate_probes.csv')
        display(probes[probes.probe.isin(['probe_private_suffix','probe_private_tenant_zero_subdomain',
            'probe_body_beyond_cap','probe_same_site_password_forms','probe_cross_site_password_forms'])].round(4))
        display(Image(filename=str(PROJECT_ROOT/'artifacts/charts/22_lightgbm_fp_candidate_context.png')))
    ''')
    add('markdown','''
        ## Review each case privately and reproduce

        The local, searchable viewer is `artifacts/private/lightgbm_fp_audit_2026-12-09/review.html`; its CSV/Parquet ledger contains all 2,965 records, per-case positive model drivers and static probes. URLs are defanged, query values redacted, source pages/scripts never rendered or fetched, and dataset text is inserted as text rather than markup. The private viewer and case rows are excluded from source/aggregate exports.

        `scripts/run_fp_audit.py` reproduces the numeric, attribution and raw-page audit using existing local data/model caches, without network visits or fitting. `--summarize-only` reuses completed local probe files. Full reproduction requires the private raw test cache and saved models; the aggregate reference tables/charts can be inspected without them.

        New feature groups must be evaluated through training-only grouped development, with recall and extraction latency constraints, followed by an independent test. Do not add a rule to trust password-free pages, known hosting providers, challenge text or SSO-looking parameters.
    ''')
    add('code','''
        print('Private case viewer:',PROJECT_ROOT/result['private_review_html'])
        print('Frozen models changed:',result['models_changed'])
        print('Thresholds changed:',result['thresholds_changed'])
        print('Measured feature-engineering precision gain: not established; no new model fitted')
    ''')
    return dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python')),nbformat=4,nbformat_minor=5)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');args=parser.parse_args()
    target=ROOT/'notebooks/05_lightgbm_false_positive_audit.ipynb'
    content=json.dumps(build(),ensure_ascii=False,indent=1)+'\n'
    if args.check:
        assert target.read_text(encoding='utf-8')==content
        print('False-positive notebook deterministic; code cells parse.')
    else:target.write_text(content,encoding='utf-8');print('Built false-positive audit reference notebook.')
