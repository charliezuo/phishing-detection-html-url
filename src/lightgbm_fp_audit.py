"""Diagnostic review of every frozen LightGBM false positive; never train or retune."""
import json
import hashlib
import html as html_escape
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from features import FEATURES
from model_release_runtime import load_model,sha256

COHORTS=['FP','TN_random','TN_hard','TP_random','FN_random']
PROBE_FLAGS=['probe_error_challenge_hint','probe_parked_hint','probe_auth_hint','probe_commerce_hint','probe_content_hint',
    'probe_spa_shell_hint','probe_oauth_query_keys','probe_same_site_password_forms','probe_cross_site_password_forms',
    'probe_legacy_cross_site_nonpassword_forms','probe_csrf_password_forms','probe_search_forms','probe_email_only_forms',
    'probe_base_changes_external','probe_body_beyond_cap','probe_prefix_ends_in_script','probe_tail_password_tag_hint',
    'probe_hidden_or_disabled_password_inputs','probe_private_suffix','probe_private_tenant_zero_subdomain']


def finish_review(root):
    root=Path(root)
    private=root/'artifacts/private/lightgbm_fp_audit_2026-12-09'
    reports=root/'artifacts/reports'
    cases=pd.read_parquet(private/'selected_cases.parquet')
    probes=pd.concat([pd.read_parquet(p) for p in sorted((private/'probes').glob('*.parquet'))],ignore_index=True)
    assert len(probes)==len(cases)==9465 and not probes.test_index.duplicated().any()
    assert set(probes.test_index)==set(cases.test_index) and probes.source_hashes_verified.all()
    from fp_feature_hypotheses import augment_host_context,extra_diagnostics
    probes=augment_host_context(probes)
    reviewed=cases.merge(probes,on=['test_index','cohort'],how='left',validate='one_to_one')
    assert reviewed.loc[reviewed.cohort.eq('FP'),'source_hashes_verified'].all()
    fp=reviewed[reviewed.cohort.eq('FP')].copy()
    assert len(fp)==2965
    contributions=np.load(private/'tree_shap_contributions.npz',allow_pickle=False)
    np.testing.assert_array_equal(contributions['test_index'],cases.test_index)
    top=[]
    for row in fp.itertuples():
        values=contributions['values'][row.Index,:-1]
        positive=np.argsort(values)[::-1]
        top.append('; '.join(f'{FEATURES[i]}={getattr(row,FEATURES[i]):.4g} ({values[i]:+.3f} margin)' for i in positive[:4] if values[i]>0))
    fp['top_positive_drivers']=top
    hint_columns=dict(error_or_challenge_hint='probe_error_challenge_hint',parked_or_default_hint='probe_parked_hint',
        authentication_hint='probe_auth_hint',commerce_hint='probe_commerce_hint',content_hint='probe_content_hint',
        spa_shell_hint='probe_spa_shell_hint',body_not_captured='probe_body_beyond_cap',
        cross_site_password_form='probe_cross_site_password_forms',same_site_password_form='probe_same_site_password_forms',
        external_nonpassword_form='probe_legacy_cross_site_nonpassword_forms')
    fp['review_hints']=fp.apply(lambda r:'; '.join(name for name,column in hint_columns.items() if r[column]>0) or 'no_named_hint',axis=1)
    fp['path_chars']=np.rint(np.expm1(fp.path_log_chars)).astype(int)
    fp['visible_chars']=np.rint(np.expm1(fp.visible_log_chars)).astype(int)
    fp.to_parquet(private/'all_2965_false_positives.parquet',index=False)
    csv=fp.drop(columns=['domain_group','url_group','html_group','html_prefix_group']).copy()
    for name in csv.select_dtypes(include=['object','string']).columns:
        csv[name]=csv[name].map(lambda value:"'"+value if isinstance(value,str) and value.lstrip().startswith(('=','+','-','@')) else value)
    csv.to_csv(private/'all_2965_false_positives.csv',index=False)
    rates=[]
    for cohort,part in reviewed.groupby('cohort',sort=False):
        for name in [c for c in probes if c.startswith('probe_')]:
            values=part[name].to_numpy(dtype=float)
            rates.append(dict(cohort=cohort,probe=name,rows=len(part),positive_count=int((values>0).sum()),
                              positive_rate=float((values>0).mean()),mean=float(values.mean()),median=float(np.median(values))))
    pd.DataFrame(rates).to_csv(reports/'lightgbm_fp_audit_candidate_probes.csv',index=False)
    domain_counts=fp.groupby('registered_domain').agg(false_positives=('case_id','size'),score_median=('score','median')).sort_values('false_positives',ascending=False)
    domain_counts.to_csv(private/'false_positive_domains.csv')
    frame=pd.read_parquet(root/'data/derived/official_test_features.parquet')
    result=json.loads((reports/'heldout_test_results.json').read_text(encoding='utf-8'))
    score=np.load(root/result['score_sources']['lightgbm/selected'],allow_pickle=False)
    threshold=float(json.loads((reports/'lightgbm_fp_audit_initial.json').read_text())['threshold'])
    registry=json.loads((reports/'model_release_registry.json').read_text(encoding='utf-8'))
    extra=extra_diagnostics(root,reviewed,frame,load_model(root/registry['directory'],'lightgbm/selected'))
    benign=frame.y.eq(0).to_numpy();predicted=score>=threshold
    path=np.rint(np.expm1(frame.path_log_chars)).astype(int)
    conditions=dict(path_0_to_5_chars=path.le(5),path_over_30_chars=path.gt(30),five_or_fewer_links=frame.link_count.le(5),
        html_at_most_64KiB=frame.html_bytes.le(65536),http_only=frame.has_https.eq(0),
        has_query_parameters=frame.query_parameter_count.gt(0),
        compact_landing_shape=path.le(5)&frame.link_count.le(5)&frame.html_bytes.le(65536))
    buckets=[]
    for name,flag in conditions.items():
        mask=benign&flag.to_numpy()
        buckets.append(dict(bucket=name,benign_rows=int(mask.sum()),false_positives=int((mask&predicted).sum()),
            false_positive_rate=float(predicted[mask].mean()) if mask.any() else None,
            share_of_all_false_positives=float((mask&predicted).sum()/2965)))
    pd.DataFrame(buckets).to_csv(reports/'lightgbm_fp_audit_benign_buckets.csv',index=False)
    hints={name:dict(count=int(fp[column].gt(0).sum()),rate=float(fp[column].gt(0).mean())) for name,column in hint_columns.items()}
    summary=json.loads((reports/'lightgbm_fp_audit_initial.json').read_text(encoding='utf-8'))
    registry=json.loads((reports/'model_release_registry.json').read_text(encoding='utf-8'))
    assert sha256(root/registry['directory']/'release_manifest.json')==summary['release_manifest_sha256']
    assert sha256(root/registry['archive'])==registry['archive_sha256']
    summary.update(automated_static_review_all_false_positives=True,raw_false_positive_rows_reviewed=2965,
        raw_comparison_rows_reviewed=len(reviewed)-2965,all_raw_source_url_html_hashes_verified=True,
        review_hints=hints,benign_buckets=buckets,extra_diagnostics=extra,maximum_fp_count_for_one_domain=int(domain_counts.false_positives.max()),
        private_case_ledger='artifacts/private/lightgbm_fp_audit_2026-12-09/all_2965_false_positives.csv',
        private_review_html='artifacts/private/lightgbm_fp_audit_2026-12-09/review.html',
        diagnostic_source_sha256={n:sha256(root/'src'/n) for n in ['lightgbm_fp_audit.py','fp_html_probe.py','fp_feature_hypotheses.py']},
        saved_release_archive_unchanged=True,
        limitations=['All official-test labels are dataset labels, not independently verified benign status.',
            'Rule-based page hints overlap and can match phishing content too; they are not verified page categories.',
            'Keyword page hints are English-centric and do not establish semantic categories for non-English captures.',
            'Native TreeSHAP explains the existing score, not causes or effects of adding a feature.',
            'Control raw pages are seeded samples; hard TNs are deliberately near the existing decision boundary.',
            'Feature proposals informed by these inspected test errors must be developed on training/development data and evaluated independently.',
            'Raw HTML is processed offline; JavaScript/rendered content, live domain ownership and reputation are not verified.',
            'No new model was fitted and no precision improvement from feature engineering has been measured.'])
    (reports/'lightgbm_fp_audit_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    make_private_viewer(fp,private/'review.html')
    # Deterministic examples for human/assistant spot-checking of summaries, not label verification.
    examples=fp.sort_values('score',ascending=False).head(19)
    for column in hint_columns.values():
        part=fp[fp[column].gt(0)].sort_values('score',ascending=False).head(2)
        examples=pd.concat([examples,part]).drop_duplicates('case_id')
    examples[['case_id','registered_domain','title','visible_excerpt','score','review_hints','top_positive_drivers']].to_json(
        private/'manual_review_examples.json',orient='records',indent=2,force_ascii=False)
    print(json.dumps(dict(reviewed_false_positives=2965,reviewed_raw_total=len(reviewed),hints=hints,buckets=buckets,
        largest_domain_count=int(domain_counts.false_positives.max())),indent=2),flush=True)
    return summary


def make_private_viewer(fp,path):
    import secrets
    nonce=secrets.token_urlsafe(24)
    columns=['case_id','display_url','registered_domain','title','visible_excerpt','score','review_hints',
        'top_positive_drivers','path_chars','visible_chars','link_count','form_count','password_input_count',
        'html_truncated','probe_password_forms','probe_cross_site_password_forms','probe_legacy_cross_site_nonpassword_forms',
        'probe_body_beyond_cap','probe_oauth_query_keys']
    records=fp[columns].sort_values('score',ascending=False).to_dict('records')
    payload=json.dumps(records,ensure_ascii=True,allow_nan=False).replace('<',chr(92)+'u003c').replace('>',chr(92)+'u003e').replace('&',chr(92)+'u0026')
    page='''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'nonce-NONCE'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'; connect-src 'none'">
<title>LightGBM: all 2,965 false-positive records</title><style>
body{font:15px system-ui;background:#f4f6f8;color:#173549;margin:24px;max-width:1600px}h1{margin-bottom:8px}p{line-height:1.5}.controls{display:flex;gap:12px;flex-wrap:wrap;margin:20px 0}input,select,button{font:inherit;padding:9px;border:1px solid #9aa5af;border-radius:5px}input{min-width:350px}table{border-collapse:collapse;background:white;width:100%}td,th{padding:12px;text-align:left;vertical-align:top;border-bottom:1px solid #dce2e6}th{background:#e6edf2}td:first-child{width:20%}.small{font-size:12px;color:#586c7b;overflow-wrap:anywhere}pre{white-space:pre-wrap;word-break:break-word;font:12px ui-monospace}.tag{color:#86529b}summary{cursor:pointer}.score{font-weight:bold}#status{margin:14px 0}</style></head><body>
<h1>LightGBM false-positive review</h1><p>Every one of the <b>2,965</b> official-test rows labeled benign and flagged by the frozen policy (threshold 0.6127130978498845). Dataset labels are not independently verified. Page hints are overlapping heuristics. Scores are uncalibrated. Original pages/scripts are never rendered or fetched here; query values are redacted and URLs are defanged.</p>
<div class="controls"><input id="search" type="search" placeholder="Filter by domain, title, hint, feature or case ID"><select id="score"><option value="0">All scores</option><option value="0.9">Score ≥ 0.90</option><option value="0.99">Score ≥ 0.99</option></select><button id="prev">Previous 50</button><button id="next">Next 50</button></div><div id="status"></div>
<table><thead><tr><th>Case / model score</th><th>Saved page text</th><th>Model drivers and static diagnostics</th></tr></thead><tbody id="rows"></tbody></table>
<script nonce="NONCE" type="application/json" id="data">PAYLOAD</script>
<script nonce="NONCE">const cases=JSON.parse(document.getElementById('data').textContent);let page=0;let current=[];
const search=document.getElementById('search'),score=document.getElementById('score'),rows=document.getElementById('rows');
function add(parent,tag,text,cls){const el=document.createElement(tag);el.textContent=text;if(cls)el.className=cls;parent.appendChild(el);return el;}
function defang(value){return String(value).replace(/https?:/gi,'hxxps:').replace(/\\./g,'[.]');}
function draw(){const term=search.value.toLowerCase();current=cases.filter(c=>c.score>=Number(score.value)&&(!term||[c.case_id,c.registered_domain,c.title,c.review_hints,c.top_positive_drivers].join(' ').toLowerCase().includes(term)));page=Math.max(0,Math.min(page,Math.max(0,Math.ceil(current.length/50)-1)));rows.replaceChildren();for(const c of current.slice(page*50,page*50+50)){const tr=add(rows,'tr','');const a=add(tr,'td','');add(a,'div',c.case_id,'small');add(a,'div',c.score.toFixed(6),'score');add(a,'p',defang(c.display_url),'small');const b=add(tr,'td','');add(b,'b',c.title||'[no title]');add(b,'p',c.visible_excerpt||'[no visible excerpt]');add(b,'div',c.review_hints,'tag');const d=add(tr,'td','');add(d,'pre',c.top_positive_drivers);const details=add(d,'details','');add(details,'summary','Static measurements');add(details,'pre',JSON.stringify(Object.fromEntries(Object.entries(c).filter(([k])=>!['case_id','display_url','registered_domain','title','visible_excerpt','score','review_hints','top_positive_drivers'].includes(k))),null,2));}document.getElementById('status').textContent=current.length+' matching cases — page '+(page+1)+' / '+Math.max(1,Math.ceil(current.length/50));}
search.addEventListener('input',()=>{page=0;draw();});score.addEventListener('change',()=>{page=0;draw();});document.getElementById('prev').addEventListener('click',()=>{page--;draw();});document.getElementById('next').addEventListener('click',()=>{page++;draw();});draw();</script></body></html>'''
    path.write_text(page.replace('NONCE',nonce).replace('PAYLOAD',payload),encoding='utf-8')


def write_charts(root):
    import matplotlib.pyplot as plt
    from analysis import plot_style
    root=Path(root);reports=root/'artifacts/reports';directory=root/'artifacts/charts'
    plot_style()
    def save(fig,name,title):
        fig.suptitle(title,fontsize=16,fontweight='bold',x=.06,ha='left',y=.99,color='#173549')
        fig.text(.06,.015,'Post-test diagnostics of frozen LightGBM; exploratory associations, not measured feature-engineering gains',fontsize=8,color='#687680')
        fig.tight_layout(rect=(.02,.045,1,.94))
        fig.savefig(directory/(name+'.png'),dpi=160,bbox_inches='tight')
        fig.savefig(directory/(name+'.svg'),bbox_inches='tight')
    summary=json.loads((reports/'lightgbm_fp_audit_summary.json').read_text(encoding='utf-8'))
    existing=pd.read_csv(reports/'lightgbm_fp_audit_existing_features.csv').set_index('feature')
    fp=summary['cohorts']['FP'];tn=summary['cohorts']['TN']
    labels=['URL path (characters)','Links (count)','Raw text nodes (characters)','HTML size (KiB)','Scripts (count)','Title (characters)']
    fp_values=[np.expm1(existing.loc['path_log_chars','fp_median']),existing.loc['link_count','fp_median'],
               fp['visible_chars_median'],fp['html_bytes_median']/1024,existing.loc['script_count','fp_median'],np.expm1(existing.loc['title_log_chars','fp_median'])]
    tn_values=[np.expm1(existing.loc['path_log_chars','tn_median']),existing.loc['link_count','tn_median'],
               tn['visible_chars_median'],tn['html_bytes_median']/1024,existing.loc['script_count','tn_median'],np.expm1(existing.loc['title_log_chars','tn_median'])]
    fig,axes=plt.subplots(1,2,figsize=(15,6))
    y=np.arange(len(labels))
    for offset,values,color,label in [(-.18,fp_values,'#ba4c5a','All false positives'),(.18,tn_values,'#247991','All true negatives')]:
        bars=axes[0].barh(y+offset,values,.35,color=color,label=label)
        axes[0].bar_label(bars,labels=[f'{v:,.0f}' for v in values],padding=3,fontsize=8)
    axes[0].set_yticks(y,labels);axes[0].invert_yaxis()
    axes[0].set(xscale='log',xlabel='Median value (log scale; units listed per row)',title='Small-page / short-path morphology')
    axes[0].set_xlim(2,max(tn_values)*2)
    axes[0].legend(frameon=False,fontsize=8)
    rates=pd.read_csv(reports/'lightgbm_fp_audit_indicator_rates.csv')
    indicators=['no_forms','no_password_inputs','html_truncated','http_only'];x=np.arange(4)
    for offset,cohort,color in [(-.25,'FP','#ba4c5a'),(0,'TN','#247991'),(.25,'TP','#398452')]:
        values=rates[rates.cohort.eq(cohort)].set_index('indicator').loc[indicators,'rate']*100
        axes[1].bar(x+offset,values,.24,label=cohort,color=color)
    axes[1].set_xticks(x,['No forms','No password field','Truncated HTML','HTTP only'],rotation=15)
    axes[1].set(ylabel='Share of cohort (%)',ylim=(0,105),title='Absence of a password form is not a benign rule')
    axes[1].legend(frameon=False,fontsize=9,ncol=3)
    save(fig,'20_lightgbm_fp_structure','All 2,965 false positives versus full-test comparator cohorts')
    table=pd.read_csv(reports/'lightgbm_fp_audit_shap.csv')
    names=table[table.cohort.eq('FP')].nlargest(12,'mean_positive_contribution').feature.tolist()
    fig,ax=plt.subplots(figsize=(12,7))
    y=np.arange(len(names))
    for offset,cohort,color,label in [(-.25,'FP','#ba4c5a','All FP (2,965)'),(0,'TN_hard','#9aa5af','Near-boundary TN sample (1,500)'),(.25,'TP_random','#398452','Random TP sample (2,000)')]:
        values=table[table.cohort.eq(cohort)].set_index('feature').loc[names,'mean_positive_contribution']
        ax.barh(y+offset,values,.24,label=label,color=color)
    ax.set_yticks(y,[name.replace('_',' ') for name in names]);ax.invert_yaxis()
    ax.set(xlabel='Mean positive TreeSHAP contribution (raw log-odds; not causal)',ylabel='')
    ax.legend(frameon=False,fontsize=9,loc='lower right')
    save(fig,'21_lightgbm_fp_tree_shap','What pushes the existing model toward phishing on its false positives')
    probes=pd.read_csv(reports/'lightgbm_fp_audit_candidate_probes.csv')
    cohorts=['FP','TN_random','TN_hard','TP_random']
    values=probes.pivot(index='probe',columns='cohort',values='positive_rate').loc[PROBE_FLAGS,cohorts].to_numpy()*100
    fig,ax=plt.subplots(figsize=(12,10))
    graphic=ax.imshow(values,vmin=0,vmax=100,cmap='Blues',aspect='auto')
    ax.set_yticks(np.arange(len(PROBE_FLAGS)),[name.removeprefix('probe_').replace('_',' ') for name in PROBE_FLAGS])
    ax.set_xticks(np.arange(4),['All FP\n2,965','Random TN\n2,000','Hard TN\n1,500','Random TP\n2,000'])
    for i in range(len(PROBE_FLAGS)):
        for j in range(4):ax.text(j,i,f'{values[i,j]:.1f}%',ha='center',va='center',fontsize=9,color='white' if values[i,j]>55 else '#173549')
    fig.colorbar(graphic,ax=ax,label='Observed positive-probe rate within each cohort (%)')
    save(fig,'22_lightgbm_fp_candidate_context','Candidate context signals overlap across benign and phishing pages')


def export_aggregates(root):
    import zipfile
    root=Path(root)
    target=root/'artifacts/lightgbm_fp_audit_artifacts.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((root/'artifacts/reports').glob('lightgbm_fp_audit_*')):
            if path.suffix in ('.json','.csv'):archive.write(path,'reports/'+path.name)
        for prefix in ('20_','21_','22_'):
            for path in sorted((root/'artifacts/charts').glob(prefix+'*')):
                if path.suffix in ('.png','.svg'):archive.write(path,'charts/'+path.name)
    return target


def prepare_review(root):
    root=Path(root)
    private=root/'artifacts/private/lightgbm_fp_audit_2026-12-09'
    private.mkdir(parents=True,exist_ok=True)
    reports=root/'artifacts/reports'
    result=json.loads((reports/'heldout_test_results.json').read_text(encoding='utf-8'))
    registry=json.loads((reports/'model_release_registry.json').read_text(encoding='utf-8'))
    release=root/registry['directory']
    detector=load_model(release,'lightgbm/selected')
    frame=pd.read_parquet(root/'data/derived/official_test_features.parquet')
    scores=np.load(root/result['score_sources']['lightgbm/selected'],allow_pickle=False)
    y=frame.y.to_numpy();predicted=scores>=detector.threshold
    masks=dict(FP=(y==0)&predicted,TN=(y==0)&~predicted,TP=(y==1)&predicted,FN=(y==1)&~predicted)
    assert masks['FP'].sum()==2965 and len(frame)==168060
    selected=[]
    rng=np.random.default_rng(20261209)
    def add(indices,cohort):
        selected.extend(dict(test_index=int(i),cohort=cohort) for i in indices)
    add(np.flatnonzero(masks['FP']),'FP')
    random_tn=rng.choice(np.flatnonzero(masks['TN']),2000,replace=False)
    add(random_tn,'TN_random')
    hard=np.flatnonzero(masks['TN'])
    hard=hard[~np.isin(hard,random_tn)]
    add(hard[np.argsort(scores[hard],kind='stable')[-1500:]],'TN_hard')
    add(rng.choice(np.flatnonzero(masks['TP']),2000,replace=False),'TP_random')
    add(rng.choice(np.flatnonzero(masks['FN']),1000,replace=False),'FN_random')
    cases=pd.DataFrame(selected)
    assert not cases.test_index.duplicated().any()
    cases=cases.merge(frame.reset_index(names='test_index'),on='test_index',how='left',validate='one_to_one')
    cases['score']=scores[cases.test_index]
    cases['case_id']=cases.apply(lambda r:f'{r.cohort}-{r.source_shard.replace(".parquet","")}-{r.source_row}',axis=1)
    cases.to_parquet(private/'selected_cases.parquet',index=False)
    with threadpool_limits(limits=1):
        x=detector.imputer.transform(cases[FEATURES].to_numpy(dtype=float))
        contributions=detector.model.predict(x,pred_contrib=True,num_threads=1)
        margin=detector.model.predict(x,raw_score=True,num_threads=1)
        additivity=float(np.max(np.abs(contributions.sum(axis=1)-margin)))
        assert additivity<1e-7
        assert np.allclose(1/(1+np.exp(-margin)),cases.score,rtol=1e-12,atol=1e-12)
    np.savez(private/'tree_shap_contributions.npz',values=contributions,test_index=cases.test_index.to_numpy(),columns=np.array(FEATURES+['expected_margin']))
    shap_rows=[]
    for cohort,part in cases.groupby('cohort',sort=False):
        values=contributions[part.index,:-1]
        for i,name in enumerate(FEATURES):
            shap_rows.append(dict(cohort=cohort,feature=name,rows=len(part),mean_contribution=float(values[:,i].mean()),
                mean_positive_contribution=float(np.maximum(values[:,i],0).mean()),mean_absolute_contribution=float(np.abs(values[:,i]).mean())))
    pd.DataFrame(shap_rows).to_csv(reports/'lightgbm_fp_audit_shap.csv',index=False)
    feature_rows=[]
    for name in FEATURES:
        fp=frame.loc[masks['FP'],name].to_numpy(dtype=float);tn=frame.loc[masks['TN'],name].to_numpy(dtype=float)
        scale=np.sqrt((np.var(fp)+np.var(tn))/2)
        record=dict(feature=name,fp_mean=float(fp.mean()),tn_mean=float(tn.mean()),fp_median=float(np.median(fp)),
                    tn_median=float(np.median(tn)),standardized_mean_difference=float((fp.mean()-tn.mean())/scale) if scale else 0.)
        feature_rows.append(record)
    pd.DataFrame(feature_rows).to_csv(reports/'lightgbm_fp_audit_existing_features.csv',index=False)
    indicators=dict(html_truncated=frame.html_truncated.eq(1),no_forms=frame.form_count.eq(0),
        no_password_inputs=frame.password_input_count.eq(0),has_password_input=frame.password_input_count.gt(0),
        external_form=frame.external_form_count.gt(0),auth_url_keyword=frame.auth_keyword_count.gt(0),
        visible_login_keyword=frame.login_terms_per_1k_chars.gt(0),no_visible_text=frame.visible_log_chars.eq(0),
        tiny_visible_text=np.expm1(frame.visible_log_chars).lt(100),http_only=frame.has_https.eq(0),
        meta_refresh=frame.meta_refresh.eq(1),iframe=frame.iframe_count.gt(0),parse_failed=frame.html_parse_failed.eq(1))
    rates=[]
    for cohort,mask in masks.items():
        for name,flag in indicators.items():rates.append(dict(cohort=cohort,indicator=name,rows=int(mask.sum()),count=int((mask&flag.to_numpy()).sum()),rate=float(flag.to_numpy()[mask].mean())))
    pd.DataFrame(rates).to_csv(reports/'lightgbm_fp_audit_indicator_rates.csv',index=False)
    language=[]
    for value,part in frame[frame.y.eq(0)].groupby('language'):
        index=part.index
        language.append(dict(language=value,benign_rows=len(part),false_positives=int(predicted[index].sum()),false_positive_rate=float(predicted[index].mean())))
    pd.DataFrame(language).sort_values('false_positives',ascending=False).to_csv(reports/'lightgbm_fp_audit_languages.csv',index=False)
    cohort_summary={}
    for cohort,mask in masks.items():
        part=frame.loc[mask]
        cohort_summary[cohort]=dict(rows=len(part),domains=int(part.domain_group.nunique()),
            html_bytes_median=float(part.html_bytes.median()),visible_chars_median=float(np.expm1(part.visible_log_chars).median()),
            score_min=float(scores[mask].min()),score_median=float(np.median(scores[mask])),score_p90=float(np.percentile(scores[mask],90)),
            score_ge_0_9=int((scores[mask]>=.9).sum()),score_ge_0_99=int((scores[mask]>=.99).sum()))
    summary=dict(scope='Post-test diagnostic error analysis; all 2965 FP reviewed statically; no retraining, retuning or causal improvement claim.',
        model_id='lightgbm/selected',threshold=detector.threshold,release_manifest_sha256=sha256(release/'release_manifest.json'),
        full_test_rows=len(frame),cohorts=cohort_summary,raw_review_cohorts=cases.cohort.value_counts().to_dict(),
        seed=20261209,tree_shap_additivity_max_abs_error=additivity,models_changed=False,thresholds_changed=False,
        shap_note='Native TreeSHAP contributions in raw log-odds, not causal explanations or calibrated probabilities.',
        raw_review_note='Every FP plus seeded random TN/TP/FN and near-boundary TN controls; control summaries from raw review are sample descriptions.')
    (reports/'lightgbm_fp_audit_initial.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)
    print('Top FP positive TreeSHAP drivers:',flush=True)
    print(pd.DataFrame(shap_rows).query("cohort=='FP'").sort_values('mean_positive_contribution',ascending=False).head(12).to_string(index=False),flush=True)
    return cases,summary
