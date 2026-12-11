"""Aggregate verification and review only; no new model selection or test scoring."""
import json,os,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'work/runtime'),str(ROOT/'src')]
os.environ['MPLBACKEND']='Agg';os.environ['MPLCONFIGDIR']=str(ROOT/'work/matplotlib')
import numpy as np
import pandas as pd
from context_data import IDENTITIES
from context_runtime import ContextPhishingModel
from dataio import sha_file
from diverse_data import membership_hash
from diverse_extract import dump
from targeted_acquire import STAGE

def summarize():
    root=ROOT;models=root/'artifacts/models'/STAGE;data=root/'data/derived'/STAGE;reports=root/'artifacts/reports'
    r=json.loads((reports/'targeted_benign_v5.json').read_text(encoding='utf-8'))
    names=['base','new_train','validation','test','prior_validation_eligible','prior_test_eligible']
    frames={n:pd.read_parquet(data/(n+'.parquet')) for n in names}
    for n,f in frames.items():
        assert sha_file(data/(n+'.parquet'))==r['partition']['partitions_sha256'][n]
        assert f.sample_key.is_unique
    for name,h in r['jobplan']['implementation_sha256'].items():assert sha_file(root/name)==h
    checks=[]
    for name,job in r['jobplan']['jobs'].items():
        directory=models/name;member=pd.read_parquet(directory/'private_membership.parquet')
        assert len(member)==job['rows'] and membership_hash(member.sample_key)==job['membership_sha256']
        # Every assessed new component is excluded from each fitted model.
        for population in ['validation','test','prior_validation_eligible','prior_test_eligible']:
            assert not set(member.connected_group)&set(frames[population].connected_group)
        result=json.loads((directory/'result.json').read_text(encoding='utf-8'))
        assert all(sha_file(directory/n)==h for n,h in result['files'].items())
        checks.append(dict(model=name,training_rows=len(member),membership_sha256=job['membership_sha256'],payload_verified=True))
    # Recompute direct six-identity overlap independently of saved group IDs.
    for a,b in [('base','validation'),('base','test'),('new_train','validation'),('new_train','test'),('validation','test')]:
        for c in IDENTITIES:assert not ((set(frames[a][c].dropna())-{''})&(set(frames[b][c].dropna())-{''})),(a,b,c)
    runtime=ContextPhishingModel(models/'selected/bundle')
    actual=runtime.predict_features(frames['test'][runtime.columns].to_numpy(float))[0]
    saved=pd.read_parquet(data/'private_target_test_scores.parquet')
    assert np.array_equal(actual,saved.selected_score.to_numpy())
    assert sha_file(root/'artifacts/models/benign_learning_v4/full_augmented/bundle/manifest.json')==r['frozen_v4_manifest_sha256']
    assert sha_file(root/'artifacts/models/releases/phishing_tabular_v1_2026-12-08.zip')=='266a8d7155684f411de7196b09df1423ab356cf23489975f90354d235bbba1ac'
    coverage=[];quality=[]
    for name in ['new_train','validation','test']:
        f=frames[name]
        for kind,part in f.groupby('source_kind'):
            if kind=='sso_provider_html':
                for provider,p in part.groupby('source_provider'):coverage.append(dict(population=name,kind='SSO archive IdP',provider=provider,rows=len(p),groups=p.connected_group.nunique()))
            else:
                from urllib.parse import urlsplit
                part=part.copy();part['platform']=['Vercel' if (urlsplit(u).hostname or '').endswith('.vercel.app') else 'Netlify' if (urlsplit(u).hostname or '').endswith('.netlify.app') else 'Other curated' for u in part.url]
                for provider,p in part.groupby('platform'):coverage.append(dict(population=name,kind='Hosted demo',provider=provider,rows=len(p),groups=p.connected_group.nunique()))
            quality.append(dict(population=name,kind=kind,rows=len(part),missing=int(part.ctx_html_missing.sum()),
                truncated=int(part.ctx_html_truncated.sum()),parse_failed=int(part.ctx_html_parse_failed.sum()),body_seen=int(part.ctx_body_seen.sum())))
    pd.DataFrame(coverage).to_csv(reports/'targeted_benign_v5_coverage.csv',index=False)
    pd.DataFrame(quality).to_csv(reports/'targeted_benign_v5_quality.csv',index=False)
    review=dict(verified_fits=checks,zero_fit_assessment_identity_overlap=True,threshold=.5,feature_count=59,
        selected_name=r['selection']['selected'],new_target_train_rows=len(frames['new_train']),final_training_rows=r['jobplan']['jobs'][r['selection']['selected']]['rows'],
        captured_source_rows=r['acquisition']['rows'],screened_rows=r['partition']['screening']['screened_rows'],
        source_duplicates_before_split=r['partition']['screening']['screened_rows']-sum(len(frames[n]) for n in ['new_train','validation','test']),
        new_test_rows=len(frames['test']),new_test_groups=frames['test'].connected_group.nunique(),raw_parity_pages=r['raw_parity_pages'],
        reload_max_score_error=0.,prior_releases_unchanged=True,coverage=coverage,quality=quality,
        interval_caveat='Row-level Wilson intervals assume independent captures and are descriptive only. SSO test has23 captures in just2 provider-domain groups; zero errors is not evidence of zero population risk. Group bootstrap can degenerate with all-zero errors and few groups.',
        source_caveat='Provenance-based weak benign labels; official IdP endpoints and platform catalog inclusion are not blanket security guarantees.',
        implementation_sha256=r['jobplan']['implementation_sha256'],
        protocol_erratum='The frozen protocol split_policy text says30313 prior rows; actual input was30213, as recorded in the partition audit and memberships. This transcription error did not affect splitting or fitting; the original frozen file remains unchanged.')
    dump(reports/'targeted_benign_v5_review.json',review)
    # Add denominators to figures without changing fitted code or results.
    import matplotlib.pyplot as plt
    from targeted_experiment import charts
    charts(root,r);figures=[plt.figure(i) for i in plt.get_fignums()]
    first=figures[-2];first.axes[0].set_xticks([0,1,2],['All benign\nn=41 /20 groups','SSO IdP HTML\nn=23 /2 groups','Hosted demos\nn=18 /18 groups'])
    first.axes[0].set_ylim(0,115);first.axes[1].set_title('Prior regression:2,762 pages /1,271 phishing')
    first.tight_layout(rect=(.02,.045,1,.94))
    for suffix in ['png','svg']:first.savefig(root/'artifacts/charts'/('37_targeted_benign_results.'+suffix),dpi=160,bbox_inches='tight')
    with zipfile.ZipFile(models/'selected_bundle.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted((models/'selected/bundle').rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:z.write(p,'bundle/'+p.relative_to(models/'selected/bundle').as_posix())
    print('PASS:3 fit memberships/payloads, tenant-aware six identities, reload parity and previous releases.')
    return review

if __name__=='__main__':summarize()
