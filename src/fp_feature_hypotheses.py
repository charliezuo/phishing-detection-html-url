"""Measure training coverage and representation sensitivity without fitting a model."""
from pathlib import Path
import ipaddress

import numpy as np
import pandas as pd
import tldextract

from boosting_benchmark import benchmark_split
from features import FEATURES,SUFFIX,parsed_url
from fp_html_probe import diagnostic_features

ICANN=tldextract.TLDExtract(suffix_list_urls=(),cache_dir=None,include_psl_private_domains=False)


def hostname_context(host):
    try:
        ipaddress.ip_address(host)
        return dict(probe_private_suffix=0,probe_total_hostname_labels=0,probe_icann_subdomain_count=0,
                    probe_private_tenant_zero_subdomain=0)
    except ValueError:pass
    tenant=SUFFIX(host)
    public=ICANN(host)
    private=bool(tenant.is_private)
    count=len(tenant.subdomain.split('.')) if tenant.subdomain else 0
    return dict(probe_private_suffix=int(private),probe_total_hostname_labels=len(host.split('.')) if host else 0,
                probe_icann_subdomain_count=len(public.subdomain.split('.')) if public.subdomain else 0,
                probe_private_tenant_zero_subdomain=int(private and count==0 and len(host.split('.'))>=3))


def augment_host_context(probes):
    unique={host:hostname_context(host) for host in probes.host.unique()}
    context=pd.DataFrame([unique[host] for host in probes.host],index=probes.index)
    return pd.concat([probes,context],axis=1)


def extra_diagnostics(root,reviewed,test,detector):
    root=Path(root);reports=root/'artifacts/reports'
    text=[]
    for cohort,part in reviewed.groupby('cohort',sort=False):
        original=np.rint(np.expm1(part.visible_log_chars)).to_numpy()
        normal=part.probe_normalized_text_chars.to_numpy()
        raw=part.probe_raw_visible_chars.to_numpy()
        good=part.html_parse_failed.eq(0)&part.probe_parse_failed.eq(0)
        assert np.allclose(original[good],raw[good],atol=1e-6,rtol=0),'Raw text accounting differs from frozen extractor'
        text.append(dict(cohort=cohort,rows=len(part),original_visible_chars_median=float(np.median(original)),
                    normalized_visible_chars_median=float(np.median(normal)),
                    original_to_normalized_ratio_median=float(np.median(original/np.maximum(normal,1))),
                    normalized_text_under_100_chars=int((normal<100).sum()),
                    formatting_whitespace_median=float(np.median(part.probe_formatting_whitespace_fraction))))
    pd.DataFrame(text).to_csv(reports/'lightgbm_fp_audit_text_normalization.csv',index=False)
    development=pd.read_parquet(root/'data/derived/pilot_features.parquet')
    train,validation,_=benchmark_split(development)
    coverage=[]
    for subset,part in [('training',train),('development_validation',validation),('official_test',test)]:
        path=np.rint(np.expm1(part.path_log_chars))
        conditions=dict(short_path=path.le(5),small_html=part.html_bytes.le(65536),few_links=part.link_count.le(5),
            compact_landing_shape=path.le(5)&part.link_count.le(5)&part.html_bytes.le(65536),
            query_parameters=part.query_parameter_count.gt(0),http_only=part.has_https.eq(0))
        for name,flag in conditions.items():
            n=int(flag.sum());benign=int((flag&part.y.eq(0)).sum());phish=int((flag&part.y.eq(1)).sum())
            coverage.append(dict(subset=subset,bucket=name,total_rows=len(part),total_benign_rows=int(part.y.eq(0).sum()),
                matching_rows=n,matching_benign_rows=benign,matching_phishing_rows=phish,
                phishing_fraction_in_bucket=phish/n if n else None))
    # Private-suffix support uses only the original training URL column, not HTML or live lookups.
    hosts={}
    for shard,part in train.groupby('source_shard'):
        urls=pd.read_parquet(root/'data/raw'/shard,columns=['url'])
        for row in part.itertuples():hosts[row.Index]=hostname_context(parsed_url(urls.iloc[row.source_row].url)[1])
    private=np.array([hosts[i]['probe_private_tenant_zero_subdomain'] for i in train.index],dtype=bool)
    coverage.append(dict(subset='training',bucket='private_tenant_zero_subdomain',total_rows=len(train),
        total_benign_rows=int(train.y.eq(0).sum()),matching_rows=int(private.sum()),
        matching_benign_rows=int((private&train.y.eq(0).to_numpy()).sum()),
        matching_phishing_rows=int((private&train.y.eq(1).to_numpy()).sum()),
        phishing_fraction_in_bucket=float(train.y.to_numpy()[private].mean()) if private.any() else None))
    pd.DataFrame(coverage).to_csv(reports/'lightgbm_fp_audit_training_coverage.csv',index=False)
    # Two synthetic documents differ only in whether formatting whitespace is visible or inside a comment.
    # Their total length and readable content are equal. No claim of dataset accuracy is made.
    sensitivity=[]
    for count in (16,64,256,1024,4096,16384):
        records=[]
        for name,padding in [('whitespace',' '*count),('comment','<!--'+' '*(count-7)+'-->')]:
            page='<html><head><title>Example company</title></head><body>'+padding+'<main><p>Company services and contact information.</p></main></body></html>'
            measured={**detector.extractor.url_features('https://example.org/'),
                      **detector.extractor.html_features(page,'https://example.org/')}
            proposed=diagnostic_features('https://example.org/',page)
            records.append((name,measured,proposed))
        different=[f for f in FEATURES if records[0][1][f]!=records[1][1][f]]
        assert different==['visible_log_chars']
        assert records[0][2]['probe_normalized_text_chars']==records[1][2]['probe_normalized_text_chars']
        for name,measured,proposed in records:
            score,_=detector.predict_features([measured[f] for f in FEATURES])
            sensitivity.append(dict(scope='Synthetic representation check, not test-set performance',padding_chars=count,
                representation=name,html_chars=int(round(np.expm1(measured['html_log_chars']))),
                original_visible_chars=int(round(np.expm1(measured['visible_log_chars']))),
                normalized_text_chars=proposed['probe_normalized_text_chars'],score=float(score[0])))
    pd.DataFrame(sensitivity).to_csv(reports/'lightgbm_fp_audit_synthetic_whitespace.csv',index=False)
    return dict(text_normalization=text,training_coverage=coverage,
                controlled_whitespace_check=dict(only_original_feature_changed='visible_log_chars',synthetic_cases=len(sensitivity),
                    maximum_paired_score_difference=max(abs(sensitivity[i]['score']-sensitivity[i+1]['score']) for i in range(0,len(sensitivity),2)),
                    normalized_readable_text_identical=True,scope='Representation diagnostic only; not an improvement estimate'))
