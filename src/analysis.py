"""Pilot diagnostics, leakage-aware baselines and exportable scientific charts."""
import json
import hashlib
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier,BaggingClassifier,HistGradientBoostingClassifier,RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score,brier_score_loss,confusion_matrix,
    precision_recall_curve,precision_score,recall_score,f1_score,roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from joblib import parallel_backend
from threadpoolctl import threadpool_limits

COLORS={'benign':'#247991','phish':'#d26a38'}
SUBTITLE='Training-only convenience pilot; inspected validation, not the official test benchmark'
MODEL_COLORS={'Prior only':'#9aa5af','URL only':'#247991','URL + HTML':'#d26a38',
    'Histogram boosting':'#398452','AdaBoost':'#86529b','Bagged trees':'#9a7325','Random forest':'#ba4c5a'}
MODEL_SHORT={'Prior only':'Prior','URL only':'LR URL','URL + HTML':'LR URL+HTML',
    'Histogram boosting':'HistGB','AdaBoost':'AdaBoost','Bagged trees':'Bagging','Random forest':'RF'}


def component_groups(frame):
    """Connect domains, URL identities and exact full/bounded HTML duplicates."""
    parent=list(range(len(frame)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(i,j):
        a,b=find(i),find(j)
        if a!=b:parent[b]=a
    for col in ('domain_group','url_group','html_group','html_prefix_group'):
        seen={}
        for i,value in enumerate(frame[col]):
            if value:
                if value in seen:union(i,seen[value])
                else:seen[value]=i
    return np.array([find(i) for i in range(len(frame))])


def audit(frame):
    sizes=pd.Series(component_groups(frame)).value_counts()
    exact=frame.groupby(['url_group','html_group'])['y'].nunique()
    return {'rows':len(frame),'labels':{str(k):int(v) for k,v in frame.label.value_counts().items()},
        'unique_domains':int(frame.domain_group.nunique()),'unique_urls':int(frame.url_group.nunique()),
        'unique_nonempty_html':int(frame.loc[frame.html_group.ne(''),'html_group'].nunique()),
        'duplicate_url_rows':int(frame.url_group.duplicated().sum()),
        'duplicate_nonempty_html_rows':int(frame.loc[frame.html_group.ne(''),'html_group'].duplicated().sum()),
        'conflicting_identical_url_html_pairs':int((exact>1).sum()),
        'html_missing':int(frame.html_missing.sum()),'html_truncated':int(frame.html_truncated.sum()),
        'html_parse_failures':int(frame.html_parse_failed.sum()),'invalid_urls':int(frame.url_invalid.sum()),
        'unparsed_dates':int(frame.collection_date.isna().sum()),'connected_groups':int(len(sizes)),
        'largest_group_rows':int(sizes.max()),'largest_group_fraction':float(sizes.max()/len(frame))}


def summarize_quality(frame):
    fields=['html_missing','html_truncated','html_parse_failed','url_invalid','target_available']
    return frame.groupby('label')[fields].mean().T.rename_axis('diagnostic').reset_index()


def fit_baselines(frame,seed=42):
    # Remove duplicate identical pairs and contradictory duplicate observations.
    conflicts=frame.groupby(['url_group','html_group'])['y'].transform('nunique')>1
    usable=frame.loc[~conflicts & frame.url_invalid.eq(0)].drop_duplicates(['url_group','html_group','y']).reset_index(drop=True)
    groups=component_groups(usable)
    train_idx,val_idx=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed).split(usable,usable.y,groups))
    train,val=usable.iloc[train_idx],usable.iloc[val_idx]
    if train.y.nunique()<2 or val.y.nunique()<2:
        raise ValueError('The pilot group split lacks both labels. Expand the training sample; do not substitute a leaky row split.')
    overlap={c:len(set(train[c][train[c].ne('')]) & set(val[c][val[c].ne('')]))
             for c in ['domain_group','url_group','html_group','html_prefix_group']}
    assert not any(overlap.values()),overlap
    models={};metrics=[];scores={}
    def logistic():
        return make_pipeline(
            SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),
            LogisticRegression(max_iter=1500,class_weight='balanced',random_state=seed))
    def tree_pipeline(estimator):
        return make_pipeline(SimpleImputer(strategy='median'),estimator)
    specs=[('Prior only',URL_FEATURES,'dummy',DummyClassifier(strategy='prior'),{}),
        ('URL only',URL_FEATURES,'logistic',logistic(),{}),
        ('URL + HTML',FEATURES,'logistic',logistic(),{}),
        ('Histogram boosting',FEATURES,'boosting',tree_pipeline(HistGradientBoostingClassifier(
            learning_rate=.05,max_iter=200,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1.,
            early_stopping=False,class_weight='balanced',random_state=seed)),{}),
        ('AdaBoost',FEATURES,'boosting',tree_pipeline(AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=2,min_samples_leaf=10,random_state=seed),
            n_estimators=200,learning_rate=.1,random_state=seed)),
            {'adaboostclassifier__sample_weight':compute_sample_weight('balanced',train.y)}),
        ('Bagged trees',FEATURES,'bagging',tree_pipeline(BaggingClassifier(
            estimator=DecisionTreeClassifier(min_samples_leaf=3,class_weight='balanced',random_state=seed),
            n_estimators=200,max_samples=.8,bootstrap=True,n_jobs=1,random_state=seed)),{}),
        ('Random forest',FEATURES,'bagging',tree_pipeline(RandomForestClassifier(
            n_estimators=200,max_features='sqrt',min_samples_leaf=2,bootstrap=True,
            class_weight='balanced_subsample',n_jobs=1,random_state=seed)),{})]
    configs={}
    for name,columns,family,estimator,fit_kwargs in specs:
        # One job/thread avoids Windows worker-pool IPC, including HGB binning.
        with parallel_backend('threading',n_jobs=1),threadpool_limits(limits=1):
            started=time.perf_counter()
            estimator.fit(train[columns],train.y,**fit_kwargs)
            fit_seconds=time.perf_counter()-started
            started=time.perf_counter()
            probability=estimator.predict_proba(val[columns])[:,1]
            predict_seconds=time.perf_counter()-started
        predicted=probability>=.5
        tn,fp,fn,tp=confusion_matrix(val.y,predicted,labels=[0,1]).ravel()
        metrics.append({'model':name,'family':family,'feature_count':len(columns),'training_rows':len(train),
            'validation_rows':len(val),'average_precision':float(average_precision_score(val.y,probability)),
            'roc_auc':float(roc_auc_score(val.y,probability)),
            'precision_at_0_5':float(precision_score(val.y,predicted,zero_division=0)),
            'recall_at_0_5':float(recall_score(val.y,predicted,zero_division=0)),
            'f1_at_0_5':float(f1_score(val.y,predicted,zero_division=0)),
            'false_positive_rate_at_0_5':float(fp/max(1,fp+tn)),
            'brier_score':float(brier_score_loss(val.y,probability)),
            'tp':int(tp),'fp':int(fp),'tn':int(tn),'fn':int(fn),
            'fit_seconds':float(fit_seconds),'validation_batch_predict_seconds':float(predict_seconds),
            'validation_batch_ms_per_page':float(1000*predict_seconds/len(val))})
        models[name]=(estimator,columns);scores[name]=probability
        final=estimator.steps[-1][1] if hasattr(estimator,'steps') else estimator
        params=final.get_params(deep=True)
        configs[name]={'family':family,'feature_columns':list(columns),'estimator':type(final).__name__,
            'parameters':{k:v for k,v in params.items() if v is None or isinstance(v,(str,int,float,bool))},
            'training_sample_weight':'balanced on training labels' if fit_kwargs else None}
    # Univariate ranking uses training rows only. Strength here is associative.
    rank=[]
    for feature in FEATURES:
        values=train[feature].fillna(train[feature].median())
        auc=roc_auc_score(train.y,values) if values.nunique()>1 else .5
        rank.append({'feature':feature,'family':'URL' if feature in URL_FEATURES else 'HTML',
                     'direction_free_auc':float(max(auc,1-auc)),
                     'benign_median':float(values[train.y.eq(0)].median()),'phish_median':float(values[train.y.eq(1)].median())})
    importances=[]
    for name in ('URL + HTML','Histogram boosting','Random forest'):
        with parallel_backend('threading',n_jobs=1),threadpool_limits(limits=1):
            values=permutation_importance(models[name][0],val[FEATURES],val.y,
                scoring='average_precision',n_repeats=3,random_state=seed,n_jobs=1)
        importances.append(pd.DataFrame({'model':name,'feature':FEATURES,'ap_drop_mean':values.importances_mean,
            'ap_drop_std':values.importances_std}).sort_values('ap_drop_mean',ascending=False))
    importance=importances[0].drop(columns='model')
    ensemble_importance=pd.concat(importances[1:],ignore_index=True)
    complete=val.html_missing.eq(0)&val.html_truncated.eq(0)&val.html_parse_failed.eq(0)
    sensitivity=[]
    if val.loc[complete,'y'].nunique()==2:
        for name,p in scores.items():
            sensitivity.append({'model':name,'rows':int(complete.sum()),
                'average_precision_complete_html':float(average_precision_score(val.loc[complete,'y'],p[complete]))})
    return {'train':train,'validation':val,'models':models,'scores':scores,
        'metrics':pd.DataFrame(metrics),'ranking':pd.DataFrame(rank).sort_values('direction_free_auc',ascending=False),
        'importance':importance,'ensemble_importance':ensemble_importance,'model_configs':configs,
        'complete_html_sensitivity':sensitivity,
        'split_audit':{'input_rows':len(frame),'eligible_unique_rows':len(usable),'conflicting_rows_removed':int(conflicts.sum()),
            'train_rows':len(train),'validation_rows':len(val),'train_phishing_fraction':float(train.y.mean()),
            'validation_phishing_fraction':float(val.y.mean()),'group_overlap':overlap,
            'train_membership_sha256':hashlib.sha256(train[['source_shard','source_row','url_group','html_group','y']].to_csv(index=False).encode()).hexdigest(),
            'validation_membership_sha256':hashlib.sha256(val[['source_shard','source_row','url_group','html_group','y']].to_csv(index=False).encode()).hexdigest(),
            'policy':'Connected domains + normalized URLs + exact full/prefix HTML; one fixed seed, no official test access',
            'validation_is_exploratory':True}}


def plot_style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,
        'axes.labelsize':10,'axes.spines.top':False,'axes.spines.right':False,
        'figure.facecolor':'#ffffff','axes.facecolor':'#ffffff','savefig.facecolor':'#ffffff',
        'axes.titlepad':12,'axes.grid':True,'grid.alpha':.18,'grid.linewidth':.7})


def save_chart(fig,directory,name,title):
    fig.suptitle(title,fontsize=17,fontweight='bold',x=.06,ha='left',y=.99,color='#173549')
    fig.text(.06,.015,SUBTITLE,fontsize=8,color='#687680')
    fig.tight_layout(rect=(.02,.045,1,.94))
    path=Path(directory);path.mkdir(parents=True,exist_ok=True)
    fig.savefig(path/(name+'.png'),dpi=160,bbox_inches='tight')
    fig.savefig(path/(name+'.svg'),bbox_inches='tight')
    return fig


def quality_chart(frame,directory):
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    counts=frame.label.value_counts().reindex(['benign','phish'],fill_value=0)
    axes[0,0].bar(counts.index,counts.values,color=[COLORS[x] for x in counts.index])
    axes[0,0].set(title='Sample label balance',ylabel='Sampled pages')
    for i,value in enumerate(counts):axes[0,0].text(i,value,f'{value:,}',ha='center',va='bottom')
    pd.crosstab(frame.source_shard,frame.label).reindex(columns=['benign','phish'],fill_value=0).plot.bar(
        stacked=True,color=[COLORS['benign'],COLORS['phish']],ax=axes[0,1],rot=0)
    axes[0,1].set(title='Labels by selected shard',xlabel='',ylabel='Sampled pages')
    flags=frame.groupby('label')[['html_missing','html_truncated','html_parse_failed']].mean().reindex(['benign','phish'])
    flags.T.plot.bar(color=[COLORS['benign'],COLORS['phish']],ax=axes[1,0],rot=12)
    axes[1,0].set(title='HTML quality and 256 KiB parsing cap',xlabel='',ylabel='Fraction within label',ylim=(0,1))
    dates=frame.dropna(subset=['collection_date']).copy()
    if not dates.empty:
        dates['month']=dates.collection_date.dt.strftime('%Y-%m')
        pd.crosstab(dates.month,dates.label).reindex(columns=['benign','phish'],fill_value=0).plot(
            color=[COLORS['benign'],COLORS['phish']],ax=axes[1,1],marker='o')
        axes[1,1].tick_params(axis='x',rotation=30)
    axes[1,1].set(title='Collection-month coverage',xlabel='',ylabel='Sampled pages')
    return save_chart(fig,directory,'01_sample_quality','What did we actually sample?')


def distribution_chart(frame,columns,directory,name,title):
    fig,axes=plt.subplots(2,3,figsize=(12,7.5))
    for ax,col in zip(axes.flat,columns):
        for label in ('benign','phish'):
            values=np.sort(frame.loc[frame.label.eq(label),col].dropna().to_numpy())
            if len(values):ax.step(values,np.arange(1,len(values)+1)/len(values),where='post',label=label,color=COLORS[label])
        ax.set(title=col,xlabel='Measured feature value',ylabel='Fraction at or below value',ylim=(0,1.02))
    axes[0,0].legend(frameon=False)
    return save_chart(fig,directory,name,title)


def binary_chart(frame,directory):
    columns=['has_https','has_ip_host','has_punycode','has_userinfo','auth_keyword_count',
             'password_input_count','external_form_count','iframe_count','meta_refresh']
    values=frame[columns].gt(0).groupby(frame.label).mean().reindex(['benign','phish']).T
    fig,ax=plt.subplots(figsize=(12,5.5))
    values.plot.barh(color=[COLORS['benign'],COLORS['phish']],ax=ax)
    ax.invert_yaxis();ax.set(xlabel='Fraction of pages with indicator',ylabel='',xlim=(0,1));ax.legend(frameon=False)
    return save_chart(fig,directory,'04_indicator_rates','Potential signals: compare rates, not assumptions')


def leakage_chart(frame,directory):
    fig,axes=plt.subplots(1,2,figsize=(12,5.2))
    rates=frame.groupby('label')[['target_available','html_missing','html_truncated']].mean().reindex(['benign','phish']).T
    rates.plot.bar(color=[COLORS['benign'],COLORS['phish']],ax=axes[0],rot=12)
    axes[0].set(title='Metadata / collection artifacts',xlabel='',ylabel='Fraction within label',ylim=(0,1))
    sizes=pd.Series(component_groups(frame)).value_counts().sort_values(ascending=False).head(15)
    axes[1].bar(range(1,len(sizes)+1),sizes.values,color='#667a91')
    axes[1].set(title='Largest connected leakage groups',xlabel='Group rank (hashed identities)',ylabel='Pages per group')
    return save_chart(fig,directory,'05_leakage_audit','Leakage audit: target metadata is never a predictor')


def correlation_chart(frame,directory):
    columns=URL_FEATURES[:10]+HTML_FEATURES[:10]
    corr=frame[columns].corr(method='spearman').fillna(0)
    fig,ax=plt.subplots(figsize=(12,10))
    im=ax.imshow(corr,vmin=-1,vmax=1,cmap='BrBG')
    ax.set_xticks(range(len(columns)),columns,rotation=65,ha='right',fontsize=8)
    ax.set_yticks(range(len(columns)),columns,fontsize=8)
    ax.grid(False);fig.colorbar(im,ax=ax,fraction=.04,pad=.03,label='Spearman correlation')
    return save_chart(fig,directory,'06_feature_correlation','Correlated features can share the same apparent signal')


def baseline_charts(result,directory):
    fig,axes=plt.subplots(1,2,figsize=(15,6.5))
    for name,values in result['scores'].items():
        color=MODEL_COLORS[name]
        p,r,_=precision_recall_curve(result['validation'].y,values)
        ap=average_precision_score(result['validation'].y,values)
        if name=='Prior only':
            axes[0].axhline(result['validation'].y.mean(),label=f'{name}: AP {ap:.3f}',color=color,linestyle='--')
        else:
            axes[0].step(r,p,where='post',label=f'{name}: AP {ap:.3f}',color=color)
    axes[0].set(xlabel='Phishing recall',ylabel='Phishing precision',xlim=(0,1),ylim=(0,1.03),title='Exploratory grouped validation')
    axes[0].legend(frameon=False,fontsize=8,loc='lower left')
    table=result['metrics'].set_index('model')[['precision_at_0_5','recall_at_0_5','false_positive_rate_at_0_5']]
    table=table.rename(index=MODEL_SHORT)
    table.plot.bar(ax=axes[1],rot=35,color=['#247991','#d26a38','#829277'])
    axes[1].set(title='Fixed score threshold 0.5; not calibrated',xlabel='',ylabel='Rate',ylim=(0,1.03))
    axes[1].legend(['Precision','Recall','False positive rate'],frameon=False,fontsize=8)
    first=save_chart(fig,directory,'07_baseline_comparison','Logistic, boosting and bagging on the same grouped validation')
    fig,ax=plt.subplots(figsize=(11,6))
    top=result['importance'].head(15).sort_values('ap_drop_mean')
    ax.barh(top.feature,top.ap_drop_mean,xerr=top.ap_drop_std,color='#247991',alpha=.9,capsize=3)
    ax.axvline(0,color='#4f5c66',linewidth=.8)
    ax.set(xlabel='Validation average-precision drop after permutation',ylabel='',title='Three permutations; correlated features can mask importance')
    second=save_chart(fig,directory,'08_permutation_importance','Logistic URL + HTML: validation feature sensitivity')
    return first,second


def ensemble_charts(result,directory):
    fig,axes=plt.subplots(1,2,figsize=(14,6.5))
    for ax,name in zip(axes,('Histogram boosting','Random forest')):
        top=result['ensemble_importance'].loc[lambda t:t.model.eq(name)].head(12).sort_values('ap_drop_mean')
        ax.barh(top.feature,top.ap_drop_mean,xerr=top.ap_drop_std,color=MODEL_COLORS[name],capsize=3)
        ax.axvline(0,color='#4f5c66',linewidth=.8)
        ax.set(title=name,xlabel='Validation AP drop after permutation',ylabel='')
    first=save_chart(fig,directory,'09_ensemble_feature_importance','What do the boosting and forest models rely on?')
    fig,axes=plt.subplots(1,2,figsize=(14,6))
    table=result['metrics'].loc[lambda t:t.family.ne('dummy')]
    names=[MODEL_SHORT[n] for n in table.model]
    colors=[MODEL_COLORS[n] for n in table.model]
    axes[0].barh(names,table.fit_seconds,color=colors)
    axes[0].set(title='Training: one local CPU run',xlabel='Fit time (seconds)',ylabel='')
    axes[0].invert_yaxis()
    axes[1].barh(names,table.validation_batch_ms_per_page,color=colors)
    axes[1].set(title=f'Batch scoring: {len(result["validation"]):,} pages, including preprocessing',
                xlabel='Batch prediction milliseconds / page (not request latency)',ylabel='')
    axes[1].invert_yaxis()
    second=save_chart(fig,directory,'10_model_compute_cost','Observed compute cost: one CPU job/thread, no service benchmark')
    return first,second


def export_reports(frame,manifest,result,root):
    directory=Path(root)/'artifacts/reports';directory.mkdir(parents=True,exist_ok=True)
    summary={'scope':'Training-only budget-selected convenience pilot; all validation is inspected/exploratory, not official test performance.',
        'dataset':manifest['dataset'],'revision':manifest['revision'],'source_files':manifest['files'],
        'selection':manifest['selection'],'official_test_split_accessed':False,'audit':audit(frame),
        'split_audit':result['split_audit'],'baseline_metrics':result['metrics'].to_dict('records'),
        'model_configurations':result['model_configs'],
        'experiment_policy':{'same_rows_and_features_for_ensembles':True,'ensemble_feature_count':len(FEATURES),
            'fixed_score_threshold':.5,'hyperparameters_chosen_before_validation_run':True,
            'validation_hyperparameter_search':False,'histogram_boosting_random_early_stopping_disabled':True,
            'parallel_execution':'one Python job and one native CPU thread; no worker pool',
            'permutation_importance_models':['URL + HTML','Histogram boosting','Random forest']},
        'complete_html_sensitivity':result['complete_html_sensitivity'],
        'excluded_predictors':['sample_id','label','target_available','language_score','collection_date','source_shard',
            'domain_group','url_group','html_group','html_prefix_group','html_missing','html_truncated','html_parse_failed','url_invalid'],
        'url_predictors':URL_FEATURES,'html_predictors':HTML_FEATURES,
        'limits':['Convenience shards do not represent the full corpus','No near-duplicate/kit or future-time benchmark yet',
            'HTML features use a 256 KiB prefix cap; JavaScript is not executed','Labels may be noisy',
            'Class-balanced model scores are not calibrated production probabilities',
            'No threshold optimization or deployment performance claims from this pilot']}
    (directory/'eda_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    result['metrics'].to_csv(directory/'baseline_metrics.csv',index=False)
    result['ranking'].to_csv(directory/'training_feature_ranking.csv',index=False)
    result['importance'].to_csv(directory/'validation_permutation_importance.csv',index=False)
    result['ensemble_importance'].to_csv(directory/'ensemble_permutation_importance.csv',index=False)
    reference=result['metrics'].set_index('model').loc['URL + HTML']
    columns=['average_precision','roc_auc','precision_at_0_5','recall_at_0_5','f1_at_0_5','false_positive_rate_at_0_5','brier_score']
    deltas=result['metrics'].loc[lambda t:t.family.isin(['boosting','bagging']),['model',*columns]].copy()
    for col in columns:deltas[col]=deltas[col]-reference[col]
    deltas=deltas.rename(columns={col:col+'_delta_vs_logistic_html' for col in columns})
    deltas.to_csv(directory/'ensemble_deltas_vs_logistic.csv',index=False)
    summarize_quality(frame).to_csv(directory/'quality_rates_by_label.csv',index=False)
    return summary


if __name__!='__main__':
    from features import FEATURES,URL_FEATURES,HTML_FEATURES
