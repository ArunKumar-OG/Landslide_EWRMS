"""Limited weather-proxy model search. No 2024 or 2025 predictions.
Keep train_dynamic_baselines.py and compare_dynamic_models.py alongside this file.
Thresholds are development diagnostics only; no operational warning model is exported.
"""
import argparse, json, platform
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
import train_dynamic_baselines as b
import compare_dynamic_models as c
UID,TARGET,SEED=b.UID,b.TARGET,b.SEED
R=[f'rain_sum_{i}d_mm' for i in (1,3,7,14,30)]
S=[f'{layer}_{suffix}' for layer in ('swvl1','swvl2') for suffix in ('latest','change_7d')]
FEATURES={'rainfall':b.RAIN,'combined':b.RAIN+c.SOIL,'compact_rain':R,'compact_combined':R+S}
FORWARD=[e for e in c.CV if e.startswith('forward')]
RECALL_TARGET=.8

def specs():
    for fs in FEATURES:
        for v in (1e-9,1e-4,1e-2): yield 'gaussian_nb',fs,'row',{'var_smoothing':v}
        yield 'gaussian_nb',fs,'group',{'var_smoothing':1e-9}
        for C in (.1,1.,10.): yield 'logistic',fs,'row',{'C':C}
        yield 'logistic',fs,'group',{'C':1.}
    for alg in ('random_forest','extra_trees','hist_gradient_boosting','xgboost'):
        for fs in ('rainfall','combined','compact_combined'):
            for profile in ('fixed','regularized'): yield alg,fs,'row',{'profile':profile}
        yield alg,'combined','group',{'profile':'fixed'}
    for fs in ('rainfall','combined','compact_combined'):
        for C in (.1,1.,10.): yield 'svm_rbf',fs,'row',{'C':C}

def identifier(alg,fs,weight,params):
    return '|'.join([alg,fs,weight,json.dumps(params,sort_keys=True,separators=(',',':'))])

def estimator(alg,cols,params):
    log=FunctionTransformer(c.log_rain,kw_args={'n':sum(x in b.RAIN for x in cols)},validate=True)
    if alg=='gaussian_nb': return make_pipeline(log,GaussianNB(**params))
    if alg=='logistic': return make_pipeline(log,StandardScaler(),LogisticRegression(**params,max_iter=2000,random_state=SEED))
    if alg=='svm_rbf': return make_pipeline(log,StandardScaler(),SVC(**params,gamma='scale',random_state=SEED))
    reg=params['profile']=='regularized'
    if alg in ('random_forest','extra_trees'):
        cls=RandomForestClassifier if alg=='random_forest' else ExtraTreesClassifier
        return cls(n_estimators=200,max_depth=3 if reg else 5,min_samples_leaf=15 if reg else 5,max_features='sqrt',random_state=SEED,n_jobs=1)
    if alg=='hist_gradient_boosting':
        return HistGradientBoostingClassifier(max_iter=100,learning_rate=.05,max_leaf_nodes=4 if reg else 7,max_depth=2 if reg else 3,min_samples_leaf=25 if reg else 15,l2_regularization=5 if reg else 1,early_stopping=False,random_state=SEED)
    if alg=='xgboost':
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=150,max_depth=2 if reg else 3,learning_rate=.05,min_child_weight=10 if reg else 5,subsample=.9,colsample_bytree=.9,reg_lambda=8 if reg else 2,objective='binary:logistic',eval_metric='logloss',tree_method='hist',random_state=SEED,n_jobs=1,verbosity=0)
    raise ValueError(alg)

def weights(frame,normalize=False):
    w=1/frame.groupby('dependence_group')[UID].transform('size').to_numpy(float)
    return w/w.mean() if normalize else w

def fit(tr,va,alg,fs,weight,params):
    cols=FEATURES[fs]; est=estimator(alg,cols,params); kwargs={}
    if weight=='group':
        w=weights(tr,True)
        if isinstance(est,Pipeline):
            kwargs={est.steps[-1][0]+'__sample_weight':w}
            if 'standardscaler' in est.named_steps: kwargs['standardscaler__sample_weight']=w
        else: kwargs={'sample_weight':w}
    est.fit(tr[cols].to_numpy(float),tr[TARGET].to_numpy(int),**kwargs)
    x=va[cols].to_numpy(float)
    if alg=='svm_rbf': score=est.decision_function(x); kind='decision_margin'; t=0.
    else: score=est.predict_proba(x)[:,list(est.classes_).index(1)]; kind='proxy_probability'; t=.5
    b.require(np.isfinite(score).all(),'Nonfinite score')
    return score,kind,t

def threshold_diagnostic(z):
    # Forward out-of-fold scores only. Threshold performance is tuned, not independent.
    blocks=[]
    for _,q in z.groupby('evaluation'):
        y=q[TARGET].to_numpy(int); s=q.score.to_numpy(float); w=weights(q)
        b.require(set(y)=={0,1},'Threshold fold lacks both classes'); blocks.append((y,s,w))
    b.require(len(blocks)==3,'Expected three forward folds')
    ts=np.r_[np.nextafter(z.score.max(),np.inf),np.unique(z.score)]
    out=[]
    for t in ts:
        rec=[]; fpr=[]; rawrec=[]; rawfpr=[]
        for y,s,w in blocks:
            p=s>=t; rec.append(w[(y==1)&p].sum()/w[y==1].sum()); fpr.append(w[(y==0)&p].sum()/w[y==0].sum()); rawrec.append(p[y==1].mean()); rawfpr.append(p[y==0].mean())
        out.append((float(t),float(np.mean(rec)),float(np.mean(fpr)),float(np.mean(rawrec)),float(np.mean(rawfpr))))
    t,r,f,rr,rf=min((v for v in out if v[1]>=RECALL_TARGET-1e-12),key=lambda v:(v[2],-v[1],-v[0]))
    return dict(threshold=t,tuned_group_recall=r,tuned_group_background_fpr=f,tuned_row_recall=rr,tuned_row_background_fpr=rf,recall_target=RECALL_TARGET)

def load(root,flat):
    base=root/'data/processed/dynamic'
    def folder(name): return flat or base/name
    d,roles,h=b.load_inputs(folder('dynamic_research_dataset_v1'),folder('dynamic_weather_audit_v1'),folder('dynamic_training_splits_v1'))
    h['soil_audit_manifest_sha256']=c.soil_check(d,folder('dynamic_soil_moisture_audit_v1'),h)
    prev,h['baseline_manifest_sha256']=b.manifest(folder('dynamic_baselines_rainfall_v1'),'baseline_complete.json','PASS_RAINFALL_PROXY_BASELINES',['baseline_fold_metrics.csv','baseline_summary.csv','baseline_validation_predictions.csv','baseline_configurations.csv'])
    b.require(all(prev[k]==h[k] for k in ('dataset_manifest_sha256','rainfall_audit_manifest_sha256','split_manifest_sha256')) and prev['test_predictions']==0,'Baseline provenance mismatch')
    m,mh=b.manifest(folder('dynamic_model_comparison_v1'),'comparison_complete.json','PASS_DYNAMIC_PROXY_COMPARISON',['comparison_fold_metrics.csv','comparison_summary.csv','comparison_validation_predictions.csv','comparison_configurations.csv','feature_ablation_deltas.csv','comparison_leaderboard.csv'])
    b.require(all(m[k]==v for k,v in h.items()) and m['test_predictions']==m['predictions_2024']==0 and m['soil_moisture_replayed'],'Comparison provenance mismatch')
    b.require(m['feature_sets']==c.SETS and m['evaluations']==c.CV,'Comparison definition mismatch'); h['comparison_manifest_sha256']=mh
    return d,roles,h

def run(root,flat):
    d,roles,h=load(root,flat); print('All upstream manifests, weather replay and split rules: PASS',flush=True)
    out=root/'data/processed/dynamic/dynamic_model_optimization_v1'; out.mkdir(parents=True,exist_ok=True); (out/'optimization_complete.json').unlink(missing_ok=True)
    records=[]; preds=[]; configs=[]
    for alg,fs,weight,params in specs():
        configs.append(dict(candidate=identifier(alg,fs,weight,params),model=alg,feature_set=fs,training_weight=weight,params_json=json.dumps(params,sort_keys=True),features=';'.join(FEATURES[fs])))
    b.require(len({x['candidate'] for x in configs})==len(configs),'Duplicate configs')
    for ev in c.CV:
        tr=d.loc[roles[ev].eq('train')]; va=d.loc[roles[ev].eq('validation')]
        b.require(tr.year.max()<=2023 and va.year.max()<=2023,'Reserved data in model inputs')
        y=va[TARGET].to_numpy(int); w=weights(va); matched=va.matched_anchor.to_numpy(bool); rb=va.evidence_class.eq('REPORT_QUEUE').to_numpy()
        for alg,fs,weight,params in specs():
            cid=identifier(alg,fs,weight,params); s,kind,t=fit(tr,va,alg,fs,weight,params); p=(s>=t).astype(int)
            for subset,mask,ww in [('all',np.ones(len(va),bool),None),('equal_group_weight',np.ones(len(va),bool),w),('matched_only',matched,None)]:
                records.append(dict(candidate=cid,evaluation=ev,strategy=ev.rsplit('_',1)[0],subset=subset,training_rows=len(tr),rows=int(mask.sum()),score_kind=kind,threshold=t,**b.metrics(y[mask],s[mask],p[mask],kind=='proxy_probability',None if ww is None else ww[mask]),report_backed_recall=float(p[rb].mean()) if subset=='all' and rb.any() else np.nan))
            preds.append(pd.DataFrame({UID:va.index,'candidate':cid,'evaluation':ev,'score':s,'score_kind':kind,TARGET:y,'dependence_group':va.dependence_group.to_numpy(),'evidence_class':va.evidence_class.to_numpy()}))
        print(f'{ev}: {len(configs)} fits completed',flush=True)
    r=pd.DataFrame(records); p=pd.concat(preds,ignore_index=True); conf=pd.DataFrame(configs)
    b.require(not p.duplicated([UID,'candidate','evaluation']).any() and not p[UID].isin(d.index[d.year>=2024]).any(),'Unexpected predictions')
    summary=r.groupby(['candidate','strategy','subset']).agg(folds=('evaluation','size'),mean_ap=('average_precision','mean'),sd_ap=('average_precision','std'),mean_roc_auc=('roc_auc','mean'),mean_recall=('recall','mean'),mean_background_fpr=('background_false_positive_rate','mean')).reset_index()
    rank=conf.copy()
    for st in ('forward_cv','grouped_cv','spatial_cv'):
        for subset,suffix in [('all','ap'),('equal_group_weight','group_ap'),('matched_only','matched_ap')]:
            sub=summary[(summary.strategy==st)&(summary.subset==subset)].set_index('candidate'); rank[st+'_'+suffix]=rank.candidate.map(sub.mean_ap)
    rank=rank.sort_values(['forward_cv_ap','forward_cv_group_ap','candidate'],ascending=[False,False,True]).reset_index(drop=True); rank.insert(0,'rank',rank.index+1)
    thresholds=pd.DataFrame([dict(candidate=cid,**threshold_diagnostic(z)) for cid,z in p[p.evaluation.isin(FORWARD)].groupby('candidate')]).merge(rank[['candidate','rank']],on='candidate').sort_values('rank')
    shortlist=pd.concat([rank.drop_duplicates('model'),rank[rank.feature_set.isin(['rainfall','compact_rain'])].head(1),rank[rank.feature_set.isin(['combined','compact_combined'])].head(1)]).drop_duplicates('candidate').sort_values('rank').merge(thresholds.drop(columns='rank'),on='candidate')
    files={'optimization_configurations.csv':conf,'optimization_fold_metrics.csv':r,'optimization_summary.csv':summary,'optimization_validation_predictions.csv':p,'optimization_leaderboard.csv':rank,'optimization_threshold_diagnostics.csv':thresholds,'optimization_shortlist.csv':shortlist}
    for name,df in files.items(): df.to_csv(out/name,index=False)
    m=dict(status='PASS_DYNAMIC_PROXY_OPTIMIZATION',scope='RETROSPECTIVE_REPORTED_EVENT_PROXY_NOT_OPERATIONAL',**h,seed=SEED,feature_sets=FEATURES,candidates=len(conf),fit_count=len(conf)*len(c.CV),validation_prediction_rows=len(p),validation_2024_rows_reserved=int(roles.chronological_holdout.eq('validation').sum()),test_rows_reserved=int(roles.chronological_holdout.eq('test').sum()),predictions_2024=0,test_predictions=0,approved_training_labels=0,confirmed_absences=0,model_exported=False,operational_availability_verified=False,weather_date_label_convention_verified=False,primary_development_metric='mean_forward_cv_average_precision',threshold_rule='min_mean_forward_equal_group_background_fpr_subject_to_mean_equal_group_recall_at_least_0.8',threshold_metrics_are_tuned_not_independent=True,versions={'python':platform.python_version(),**{k:version(k) for k in ['numpy','pandas','scikit-learn','xgboost']}},output_sha256={name:b.digest(out/name) for name in files})
    (out/'optimization_complete.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8')
    print(shortlist[['rank','model','feature_set','training_weight','forward_cv_ap','forward_cv_group_ap','grouped_cv_ap','spatial_cv_ap','threshold','tuned_group_recall','tuned_group_background_fpr']].to_string(index=False,float_format=lambda v:f'{v:.4f}')); print(json.dumps(m,indent=2)); print('Output:',out)

def self_test():
    rng=np.random.default_rng(SEED)
    def frame(n):
        x=pd.DataFrame(np.column_stack([rng.uniform(0,20,(n,15)),rng.uniform(.05,.55,(n,10))]),columns=b.RAIN+c.SOIL); x['swvl1_change_7d']-=.3; x['swvl2_change_7d']-=.3; x[TARGET]=(x[b.RAIN[0]]>10).astype(int); x[UID]=[str(i) for i in range(n)]; x['dependence_group']=[str(i//3) for i in range(n)]; return x
    tr=frame(80); va=frame(30); flip=va.copy(); flip[TARGET]=1-va[TARGET]
    for alg,fs,weight,params in specs():
        s,k,t=fit(tr,va,alg,fs,weight,params); s2,k2,t2=fit(tr,flip,alg,fs,weight,params); b.require(np.allclose(s,s2,atol=1e-10,rtol=1e-10) and (k,t)==(k2,t2),'Validation label leakage')
    z=pd.concat([pd.DataFrame({UID:['a','b','c','d'],TARGET:[0,0,1,1],'score':[.1,.2,.8,.9],'dependence_group':['a','b','c','d'],'evaluation':ev}) for ev in FORWARD]); v=threshold_diagnostic(z); b.require(v['tuned_group_recall']==1 and v['tuned_group_background_fpr']==0,'Threshold diagnostic failure')
    print('Synthetic candidate fitting, weighted training, validation-label isolation and threshold diagnostics: PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path.cwd()); p.add_argument('--flat-inputs',type=Path); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    with threadpool_limits(limits=1):
        if a.self_test: self_test()
        else: run(a.root,a.flat_inputs)
