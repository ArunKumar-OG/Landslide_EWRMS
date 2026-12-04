"""Research-only weather model comparison. Keep train_dynamic_baselines.py beside this script."""
import argparse,json,platform
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer,StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier,HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
import train_dynamic_baselines as b
UID,TARGET,SEED=b.UID,b.TARGET,b.SEED
SOIL=[f'{l}_{s}' for l in ('swvl1','swvl2') for s in ('latest','mean_3d','mean_7d','mean_14d','change_7d')]
SETS={'rainfall':b.RAIN,'soil_moisture':SOIL,'combined':b.RAIN+SOIL}
CV=[e for e in b.EVALS if e!='chronological_holdout']

def log_rain(x,n):
    x=np.array(x,dtype=float,copy=True); x[:,:n]=np.log1p(x[:,:n]); return x

def specs(xgb=True,lgb=False):
    for fs,cols in SETS.items():
        def transform(): return FunctionTransformer(log_rain,kw_args={'n':sum(c in b.RAIN for c in cols)},validate=True)
        models={'logistic':make_pipeline(transform(),StandardScaler(),LogisticRegression(C=1,max_iter=2000,random_state=SEED)),
          'decision_tree':DecisionTreeClassifier(max_depth=3,min_samples_leaf=10,random_state=SEED),
          'gaussian_nb':make_pipeline(transform(),GaussianNB()),
          'random_forest':RandomForestClassifier(n_estimators=200,max_depth=5,min_samples_leaf=5,max_features='sqrt',random_state=SEED,n_jobs=1),
          'extra_trees':ExtraTreesClassifier(n_estimators=200,max_depth=5,min_samples_leaf=5,max_features='sqrt',random_state=SEED,n_jobs=1),
          'hist_gradient_boosting':HistGradientBoostingClassifier(max_iter=100,learning_rate=.05,max_leaf_nodes=7,max_depth=3,min_samples_leaf=15,l2_regularization=1,early_stopping=False,random_state=SEED),
          'svm_rbf':make_pipeline(transform(),StandardScaler(),SVC(C=1,gamma='scale',probability=False,random_state=SEED))}
        if xgb:
            from xgboost import XGBClassifier
            models['xgboost']=XGBClassifier(n_estimators=150,max_depth=3,learning_rate=.05,min_child_weight=5,subsample=.9,colsample_bytree=.9,reg_lambda=2,objective='binary:logistic',eval_metric='logloss',tree_method='hist',random_state=SEED,n_jobs=1,verbosity=0)
        if lgb:
            from lightgbm import LGBMClassifier
            models['lightgbm']=LGBMClassifier(n_estimators=150,learning_rate=.05,max_depth=3,num_leaves=7,min_child_samples=15,reg_lambda=2,random_state=SEED,n_jobs=1,verbosity=-1,deterministic=True,force_col_wise=True)
        for alg,est in models.items(): yield alg,fs,cols,est
    yield 'dummy_prior','reference',[b.RAIN[0]],DummyClassifier(strategy='prior')
    yield 'rainfall_7d_threshold','reference',['rain_sum_7d_mm'],None
    yield 'logistic_rain_soil_2','reference',['rain_sum_7d_mm','swvl2_latest'],make_pipeline(FunctionTransformer(log_rain,kw_args={'n':1},validate=True),StandardScaler(),LogisticRegression(C=1,max_iter=2000,random_state=SEED))

def soil_check(d,folder,hashes):
    m,h=b.manifest(folder,'soil_audit_complete.json','PASS_SOIL_MOISTURE_REPLAY',['soil_moisture_replay_audit.csv','soil_predictor_summary.csv','soil_daily_replay.csv'])
    b.require(all(m[k]==hashes[k] for k in ('dataset_manifest_sha256','rainfall_audit_manifest_sha256')),'Soil provenance mismatch')
    b.require(m['soil_moisture_replayed'] and m['failed_rows']==m['failed_feature_values']==0 and m['change_7d_rule']=='seven_elapsed_days' and m['change_definition_uniquely_reproduced'],'Soil audit incomplete')
    b.require(m['rows']==len(d) and m['feature_values_checked']==len(d)*10 and m['daily_layer_values_checked']==len(d)*60 and set(m['predictors'])==set(SOIL),'Incomplete soil replay')
    a=pd.read_csv(folder/'soil_moisture_replay_audit.csv').set_index(UID)
    b.require(a.index.is_unique and set(a.index)==set(d.index),'Soil IDs mismatch'); a=a.loc[d.index]
    b.require(a.soil_features_pass.eq(True).all(),'Failed soil row')
    for c in ('day','soil_grid_id','rain_grid_id','window_start','window_end',TARGET): b.require(a[c].eq(d[c]).all(),f'Soil metadata mismatch: {c}')
    z=pd.read_csv(folder/'soil_daily_replay.csv').sort_values([UID,'date']); g=z.groupby(UID)
    b.require(set(z[UID])==set(d.index) and not z.duplicated([UID,'date']).any() and g.size().eq(30).all(),'Incomplete daily replay')
    b.require(g.soil_grid_id.nunique().eq(1).all() and g.soil_grid_id.first().loc[d.index].eq(d.soil_grid_id).all(),'Soil grid mismatch')
    b.require(g.date.first().loc[d.index].eq(d.window_start).all() and g.date.last().loc[d.index].eq(d.window_end).all() and pd.to_datetime(z.date).groupby(z[UID]).diff().dropna().eq(pd.Timedelta(days=1)).all(),'Soil daily dates mismatch')
    v=z[['swvl1','swvl2']].to_numpy(float); b.require(np.isfinite(v).all() and ((v>=0)&(v<=1)).all(),'Invalid daily moisture')
    z['offset']=g.cumcount()
    for layer in ('swvl1','swvl2'):
        x=z.pivot(index=UID,columns='offset',values=layer).loc[d.index].to_numpy(float)
        for s,v in {'latest':x[:,-1],'mean_3d':x[:,-3:].mean(1),'mean_7d':x[:,-7:].mean(1),'mean_14d':x[:,-14:].mean(1),'change_7d':x[:,-1]-x[:,-8]}.items():
            c=f'{layer}_{s}'
            for vals in (v,a['stored_'+c],a['replayed_'+c]): b.require(np.allclose(d[c],vals,atol=1e-6,rtol=1e-7),f'Soil replay mismatch: {c}')
    return h

def fit(tr,va,cols,est):
    if est is None:
        s,p,t,pr=b.fit_predict(tr,va,cols,None); return s,p,t,pr,'rainfall_mm'
    est.fit(tr[cols].to_numpy(float),tr[TARGET].to_numpy(int)); v=va[cols].to_numpy(float)
    if hasattr(est,'predict_proba'): s=est.predict_proba(v)[:,list(est.classes_).index(1)]; t=.5; pr=True; kind='proxy_probability'
    else:
        b.require(list(est.classes_)==[0,1],'Class order mismatch'); s=est.decision_function(v); t=0.; pr=False; kind='decision_margin'
    b.require(np.isfinite(s).all(),'Nonfinite score'); return s,(s>=t).astype(int),t,pr,kind

def run(root,flat,xgb,lgb):
    base=root/'data/processed/dynamic'; src=flat or base/'dynamic_research_dataset_v1'; rain=flat or base/'dynamic_weather_audit_v1'; spl=flat or base/'dynamic_training_splits_v1'; soil=flat or base/'dynamic_soil_moisture_audit_v1'; old=flat or base/'dynamic_baselines_rainfall_v1'
    d,roles,h=b.load_inputs(src,rain,spl); h['soil_audit_manifest_sha256']=soil_check(d,soil,h)
    prev,h['baseline_manifest_sha256']=b.manifest(old,'baseline_complete.json','PASS_RAINFALL_PROXY_BASELINES',['baseline_fold_metrics.csv','baseline_summary.csv','baseline_validation_predictions.csv','baseline_configurations.csv'])
    b.require(all(prev[k]==h[k] for k in ('dataset_manifest_sha256','rainfall_audit_manifest_sha256','split_manifest_sha256')) and prev['test_predictions']==0,'Baseline provenance mismatch')
    b.require(set(json.loads((spl/'predictor_allowlist.json').read_text(encoding='utf-8-sig')))==set(b.RAIN+SOIL),'Allowlist mismatch')
    print('Dataset, rainfall, soil, baseline and split integrity: PASS',flush=True)
    out=base/('dynamic_model_comparison_v1'+('_no_xgb' if not xgb else '')+('_with_lgb' if lgb else '')); out.mkdir(parents=True,exist_ok=True); (out/'comparison_complete.json').unlink(missing_ok=True)
    records=[]; predictions=[]; configs=[]
    for ev in CV:
        tr=d.loc[roles[ev].eq('train')]; va=d.loc[roles[ev].eq('validation')]
        b.require(tr.year.max()<=2023 and va.year.max()<=2023,'Reserved year in inputs')
        y=va[TARGET].to_numpy(int); w=1/va.groupby('dependence_group')[UID].transform('size').to_numpy(float); rb=va.evidence_class.eq('REPORT_QUEUE').to_numpy()
        for alg,fs,cols,est in specs(xgb,lgb):
            s,p,t,pr,kind=fit(tr,va,cols,est); meta=dict(evaluation=ev,model=alg,feature_set=fs,training_rows=len(tr),threshold=t,score_kind=kind)
            configs.append({**meta,'features':';'.join(cols),'estimator':repr(est),'training_events':int(tr[TARGET].sum())})
            for subset,mask,weights in [('all',np.ones(len(va),bool),None),('matched_only',va.matched_anchor.to_numpy(bool),None),('equal_group_weight',np.ones(len(va),bool),w)]:
                q=va.iloc[np.flatnonzero(mask)]; records.append({**meta,'subset':subset,'rows':len(q),'events':int(q[TARGET].sum()),'groups':q.dependence_group.nunique(),**b.metrics(y[mask],s[mask],p[mask],pr,None if weights is None else weights[mask]),'report_backed_recall':float(p[rb].mean()) if subset=='all' and rb.any() else np.nan,'report_backed_rows':int(rb.sum()) if subset=='all' else np.nan})
            predictions.append(pd.DataFrame({UID:va.index,'evaluation':ev,'model':alg,'feature_set':fs,'score':s,'predicted_proxy':p,TARGET:y,'dependence_group':va.dependence_group.to_numpy(),'evidence_class':va.evidence_class.to_numpy()}))
        print(f'{ev}: train={len(tr)}, validation={len(va)}, completed fits={len(configs)}',flush=True)
    r=pd.DataFrame(records); p=pd.concat(predictions,ignore_index=True); c=pd.DataFrame(configs)
    b.require(not p[UID].isin(d.index[d.year.ge(2024)]).any() and not p.duplicated([UID,'evaluation','model','feature_set']).any(),'Reserved or duplicate prediction')
    r['strategy']=r.evaluation.str.replace(r'_cv_\d+$','_cv',regex=True)
    s=r.groupby(['strategy','model','feature_set','subset']).agg(folds=('evaluation','size'),mean_ap=('average_precision','mean'),sd_ap=('average_precision','std'),mean_roc_auc=('roc_auc','mean'),mean_recall=('recall','mean'),mean_f1=('f1','mean'),mean_balanced_accuracy=('balanced_accuracy','mean'),mean_background_fpr=('background_false_positive_rate','mean')).reset_index()
    q=r.loc[r.feature_set.isin(SETS)].pivot(index=['evaluation','strategy','model','subset'],columns='feature_set',values='average_precision').reset_index(); q['combined_minus_rainfall_ap']=q.combined-q.rainfall; q['combined_minus_soil_ap']=q.combined-q.soil_moisture
    rank=s.loc[(s.strategy=='forward_cv')&(s.subset=='all'),['model','feature_set','mean_ap','sd_ap','mean_roc_auc','mean_background_fpr']].merge(s.loc[(s.strategy=='forward_cv')&(s.subset=='equal_group_weight'),['model','feature_set','mean_ap']].rename(columns={'mean_ap':'group_weighted_forward_ap'}),on=['model','feature_set'],validate='one_to_one').sort_values(['mean_ap','group_weighted_forward_ap','model','feature_set'],ascending=[False,False,True,True]); rank.insert(0,'rank',range(1,len(rank)+1))
    files={'comparison_fold_metrics.csv':r,'comparison_summary.csv':s,'comparison_validation_predictions.csv':p,'comparison_configurations.csv':c,'feature_ablation_deltas.csv':q,'comparison_leaderboard.csv':rank}
    for name,df in files.items(): df.to_csv(out/name,index=False)
    versions={k:version(k) for k in ['numpy','pandas','scikit-learn']+(['xgboost'] if xgb else [])+(['lightgbm'] if lgb else [])}
    m=dict(status='PASS_DYNAMIC_PROXY_COMPARISON',scope='RETROSPECTIVE_REPORTED_EVENT_PROXY_NOT_OPERATIONAL',**h,seed=SEED,feature_sets=SETS,evaluations=CV,fit_count=len(c),validation_prediction_rows=len(p),test_rows_reserved=int(roles.chronological_holdout.eq('test').sum()),validation_2024_rows_reserved=int(roles.chronological_holdout.eq('validation').sum()),predictions_2024=0,test_predictions=0,soil_moisture_replayed=True,model_trained=True,model_exported=False,approved_training_labels=0,confirmed_absences=0,operational_availability_verified=False,weather_date_label_convention_verified=False,primary_development_metric='mean_forward_cv_average_precision',secondary_metric='equal_group_weight_forward_ap',class_balancing='none',hyperparameter_search=False,with_xgboost=xgb,with_lightgbm=lgb,versions={'python':platform.python_version(),**versions},output_sha256={name:b.digest(out/name) for name in files})
    (out/'comparison_complete.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8'); print(rank.to_string(index=False,float_format=lambda x:f'{x:.4f}')); print(json.dumps(m,indent=2)); print('Output:',out)

def self_test(xgb,lgb):
    rng=np.random.default_rng(SEED)
    def frame(n):
        x=pd.DataFrame(np.column_stack([rng.uniform(0,20,(n,15)),rng.uniform(.05,.55,(n,10))]),columns=b.RAIN+SOIL); x['swvl1_change_7d']-=.3; x['swvl2_change_7d']-=.3; x[TARGET]=(x[b.RAIN[0]]>10).astype(int); return x
    tr=frame(80); va=frame(30); flip=va.copy(); flip[TARGET]=1-va[TARGET]
    for alg,fs,cols,est in specs(xgb,lgb):
        s,p,t,pr,k=fit(tr,va,cols,est); s2,p2,t2,pr2,k2=fit(tr,flip,cols,est)
        b.require(np.allclose(s,s2,atol=1e-10,rtol=1e-10) and np.array_equal(p,p2) and (t,pr,k)==(t2,pr2,k2),f'Validation label affected model: {alg}/{fs}')
    print('Synthetic fixed model fitting, negative soil changes, validation-label isolation and scoring: PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path.cwd()); p.add_argument('--flat-inputs',type=Path); p.add_argument('--self-test',action='store_true'); p.add_argument('--without-xgboost',action='store_true'); p.add_argument('--with-lightgbm',action='store_true'); a=p.parse_args()
    with threadpool_limits(limits=1):
        if a.self_test: self_test(not a.without_xgboost,a.with_lightgbm)
        else: run(a.root,a.flat_inputs,not a.without_xgboost,a.with_lightgbm)
