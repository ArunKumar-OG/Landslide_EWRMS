"""Rainfall-only retrospective proxy baselines. No 2025 test scoring or model export.
Run from project root: python scripts/train_dynamic_baselines.py [--self-test]
Requires numpy, pandas, scikit-learn. Optional --root and --flat-inputs for audit copies.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.metrics import (average_precision_score, roc_auc_score, roc_curve,
    balanced_accuracy_score, precision_score, recall_score, f1_score,
    accuracy_score, confusion_matrix, brier_score_loss)

UID = 'weather_unit_id'
TARGET = 'target_reported_event_proxy'
SEED = 42
RAIN = [f'rain_sum_{n}d_mm' for n in (1,2,3,7,10,14,30)] + [
    f'rain_{s}_{n}d' + ('_mm' if s=='max' else '')
    for n in (3,7,14,30) for s in ('max','wetdays_ge1mm')]
TWO = ['rain_sum_7d_mm','rain_sum_30d_mm']
EVALS = ['chronological_holdout'] + [f'{s}_cv_{k}' for s in ('grouped','spatial','forward') for k in (1,2,3)]


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def manifest(folder, name, status, expected):
    path = folder/name
    m = json.loads(path.read_text(encoding='utf-8-sig'))
    require(m['status']==status, f'{name}: invalid status')
    require(set(m['output_sha256'])==set(expected), f'{name}: unexpected output list')
    for f,h in m['output_sha256'].items():
        require(digest(folder/f)==h, f'Checksum mismatch: {folder/f}')
    return m, digest(path)


def load_inputs(src,aud,spl):
    m,mh = manifest(src,'complete.json','PASS_RESEARCH_DATASET',[
        'candidate_source_links.csv','inventory_proxy_screen.csv','background_sampling_coverage.csv',
        'dynamic_research_features.csv','annual_evidence_counts.csv'])
    a,ah = manifest(aud,'audit_complete.json','PASS_RAINFALL_REPLAY',[
        'rainfall_replay_audit.csv','extreme_weather_audit.csv','extreme_daily_rainfall.csv'])
    s,sh = manifest(spl,'split_complete.json','PASS_PROXY_RESEARCH_SPLITS',[
        'weather_group_metadata.csv','split_assignments.csv','split_summary.csv','predictor_allowlist.json'])
    require(a['dataset_manifest_sha256']==s['dataset_manifest_sha256']==mh and s['audit_manifest_sha256']==ah,'Upstream manifest mismatch')
    require(a['failed_rows']==a['failed_feature_values']==0,'Rain replay failed')
    require(set(a['predictors'])==set(RAIN),'Rain predictor mismatch')
    allow = json.loads((spl/'predictor_allowlist.json').read_text(encoding='utf-8-sig'))
    require(allow==m['predictors'] and len(allow)==25 and set(RAIN)<=set(allow),'Allowlist mismatch')
    d = pd.read_csv(src/'dynamic_research_features.csv')
    g = pd.read_csv(spl/'weather_group_metadata.csv')
    r = pd.read_csv(spl/'split_assignments.csv')
    require(len(d)==len(g)==m['case_grid_days']+m['background_grid_days']==a['rows']==s['rows'],'Row count mismatch')
    require(a['feature_values_checked']==len(d)*len(RAIN),'Incomplete rain replay')
    require(d[UID].notna().all() and d[UID].is_unique and g[UID].is_unique and set(d[UID])==set(g[UID]),'UID mismatch')
    require(set(d[TARGET])=={0,1} and d[TARGET].sum()==m['case_grid_days'],'Invalid proxy target')
    require(d.approved_training_label.eq(False).all(),'Unexpected approved label state')
    common=sorted(set(d.columns)&set(g.columns))
    require(d[common].sort_values(UID).reset_index(drop=True).equals(g[common].sort_values(UID).reset_index(drop=True)),'Metadata mismatch')
    d=d.merge(g[[UID,'matched_anchor','dependence_group','spatial_block']],on=UID,validate='one_to_one').set_index(UID,drop=False).sort_index()
    require(d[['matched_anchor','dependence_group','spatial_block']].notna().all().all(),'Missing group metadata')
    require(np.isfinite(d[RAIN].to_numpy(float)).all() and (d[RAIN]>=0).all().all(),'Invalid rainfall')
    require(set(r.evaluation)==set(EVALS) and not r.duplicated(['evaluation',UID]).any(),'Unexpected evaluation definitions')
    require(set(r.role)<= {'train','validation','test','excluded'},'Unknown role')
    roles=r.pivot(index=UID,columns='evaluation',values='role').reindex(d.index)
    require(len(r)==len(d)*len(EVALS) and roles.notna().all().all() and set(r[UID])==set(d.index),'Incomplete assignments')
    validate_roles(d,roles)
    # Verify published counts independently.
    summary=pd.read_csv(spl/'split_summary.csv').set_index(['evaluation','role'])
    require(summary.index.is_unique and len(summary)==4*len(EVALS),'Unexpected split summary')
    for ev in EVALS:
        for role in ('train','validation','test','excluded'):
            q=d.loc[roles[ev]==role]; n=int(q[TARGET].sum())
            actual=[len(q),n,len(q)-n,int(q.evidence_class.eq('REPORT_QUEUE').sum()),int(q.matched_anchor.sum()),q.dependence_group.nunique()]
            require(actual==summary.loc[(ev,role),['rows','events','backgrounds','report_backed','matched_rows','dependence_groups']].tolist(),f'Summary mismatch: {ev}/{role}')
    return d,roles,{'dataset_manifest_sha256':mh,'rainfall_audit_manifest_sha256':ah,'split_manifest_sha256':sh}


def validate_roles(d,roles):
    main=roles['chronological_holdout']
    require((main.eq('test')==d.year.eq(2025)).all(),'Final test year not intact')
    require(d.loc[main.eq('train'),'year'].le(2023).all() and d.loc[main.eq('validation'),'year'].eq(2024).all(),'Holdout year mismatch')
    for ev in EVALS:
        role=roles[ev]; active=role.ne('excluded'); z=d.loc[active]; rr=role.loc[active]
        require(set(z.loc[rr.eq('train'),TARGET])=={0,1} and set(z.loc[rr.eq('validation'),TARGET])=={0,1},f'One-class fold: {ev}')
        require(rr.groupby(z.dependence_group).nunique().max()==1,f'Group leakage: {ev}')
        for uid,anchor in z.anchor_unit_id.dropna().items():
            require(anchor in rr.index and rr.loc[anchor]==rr.loc[uid],f'Anchor leakage: {ev}/{uid}')
        if ev!='chronological_holdout':
            require((main.loc[z.index]=='train').all() and not rr.eq('test').any(),f'Holdout leakage: {ev}')
        if ev=='chronological_holdout' or ev.startswith('forward'):
            ordered=[k for k in ('train','validation','test') if rr.eq(k).any()]
            for x,y in zip(ordered,ordered[1:]):
                require(z.loc[rr.eq(x),'window_end'].max()<z.loc[rr.eq(y),'window_start'].min(),f'Window overlap: {ev}')
        if ev.startswith('spatial'):
            tr=z.loc[rr.eq('train')]; va=z.loc[rr.eq('validation')]
            require(not set(tr.spatial_block)&set(va.spatial_block) and not set(tr.soil_grid_id)&set(va.soil_grid_id),f'Spatial leakage: {ev}')
            x=tr.rain_grid_id.unique(); y=va.rain_grid_id.unique()
            near=(abs(x[:,None]//135-y[None,:]//135)<=1)&(abs(x[:,None]%135-y[None,:]%135)<=1)
            require(not near.any(),f'Rain grid buffer overlap: {ev}')


def models():
    # Fixed configurations, no search or resampling. log1p is appropriate for
    # nonnegative skewed rainfall; scaling is fitted on training rows only.
    def lr():
        return make_pipeline(FunctionTransformer(np.log1p,validate=True),StandardScaler(),
            LogisticRegression(C=1.0,max_iter=2000,random_state=SEED))
    return [
        ('dummy_prior', [RAIN[0]], DummyClassifier(strategy='prior')),
        ('rainfall_7d_threshold', ['rain_sum_7d_mm'], None),
        ('logistic_2', TWO, lr()),
        ('logistic_15', RAIN, lr()),
        ('decision_tree_15', RAIN, DecisionTreeClassifier(max_depth=3,min_samples_leaf=10,random_state=SEED)),
        ('gaussian_nb_15', RAIN, make_pipeline(FunctionTransformer(np.log1p,validate=True),GaussianNB()))]


def fit_predict(tr,va,features,estimator):
    x=tr[features].to_numpy(float); y=tr[TARGET].to_numpy(int); v=va[features].to_numpy(float)
    if estimator is None:
        # Choose maximum training Youden J (balanced accuracy); ties choose
        # highest threshold. Include all-negative choice without infinity.
        fpr,tpr,th=roc_curve(y,x[:,0],drop_intermediate=False)
        th=np.asarray(th,dtype=float); th[~np.isfinite(th)]=np.nextafter(x[:,0].max(),np.inf)
        j=tpr-fpr; threshold=float(th[np.isclose(j,j.max(),atol=1e-12,rtol=0)].max())
        score=v[:,0]; probability=False
    else:
        estimator.fit(x,y)
        score=estimator.predict_proba(v)[:,list(estimator.classes_).index(1)]
        threshold=.5; probability=True
    require(np.isfinite(score).all(),'Non-finite model score')
    return score,(score>=threshold).astype(int),threshold,probability


def metrics(y,score,pred,probability,weights=None):
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1],sample_weight=weights).ravel()
    both=len(np.unique(y))==2
    return dict(average_precision=average_precision_score(y,score,sample_weight=weights) if both else np.nan,
        roc_auc=roc_auc_score(y,score,sample_weight=weights) if both else np.nan,
        accuracy=accuracy_score(y,pred,sample_weight=weights),
        balanced_accuracy=balanced_accuracy_score(y,pred,sample_weight=weights) if both else np.nan,
        precision=precision_score(y,pred,sample_weight=weights,zero_division=0),
        recall=recall_score(y,pred,sample_weight=weights,zero_division=0),
        f1=f1_score(y,pred,sample_weight=weights,zero_division=0),
        background_false_positive_rate=fp/(fp+tn) if fp+tn else np.nan,
        brier_proxy=brier_score_loss(y,score,sample_weight=weights) if probability else np.nan,
        tn=tn,fp=fp,fn=fn,tp=tp)


def evaluate(d,roles):
    results=[]; predictions=[]; info=[]
    for ev in EVALS:
        # Never pass test or excluded rows to a model, even for prediction.
        tr=d.loc[roles[ev].eq('train')]; va=d.loc[roles[ev].eq('validation')]
        require(tr.year.max()<=2023 and va.year.max()<=2024,'Forbidden year in model inputs')
        y=va[TARGET].to_numpy(int)
        weights=1/va.groupby('dependence_group')[UID].transform('size').to_numpy(float)
        for name,features,est in models():
            score,pred,threshold,prob=fit_predict(tr,va,features,est)
            base=dict(evaluation=ev,model=name,training_rows=len(tr),threshold=threshold,score_kind='proxy_probability' if prob else 'rainfall_mm')
            info.append({**base,'features':';'.join(features),'training_events':int(tr[TARGET].sum())})
            for subset,mask,w in [('all',np.ones(len(va),bool),None),('matched_only',va.matched_anchor.to_numpy(bool),None),('equal_group_weight',np.ones(len(va),bool),weights)]:
                require(mask.any(),'Empty validation subset')
                q=va.iloc[np.flatnonzero(mask)]
                results.append({**base,'subset':subset,'rows':len(q),'events':int(q[TARGET].sum()),'groups':q.dependence_group.nunique(),
                    **metrics(y[mask],score[mask],pred[mask],prob,None if w is None else w[mask])})
            rb=va.evidence_class.eq('REPORT_QUEUE').to_numpy()
            results[-3]['report_backed_recall']=float(pred[rb].mean()) if rb.any() else np.nan
            results[-3]['report_backed_rows']=int(rb.sum())
            predictions.append(pd.DataFrame({UID:va[UID].to_numpy(),'evaluation':ev,'model':name,'score':score,'predicted_proxy':pred,TARGET:y,'dependence_group':va.dependence_group.to_numpy(),'evidence_class':va.evidence_class.to_numpy()}))
        print(f'{ev}: fitted {len(models())} fixed baselines; train={len(tr)} validation={len(va)}; test predictions=0')
    res=pd.DataFrame(results); preds=pd.concat(predictions,ignore_index=True)
    require(not preds[UID].isin(d.index[d.year.eq(2025)]).any(),'Test prediction detected')
    return res,preds,pd.DataFrame(info)


def run(root,flat=None):
    base=root/'data/processed/dynamic'
    src=flat or base/'dynamic_research_dataset_v1'; aud=flat or base/'dynamic_weather_audit_v1'; spl=flat or base/'dynamic_training_splits_v1'
    d,roles,hashes=load_inputs(src,aud,spl)
    print('Dataset, rainfall replay, split checksums and partition rules: PASS')
    out=base/'dynamic_baselines_rainfall_v1'; out.mkdir(parents=True,exist_ok=True)
    (out/'baseline_complete.json').unlink(missing_ok=True)
    res,preds,configs=evaluate(d,roles)
    res['strategy']=res.evaluation.str.replace(r'_cv_\d+$','_cv',regex=True)
    agg=res.groupby(['strategy','model','subset'],sort=True).agg(folds=('evaluation','size'),mean_ap=('average_precision','mean'),sd_ap=('average_precision','std'),mean_roc_auc=('roc_auc','mean'),mean_recall=('recall','mean'),mean_precision=('precision','mean'),mean_f1=('f1','mean'),mean_balanced_accuracy=('balanced_accuracy','mean'),mean_background_fpr=('background_false_positive_rate','mean')).reset_index()
    files={'baseline_fold_metrics.csv':res,'baseline_summary.csv':agg,'baseline_validation_predictions.csv':preds,'baseline_configurations.csv':configs}
    for fn,df in files.items(): df.to_csv(out/fn,index=False)
    m=dict(status='PASS_RAINFALL_PROXY_BASELINES',scope='RETROSPECTIVE_REPORTED_EVENT_PROXY_NOT_OPERATIONAL',**hashes,seed=SEED,predictors=RAIN,models=[n for n,_,_ in models()],evaluations=EVALS,fit_count=len(configs),validation_prediction_rows=len(preds),test_rows_reserved=int(roles.chronological_holdout.eq('test').sum()),test_predictions=0,soil_moisture_used=False,model_trained=True,model_exported=False,approved_training_labels=0,confirmed_absences=0,operational_availability_verified=False,primary_development_metric='mean_forward_cv_average_precision',class_balancing='none',threshold_rule='training-only Youden J for rainfall threshold; fixed 0.5 for probability scores',versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__),output_sha256={fn:digest(out/fn) for fn in files})
    (out/'baseline_complete.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8')
    print(agg.loc[agg.subset.eq('all'),['strategy','model','mean_ap','mean_roc_auc','mean_recall','mean_f1','mean_balanced_accuracy']].to_string(index=False,float_format=lambda v:f'{v:.4f}'))
    print(json.dumps(m,indent=2)); print('Output:',out)


def self_test():
    # Separate fixed train and validation data. Check metric semantics and
    # that changing validation labels cannot change fitted scores/threshold.
    rng=np.random.default_rng(SEED); tr=pd.DataFrame(rng.uniform(0,10,(60,len(RAIN))),columns=RAIN); va=pd.DataFrame(rng.uniform(0,10,(20,len(RAIN))),columns=RAIN)
    tr[TARGET]=(tr[RAIN[0]]>5).astype(int); va[TARGET]=(va[RAIN[0]]>5).astype(int)
    for name,cols,est in models():
        s,p,t,pr=fit_predict(tr,va,cols,est)
        est2=next(e for n,c,e in models() if n==name)
        changed=va.copy(); changed[TARGET]=1-changed[TARGET]
        s2,p2,t2,pr2=fit_predict(tr,changed,cols,est2)
        require(np.allclose(s,s2,atol=1e-12,rtol=1e-12) and np.array_equal(p,p2) and t==t2 and pr==pr2,'Validation label affected fit')
        require(np.isfinite(s).all() and set(p)<={0,1},'Bad prediction')
    z=metrics(np.array([0,0,1,1]),np.array([0.,0.,1.,1.]),np.array([0,0,1,1]),True)
    require(z['average_precision']==z['roc_auc']==z['f1']==1 and z['brier_proxy']==0,'Metric self-test failed')
    print('Synthetic fixed baseline fitting, validation-label isolation and metric calculations: PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path.cwd()); p.add_argument('--flat-inputs',type=Path,help='Optional directory containing all audit copies'); p.add_argument('--self-test',action='store_true'); args=p.parse_args()
    if args.self_test: self_test()
    else: run(args.root,args.flat_inputs)
