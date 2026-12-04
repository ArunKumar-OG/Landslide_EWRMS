"""Frozen 2024 shortlist validation for retrospective reported-event proxies.
Run from the project root. Requires prior baseline, comparison and optimization scripts.
No 2025 feature rows passed to estimators; no threshold tuning or model export.
"""
import argparse, json, platform
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import optimize_dynamic_models as o
import train_dynamic_baselines as b

UID,TARGET=b.UID,b.TARGET
FILES=['optimization_'+s+'.csv' for s in ['configurations','fold_metrics','summary','validation_predictions','leaderboard','threshold_diagnostics','shortlist']]
RULE='Among frozen shortlist candidates meeting 2024 equal-group-weight recall >= 0.8, rank by lowest equal-group-weight background FPR, then highest equal-group-weight AP, then highest development forward AP, then candidate ID. If none meet recall, no threshold-qualified candidate. AP leader reported separately; neither is an operational approval.'

def require(c,msg): b.require(c,msg)

def load(root,flat):
    d,roles,h=o.load(root,flat)
    src=flat or root/'data/processed/dynamic/dynamic_model_optimization_v1'
    m,mh=b.manifest(src,'optimization_complete.json','PASS_DYNAMIC_PROXY_OPTIMIZATION',FILES)
    require(all(m[k]==v for k,v in h.items()),'Optimization provenance mismatch')
    require(m['feature_sets']==o.FEATURES and m['candidates']==69 and m['fit_count']==621 and m['predictions_2024']==m['test_predictions']==0 and m['threshold_metrics_are_tuned_not_independent'],'Unexpected optimization protocol')
    h['optimization_manifest_sha256']=mh
    conf=pd.read_csv(src/FILES[0],float_precision='round_trip'); rank=pd.read_csv(src/FILES[4],float_precision='round_trip'); th=pd.read_csv(src/FILES[5],float_precision='round_trip'); short=pd.read_csv(src/FILES[6],float_precision='round_trip'); p=pd.read_csv(src/FILES[3],float_precision='round_trip')
    spec={o.identifier(a,f,w,k):(a,f,w,k) for a,f,w,k in o.specs()}
    require(len(conf)==len(rank)==len(th)==len(spec)==69 and len(short)==8,'Unexpected config count')
    for z in (conf,rank,th,short): require(z.candidate.is_unique and set(z.candidate)<=set(spec),'Invalid candidate IDs')
    require(set(conf.candidate)==set(rank.candidate)==set(th.candidate)==set(spec),'Missing candidates')
    require(rank['rank'].tolist()==list(range(1,70)),'Incorrect rank ordering')
    expected=pd.concat([rank.drop_duplicates('model'),rank[rank.feature_set.isin(['rainfall','compact_rain'])].head(1),rank[rank.feature_set.isin(['combined','compact_combined'])].head(1)]).drop_duplicates('candidate').sort_values('rank')
    require(short.candidate.tolist()==expected.candidate.tolist(),'Shortlist rule mismatch')
    ci=conf.set_index('candidate'); ri=rank.set_index('candidate'); ti=th.set_index('candidate')
    for row in short.itertuples(index=False):
        a,f,w,k=spec[row.candidate]; z=ci.loc[row.candidate]; r=ri.loc[row.candidate]; t=ti.loc[row.candidate]
        require((row.model,row.feature_set,row.training_weight)==(a,f,w) and json.loads(row.params_json)==k and row.features==';'.join(o.FEATURES[f]),'Shortlist configuration mismatch')
        require((z.model,z.feature_set,z.training_weight)==(a,f,w) and json.loads(z.params_json)==k and z.features==row.features,'Config provenance mismatch')
        require(row.rank==r['rank'] and np.isclose(row.forward_cv_ap,r.forward_cv_ap,atol=1e-12,rtol=0),'Rank provenance mismatch')
        for name in ['threshold','tuned_group_recall','tuned_group_background_fpr','tuned_row_recall','tuned_row_background_fpr','recall_target']:
            require(np.isclose(getattr(row,name),t[name],atol=1e-12,rtol=0),'Threshold provenance mismatch')
    require(len(p)==m['validation_prediction_rows']==116265 and not p.duplicated([UID,'candidate','evaluation']).any() and set(p.candidate)==set(spec) and set(p.evaluation)==set(o.c.CV),'Prediction coverage mismatch')
    require(np.isfinite(p.score).all(),'Nonfinite development score')
    for ev,z in p.groupby('evaluation'):
        ids=roles.index[roles[ev].eq('validation')]; require(len(z)==len(ids)*69 and set(z[UID])==set(ids) and z.groupby('candidate')[UID].nunique().eq(len(ids)).all(),'Development partition mismatch')
        for col in [TARGET,'dependence_group','evidence_class']:
            require(np.array_equal(z[col].to_numpy(),d.loc[z[UID],col].to_numpy()),'Development metadata mismatch')
    # Independently reproduce frozen thresholds for the eight selected candidates.
    for row in short.itertuples(index=False):
        z=p[p.candidate.eq(row.candidate)&p.evaluation.isin(o.FORWARD)]
        diag=o.threshold_diagnostic(z)
        for key,val in diag.items(): require(np.isclose(val,getattr(row,key),atol=1e-10,rtol=0),f'Threshold replay mismatch: {row.candidate} {key}')
    return d,roles,h,short

def fit_frozen(tr,va,short):
    require(tr.year.le(2023).all() and va.year.eq(2024).all(),'Forbidden year in estimator inputs')
    require(not set(tr.index)&set(va.index) and not set(tr.dependence_group)&set(va.dependence_group),'Train/validation leakage')
    y=va[TARGET].to_numpy(int); w=o.weights(va); largest=va.groupby('dependence_group').size().sort_values(ascending=False).index[0]
    allrows=np.ones(len(va),bool); matched=va.matched_anchor.to_numpy(bool); without=va.dependence_group.ne(largest).to_numpy(); rb=va.evidence_class.eq('REPORT_QUEUE').to_numpy()
    metrics=[]; preds=[]; groups=[]
    for row in short.itertuples(index=False):
        s,kind,default=o.fit(tr,va,row.model,row.feature_set,row.training_weight,json.loads(row.params_json)); threshold=float(row.threshold); p=s>=threshold
        info=dict(candidate=row.candidate,development_rank=int(row.rank),model=row.model,feature_set=row.feature_set,training_weight=row.training_weight,score_kind=kind,threshold=threshold,forward_cv_ap=row.forward_cv_ap)
        for name,mask,weights in [('all',allrows,None),('equal_group_weight',allrows,w),('matched_only',matched,None),('without_largest_group',without,None),('without_largest_group_equal_weight',without,w)]:
            z=va.iloc[np.flatnonzero(mask)]; require(len(z)>0,'Empty validation subset')
            metrics.append(dict(**info,subset=name,rows=len(z),events=int(y[mask].sum()),groups=z.dependence_group.nunique(),**b.metrics(y[mask],s[mask],p[mask],kind=='proxy_probability',None if weights is None else weights[mask]),report_backed_rows=int((rb&mask).sum()),report_backed_recall=float(p[rb&mask].mean()) if (rb&mask).any() else np.nan))
        for group in sorted(va.dependence_group.unique()):
            mask=va.dependence_group.eq(group).to_numpy(); yy=y[mask]; pp=p[mask]; positive=yy==1; negative=~positive
            groups.append(dict(**info,dependence_group=group,rows=int(mask.sum()),events=int(positive.sum()),backgrounds=int(negative.sum()),tp=int((positive&pp).sum()),fn=int((positive&~pp).sum()),fp=int((negative&pp).sum()),tn=int((negative&~pp).sum()),recall=float(pp[positive].mean()) if positive.any() else np.nan,background_false_positive_rate=float(pp[negative].mean()) if negative.any() else np.nan,average_precision=b.metrics(yy,s[mask],pp,kind=='proxy_probability')['average_precision'] if positive.any() and negative.any() else np.nan))
        preds.append(pd.DataFrame({UID:va.index,'candidate':row.candidate,'score':s,'score_kind':kind,'threshold':threshold,'predicted_proxy':p.astype(int),TARGET:y,'dependence_group':va.dependence_group.to_numpy(),'evidence_class':va.evidence_class.to_numpy()}))
    return pd.DataFrame(metrics),pd.concat(preds,ignore_index=True),pd.DataFrame(groups),str(largest)

def select(metrics):
    q=metrics[metrics.subset.eq('equal_group_weight')].copy()
    q['meets_research_recall_target']=q.recall.ge(.8-1e-12)
    q=q.sort_values(['meets_research_recall_target','background_false_positive_rate','average_precision','forward_cv_ap','candidate'],ascending=[False,True,False,False,True]).reset_index(drop=True)
    q['threshold_qualified_rank']=pd.Series(np.arange(1,len(q)+1),dtype='Int64').where(q.meets_research_recall_target)
    eligible=q[q.meets_research_recall_target]; preferred=None if eligible.empty else str(eligible.candidate.iloc[0])
    return q,preferred

def run(root,flat):
    d,r,h,short=load(root,flat); print('All upstream checksums, optimization coverage and frozen shortlist thresholds: PASS',flush=True)
    tr=d.loc[r.chronological_holdout.eq('train')]; va=d.loc[r.chronological_holdout.eq('validation')]; require(len(tr)==689 and len(va)==332 and r.chronological_holdout.eq('test').sum()==516,'Partition size mismatch')
    print('Frozen selection rule:',RULE,flush=True)
    out=root/'data/processed/dynamic/dynamic_shortlist_validation_v1'; out.mkdir(parents=True,exist_ok=True); (out/'shortlist_validation_complete.json').unlink(missing_ok=True)
    m,p,g,largest=fit_frozen(tr,va,short); q,preferred=select(m)
    require(len(p)==len(short)*len(va) and not p.duplicated([UID,'candidate']).any() and set(p[UID])==set(va.index) and not p[UID].isin(d.index[d.year.eq(2025)]).any(),'Unexpected validation predictions')
    require(len(m)==40 and len(g)==48,'Incomplete metric coverage')
    files={'shortlist_frozen_configurations.csv':short,'shortlist_validation_metrics.csv':m,'shortlist_validation_predictions.csv':p,'shortlist_group_metrics.csv':g,'shortlist_validation_ranking.csv':q}
    for fn,df in files.items(): df.to_csv(out/fn,index=False)
    info=dict(status='PASS_FROZEN_2024_PROXY_VALIDATION',scope='RETROSPECTIVE_REPORTED_EVENT_PROXY_NOT_OPERATIONAL',**h,fit_count=len(short),training_rows=len(tr),validation_2024_rows=len(va),validation_groups=int(va.dependence_group.nunique()),largest_validation_group=largest,largest_validation_group_rows=int(va.dependence_group.eq(largest).sum()),validation_predictions=len(p),test_rows_reserved=516,test_predictions=0,thresholds_retuned=False,selection_rule=RULE,threshold_qualified_candidates=int(q.meets_research_recall_target.sum()),threshold_qualified_research_candidate=preferred,development_ap_leader=str(short.iloc[0].candidate),validation_2024_previously_examined_for_baselines=True,model_exported=False,approved_training_labels=0,confirmed_absences=0,operational_availability_verified=False,weather_date_label_convention_verified=False,versions={'python':platform.python_version(),**{k:version(k) for k in ['numpy','pandas','scikit-learn','xgboost']}},output_sha256={fn:b.digest(out/fn) for fn in files})
    (out/'shortlist_validation_complete.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    print(q[['development_rank','model','feature_set','average_precision','recall','background_false_positive_rate','meets_research_recall_target']].to_string(index=False,float_format=lambda v:f'{v:.4f}')); print(json.dumps(info,indent=2)); print('Output:',out)

def self_test():
    rng=np.random.default_rng(42)
    def frame(n,year,prefix):
        x=pd.DataFrame(rng.uniform(.01,1,(n,25)),columns=o.FEATURES['combined']); x['swvl1_change_7d']-=.5; x['swvl2_change_7d']-=.5; x[TARGET]=(x[o.R[0]]>.5).astype(int); x[UID]=[prefix+str(i) for i in range(n)]; x['dependence_group']=[prefix+str(i//3) for i in range(n)]; x['matched_anchor']=True; x['evidence_class']=np.where(x[TARGET].eq(1),'REPORT_QUEUE','NO_REPORT_BACKGROUND'); x['year']=year; return x.set_index(UID,drop=False)
    tr=frame(60,2023,'t'); va=frame(30,2024,'v'); short=pd.DataFrame([dict(candidate='test',rank=1,model='gaussian_nb',feature_set='compact_combined',training_weight='group',params_json='{"var_smoothing":1e-9}',threshold=.4,forward_cv_ap=.7)])
    m,p,g,_=fit_frozen(tr,va,short); changed=va.copy(); changed[TARGET]=1-changed[TARGET]; _,p2,_,_=fit_frozen(tr,changed,short)
    require(np.array_equal(p.score,p2.score) and np.array_equal(p.predicted_proxy,p2.predicted_proxy),'Validation labels affected scoring')
    require(len(m)==5 and len(g)==10 and p.threshold.eq(.4).all(),'Frozen threshold or subset test failed')
    bad=va.copy(); bad['year']=2025
    try: fit_frozen(tr,bad,short)
    except ValueError: pass
    else: raise AssertionError('Test-year guard failed')
    q=m.copy(); q['recall']=.79; require(select(q)[1] is None,'Ineligible candidate selected'); q['recall']=.8; require(select(q)[1]=='test','Eligible candidate not selected')
    print('Synthetic frozen thresholds, validation-label isolation, test-year rejection and selection rule: PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path.cwd()); p.add_argument('--flat-inputs',type=Path); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    with threadpool_limits(limits=1):
        if a.self_test: self_test()
        else: run(a.root,a.flat_inputs)
