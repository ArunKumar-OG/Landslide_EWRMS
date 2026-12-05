"""Frozen 2024 research-model explanations; no model selection, label edits,
threshold retuning, test scoring or deployment. Run from project root.
Keep previous training and validation scripts. Only development validation is explained.
"""
import argparse, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import train_dynamic_baselines as b
import optimize_dynamic_models as o
import analyze_dynamic_validation_errors as e

UID,TARGET=b.UID,b.TARGET
BASE=Path('data/processed/dynamic')
REPS=30

def require(ok,msg): b.require(ok,msg)

def load(root,flat):
    def folder(name): return flat or root/BASE/name
    d,roles,h=o.load(root,flat)
    chain=[('dynamic_model_optimization_v1','optimization_complete.json','PASS_DYNAMIC_PROXY_OPTIMIZATION',['optimization_'+s+'.csv' for s in ['configurations','fold_metrics','summary','validation_predictions','leaderboard','threshold_diagnostics','shortlist']],'optimization_manifest_sha256'),('dynamic_shortlist_validation_v1','shortlist_validation_complete.json','PASS_FROZEN_2024_PROXY_VALIDATION',e.FILES,'shortlist_manifest_sha256'),('dynamic_validation_error_analysis_v1','error_analysis_complete.json','PASS_2024_PROXY_ERROR_ANALYSIS',['error_consensus.csv','error_group_influence.csv','error_candidate_metrics.csv','error_matched_pairs.csv','error_priority_source_review.csv'],'error_analysis_manifest_sha256')]
    for name,fn,status,files,key in chain:
        m,digest=b.manifest(folder(name),fn,status,files)
        require(all(m[k]==v for k,v in h.items()),'Manifest provenance mismatch '+fn)
        require(m['test_predictions']==0,'Unexpected test scoring')
        h[key]=digest
    rev,rh=b.manifest(folder('dynamic_priority_gsi_review_v3'),'priority_gsi_review_complete.json','PASS_PRIORITY_REVIEW_PACKET',['priority_gsi_review_queue.csv','priority_gsi_raw_matches.csv','priority_gsi_processed_matches.csv','priority_gsi_raw_processed_comparison.csv','priority_gsi_scan_log.csv'])
    require(rev['error_analysis_manifest_sha256']==h['error_analysis_manifest_sha256'] and not rev['labels_changed'],'Review provenance mismatch')
    h['review_manifest_sha256']=rh
    diag,dh=b.manifest(folder('dynamic_priority_date_diagnostics_v1'),'date_diagnostics_complete.json','PASS_PRIORITY_DATE_DIAGNOSTICS',['priority_source_attributes.csv','priority_daily_rainfall.csv','priority_cutoff_diagnostics.csv','priority_report_text_hits.csv','priority_report_scan_log.csv'])
    require(diag['review_manifest_sha256']==rh and not diag['labels_changed'] and diag['test_predictions']==0 and diag['date_verified']==0,'Date review changed or invalid')
    h['date_diagnostics_manifest_sha256']=dh
    src=folder('dynamic_shortlist_validation_v1')
    short=pd.read_csv(src/e.FILES[0]); p=pd.read_csv(src/e.FILES[2]);
    require(b.digest(src/e.FILES[0])==b.digest(folder('dynamic_model_optimization_v1')/'optimization_shortlist.csv'),'Frozen configuration mismatch')
    tr=d.loc[roles.chronological_holdout.eq('train')].copy(); va=d.loc[roles.chronological_holdout.eq('validation')].copy()
    require(len(tr)==689 and len(va)==332 and roles.chronological_holdout.eq('test').sum()==516,'Partition size mismatch')
    require(tr.year.le(2023).all() and va.year.eq(2024).all(),'Year guard')
    e.verify_predictions(p,va,short)
    misses=pd.read_csv(folder('dynamic_priority_date_diagnostics_v1')/'priority_cutoff_diagnostics.csv')
    require(len(misses)==4 and misses[UID].is_unique and set(misses[UID])<=set(va.index),'Invalid priority IDs')
    votes=p.groupby(UID).predicted_proxy.sum(); require(set(misses[UID])==set(va.index[va[TARGET].eq(1)&votes.reindex(va.index).eq(0)]),'Priority cases mismatch')
    return tr,va,short,p,misses,h

def fitted(tr, row):
    cols=o.FEATURES[row.feature_set]; params=json.loads(row.params_json)
    require(row.candidate==o.identifier(row.model,row.feature_set,row.training_weight,params) and row.features==';'.join(cols),'Config mismatch')
    require(tr.year.le(2023).all(),'Forbidden training year')
    est=o.estimator(row.model,cols,params); kwargs={}
    if row.training_weight=='group':
        w=o.weights(tr,True)
        if isinstance(est,Pipeline):
            kwargs={est.steps[-1][0]+'__sample_weight':w}
            if 'standardscaler' in est.named_steps: kwargs['standardscaler__sample_weight']=w
        else: kwargs={'sample_weight':w}
    est.fit(tr[cols].to_numpy(float),tr[TARGET].to_numpy(int),**kwargs)
    return est,cols

def scores(est,x,model):
    s=est.decision_function(x) if model=='svm_rbf' else est.predict_proba(x)[:,list(est.classes_).index(1)]
    require(np.isfinite(s).all(),'Nonfinite score'); return s

def contributions(est,x,model):
    # Exact additive class-1 vs class-0 log odds, not SHAP values.
    z=est[:-1].transform(x); final=est.steps[-1][1]
    if model=='gaussian_nb':
        i,j=[list(final.classes_).index(k) for k in (0,1)]
        v=final.var_; mu=final.theta_
        parts=-.5*(np.log(v[j]/v[i])+(z-mu[j])**2/v[j]-(z-mu[i])**2/v[i]); intercept=float(np.log(final.class_prior_[j]/final.class_prior_[i]))
    elif model=='logistic':
        require(list(final.classes_)==[0,1],'Unexpected class order')
        parts=z*final.coef_[0]; intercept=float(final.intercept_[0])
    else: raise ValueError(model)
    require(np.allclose(expit(intercept+parts.sum(axis=1)),scores(est,x,model),atol=1e-10,rtol=1e-10),'Additive log-odds replay mismatch')
    return parts,intercept

def block_permutation(est,cols,va,model,base):
    # Shuffle feature blocks together across 2024 rows. A diagnostic of fitted-model
    # reliance only: can break physical correlations, not a causal intervention.
    require(va.year.eq(2024).all(),'Forbidden explanation year')
    x=va[cols].to_numpy(float); y=va[TARGET].to_numpy(int); w=o.weights(va)
    blocks={'rainfall_all':[i for i,c in enumerate(cols) if c in b.RAIN], 'soil_all':[i for i,c in enumerate(cols) if c.startswith('swvl')], 'surface_soil':[i for i,c in enumerate(cols) if c.startswith('swvl1_')], 'subsurface_soil':[i for i,c in enumerate(cols) if c.startswith('swvl2_')]}
    ap=average_precision_score(y,base); gap=average_precision_score(y,base,sample_weight=w)
    rng=np.random.default_rng(42); perms=[rng.permutation(len(x)) for _ in range(REPS)]
    out=[]
    for name,idx in blocks.items():
        if not idx: continue
        a=[]; g=[]
        for perm in perms:
            xp=x.copy(); xp[:,idx]=x[perm][:,idx]; s=scores(est,xp,model)
            a.append(ap-average_precision_score(y,s)); g.append(gap-average_precision_score(y,s,sample_weight=w))
        out.append(dict(block=name,features=';'.join(cols[i] for i in idx),repeats=REPS,baseline_ap=ap,baseline_group_ap=gap,mean_ap_drop=np.mean(a),sd_ap_drop=np.std(a,ddof=1),mean_group_ap_drop=np.mean(g),sd_group_ap_drop=np.std(g,ddof=1)))
    return out

def run(root,flat):
    out=root/BASE/'dynamic_explainability_v1'; out.mkdir(parents=True,exist_ok=True); manifest=out/'explainability_complete.json'; manifest.unlink(missing_ok=True)
    tr,va,short,p,misses,h=load(root,flat)
    replay=[]; perm=[]; local=[]; dispositions=[]
    for row in short.itertuples(index=False):
        est,cols=fitted(tr,row); x=va[cols].to_numpy(float); s=scores(est,x,row.model)
        saved=p[p.candidate.eq(row.candidate)].set_index(UID).loc[va.index]; old=saved.score.to_numpy(float)
        err=float(np.max(np.abs(s-old))); decisions=int(np.sum((s>=row.threshold)!=saved.predicted_proxy.to_numpy(int)))
        ok=bool(np.allclose(s,old,atol=1e-6,rtol=1e-6) and decisions==0)
        replay.append(dict(candidate=row.candidate,model=row.model,feature_set=row.feature_set,max_abs_score_difference=err,decision_differences=decisions,reproduced=ok))
        if not ok:
            print(row.model,row.feature_set,': score replay mismatch; explanations skipped',flush=True); continue
        for q in block_permutation(est,cols,va,row.model,s): perm.append(dict(candidate=row.candidate,model=row.model,feature_set=row.feature_set,**q))
        if row.model in ('gaussian_nb','logistic'):
            parts,intercept=contributions(est,x,row.model)
            for i,uid in enumerate(va.index):
                for j,col in enumerate(cols): local.append(dict(candidate=row.candidate,model=row.model,weather_unit_id=uid,feature=col,raw_value=x[i,j],log_odds_contribution=parts[i,j],intercept_log_odds=intercept,total_log_odds=intercept+parts[i].sum(),score=s[i],threshold=row.threshold,target_reported_event_proxy=int(va.loc[uid,TARGET]),priority_miss=uid in set(misses[UID])))
        print(row.model,row.feature_set,': score replay and explanation PASS',flush=True)
    for r in misses.itertuples(index=False):
        date=str(r.day); flag='POST_CUTOFF_RAINFALL_PRESENT_DATE_UNVERIFIED' if date=='2024-07-02' else ('OLDER_FAILURE_REFERENCED_DATE_AMBIGUOUS' if date=='2024-11-12' else 'RECENT_GRID_RAINFALL_DOES_NOT_CORROBORATE_TRIGGER')
        dispositions.append(dict(weather_unit_id=r.weather_unit_id,day=date,diagnostic_flag=flag,post_cutoff_rain_mm=r.D_minus_1_plus_D_mm,label_changed=False,disposition='RETAIN_ORIGINAL_PROXY_UNVERIFIED'))
    rep=pd.DataFrame(replay); pm=pd.DataFrame(perm,columns=['candidate','model','feature_set','block','features','repeats','baseline_ap','baseline_group_ap','mean_ap_drop','sd_ap_drop','mean_group_ap_drop','sd_group_ap_drop']); loc=pd.DataFrame(local,columns=['candidate','model','weather_unit_id','feature','raw_value','log_odds_contribution','intercept_log_odds','total_log_odds','score','threshold','target_reported_event_proxy','priority_miss'])
    sm=loc.groupby(['candidate','model','feature'],as_index=False).agg(mean_abs_log_odds=('log_odds_contribution',lambda z:np.abs(z).mean()),mean_log_odds=('log_odds_contribution','mean'))
    files={'explanation_score_replay.csv':rep,'explanation_block_permutation.csv':pm,'explanation_log_odds.csv':loc,'explanation_log_odds_summary.csv':sm,'priority_evidence_disposition.csv':pd.DataFrame(dispositions)}
    for name,frame in files.items(): frame.to_csv(out/name,index=False)
    result=dict(status='PASS_2024_PROXY_EXPLAINABILITY' if rep.reproduced.all() else 'PARTIAL_SCORE_REPLAY_VERSION_CHECK_REQUIRED',scope='DESCRIPTIVE_2024_DEVELOPMENT_ONLY',**h,training_rows=len(tr),validation_rows=len(va),frozen_model_refits=len(rep),models_reproduced=int(rep.reproduced.sum()),permutation_repeats=REPS,permutation_blocks=len(pm),additive_contribution_rows=len(loc),priority_units_retained=len(dispositions),test_rows_reserved=516,test_predictions=0,thresholds_retuned=False,labels_changed=False,model_exported=False,selection_changed=False,operational_approval=False,python=platform.python_version(),output_sha256={k:b.digest(out/k) for k in files})
    manifest.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8'); print(pm[['model','feature_set','block','mean_ap_drop','mean_group_ap_drop']].to_string(index=False)); print(json.dumps(result,indent=2));print('Output:',out)

def self_test():
    rng=np.random.default_rng(42); cols=o.FEATURES['compact_combined']; x=rng.uniform(.01,1,(100,len(cols))); x[:,[6,8]]-=.5
    tr=pd.DataFrame(x,columns=cols); tr[TARGET]=(x[:,0]>.5).astype(int);tr['year']=2023;tr[UID]=[str(i) for i in range(100)];tr['dependence_group']=[str(i//5) for i in range(100)]
    for model,params in [('gaussian_nb',{'var_smoothing':1e-9}),('logistic',{'C':.1})]:
        from types import SimpleNamespace
        row=SimpleNamespace(model=model,feature_set='compact_combined',training_weight='row',params_json=json.dumps(params),candidate=o.identifier(model,'compact_combined','row',params),features=';'.join(cols)); est,_=fitted(tr,row); contributions(est,x,model)
        va=tr.assign(year=2024); a=block_permutation(est,cols,va,model,scores(est,x,model)); require(len(a)==4,'Block count')
        try: block_permutation(est,cols,va.assign(year=2025),model,scores(est,x,model))
        except ValueError: pass
        else: raise AssertionError('Test-year guard failed')
    print('Synthetic additive log-odds replay, block permutation and test-year guard: PASS')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--flat-inputs',type=Path);ap.add_argument('--self-test',action='store_true');a=ap.parse_args()
    with threadpool_limits(limits=1):
        if a.self_test: self_test()
        else: run(a.root,a.flat_inputs)
