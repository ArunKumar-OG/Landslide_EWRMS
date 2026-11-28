"""Validation-only paired spatial block bootstrap and grouped permutation importance.
No model fitting, test scoring, or threshold selection. Run from project scripts.
"""
import argparse, json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
import train_static_baseline_models as b
from test_static_footprint_augmentation import verify_incumbent

FILES=['complete.json','selected_model.joblib','selected_model_schema.json','selected_validation_predictions.csv','validation_predictions.csv','selected_training_ids.csv','augmentation_validation_comparison.csv','state_validation_comparison.csv']

def stats(y,p,w=None):
    return np.array([average_precision_score(y,p,sample_weight=w),roc_auc_score(y,p,sample_weight=w)])

def bootstrap(y,p,q,blocks,n=500,seed=42):
    labels,ix=np.unique(blocks,return_inverse=True); k=len(labels)
    b.require(k>=2 and n>=2,'Insufficient blocks or bootstrap repetitions')
    rng=np.random.default_rng(seed); result=[]
    for _ in range(n):
        w=np.bincount(rng.integers(0,k,k),minlength=k)[ix]
        if not (w[y==0].sum() and w[y==1].sum()): continue
        a=stats(y,p,w); c=stats(y,q,w)
        result.append(np.r_[a,c,c-a])
    b.require(len(result)>=max(2,int(.9*n)),'Too many single-class bootstrap draws')
    a=stats(y,p); c=stats(y,q); point=np.r_[a,c,c-a]; arr=np.array(result)
    lo,hi=np.quantile(arr,[.025,.975],axis=0)
    names=['baseline_ap','baseline_auc','augmented_ap','augmented_auc','delta_ap','delta_auc']
    return pd.DataFrame(dict(metric=names,estimate=point,lower_95=lo,upper_95=hi,valid_draws=len(arr),blocks=k)),arr

def importance(model,va,c,repeats=5,seed=42):
    x=b.design(va,c); y=va.provisional_target.to_numpy(int); ref=stats(y,model.predict_proba(x)[:,1]); rng=np.random.default_rng(seed)
    groups=[(k,[k]) for k in x.columns if k not in ('aspect_sin','aspect_cos')]+[('aspect',['aspect_sin','aspect_cos'])]
    rows=[]
    for name,cols in groups:
        drops=[]
        for _ in range(repeats):
            z=x.copy(); z.loc[:,cols]=x[cols].to_numpy()[rng.permutation(len(x))]
            drops.append(ref-stats(y,model.predict_proba(z)[:,1]))
        a=np.array(drops); rows.append(dict(feature=name,columns='|'.join(cols),ap_drop_mean=a[:,0].mean(),ap_drop_sd=a[:,0].std(ddof=1),auc_drop_mean=a[:,1].mean(),auc_drop_sd=a[:,1].std(ddof=1),repeats=repeats))
    return pd.DataFrame(rows).sort_values('ap_drop_mean',ascending=False).reset_index(drop=True)

def threshold_table(y,p):
    rows=[]
    for t in np.round(np.arange(.05,1,.05),2):
        pred=p>=t; tp=int(np.sum(pred & (y==1))); fp=int(np.sum(pred & (y==0))); fn=int(np.sum(~pred & (y==1))); tn=int(np.sum(~pred & (y==0)))
        recall=tp/(tp+fn); specificity=tn/(tn+fp)
        rows.append(dict(threshold=t,tn=tn,fp=fp,fn=fn,tp=tp,recall=recall,specificity=specificity,precision=tp/(tp+fp) if tp+fp else 0,f1=2*tp/(2*tp+fp+fn),balanced_accuracy=(recall+specificity)/2,flagged_fraction=(tp+fp)/len(y)))
    return pd.DataFrame(rows)

def run(va,p,q,model,c,out,n=500,repeats=5):
    y=va.provisional_target.to_numpy(int)
    b.require(va.sample_id.is_unique and set(y)=={0,1},'Invalid validation samples')
    for scores in (p,q): b.require(len(scores)==len(y) and np.isfinite(scores).all() and ((scores>=0)&(scores<=1)).all(),'Invalid scores')
    b.require(np.allclose(model.predict_proba(b.design(va,c))[:,1],q,rtol=0,atol=1e-12),'Selected prediction mismatch')
    ci,draws=bootstrap(y,p,q,va.block_id.to_numpy(),n)
    imp=importance(model,va,c,repeats)
    tt=threshold_table(y,q)
    b.write(out/'paired_block_bootstrap_summary.csv',ci)
    b.write(out/'paired_block_bootstrap_draws.csv',pd.DataFrame(draws,columns=ci.metric.tolist()))
    b.write(out/'permutation_feature_importance.csv',imp)
    b.write(out/'validation_threshold_diagnostics.csv',tt)
    reg=[]
    for state,g in va.groupby('state'):
        ii=g.index.to_numpy(); reg.append(dict(state=state,validation_blocks=g.block_id.nunique(),**b.metrics(y[ii],q[ii])))
    b.write(out/'regional_validation_support.csv',pd.DataFrame(reg))
    print(ci.to_string(index=False),flush=True); print(imp.to_string(index=False),flush=True)
    return dict(validation_rows=len(va),validation_blocks=va.block_id.nunique(),bootstrap_requested=n,bootstrap_valid=len(draws),permutation_groups=len(imp),permutation_repeats=repeats,thresholds_examined=len(tt),threshold_selected=False,test_predictions_generated=0,model_refitted=False)

def verify(root,va,tr,hashes):
    prior=root/b.REL/'static_augmentation_v1'; incumbent=root/b.REL/'static_additional_training_v1'; mark=b.json_read(prior/'complete.json')
    b.require(mark['status']=='PASS' and mark['selected_training_variant']=='AUGMENTED' and mark['selected_training_rows']==59303 and mark['test_predictions_generated']==0 and mark['sensitivity_rows_used']==4033,'Unexpected augmentation marker')
    inherited=mark['input_sha256']; b.require(all(inherited.get(k)==v for k,v in hashes.items()) and all(b.sha256(root/k)==v for k,v in inherited.items()),'Frozen fingerprint mismatch')
    hashes={**inherited,**{str((prior/k).relative_to(root)):b.sha256(prior/k) for k in FILES}}
    old,_,p=verify_incumbent(incumbent,va)
    schema=b.json_read(prior/'selected_model_schema.json'); c=schema['experiment']; b.require(c=='B' and schema['algorithm']=='T3_LARGE_REGULARIZED' and schema['training_variant']=='AUGMENTED' and schema['design_columns']==b.CONFIGS[c],'Schema mismatch')
    model=joblib.load(prior/'selected_model.joblib'); b.require(list(model.classes_)==[0,1] and model.named_steps['classifier'].get_params()==old.named_steps['classifier'].get_params(),'Estimator mismatch')
    q=model.predict_proba(b.design(va,c))[:,1]
    for name,cols,values in [('validation_predictions.csv',['baseline_score','augmented_score'],[p,q]),('selected_validation_predictions.csv',['score'],[q])]:
        d=pd.read_csv(prior/name,dtype={'sample_id':str}).set_index('sample_id'); b.require(d.index.is_unique and set(d.index)==set(va.sample_id),'Prediction IDs mismatch'); d=d.loc[va.sample_id]
        b.require(np.array_equal(d.provisional_target,va.provisional_target),'Prediction target mismatch')
        for col,v in zip(cols,values): b.require(np.allclose(d[col],v,atol=1e-12,rtol=0),'Saved prediction mismatch '+col)
    comparison=pd.read_csv(prior/'augmentation_validation_comparison.csv').set_index('training_variant'); b.require(comparison.index.is_unique and set(comparison.index)=={'BASELINE','AUGMENTED'},'Comparison mismatch')
    for name,v in [('BASELINE',p),('AUGMENTED',q)]:
        m=b.metrics(va.provisional_target,v); b.require(all(np.isclose(comparison.loc[name,k],value,atol=1e-10,rtol=0,equal_nan=True) for k,value in m.items()),'Metric mismatch')
    ids=b.load_csv(prior/'selected_training_ids.csv'); sens=b.load_csv(root/b.REL/'static_spatial_split_v1'/'sensitivity_train_ids.csv'); b.require(ids.sample_id.is_unique and len(ids)==59303 and set(ids.sample_id)==set(tr.sample_id)|set(sens.sample_id),'Selected training IDs mismatch')
    return p,q,model,c,hashes

def self_test():
    rng=np.random.default_rng(17); n=240; f=pd.DataFrame({k:rng.uniform(1,10,n) for k in b.FEATURES}); f['aspect']=rng.uniform(0,360,n); f['lithology']=rng.integers(1,4,n); f['landcover']=10*rng.integers(1,4,n); f['sample_id']=['s'+str(i) for i in range(n)]; f['block_id']=[str(i//10) for i in range(n)]; f['state']='UK'; f['provisional_target']=(f.slope>5.5).astype(int)
    tr=f.iloc[:120].reset_index(drop=True); va=f.iloc[120:].reset_index(drop=True)
    model=b.pipeline('B','LOGISTIC',1).fit(b.design(tr,'B'),tr.provisional_target); q=model.predict_proba(b.design(va,'B'))[:,1]; p=np.clip(q*.8+.1,0,1)
    with TemporaryDirectory() as tmp,threadpool_limits(limits=1):
        out=Path(tmp); r=run(va,p,q,model,'B',out,40,2); b.require(r['permutation_groups']==16 and r['bootstrap_valid']==40,'Synthetic counts mismatch'); ci=pd.read_csv(out/'paired_block_bootstrap_summary.csv'); b.require(np.allclose(ci.loc[ci.metric.str.startswith('delta'),'estimate'],0,atol=1e-12),'Rank invariance failed'); b.require(bootstrap(va.provisional_target.to_numpy(),q,q,va.block_id,20)[1][:,4:].max()==0,'Paired equality failed')
        try: run(va,p,np.ones(len(q)),model,'B',out,20,2)
        except ValueError: pass
        else: raise AssertionError('Corrupt selected prediction accepted')
    print('Synthetic paired bootstrap, grouped permutation, threshold diagnostics, CSV readback and corruption rejection: PASS')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=b.ROOT); ap.add_argument('--jobs',type=int,default=4); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args(); b.require(a.jobs>=1,'Invalid jobs')
    if a.self_test: self_test(); return
    tr,va,h=b.load(a.root); out=a.root/b.REL/'static_robustness_v1'; stage=out.with_name(out.name+'.staging'); b.require(not out.exists() and not stage.exists(),'Output/staging exists; preserve before rerun')
    with threadpool_limits(limits=a.jobs):
        p,q,model,c,h=verify(a.root,va,tr,h); stage.mkdir(parents=True); r=run(va,p,q,model,c,stage)
    b.require(all(b.sha256(a.root/k)==v for k,v in h.items()),'Input changed during run'); result=dict(status='PASS',scope='VALIDATION_ONLY',**r,approved_training_labels=0,confirmed_absences=0,input_sha256=h); (stage/'complete.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); stage.rename(out); print(json.dumps({k:v for k,v in result.items() if k!='input_sha256'},indent=2)); print('Output:',out,'| Test reserved; selected model unchanged.')

if __name__=='__main__': main()
