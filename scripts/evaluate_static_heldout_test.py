"""Evaluate the frozen static model once on the reserved spatial test set.
No refit, model selection, threshold adjustment, or production export.
"""
import argparse, json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from threadpoolctl import threadpool_limits
import train_static_baseline_models as b
import audit_static_model_robustness as r
from freeze_static_model_threshold import regional


def metrics(y,p,t):
    y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=float)
    b.require(len(y)==len(p)>0 and set(y).issubset({0,1}) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'Invalid evaluation input')
    z=p>=t; tp=int((z&(y==1)).sum()); fp=int((z&(y==0)).sum()); tn=int((~z&(y==0)).sum()); fn=int((~z&(y==1)).sum())
    def div(a,d): return a/d if d else np.nan
    rec=div(tp,tp+fn); spec=div(tn,tn+fp); both=set(y)=={0,1}
    return dict(threshold=t,rows=len(y),positive=tp+fn,background=tn+fp,tp=tp,fp=fp,tn=tn,fn=fn,
        recall=rec,specificity=spec,precision=div(tp,tp+fp),f1=div(2*tp,2*tp+fp+fn) if both else np.nan,
        accuracy=(tp+tn)/len(y),balanced_accuracy=(rec+spec)/2,flagged_fraction=(tp+fp)/len(y),
        roc_auc=roc_auc_score(y,p) if both else np.nan,average_precision=average_precision_score(y,p) if both else np.nan,brier=brier_score_loss(y,p))


def run(te,p,t,out,n=500):
    y=te.provisional_target.to_numpy(int)
    b.require(te.sample_id.is_unique and set(y)=={0,1},'Test ID or class mismatch')
    main=metrics(y,p,t); ref=metrics(y,p,.5)
    comp=pd.DataFrame([dict(role='FROZEN_PRIMARY',**main),dict(role='DEFAULT_REFERENCE',**ref)])
    b.write(out/'test_metrics.csv',comp)
    reg=[]
    for s,g in te.groupby('state',sort=True):
        ix=g.index.to_numpy(); reg.append(dict(state=s,blocks=g.block_id.nunique(),**metrics(y[ix],p[ix],t)))
    reg=pd.DataFrame(reg)
    for k in ('rows','positive','background','tp','fp','tn','fn'):
        b.require(int(reg[k].sum())==main[k],'Regional accounting mismatch: '+k)
    b.write(out/'state_test_metrics.csv',reg)
    pred=te[['sample_id','state','district','block_id','provisional_target']].copy(); pred['score']=p; pred['screening_class']=(p>=t).astype(int)
    b.write(out/'test_predictions.csv',pred)
    # Cluster bootstrap: resample whole occupied test blocks with replacement.
    blocks,ix=np.unique(te.block_id,return_inverse=True); rng=np.random.default_rng(42); draws=[]
    b.require(len(blocks)>1 and n>=2,'Insufficient test blocks')
    for _ in range(n):
        w=np.bincount(rng.integers(0,len(blocks),len(blocks)),minlength=len(blocks))[ix]
        if w[y==0].sum()==0 or w[y==1].sum()==0: continue
        draws.append([roc_auc_score(y,p,sample_weight=w),average_precision_score(y,p,sample_weight=w),w[(y==1)&(p>=t)].sum()/w[y==1].sum(),w[(y==0)&(p<t)].sum()/w[y==0].sum()])
    b.require(len(draws)>=max(2,int(.9*n)),'Insufficient valid bootstrap draws')
    names=['roc_auc','average_precision','recall','specificity']; lo,hi=np.quantile(draws,[.025,.975],axis=0)
    ci=pd.DataFrame(dict(metric=names,estimate=[main[k] for k in names],lower_95=lo,upper_95=hi,valid_draws=len(draws),blocks=len(blocks)))
    b.write(out/'test_block_bootstrap_summary.csv',ci)
    print(comp.to_string(index=False)); print(ci.to_string(index=False)); return main,len(draws)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=b.ROOT); ap.add_argument('--jobs',type=int,default=4); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    if a.self_test: self_test(); return
    b.require(a.jobs>=1,'Invalid jobs'); root=a.root
    out=root/b.REL/'static_heldout_test_v1'; stage=out.with_name(out.name+'.staging')
    b.require(not out.exists() and not stage.exists(),'Test output/staging exists; do not repeat evaluation to tune model')
    freeze=root/b.REL/'static_threshold_freeze_v1'; fm=b.json_read(freeze/'complete.json'); dec=b.json_read(freeze/'decision_threshold.json')
    b.require(fm['status']=='PASS' and fm['scope']=='VALIDATION_ONLY_FROZEN' and fm['threshold']==.35 and fm['test_predictions_generated']==0 and not fm['model_refitted'],'Invalid freeze marker')
    b.require(fm['decision_sha256']==b.sha256(freeze/'decision_threshold.json') and dec['status']=='FROZEN' and dec['threshold']==.35 and dec['experiment']=='B' and dec['training_variant']=='AUGMENTED' and dec['training_rows']==59303 and dec['test_rows_reserved']==12351,'Frozen decision mismatch')
    h=fm['input_sha256']; b.require(all(b.sha256(root/k)==v for k,v in h.items()),'Frozen input fingerprint mismatch')
    b.require(b.sha256(root/dec['model_path'])==dec['model_sha256'] and b.sha256(root/dec['schema_path'])==dec['schema_sha256'],'Frozen artifact mismatch')
    prior=root/b.REL/'static_augmentation_v1'
    b.require(root/dec['model_path']==prior/'selected_model.joblib' and root/dec['schema_path']==prior/'selected_model_schema.json','Unexpected frozen model path')
    tr,va,hh=b.load(root)
    with threadpool_limits(limits=a.jobs):
        _,q,model,c,verified=r.verify(root,va,tr,hh)
    b.require(all(h.get(k)==v for k,v in verified.items()),'Verified inputs differ from freeze')
    vv=metrics(va.provisional_target,q,dec['threshold'])
    b.require(all(np.isclose(vv[k],v,atol=1e-12,rtol=0) for k,v in dec['validation_metrics'].items()),'Frozen validation metrics mismatch')
    b.require(np.isclose(vv['roc_auc'],dec['validation_roc_auc'],atol=1e-12) and np.isclose(vv['average_precision'],dec['validation_average_precision'],atol=1e-12),'Frozen ranking metrics mismatch')
    split=root/b.REL/'static_spatial_split_v1'; raw=b.load_csv(root/b.REL/'static_feature_extraction_batch_v1'/'baseline_features.csv'); man=b.load_csv(split/'split_manifest.csv'); ids=b.load_csv(split/'test_ids.csv'); sel=b.load_csv(prior/'selected_training_ids.csv')
    te=raw[raw.sample_id.isin(ids.sample_id)].copy(); mm=man[man.split_status.eq('TEST')].copy()
    b.require(len(te)==12351 and te.sample_id.is_unique and set(te.sample_id)==set(ids.sample_id)==set(mm.sample_id) and set(te.sample_id).isdisjoint(set(sel.sample_id)|set(va.sample_id)),'Test membership mismatch')
    cols=['sample_id','state','district','sample_kind','provisional_target','source','qa_record_id','background_id','row','col','epsg','lithology']
    check=te[cols].merge(mm[cols],on='sample_id',suffixes=('_raw','_manifest'),validate='one_to_one')
    b.require(all(check[k+'_raw'].eq(check[k+'_manifest']).all() for k in cols[1:]),'Test metadata mismatch')
    te=te.merge(mm[['sample_id','block_id']],on='sample_id',validate='one_to_one').sort_values('sample_id').reset_index(drop=True)
    for k in b.FEATURES+['provisional_target']: te[k]=pd.to_numeric(te[k],errors='raise')
    b.require(np.isfinite(te[b.FEATURES].to_numpy(float)).all() and te.provisional_target.eq(te.sample_kind.ne(b.BG).astype(int)).all() and int(te.provisional_target.sum())==5837 and te.block_id.nunique()==168,'Test feature/class/block mismatch')
    b.require(te.lithology.isin(range(1,14)).all() and te.landcover.isin([10,20,30,40,50,60,90,95,100]).all() and te.aspect.ge(0).all() and te.aspect.lt(360).all(),'Invalid test categories or aspect')
    b.require(set(te.block_id).isdisjoint(set(tr.block_id)|set(va.block_id)),'Test block leakage')
    h={**h,**{str((freeze/k).relative_to(root)):b.sha256(freeze/k) for k in ['complete.json','decision_threshold.json']}}
    stage.mkdir(parents=True)
    with threadpool_limits(limits=a.jobs):
        p=model.predict_proba(b.design(te,c))[:,1]; result,n=run(te,p,dec['threshold'],stage)
    b.require(all(b.sha256(root/k)==v for k,v in h.items()),'Input changed during evaluation')
    marker=dict(status='PASS',scope='FROZEN_HELDOUT_EVALUATION',test_rows=len(te),test_blocks=te.block_id.nunique(),threshold=dec['threshold'],test_metrics=result,bootstrap_valid=n,model_refitted=False,threshold_changed=False,approved_training_labels=0,confirmed_absences=0,input_sha256=h,output_sha256={k.name:b.sha256(k) for k in stage.glob('*.csv')})
    (stage/'complete.json').write_text(json.dumps(marker,indent=2,allow_nan=False),encoding='utf-8'); stage.rename(out)
    print(json.dumps({k:v for k,v in marker.items() if k!='input_sha256'},indent=2)); print('Output:',out,'| Frozen model unchanged; no threshold adjustment.')


def self_test():
    te=pd.DataFrame(dict(sample_id=[str(i) for i in range(8)],state=['UK']*6+['AS']*2,district='demo',block_id=['a','a','b','b','c','c','d','d'],provisional_target=[1,0,1,0,1,0,0,0]))
    p=np.array([.8,.2,.4,.6,.3,.1,.7,.2]); m=metrics(te.provisional_target,p,.35)
    assert (m['tp'],m['fp'],m['tn'],m['fn'])==(2,2,3,1)
    with TemporaryDirectory() as tmp:
        run(te,p,.35,Path(tmp),100); reg=pd.read_csv(Path(tmp)/'state_test_metrics.csv'); assert np.isnan(reg.loc[reg.state.eq('AS'),'roc_auc']).all()
    try: metrics([0,1],[.4,np.nan],.35)
    except ValueError: pass
    else: raise AssertionError('Nonfinite scores accepted')
    print('Synthetic frozen-threshold metrics, single-class regional reporting, block bootstrap and CSV readback: PASS')

if __name__=='__main__': main()
