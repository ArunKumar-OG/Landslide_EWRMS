"""One fixed small-footprint training augmentation experiment. No test predictions."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import train_static_baseline_models as b

PRIOR_FILES=['complete.json','combined_validation_comparison.csv','selected_model.joblib','selected_model_schema.json','selected_validation_predictions.csv']

def load_extra(root):
    p=root/b.REL/'static_feature_extraction_batch_v1'; s=root/b.REL/'static_spatial_split_v1'
    raw=b.load_csv(p/'overlap25_features.csv'); man=b.load_csv(s/'split_manifest.csv'); ids=b.load_csv(s/'sensitivity_train_ids.csv')
    b.require(len(raw)==6133 and raw.sample_id.is_unique and set(raw.sample_id)==set(man.loc[man.sample_kind.eq(b.EXTRA),'sample_id']),'Overlap source mismatch')
    b.require(len(ids)==4033 and ids.sample_id.is_unique and list(ids)==['sample_id'],'Sensitivity ID list mismatch')
    eligible=man[man.split_status.eq(b.SENS)].copy()
    b.require(set(eligible.sample_id)==set(ids.sample_id) and eligible.initial_block_fold.eq('TRAIN').all(),'Sensitivity membership mismatch')
    b.require(pd.to_numeric(eligible.nearest_protected_m,errors='raise').ge(2000).all(),'Sensitivity holdout separation mismatch')
    blocks=b.load_csv(s/'block_assignments.csv').set_index('block_id')
    b.require(eligible.block_id.map(blocks.initial_block_fold).eq('TRAIN').all(),'Sensitivity not in train blocks')
    raw=raw[raw.sample_id.isin(ids.sample_id)].copy()
    cols=['state','district','sample_kind','provisional_target','source','qa_record_id','background_id','row','col','epsg','lithology','longitude','latitude','approved_training_label']
    chk=raw[['sample_id']+cols].merge(eligible[['sample_id']+cols],on='sample_id',validate='one_to_one',suffixes=('_raw','_manifest'))
    for k in cols:
        if k in ('longitude','latitude'):
            b.require(np.allclose(pd.to_numeric(chk[k+'_raw']),pd.to_numeric(chk[k+'_manifest']),atol=1e-10,rtol=0),f'Manifest mismatch {k}')
        else: b.require(chk[k+'_raw'].eq(chk[k+'_manifest']).all(),f'Manifest mismatch {k}')
    raw=raw.merge(eligible[['sample_id','block_id','split_status']],on='sample_id',validate='one_to_one')
    for k in b.FEATURES+['provisional_target']: raw[k]=pd.to_numeric(raw[k],errors='raise')
    b.require(len(raw)==4033 and raw.sample_kind.eq(b.EXTRA).all() and raw.provisional_target.eq(1).all() and raw.approved_training_label.str.lower().eq('false').all(),'Sensitivity labels mismatch')
    b.require(pd.to_numeric(raw.overlap_fraction,errors='raise').between(.25,1).all(),'Overlap threshold invalid')
    b.require(np.isfinite(raw[b.FEATURES].to_numpy(float)).all() and raw.lithology.isin(range(1,14)).all() and raw.landcover.isin([10,20,30,40,50,60,90,95,100]).all() and raw.aspect.ge(0).all() and raw.aspect.lt(360).all(),'Sensitivity features invalid')
    return raw.sort_values('sample_id').reset_index(drop=True)

def verify_incumbent(prior,va,expected=28):
    tab=pd.read_csv(prior/'combined_validation_comparison.csv')
    b.require(len(tab)==expected and not tab.duplicated(['experiment','algorithm']).any(),'Comparison invalid')
    good=tab[tab.fit_converged.eq(True)].sort_values(['average_precision','roc_auc'],ascending=False,kind='stable')
    schema=b.json_read(prior/'selected_model_schema.json'); c=schema['experiment']; a=schema['algorithm']
    row=good[(good.experiment==c)&(good.algorithm==a)]
    b.require(len(row)==1 and tuple(row.iloc[0][['average_precision','roc_auc']])==tuple(good.iloc[0][['average_precision','roc_auc']]),'Incumbent is not winner')
    b.require(c=='B' and a=='T3_LARGE_REGULARIZED' and schema['design_columns']==b.CONFIGS[c],'Unexpected incumbent schema')
    model=joblib.load(prior/'selected_model.joblib')
    b.require(isinstance(model.named_steps['classifier'],HistGradientBoostingClassifier) and list(model.classes_)==[0,1],'Unexpected incumbent estimator')
    scores=model.predict_proba(b.design(va,c))[:,1]
    pred=pd.read_csv(prior/'selected_validation_predictions.csv',dtype={'sample_id':str}).set_index('sample_id')
    b.require(pred.index.is_unique and set(pred.index)==set(va.sample_id),'Prior validation IDs mismatch')
    pred=pred.loc[va.sample_id]
    b.require(np.array_equal(pred.provisional_target,va.provisional_target) and np.allclose(scores,pred.score,atol=1e-12,rtol=0),'Prior predictions mismatch')
    m=b.metrics(va.provisional_target,scores)
    b.require(all(np.isclose(float(row.iloc[0][k]),float(v),rtol=0,atol=1e-10,equal_nan=True) for k,v in m.items()),'Prior metric mismatch')
    return model,schema,scores

def run(tr,va,extra,prior,out,jobs,expected=28):
    sets=[set(f.sample_id) for f in (tr,va,extra)]
    b.require(all(len(s)==len(f) for s,f in zip(sets,(tr,va,extra))) and sum(map(len,sets))==len(set.union(*sets)),'Duplicate or overlapping IDs')
    b.require(set(tr.provisional_target)==set(va.provisional_target)=={0,1} and set(extra.provisional_target)=={1},'Invalid targets')
    b.require(set(tr.block_id).union(extra.block_id).isdisjoint(va.block_id),'Validation block leakage')
    aug=pd.concat([tr,extra],ignore_index=True).sort_values('sample_id').reset_index(drop=True)
    with threadpool_limits(limits=jobs):
        old,schema,p=verify_incumbent(prior,va,expected)
        c=schema['experiment']; model=clone(old)
        # Same estimator configuration, same preprocessing; fit on augmented training only.
        model.fit(b.design(aug,c),aug.provisional_target)
        q=model.predict_proba(b.design(va,c))[:,1]
        m0=b.metrics(va.provisional_target,p); m1=b.metrics(va.provisional_target,q)
        names=['BASELINE','AUGMENTED']; mets=[m0,m1]; scores=[p,q]; models=[old,model]
        ix=int((m1['average_precision'],m1['roc_auc'])>(m0['average_precision'],m0['roc_auc']))
        comp=pd.DataFrame([dict(training_variant=n,training_rows=len(f),training_positive=int(f.provisional_target.sum()),training_background=int((f.provisional_target==0).sum()),**m) for n,f,m in zip(names,[tr,aug],mets)])
        b.write(out/'augmentation_validation_comparison.csv',comp)
        b.write(out/'validation_predictions.csv',pd.DataFrame(dict(sample_id=va.sample_id,provisional_target=va.provisional_target,baseline_score=p,augmented_score=q)))
        b.write(out/'state_validation_comparison.csv',pd.DataFrame([dict(state=s,training_variant=n,**b.metrics(z.provisional_target,sc[z.index.to_numpy()])) for s,z in va.groupby('state') for n,sc in zip(names,scores)]))
        b.write(out/'selected_validation_predictions.csv',pd.DataFrame(dict(sample_id=va.sample_id,provisional_target=va.provisional_target,score=scores[ix])))
        b.write(out/'selected_training_ids.csv',(aug if ix else tr)[['sample_id']])
        winner=models[ix]; joblib.dump(winner,out/'selected_model.joblib',compress=3)
        b.require(np.allclose(joblib.load(out/'selected_model.joblib').predict_proba(b.design(va,c))[:,1],scores[ix],atol=1e-12,rtol=0),'Serialization mismatch')
        schema=dict(schema,training_variant=names[ix],selection_stage='FOOTPRINT_AUGMENTATION_VALIDATION',selection='maximum validation AP then ROC-AUC; exact tie retains baseline',encoded_feature_names=winner.named_steps['preprocess'].get_feature_names_out().tolist())
        (out/'selected_model_schema.json').write_text(json.dumps(schema,indent=2),encoding='utf-8')
    print(comp.to_string(index=False),flush=True)
    return dict(selected_training_variant=names[ix],selected_experiment=c,selected_algorithm=schema['algorithm'],validation_average_precision=mets[ix]['average_precision'],validation_roc_auc=mets[ix]['roc_auc'],validation_f1_at_0_5=mets[ix]['f1'],augmentation_ap_delta=m1['average_precision']-m0['average_precision'],augmentation_auc_delta=m1['roc_auc']-m0['roc_auc'],sensitivity_rows_used=len(extra) if ix else 0,selected_training_rows=len(aug) if ix else len(tr))

def self_test():
    import train_static_gradient_boosting as g
    rng=np.random.default_rng(33); n=180
    f=pd.DataFrame({k:rng.uniform(1,10,n) for k in b.FEATURES}); f['aspect']=rng.uniform(0,360,n); f['lithology']=rng.integers(1,4,n); f['landcover']=10*rng.integers(1,4,n)
    f['sample_id']=['s'+str(i) for i in range(n)]; f['block_id']=['a']*100+['b']*60+['a']*20; f['state']='UK'; f['provisional_target']=np.arange(n)%2; f.loc[160:,'provisional_target']=1
    tr=f.iloc[:100].reset_index(drop=True); va=f.iloc[100:160].reset_index(drop=True); ex=f.iloc[160:].reset_index(drop=True)
    with TemporaryDirectory() as tmp,threadpool_limits(limits=1):
        prior=Path(tmp)/'prior'; out=Path(tmp)/'out'; prior.mkdir(); out.mkdir()
        m=g.build('B','HGB_MEDIUM',True).fit(b.design(tr,'B'),tr.provisional_target); sc=m.predict_proba(b.design(va,'B'))[:,1]
        joblib.dump(m,prior/'selected_model.joblib'); (prior/'selected_model_schema.json').write_text(json.dumps(dict(experiment='B',algorithm='T3_LARGE_REGULARIZED',design_columns=b.CONFIGS['B'])))
        b.write(prior/'combined_validation_comparison.csv',pd.DataFrame([dict(experiment='B',algorithm='T3_LARGE_REGULARIZED',fit_converged=True,**b.metrics(va.provisional_target,sc))]))
        b.write(prior/'selected_validation_predictions.csv',pd.DataFrame(dict(sample_id=va.sample_id,provisional_target=va.provisional_target,score=sc)))
        res=run(tr,va,ex,prior,out,1,1)
        b.require(res['validation_average_precision']>=b.metrics(va.provisional_target,sc)['average_precision'],'Incumbent protection failed')
        b.require(len(pd.read_csv(out/'selected_training_ids.csv'))==res['selected_training_rows'],'Training IDs mismatch')
        for bad in (ex.assign(block_id='b'),ex.assign(sample_id=tr.sample_id.iloc[0])):
            try: run(tr,va,bad,prior,out,1,1)
            except ValueError: pass
            else: raise AssertionError('Leakage accepted')
        bad=pd.read_csv(prior/'selected_validation_predictions.csv'); bad.loc[0,'score']=2; bad.to_csv(prior/'selected_validation_predictions.csv',index=False)
        try: verify_incumbent(prior,va,1)
        except ValueError: pass
        else: raise AssertionError('Corrupt score accepted')
    print('Synthetic augmentation, incumbent protection, leakage rejection, corruption rejection and serialization: PASS')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=b.ROOT); ap.add_argument('--jobs',type=int,default=4); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    b.require(a.jobs>=1,'Jobs must be positive')
    if a.self_test: self_test(); return
    tr,va,h=b.load(a.root); prior=a.root/b.REL/'static_additional_training_v1'; mark=b.json_read(prior/'complete.json')
    b.require(mark['status']=='PASS' and mark['combined_experiments']==28 and mark['test_predictions_generated']==0 and mark['sensitivity_rows_used']==0 and mark['training_rows']==len(tr) and mark['validation_rows']==len(va),'Prior marker mismatch')
    inherited=mark['input_sha256']; b.require(all(inherited.get(k)==v for k,v in h.items()) and all(b.sha256(a.root/k)==v for k,v in inherited.items()),'Frozen input fingerprint mismatch')
    hashes={**inherited,**{str((prior/k).relative_to(a.root)):b.sha256(prior/k) for k in PRIOR_FILES}}
    ex=load_extra(a.root); out=a.root/b.REL/'static_augmentation_v1'; stage=out.with_name(out.name+'.staging')
    b.require(not out.exists() and not stage.exists(),'Output/staging exists; preserve before rerun'); stage.mkdir(parents=True)
    res=run(tr,va,ex,prior,stage,a.jobs)
    b.require(all(b.sha256(a.root/k)==v for k,v in hashes.items()),'Input changed during run')
    result=dict(status='PASS',baseline_training_rows=len(tr),augmented_training_rows=len(tr)+len(ex),augmentation_candidates=len(ex),validation_rows=len(va),test_rows_reserved=b.COUNTS['TEST'][0],test_predictions_generated=0,approved_training_labels=0,confirmed_absences=0,input_sha256=hashes,**res)
    (stage/'complete.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); stage.rename(out); print(json.dumps(result,indent=2)); print('Output:',out,'| Test reserved; original files unchanged.')

if __name__=='__main__': main()
