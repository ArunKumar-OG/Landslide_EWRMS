"""Bounded HGB tuning on frozen training/validation only. No test scoring."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
import train_static_baseline_models as b
import train_static_gradient_boosting as g

# Prespecified search, not an exhaustive optimization.
SETTINGS={
 'T1_REGULARIZED':dict(max_iter=350,learning_rate=.04,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=3.),
 'T2_MEDIUM_LONG':dict(max_iter=400,learning_rate=.035,max_leaf_nodes=31,min_samples_leaf=25,l2_regularization=1.),
 'T3_LARGE_REGULARIZED':dict(max_iter=300,learning_rate=.04,max_leaf_nodes=63,min_samples_leaf=40,l2_regularization=3.),
 'T4_MEDIUM_SHRINKAGE':dict(max_iter=500,learning_rate=.025,max_leaf_nodes=31,min_samples_leaf=50,l2_regularization=5.),
}

def verify_incumbent(folder, va):
    tab=pd.read_csv(folder/'combined_validation_comparison.csv')
    b.require(len(tab)==16 and not tab.duplicated(['experiment','algorithm']).any(),'Invalid previous comparison')
    good=tab[tab.fit_converged==True].sort_values(['average_precision','roc_auc'],ascending=False,kind='stable')
    schema=b.json_read(folder/'selected_model_schema.json'); key=(schema['experiment'],schema['algorithm'])
    rows=good[(good.experiment==key[0])&(good.algorithm==key[1])]
    b.require(len(rows)==1,'Incumbent missing')
    row=rows.iloc[0].to_dict()
    b.require(g.rank(row)==g.rank(good.iloc[0]),'Incumbent not previous winner')
    b.require(schema['design_columns']==b.CONFIGS[key[0]],'Invalid design schema')
    model=joblib.load(folder/'selected_model.joblib')
    p=pd.read_csv(folder/'selected_validation_predictions.csv',dtype={'sample_id':str}).set_index('sample_id')
    b.require(p.index.is_unique and set(p.index)==set(va.sample_id),'Invalid previous validation IDs')
    p=p.loc[va.sample_id]
    b.require(np.array_equal(p.provisional_target,va.provisional_target),'Previous target mismatch')
    scores=model.predict_proba(b.design(va,key[0]))[:,1]
    b.require(list(model.classes_)==[0,1] and np.allclose(scores,p.score,rtol=0,atol=1e-12),'Incumbent prediction mismatch')
    m=b.metrics(va.provisional_target,scores)
    b.require(all(np.isclose(float(row[k]),float(v),rtol=0,atol=1e-10,equal_nan=True) for k,v in m.items()),'Incumbent metric mismatch')
    return tab,row,model,schema,scores

def run(tr,va,prior,out,jobs,synthetic=False):
    b.require(set(tr.provisional_target)==set(va.provisional_target)=={0,1} and set(tr.sample_id).isdisjoint(va.sample_id) and set(tr.block_id).isdisjoint(va.block_id),'Invalid development split')
    with threadpool_limits(limits=jobs):
        old,wrow,wmodel,wschema,wp=verify_incumbent(prior,va)
        results=[]; predictions=[]
        for c in ('B','C'):
            x=b.design(tr,c); vx=b.design(va,c)
            for name,params in SETTINGS.items():
                model=g.build(c,'HGB_MEDIUM',synthetic)
                params=dict(params)
                if synthetic: params['max_iter']=8
                model.named_steps['classifier'].set_params(**params)
                model.fit(x,tr.provisional_target)
                b.require(list(model.classes_)==[0,1],'Invalid model classes')
                p=model.predict_proba(vx)[:,1]
                m=b.metrics(va.provisional_target,p)
                row=dict(experiment=c,algorithm=name,raw_design_columns=len(x.columns),encoded_columns=len(model.named_steps['preprocess'].get_feature_names_out()),fit_converged=True,**m)
                results.append(row)
                predictions.append(pd.DataFrame(dict(sample_id=va.sample_id,experiment=c,algorithm=name,provisional_target=va.provisional_target,score=p)))
                print(f'{c} {name} | AP {m["average_precision"]:.6f} | ROC-AUC {m["roc_auc"]:.6f} | F1 {m["f1"]:.6f}',flush=True)
                # Strict improvement only; exact tie retains incumbent.
                if g.rank(row)>g.rank(wrow):
                    wrow,wmodel,wp=row,model,p.copy()
                    wschema=dict(wschema,experiment=c,algorithm=name,design_columns=b.CONFIGS[c],categorical_columns=[k for k in b.CONFIGS[c] if k in b.CAT],encoded_feature_names=model.named_steps['preprocess'].get_feature_names_out().tolist(),hyperparameters=model.named_steps['classifier'].get_params())
        tuned=pd.DataFrame(results)
        b.write(out/'tuning_validation_comparison.csv',tuned)
        b.write(out/'tuning_validation_predictions.csv',pd.concat(predictions,ignore_index=True))
        combined=pd.concat([old,tuned.assign(stage='BOUNDED_TUNING')],ignore_index=True).sort_values(['average_precision','roc_auc'],ascending=False,kind='stable')
        b.write(out/'combined_validation_comparison.csv',combined)
        wschema=dict(wschema,selection_stage='BOUNDED_TUNING_VALIDATION',selection='maximum validation AP then ROC-AUC; exact ties retain earlier winner')
        joblib.dump(wmodel,out/'selected_model.joblib',compress=3)
        restored=joblib.load(out/'selected_model.joblib')
        b.require(np.allclose(restored.predict_proba(b.design(va,wrow['experiment']))[:,1],wp,rtol=0,atol=1e-12),'Model readback mismatch')
        (out/'selected_model_schema.json').write_text(json.dumps(wschema,indent=2),encoding='utf-8')
        b.write(out/'selected_validation_predictions.csv',pd.DataFrame(dict(sample_id=va.sample_id,provisional_target=va.provisional_target,score=wp)))
        b.write(out/'selected_model_state_validation.csv',pd.DataFrame([dict(state=s,**b.metrics(z.provisional_target,wp[z.index.to_numpy()])) for s,z in va.groupby('state')]))
        return wrow

def self_test():
    rng=np.random.default_rng(31); n=180
    f=pd.DataFrame({k:rng.uniform(1,10,n) for k in b.FEATURES})
    f['aspect']=rng.uniform(0,360,n); f['lithology']=rng.integers(1,4,n); f['landcover']=10*rng.integers(1,4,n)
    f['sample_id']=['s'+str(i) for i in range(n)]; f['block_id']=['a']*120+['b']*60; f['state']='UK'; f['provisional_target']=np.arange(n)%2
    tr=f.iloc[:120].reset_index(drop=True); va=f.iloc[120:].reset_index(drop=True)
    with TemporaryDirectory() as t:
        base=Path(t)/'base'; prior=Path(t)/'prior'; out=Path(t)/'out'
        for p in (base,prior,out): p.mkdir()
        with threadpool_limits(limits=1):
            b.run(tr,va,base,1,True); _,old=g.run(tr,va,base,prior,1,True)
            new=run(tr,va,prior,out,1,True)
        b.require(g.rank(new)>=g.rank(old),'Incumbent lost')
        b.require(len(pd.read_csv(out/'combined_validation_comparison.csv'))==24,'Comparison count')
        bad=pd.read_csv(prior/'selected_validation_predictions.csv'); bad.loc[0,'score']=2; bad.to_csv(prior/'selected_validation_predictions.csv',index=False)
        try: verify_incumbent(prior,va)
        except ValueError: pass
        else: raise AssertionError('Corrupt predictions accepted')
    print('Synthetic eight tuning fits, incumbent protection, corruption rejection and readback: PASS')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=b.ROOT); ap.add_argument('--jobs',type=int,default=4); ap.add_argument('--self-test',action='store_true'); args=ap.parse_args()
    b.require(args.jobs>=1,'Jobs must be positive')
    if args.self_test: self_test(); return
    tr,va,hashes=b.load(args.root)
    prior=args.root/b.REL/'static_gradient_training_v1'; mark=b.json_read(prior/'complete.json')
    b.require(mark['status']=='PASS' and mark['training_rows']==len(tr) and mark['validation_rows']==len(va) and mark['combined_experiments']==16 and mark['test_predictions_generated']==0 and mark['sensitivity_rows_used']==0,'Prior marker mismatch')
    inherited=mark['input_sha256']
    b.require(all(inherited.get(k)==v for k,v in hashes.items()) and all(b.sha256(args.root/k)==v for k,v in inherited.items()),'Frozen input fingerprint mismatch')
    files=['complete.json','combined_validation_comparison.csv','selected_model.joblib','selected_model_schema.json','selected_validation_predictions.csv']
    all_hashes={**inherited,**{str((prior/k).relative_to(args.root)):b.sha256(prior/k) for k in files}}
    out=args.root/b.REL/'static_tuning_v1'; stage=out.with_name(out.name+'.staging')
    b.require(not out.exists() and not stage.exists(),'Output/staging exists; preserve or rename before rerun')
    stage.mkdir(parents=True)
    winner=run(tr,va,prior,stage,args.jobs)
    b.require(all(b.sha256(args.root/k)==v for k,v in all_hashes.items()),'Input changed during tuning')
    result=dict(status='PASS',training_rows=len(tr),validation_rows=len(va),test_rows_reserved=b.COUNTS['TEST'][0],tuning_experiments=8,combined_experiments=24,selected_experiment=winner['experiment'],selected_algorithm=winner['algorithm'],validation_average_precision=winner['average_precision'],validation_roc_auc=winner['roc_auc'],validation_f1_at_0_5=winner['f1'],test_predictions_generated=0,sensitivity_rows_used=0,approved_training_labels=0,confirmed_absences=0,input_sha256=all_hashes)
    (stage/'complete.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); stage.rename(out)
    print(json.dumps(result,indent=2)); print('Output:',out,'| Test reserved; previous outputs unchanged.')

if __name__=='__main__': main()
