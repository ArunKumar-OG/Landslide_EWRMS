"""Final bounded algorithm comparison: XGBoost and MLP; no test scoring."""
import argparse, json, warnings
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning
import train_static_baseline_models as b
import train_static_gradient_boosting as g
import tune_static_gradient_boosting as t
from xgboost import XGBClassifier, __version__ as xgb_version


def verify_prior(folder, va):
    tab=pd.read_csv(folder/'combined_validation_comparison.csv')
    keys={(c,a) for c in b.CONFIGS for a in ('LOGISTIC','RANDOM_FOREST','HGB_SMALL','HGB_MEDIUM')} | {(c,a) for c in ('B','C') for a in t.SETTINGS}
    b.require(len(tab)==24 and set(zip(tab.experiment,tab.algorithm))==keys,'Previous comparison invalid')
    good=tab[tab.fit_converged==True].sort_values(['average_precision','roc_auc'],ascending=False,kind='stable')
    schema=b.json_read(folder/'selected_model_schema.json'); c=schema['experiment']; a=schema['algorithm']
    rows=good[(good.experiment==c)&(good.algorithm==a)]
    b.require(len(rows)==1 and g.rank(rows.iloc[0])==g.rank(good.iloc[0]),'Invalid incumbent selection')
    row=rows.iloc[0].to_dict()
    b.require(schema['design_columns']==b.CONFIGS[c],'Incumbent schema mismatch')
    model=joblib.load(folder/'selected_model.joblib')
    p=pd.read_csv(folder/'selected_validation_predictions.csv',dtype={'sample_id':str}).set_index('sample_id')
    b.require(p.index.is_unique and set(p.index)==set(va.sample_id),'Incumbent IDs invalid')
    p=p.loc[va.sample_id]
    b.require(np.array_equal(p.provisional_target,va.provisional_target),'Incumbent target mismatch')
    score=model.predict_proba(b.design(va,c))[:,1]
    b.require(list(model.classes_)==[0,1] and np.allclose(score,p.score,rtol=0,atol=1e-12),'Incumbent prediction mismatch')
    m=b.metrics(va.provisional_target,score)
    b.require(all(np.isclose(float(row[k]),float(v),rtol=0,atol=1e-10,equal_nan=True) for k,v in m.items()),'Incumbent metric mismatch')
    return tab,row,model,schema,score


def build(c, alg, jobs, synthetic=False):
    cats=[k for k in b.CONFIGS[c] if k in b.CAT]
    nums=[k for k in b.CONFIGS[c] if k not in b.CAT]
    prep=ColumnTransformer([('numeric',StandardScaler() if alg=='MLP' else 'passthrough',nums),('categorical',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cats)],remainder='drop')
    if alg=='XGBOOST':
        clf=XGBClassifier(n_estimators=8 if synthetic else 400,max_depth=5,learning_rate=.04,min_child_weight=10,subsample=.85,colsample_bytree=.85,reg_lambda=3.,objective='binary:logistic',eval_metric='logloss',tree_method='hist',device='cpu',n_jobs=jobs,random_state=b.SEED)
    elif alg=='MLP':
        clf=MLPClassifier(hidden_layer_sizes=(64,32),activation='relu',solver='adam',alpha=.01,batch_size=256,learning_rate_init=.001,max_iter=30 if synthetic else 250,early_stopping=False,tol=.01 if synthetic else .0001,n_iter_no_change=5 if synthetic else 15,random_state=b.SEED)
    else: raise ValueError('Unknown algorithm')
    return Pipeline([('preprocess',prep),('classifier',clf)])


def run(tr, va, prior, out, jobs, synthetic=False):
    b.require(set(tr.provisional_target)==set(va.provisional_target)=={0,1} and set(tr.sample_id).isdisjoint(va.sample_id) and set(tr.block_id).isdisjoint(va.block_id),'Invalid development split')
    with threadpool_limits(limits=jobs):
        old,wrow,wmodel,wschema,wp=verify_prior(prior,va)
        results=[]; preds=[]; extra=[]
        for c in ('B','C'):
            x=b.design(tr,c); vx=b.design(va,c)
            for alg in ('XGBOOST','MLP'):
                model=build(c,alg,jobs,synthetic)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always',ConvergenceWarning)
                    model.fit(x,tr.provisional_target)
                converged=not any(issubclass(z.category,ConvergenceWarning) for z in caught)
                b.require(list(model.classes_)==[0,1],'Model classes invalid')
                p=model.predict_proba(vx)[:,1].astype(float); m=b.metrics(va.provisional_target,p)
                names=model.named_steps['preprocess'].get_feature_names_out().tolist()
                row=dict(experiment=c,algorithm=alg,raw_design_columns=len(x.columns),encoded_columns=len(names),fit_converged=converged,**m)
                results.append(row)
                preds.append(pd.DataFrame(dict(sample_id=va.sample_id,experiment=c,algorithm=alg,provisional_target=va.provisional_target,score=p)))
                extra.append(dict(experiment=c,algorithm=alg,fit_converged=converged,warning_messages=' | '.join(str(z.message) for z in caught),iterations=getattr(model.named_steps['classifier'],'n_iter_',None)))
                print(f'{c} {alg} | AP {m["average_precision"]:.6f} | ROC-AUC {m["roc_auc"]:.6f} | F1 {m["f1"]:.6f} | converged {converged}',flush=True)
                if converged and g.rank(row)>g.rank(wrow):
                    wrow,wmodel,wp=row,model,p.copy()
                    # Preserve existing raw/design schema; replace estimator-specific details.
                    params=model.named_steps['classifier'].get_params()
                    # XGBoost uses NaN as its missing-value sentinel; keep JSON portable.
                    params={k:('NaN' if isinstance(v,(float,np.floating)) and np.isnan(v) else v) for k,v in params.items()}
                    wschema=dict(wschema,experiment=c,algorithm=alg,design_columns=b.CONFIGS[c],categorical_columns=[k for k in b.CONFIGS[c] if k in b.CAT],encoded_feature_names=names,hyperparameters=params)
                    if alg=='XGBOOST': wschema['xgboost']=xgb_version
                    else: wschema.pop('xgboost',None)
        tab=pd.DataFrame(results)
        combined=pd.concat([old,tab.assign(stage='ADDITIONAL_ALGORITHMS')],ignore_index=True).sort_values(['average_precision','roc_auc'],ascending=False,kind='stable')
        b.require(len(combined)==28 and not combined.duplicated(['experiment','algorithm']).any(),'Combined accounting invalid')
        b.write(out/'additional_validation_comparison.csv',tab)
        b.write(out/'additional_validation_predictions.csv',pd.concat(preds,ignore_index=True))
        b.write(out/'additional_fit_audit.csv',pd.DataFrame(extra))
        b.write(out/'combined_validation_comparison.csv',combined)
        wschema=dict(wschema,selection_stage='ADDITIONAL_ALGORITHMS_VALIDATION',selection='maximum validation AP then ROC-AUC among converged models; exact ties retain incumbent')
        joblib.dump(wmodel,out/'selected_model.joblib',compress=3)
        restored=joblib.load(out/'selected_model.joblib')
        b.require(np.allclose(restored.predict_proba(b.design(va,wrow['experiment']))[:,1],wp,rtol=0,atol=1e-12),'Model readback mismatch')
        (out/'selected_model_schema.json').write_text(json.dumps(wschema,indent=2),encoding='utf-8')
        b.write(out/'selected_validation_predictions.csv',pd.DataFrame(dict(sample_id=va.sample_id,provisional_target=va.provisional_target,score=wp)))
        b.write(out/'selected_model_state_validation.csv',pd.DataFrame([dict(state=s,**b.metrics(z.provisional_target,wp[z.index.to_numpy()])) for s,z in va.groupby('state')]))
    return wrow, int(tab.fit_converged.sum())


def self_test():
    rng=np.random.default_rng(50); n=180
    f=pd.DataFrame({k:rng.uniform(1,10,n) for k in b.FEATURES})
    f['aspect']=rng.uniform(0,360,n); f['lithology']=rng.integers(1,4,n); f['landcover']=10*rng.integers(1,4,n)
    f['sample_id']=['s'+str(i) for i in range(n)]; f['block_id']=['a']*120+['b']*60; f['state']='UK'; f['provisional_target']=np.arange(n)%2
    f.loc[120:,'lithology']=13
    tr=f.iloc[:120].reset_index(drop=True); va=f.iloc[120:].reset_index(drop=True)
    with TemporaryDirectory() as tmp:
        base,grad,prior,out=[Path(tmp)/k for k in ('base','grad','prior','out')]
        for p in (base,grad,prior,out): p.mkdir()
        with threadpool_limits(limits=1):
            b.run(tr,va,base,1,True); g.run(tr,va,base,grad,1,True); old=t.run(tr,va,grad,prior,1,True)
            new,_=run(tr,va,prior,out,1,True)
        b.require(g.rank(new)>=g.rank(old),'Incumbent lost')
        for alg in ('XGBOOST','MLP'):
            with threadpool_limits(limits=1), warnings.catch_warnings():
                warnings.simplefilter('ignore',ConvergenceWarning)
                model=build('B',alg,1,True).fit(b.design(tr,'B'),tr.provisional_target)
                scores=model.predict_proba(b.design(va,'B'))[:,1].astype(float)
                path=out/(alg+'.joblib'); joblib.dump(model,path)
                saved=joblib.load(path).predict_proba(b.design(va,'B'))[:,1]
                b.write(out/(alg+'.csv'),pd.DataFrame({'score':scores}))
                b.require(np.allclose(scores,saved,rtol=0,atol=1e-12) and np.allclose(scores,pd.read_csv(out/(alg+'.csv')).score,rtol=0,atol=1e-12),'Additional candidate serialization mismatch')
        b.require(len(pd.read_csv(out/'combined_validation_comparison.csv'))==28 and len(pd.read_csv(out/'additional_validation_predictions.csv'))==4*len(va),'Synthetic output accounting')
        bad=pd.read_csv(prior/'selected_validation_predictions.csv'); bad.loc[0,'score']=2; bad.to_csv(prior/'selected_validation_predictions.csv',index=False)
        try: verify_prior(prior,va)
        except ValueError: pass
        else: raise AssertionError('Corrupt predictions accepted')
    print('Synthetic four additional fits, unseen categories, incumbent protection, corruption rejection and model readback: PASS')


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=b.ROOT); ap.add_argument('--jobs',type=int,default=4); ap.add_argument('--self-test',action='store_true'); args=ap.parse_args()
    b.require(args.jobs>=1,'Jobs must be positive')
    if args.self_test: self_test(); return
    tr,va,hashes=b.load(args.root)
    prior=args.root/b.REL/'static_tuning_v1'; mark=b.json_read(prior/'complete.json')
    b.require(mark['status']=='PASS' and mark['training_rows']==len(tr) and mark['validation_rows']==len(va) and mark['combined_experiments']==24 and mark['test_predictions_generated']==0 and mark['sensitivity_rows_used']==0,'Prior marker mismatch')
    inherited=mark['input_sha256']
    b.require(all(inherited.get(k)==v for k,v in hashes.items()) and all(b.sha256(args.root/k)==v for k,v in inherited.items()),'Frozen input fingerprint mismatch')
    files=['complete.json','combined_validation_comparison.csv','selected_model.joblib','selected_model_schema.json','selected_validation_predictions.csv']
    all_hashes={**inherited,**{str((prior/k).relative_to(args.root)):b.sha256(prior/k) for k in files}}
    out=args.root/b.REL/'static_additional_training_v1'; stage=out.with_name(out.name+'.staging')
    b.require(not out.exists() and not stage.exists(),'Output/staging exists; preserve or rename before rerun')
    stage.mkdir(parents=True)
    winner,converged=run(tr,va,prior,stage,args.jobs)
    b.require(all(b.sha256(args.root/k)==v for k,v in all_hashes.items()),'Input changed during additional training')
    result=dict(status='PASS',training_rows=len(tr),validation_rows=len(va),test_rows_reserved=b.COUNTS['TEST'][0],additional_experiments=4,additional_converged=converged,combined_experiments=28,selected_experiment=winner['experiment'],selected_algorithm=winner['algorithm'],validation_average_precision=winner['average_precision'],validation_roc_auc=winner['roc_auc'],validation_f1_at_0_5=winner['f1'],test_predictions_generated=0,sensitivity_rows_used=0,approved_training_labels=0,confirmed_absences=0,xgboost_version=xgb_version,input_sha256=all_hashes)
    (stage/'complete.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); stage.rename(out)
    print(json.dumps(result,indent=2)); print('Output:',out,'| Test reserved; previous outputs unchanged.')

if __name__=='__main__': main()
