"""Train initial static susceptibility models against frozen spatial validation.
No test predictions, no refit on validation, no confirmed absence claims.
Run from project scripts directory, with previous audit scripts alongside.
"""
import argparse
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import numpy as np
import pandas as pd
import sklearn
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
    balanced_accuracy_score, precision_score, recall_score, f1_score, brier_score_loss,
    confusion_matrix)
from audit_static_ml_dataset import ROOT, REL, FEATURES, CAT, BASE, BG, EXTRA, require, load_csv, write
from create_static_spatial_split import sha256

SEED=42
FOLDS=('TRAIN','VALIDATION','TEST')
SENS='SENSITIVITY_TRAIN_ELIGIBLE'
COUNTS={'TRAIN':(55270,27979),'VALIDATION':(11744,5607),'TEST':(12351,5837),SENS:(4033,4033)}
# Fixed experiment definitions, before validation scores are observed.
ALL=[k for k in FEATURES if k!='aspect']+['aspect_sin','aspect_cos']
CONFIGS={'A':ALL,'B':[k for k in ALL if k not in ('upa','spi')]}
CONFIGS['C']=[k for k in CONFIGS['B'] if k not in ('tri','plan_curvature')]
CONFIGS['D']=[k for k in CONFIGS['B'] if k!='landcover']


def json_read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def load(root):
    p=root/REL/'static_feature_extraction_batch_v1'; s=root/REL/'static_spatial_split_v1'
    m=json_read(s/'complete.json'); e=json_read(p/'complete.json')
    require(m['status']=='PASS' and m['baseline_rows']==83768 and m['overlap25_rows']==6133 and m['retained_baseline_rows']==79365 and m['baseline_buffer_excluded']==4377 and m['baseline_review_rows']==26 and m['sensitivity_train_eligible']==4033 and m['minimum_cross_fold_great_circle_m']==2000 and not m['model_trained'],'Split marker mismatch')
    require(e['status']=='PASS' and e['scope']=='ALL_DISTRICTS' and e['pilot_value_crosscheck']=='PASS','Feature extraction incomplete')
    fn=['baseline_features.csv','overlap25_features.csv']
    paths=[p/n for n in fn]+[s/n for n in ['complete.json','split_manifest.csv','block_assignments.csv','train_ids.csv','validation_ids.csv','test_ids.csv','sensitivity_train_ids.csv','split_counts.csv','cross_split_distance_audit.csv']]
    hashes={str(x.relative_to(root)):sha256(x) for x in paths}
    require({n:sha256(p/n) for n in fn}==m['input_sha256'],'Feature input SHA-256 differs from frozen split')
    man=load_csv(s/'split_manifest.csv'); require(len(man)==89901 and man.sample_id.is_unique and man.sample_id.ne('').all(),'Manifest count or ID mismatch')
    require(man.approved_training_label.str.lower().eq('false').all(),'Unexpected approved label')
    ids={}
    for fold,name in zip((*FOLDS,SENS),['train_ids.csv','validation_ids.csv','test_ids.csv','sensitivity_train_ids.csv']):
        t=load_csv(s/name); require(list(t)==['sample_id'] and t.sample_id.is_unique,'ID list invalid: '+fold)
        g=man[man.split_status.eq(fold)]
        require(set(t.sample_id)==set(g.sample_id) and len(g)==COUNTS[fold][0],'ID membership mismatch: '+fold)
        require(pd.to_numeric(g.provisional_target).sum()==COUNTS[fold][1],'Class count mismatch: '+fold)
        require(g.initial_block_fold.eq('TRAIN' if fold==SENS else fold).all(),'Block assignment mismatch')
        require(not pd.to_numeric(g.lithology).isin([14,15]).any(),'Review geology leaked')
        require(g.sample_kind.eq(EXTRA).all() if fold==SENS else g.sample_kind.isin([BASE,BG]).all(),'Sample kind mismatch')
        ids[fold]=set(t.sample_id)
    require(sum(map(len,ids.values()))==len(set.union(*ids.values())),'Overlapping fold IDs')
    g=man[man.split_status.isin(FOLDS)]
    require(g.groupby('block_id').split_status.nunique().le(1).all(),'Block leakage')
    blocks=load_csv(s/'block_assignments.csv'); require(blocks.block_id.is_unique,'Duplicate block assignment')
    require(g.block_id.map(blocks.set_index('block_id').initial_block_fold).eq(g.split_status).all(),'Frozen block mismatch')
    audit=pd.read_csv(s/'cross_split_distance_audit.csv')
    pairs={('TRAIN','VALIDATION'),('TRAIN','TEST'),('VALIDATION','TEST'),(SENS,'VALIDATION'),(SENS,'TEST')}
    require(len(audit)==5 and set(zip(audit.query_fold,audit.reference_fold))==pairs and audit.under_buffer.eq(0).all() and audit.minimum_m.ge(2000).all(),'Cross-fold audit mismatch')
    # Load only baseline predictors used in development. Test IDs/targets and
    # spatial metadata are checked above, but no test predictor is scored or fitted.
    raw=load_csv(p/fn[0]); require(len(raw)==83768 and raw.sample_id.is_unique and set(raw.sample_id)==set(man.loc[man.sample_kind.ne(EXTRA),'sample_id']),'Baseline source mismatch')
    raw=raw[raw.sample_id.isin(ids['TRAIN']|ids['VALIDATION'])].copy()
    cols=['sample_id','state','district','sample_kind','provisional_target','source','qa_record_id','background_id','row','col','epsg','lithology']
    chk=raw[cols].merge(man[cols+['split_status','block_id']],on='sample_id',suffixes=('_raw','_manifest'),validate='one_to_one')
    for k in cols[1:]:
        require(chk[k+'_raw'].eq(chk[k+'_manifest']).all(),f'Manifest value mismatch: {k}')
    raw=raw.merge(man[['sample_id','split_status','block_id']],on='sample_id',validate='one_to_one')
    for k in FEATURES+['provisional_target']: raw[k]=pd.to_numeric(raw[k],errors='raise')
    require(np.isfinite(raw[FEATURES].to_numpy(dtype=float)).all(),'Invalid development predictors')
    require(raw.provisional_target.eq(raw.sample_kind.ne(BG).astype(int)).all(),'Target mismatch')
    require(raw.lithology.isin(range(1,14)).all() and raw.landcover.isin([10,20,30,40,50,60,90,95,100]).all(),'Invalid category')
    require(raw.aspect.ge(0).all() and raw.aspect.lt(360).all(),'Aspect range')
    tr=raw[raw.split_status.eq('TRAIN')].sort_values('sample_id').reset_index(drop=True)
    va=raw[raw.split_status.eq('VALIDATION')].sort_values('sample_id').reset_index(drop=True)
    for fold,f in [('TRAIN',tr),('VALIDATION',va)]: require((len(f),int(f.provisional_target.sum()))==COUNTS[fold],'Development count mismatch')
    return tr,va,hashes


def design(f,config):
    # Pure row-wise transformation; no fitted state, no location/ID metadata.
    require(config in CONFIGS,'Unknown feature configuration')
    x=f[FEATURES].copy()
    angle=np.deg2rad(x.pop('aspect').to_numpy(dtype=float))
    x['aspect_sin']=np.sin(angle); x['aspect_cos']=np.cos(angle)
    x=x[CONFIGS[config]]
    require(np.isfinite(x.to_numpy(dtype=float)).all(),'Nonfinite design matrix')
    return x


def pipeline(config,algorithm,jobs,small=False):
    cat=[k for k in CONFIGS[config] if k in CAT]; num=[k for k in CONFIGS[config] if k not in CAT]
    prep=ColumnTransformer([('numeric',StandardScaler() if algorithm=='LOGISTIC' else 'passthrough',num),('categorical',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat)],remainder='drop')
    if algorithm=='LOGISTIC': model=LogisticRegression(C=1.0,max_iter=3000,random_state=SEED)
    else: model=RandomForestClassifier(n_estimators=8 if small else 200,max_depth=18,min_samples_leaf=5,max_features='sqrt',random_state=SEED,n_jobs=jobs)
    return Pipeline([('preprocess',prep),('classifier',model)])


def metrics(y,p):
    y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=float)
    require(len(y)==len(p) and len(y)>0 and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'Invalid scores')
    pred=(p>=.5).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel(); both=len(np.unique(y))==2
    return dict(rows=len(y),positive=int(y.sum()),background=int((y==0).sum()),roc_auc=roc_auc_score(y,p) if both else np.nan,average_precision=average_precision_score(y,p) if both else np.nan,accuracy=accuracy_score(y,pred),balanced_accuracy=balanced_accuracy_score(y,pred) if both else np.nan,precision=precision_score(y,pred,zero_division=0) if both else np.nan,recall=recall_score(y,pred,zero_division=0) if both else np.nan,f1=f1_score(y,pred,zero_division=0) if both else np.nan,brier=brier_score_loss(y,p),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))


def run(tr,va,out,jobs,small=False):
    y=tr.provisional_target.astype(int); vy=va.provisional_target.astype(int)
    require(set(y)==set(vy)=={0,1} and set(tr.sample_id).isdisjoint(va.sample_id) and set(tr.block_id).isdisjoint(va.block_id),'Invalid development split')
    results=[]; scores=[]; best=None; best_key=None; best_info=None; best_p=None
    for c in CONFIGS:
        x=design(tr,c); vx=design(va,c)
        for alg in ['LOGISTIC','RANDOM_FOREST']:
            model=pipeline(c,alg,jobs,small)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always',ConvergenceWarning)
                model.fit(x,y)
            converged=not any(issubclass(z.category,ConvergenceWarning) for z in w)
            require(list(model.classes_)==[0,1],'Class order mismatch')
            p=model.predict_proba(vx)[:,1]; m=metrics(vy,p)
            n=len(model.named_steps['preprocess'].get_feature_names_out())
            row=dict(experiment=c,algorithm=alg,raw_design_columns=len(x.columns),encoded_columns=n,fit_converged=converged,**m)
            results.append(row)
            scores.append(pd.DataFrame({'sample_id':va.sample_id,'experiment':c,'algorithm':alg,'provisional_target':vy,'score':p}))
            print(f'{c} {alg} | encoded {n} | val AP {m["average_precision"]:.6f} | ROC-AUC {m["roc_auc"]:.6f} | F1 {m["f1"]:.6f} | converged {converged}',flush=True)
            # Primary criterion fixed in advance. Exact ties keep earlier run.
            key=(m['average_precision'],m['roc_auc'])
            if converged and (best_key is None or key>best_key):
                best=model; best_key=key; best_info=row.copy(); best_p=p.copy()
    require(best is not None,'No converged model')
    write(out/'validation_model_comparison.csv',pd.DataFrame(results))
    write(out/'validation_predictions.csv',pd.concat(scores,ignore_index=True))
    rows=[]
    for state,g in va.groupby('state'):
        rows.append(dict(state=state,**metrics(g.provisional_target,best_p[g.index.to_numpy()])))
    write(out/'selected_model_state_validation.csv',pd.DataFrame(rows))
    c=best_info['experiment']; alg=best_info['algorithm']
    joblib.dump(best,out/'selected_model.joblib',compress=3)
    loaded=joblib.load(out/'selected_model.joblib')
    require(np.allclose(loaded.predict_proba(design(va,c))[:,1],best_p,rtol=0,atol=1e-12),'Model readback prediction mismatch')
    schema=dict(experiment=c,algorithm=alg,raw_input_features=FEATURES,design_columns=CONFIGS[c],aspect_transform='sin/cos of degrees; use design() before pipeline prediction',categorical_columns=[k for k in CONFIGS[c] if k in CAT],encoded_feature_names=best.named_steps['preprocess'].get_feature_names_out().tolist(),positive_class=1,threshold=.5,score_meaning='provisional footprint versus sampled background classification score; not calibrated landslide probability',selection='maximum validation average precision, then ROC-AUC; exact ties first run',python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,joblib=joblib.__version__,seed=SEED)
    (out/'selected_model_schema.json').write_text(json.dumps(schema,indent=2),encoding='utf-8')
    return best_info


def self_test():
    rng=np.random.default_rng(7); n=120
    f=pd.DataFrame({k:rng.uniform(1,10,n) for k in FEATURES})
    f['aspect']=rng.uniform(0,360,n); f['lithology']=rng.integers(1,4,n); f['landcover']=10*rng.integers(1,4,n)
    f['sample_id']=['s'+str(i) for i in range(n)]; f['block_id']=['a']*80+['b']*40; f['state']='UK'; f['provisional_target']=np.arange(n)%2
    f.loc[80:,'lithology']=13 # unseen category at validation
    f.loc[0,'aspect']=0; f.loc[1,'aspect']=359.999
    require(abs(design(f,'B').aspect_cos.iloc[0]-design(f,'B').aspect_cos.iloc[1])<1e-8,'Cyclic wrap failure')
    require([len(CONFIGS[c]) for c in CONFIGS]==[19,17,15,16],'Feature configuration counts')
    tr=f.iloc[:80].reset_index(drop=True); va=f.iloc[80:].reset_index(drop=True)
    with TemporaryDirectory() as t:
        p=Path(t); result=run(tr,va,p,1,True)
        require(len(pd.read_csv(p/'validation_model_comparison.csv'))==8 and len(pd.read_csv(p/'validation_predictions.csv'))==320,'Synthetic output count')
        require((p/'selected_model.joblib').is_file(),'Missing fitted model')
    try: run(tr,tr,Path('.'),1,True)
    except ValueError: pass
    else: raise AssertionError('Overlapping IDs accepted')
    print('Synthetic cyclic encoding, unseen categories, eight fits, validation metrics, overlap rejection and model readback: PASS')


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=ROOT); ap.add_argument('--self-test',action='store_true'); ap.add_argument('--jobs',type=int,default=4); args=ap.parse_args()
    require(args.jobs>=1,'--jobs must be positive')
    if args.self_test: self_test(); return
    tr,va,hashes=load(args.root)
    out=args.root/REL/'static_baseline_training_v1'; stage=out.with_name(out.name+'.staging')
    require(not out.exists() and not stage.exists(),'Output/staging exists; preserve or rename before rerun')
    stage.mkdir(parents=True)
    best=run(tr,va,stage,args.jobs)
    require(all(sha256(args.root/k)==v for k,v in hashes.items()),'Input changed during training')
    result=dict(status='PASS',training_rows=len(tr),validation_rows=len(va),test_rows_reserved=COUNTS['TEST'][0],experiments=8,selected_experiment=best['experiment'],selected_algorithm=best['algorithm'],validation_average_precision=best['average_precision'],validation_roc_auc=best['roc_auc'],validation_f1_at_0_5=best['f1'],test_predictions_generated=0,sensitivity_rows_used=0,approved_training_labels=0,confirmed_absences=0,input_sha256=hashes)
    (stage/'complete.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); stage.rename(out)
    print(json.dumps(result,indent=2)); print('Output:',out,'| Test reserved; no test metrics or confirmed absences.')

if __name__=='__main__': main()
