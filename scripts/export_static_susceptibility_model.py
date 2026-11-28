"""Export exact evaluated static model; no refitting or threshold selection.
Run alongside earlier scripts. Writes models/static atomically, never overwrites.
"""
import argparse
import hashlib
import json
import platform
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import train_static_baseline_models as b
from evaluate_static_heldout_test import metrics

# Standalone deployment module: no dependency on training scripts.
HELPER = '''"""Raw-feature inference for the frozen research susceptibility model.
Only load trusted local joblib artifacts. Scores are not event probabilities.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import joblib
import sklearn

class StaticSusceptibility:
    def __init__(self, directory=None):
        folder = Path(directory) if directory is not None else Path(__file__).resolve().parent
        self.schema = json.loads((folder / "model_schema.json").read_text(encoding="utf-8"))
        if sklearn.__version__ != self.schema["runtime_versions"]["scikit-learn"]:
            raise RuntimeError("Use the recorded scikit-learn version")
        model_path = folder / "susceptibility_model.joblib"
        if hashlib.sha256(model_path.read_bytes()).hexdigest() != self.schema["model_sha256"]:
            raise ValueError("Model checksum mismatch")
        self.model = joblib.load(model_path)
        self.threshold = float(self.schema["threshold"])
        self.raw_features = self.schema["required_raw_features"]
        if list(self.model.classes_) != [0, 1] or self.threshold != 0.35:
            raise ValueError("Unexpected model classes or threshold")
        if list(self.model.feature_names_in_) != self.schema["design_columns"]:
            raise ValueError("Unexpected model input schema")

    def predict(self, frame):
        """Return score, frozen screening class, unseen-category diagnostic.
        Invalid or missing feature rows must be masked upstream, not filled.
        """
        if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique or frame.empty:
            raise ValueError("Expected nonempty DataFrame with unique columns")
        missing = set(self.raw_features) - set(frame.columns)
        if missing:
            raise ValueError("Missing raw features: " + str(sorted(missing)))
        x = frame[self.raw_features].apply(pd.to_numeric, errors="raise")
        if not np.isfinite(x.to_numpy(dtype=float)).all():
            raise ValueError("Nonfinite predictors")
        if not (x.aspect.ge(0) & x.aspect.lt(360)).all():
            raise ValueError("Aspect must be in [0, 360) degrees")
        if not x.lithology.isin(range(1,14)).all() or not x.landcover.isin([10,20,30,40,50,60,90,95,100]).all():
            raise ValueError("Invalid or excluded geology/land-cover code")
        if not x.slope.between(0,90).all() or not x.hydro_slope.between(0,90).all():
            raise ValueError("Invalid slope")
        if not (x[["log_upa","log_spi","distance_upa_5km2"]] >= 0).all().all():
            raise ValueError("Invalid negative hydrological predictor")
        unseen = np.zeros(len(x), dtype=bool)
        for name, values in self.schema["training_categories"].items():
            unseen |= ~x[name].isin(values).to_numpy()
        angle = np.deg2rad(x.pop("aspect").to_numpy(dtype=float))
        x["aspect_sin"] = np.sin(angle)
        x["aspect_cos"] = np.cos(angle)
        scores = self.model.predict_proba(x[self.schema["design_columns"]])[:,1]
        if not np.isfinite(scores).all() or not ((scores>=0)&(scores<=1)).all():
            raise ValueError("Invalid model output")
        return pd.DataFrame({"susceptibility_score":scores,
            "screening_class":(scores>=self.threshold).astype("uint8"),
            "unseen_category":unseen}, index=frame.index)
'''

README = '''# Static landslide susceptibility model — research version 1

The joblib artifact is an exact byte-for-byte copy of the fitted, held-out-evaluated pipeline. It expects the transformed design columns; use `predict_static.py` for raw raster features. The helper includes aspect sine/cosine conversion, feature ordering, category validation and the frozen 0.35 screening threshold. No refit or calibration was performed.

Example (from the models/static directory):

```python
import pandas as pd
from predict_static import StaticSusceptibility
model = StaticSusceptibility()
raw = pd.read_csv("your_valid_raw_features.csv")
result = model.predict(raw)
```

See model_schema.json for required inputs, training categories, exact software versions and feature order. The helper rejects invalid rows; mask them upstream as NoData and do not classify them as safe. An unseen_category flag identifies a permitted category absent from training, which the fitted encoder handles as unknown. This is not a complete out-of-distribution check. Do not use metadata, coordinates or targets as features. Use the same raster sources, units and processing as training.

The model distinguishes mapped slide-footprint candidates from sampled background, not confirmed absences or independently verified initiation points. Scores are relative susceptibility, not calibrated event probabilities. The threshold is a research screening rule, not a warning or evacuation trigger. Geographic coverage is incomplete; there is no test evidence for five state/UT groups, and Assam has only background test samples. 2021 land cover may reflect past failures. Respect original dataset licenses, including noncommercial MERIT Hydro and UGLC terms. Not an operational safety system.

The evaluation and feature-importance reports preserve the original test and validation results. Feature importance is predictive, not causal. Load only trusted model files; joblib deserialization can execute code.
'''

def save_json(p,obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')

def verify_hashes(root, entries):
    b.require(bool(entries),'Missing fingerprint ledger')
    for key, value in entries.items():
        p=root/key
        b.require(p.is_file() and b.sha256(p)==value,'Fingerprint mismatch: '+str(p))

def schema_for(model, original, digest):
    c=original['experiment']; b.require(c=='B' and original['design_columns']==b.CONFIGS[c],'Design schema mismatch')
    b.require(list(model.feature_names_in_)==b.CONFIGS[c] and list(model.classes_)==[0,1],'Model schema mismatch')
    enc=model.named_steps['preprocess'].named_transformers_['categorical']
    cats={k:v.tolist() for k,v in zip(original['categorical_columns'],enc.categories_)}
    required=[k for k in b.FEATURES if k not in ('upa','spi')]
    b.require(len(required)==16 and len(cats)==2,'Raw/category schema mismatch')
    return dict(original,required_raw_features=required,raw_input_features=required,
        threshold=.35,threshold_meaning='score >= threshold: research screening flag',
        aspect_transform='predict_static.py converts degrees to sine/cosine before pipeline prediction',
        model_sha256=digest,training_categories=cats,
        runtime_versions={'python':platform.python_version(),'scikit-learn':sklearn.__version__,
                          'numpy':np.__version__,'pandas':pd.__version__,'joblib':joblib.__version__})

def make_package(stage,model_path,original,raw,expected_scores):
    shutil.copy2(model_path,stage/'susceptibility_model.joblib')
    digest=b.sha256(model_path)
    b.require(b.sha256(stage/'susceptibility_model.joblib')==digest,'Copied model mismatch')
    model=joblib.load(stage/'susceptibility_model.joblib')
    schema=schema_for(model,original,digest)
    save_json(stage/'model_schema.json',schema)
    (stage/'predict_static.py').write_text(HELPER,encoding='utf-8')
    (stage/'README.md').write_text(README,encoding='utf-8')
    (stage/'requirements-inference.txt').write_text('\n'.join(f'{k}=={v}' for k,v in schema['runtime_versions'].items() if k!='python')+'\n',encoding='utf-8')
    # Exercise the actual exported helper without introducing a training-script dependency.
    ns={'__file__':str(stage/'predict_static.py')}; exec(compile((stage/'predict_static.py').read_text(encoding='utf-8'),ns['__file__'],'exec'),ns)
    runtime=ns['StaticSusceptibility'](stage)
    result=runtime.predict(raw[schema['required_raw_features']])
    b.require(np.allclose(result.susceptibility_score,expected_scores,atol=1e-12,rtol=0),'Exported score mismatch')
    b.require(np.array_equal(result.screening_class,np.asarray(expected_scores)>=.35),'Exported screening class mismatch')
    return schema,result,runtime

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=b.ROOT); ap.add_argument('--jobs',type=int,default=4); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    if a.self_test: self_test(); return
    root=a.root.resolve(); b.require(a.jobs>=1,'Invalid jobs')
    rel=root/b.REL; held=rel/'static_heldout_test_v1'; freeze=rel/'static_threshold_freeze_v1'; aug=rel/'static_augmentation_v1'; robust=rel/'static_robustness_v1'
    out=root/'models'/'static'; stage=out.with_name('static.staging')
    b.require(not out.exists() and not stage.exists(),'models/static or staging exists; preserve existing version, do not overwrite')
    em=b.json_read(held/'complete.json'); fm=b.json_read(freeze/'complete.json'); dec=b.json_read(freeze/'decision_threshold.json'); am=b.json_read(aug/'complete.json')
    b.require(em['status']=='PASS' and em['scope']=='FROZEN_HELDOUT_EVALUATION' and em['test_rows']==12351 and em['test_blocks']==168 and em['threshold']==.35 and em['bootstrap_valid']==500 and not em['model_refitted'] and not em['threshold_changed'],'Invalid held-out marker')
    b.require(fm['status']=='PASS' and fm['decision_sha256']==b.sha256(freeze/'decision_threshold.json') and dec['status']=='FROZEN' and dec['threshold']==.35 and dec['training_rows']==59303 and dec['experiment']=='B' and dec['algorithm']=='T3_LARGE_REGULARIZED' and dec['training_variant']=='AUGMENTED','Invalid frozen decision')
    b.require(am['selected_training_variant']=='AUGMENTED' and am['selected_training_rows']==59303 and am['sensitivity_rows_used']==4033,'Augmentation marker mismatch')
    b.require(all(em['input_sha256'].get(k)==v for k,v in fm['input_sha256'].items()),'Evaluation/freeze ledger mismatch')
    verify_hashes(root,em['input_sha256']); verify_hashes(held,em['output_sha256'])
    model_path=root/dec['model_path']; schema_path=root/dec['schema_path']
    b.require(model_path==aug/'selected_model.joblib' and schema_path==aug/'selected_model_schema.json','Unexpected model paths')
    b.require(b.sha256(model_path)==dec['model_sha256'] and b.sha256(schema_path)==dec['schema_sha256'],'Frozen artifact mismatch')
    original=b.json_read(schema_path)
    b.require(original['algorithm']==dec['algorithm'] and original['training_variant']=='AUGMENTED' and original['sklearn']==sklearn.__version__,'Model schema/version mismatch')
    model=joblib.load(model_path); clf=model.named_steps['classifier']
    b.require(isinstance(clf,HistGradientBoostingClassifier) and clf.max_iter==300 and clf.max_leaf_nodes==63 and clf.learning_rate==.04 and clf.min_samples_leaf==40 and clf.l2_regularization==3 and len(original['encoded_feature_names'])==32,'Unexpected fitted model')
    # Replay existing held-out predictions only for export equivalence, not selection.
    pred=pd.read_csv(held/'test_predictions.csv',dtype={'sample_id':str}).set_index('sample_id')
    ids=b.load_csv(rel/'static_spatial_split_v1'/'test_ids.csv'); raw=b.load_csv(rel/'static_feature_extraction_batch_v1'/'baseline_features.csv').set_index('sample_id')
    b.require(pred.index.is_unique and raw.index.is_unique and ids.sample_id.is_unique and len(pred)==12351 and set(pred.index)==set(ids.sample_id),'Test IDs mismatch')
    raw=raw.loc[pred.index].copy()
    b.require(np.array_equal(raw.provisional_target.astype(int),pred.provisional_target) and np.array_equal(pred.screening_class,pred.score.ge(.35).astype(int)),'Stored test labels/classes mismatch')
    actual=metrics(pred.provisional_target,pred.score,.35)
    b.require(all(np.isclose(v,em['test_metrics'][k],atol=1e-12,rtol=0) for k,v in actual.items()),'Test metric mismatch')
    # Preserve exact audit evidence without exporting test-location data.
    copies={ 'original_model_schema.json':schema_path,'decision_threshold.json':freeze/'decision_threshold.json',
        'heldout_evaluation_record.json':held/'complete.json','test_metrics.csv':held/'test_metrics.csv',
        'state_test_metrics.csv':held/'state_test_metrics.csv','test_block_bootstrap_summary.csv':held/'test_block_bootstrap_summary.csv',
        'feature_importance.csv':robust/'permutation_feature_importance.csv','state_validation_at_threshold.csv':freeze/'state_validation_at_threshold.csv',
        'algorithm_comparison.csv':rel/'static_additional_training_v1'/'combined_validation_comparison.csv',
        'augmentation_comparison.csv':aug/'augmentation_validation_comparison.csv' }
    checks={str(p.relative_to(root)):b.sha256(p) for p in copies.values()}
    stage.mkdir(parents=True)
    with threadpool_limits(limits=a.jobs):
        schema,result,_=make_package(stage,model_path,original,raw,pred.score.to_numpy())
    for name,p in copies.items():
        shutil.copy2(p,stage/name); b.require(b.sha256(stage/name)==checks[str(p.relative_to(root))],'Evidence copy mismatch')
    save_json(stage/'evaluation_metrics.json',dict(scope=em['scope'],test_metrics=em['test_metrics'],bootstrap_valid=500,test_blocks=168,threshold=.35))
    save_json(stage/'model_metadata.json',dict(version='static_v1',status='RESEARCH_MODEL_NOT_OPERATIONAL_WARNING',algorithm=dec['algorithm'],experiment='B',training_variant='AUGMENTED',training_rows=59303,validation_rows=11744,test_rows=12351,threshold=.35,model_refitted=False,model_sha256=dec['model_sha256'],decision_sha256=fm['decision_sha256'],test_replay_rows=len(result),test_replay_max_abs_error=float(np.max(np.abs(result.susceptibility_score.to_numpy()-pred.score.to_numpy()))),unseen_category_test_rows=int(result.unseen_category.sum()),approved_training_labels=0,confirmed_absences=0))
    verify_hashes(root,em['input_sha256']); verify_hashes(held,em['output_sha256']); verify_hashes(root,checks)
    marker=dict(status='PASS',scope='STATIC_RESEARCH_EXPORT',model_refitted=False,threshold_changed=False,threshold=.35,model_sha256=dec['model_sha256'],test_replay_rows=len(result),max_score_error=float(np.max(np.abs(result.susceptibility_score.to_numpy()-pred.score.to_numpy()))),class_mismatches=0,output_sha256={p.name:b.sha256(p) for p in stage.iterdir() if p.is_file()})
    save_json(stage/'complete.json',marker); stage.rename(out)
    print(json.dumps(marker,indent=2)); print('Output:',out,'| Exact evaluated model exported; no refit or threshold change.')

def self_test():
    from train_static_gradient_boosting import build
    rng=np.random.default_rng(42); n=160
    f=pd.DataFrame({k:rng.uniform(1,10,n) for k in b.FEATURES}); f['aspect']=rng.uniform(0,360,n); f['lithology']=rng.integers(1,4,n); f['landcover']=10*rng.integers(1,4,n)
    y=(f.slope>5).astype(int)
    with TemporaryDirectory() as tmp,threadpool_limits(limits=1):
        root=Path(tmp); stage=root/'export'; stage.mkdir(); model=build('B','HGB_MEDIUM',True).fit(b.design(f.iloc[:120],'B'),y.iloc[:120]); source=root/'source.joblib'; joblib.dump(model,source)
        schema=dict(experiment='B',algorithm='T3_LARGE_REGULARIZED',design_columns=b.CONFIGS['B'],categorical_columns=b.CAT)
        scores=model.predict_proba(b.design(f.iloc[120:],'B'))[:,1]
        _,result,runtime=make_package(stage,source,schema,f.iloc[120:],scores)
        b.require(b.sha256(source)==b.sha256(stage/'susceptibility_model.joblib') and len(result)==40,'Synthetic copy mismatch')
        for bad in [f.iloc[120:].assign(aspect=360),f.iloc[120:].assign(lithology=14),f.iloc[120:].assign(landcover=80),f.iloc[120:].assign(slope=np.nan),f.iloc[120:].drop(columns='tri')]:
            try: runtime.predict(bad)
            except ValueError: pass
            else: raise AssertionError('Invalid raw input accepted')
        b.require(runtime.predict(f.iloc[120:].assign(lithology=13)).unseen_category.all(),'Unknown category diagnostic failed')
        with (stage/'susceptibility_model.joblib').open('ab') as fh: fh.write(b'corrupt')
        try: verify_hashes(stage,{'susceptibility_model.joblib':b.sha256(source)})
        except ValueError: pass
        else: raise AssertionError('Corruption accepted')
    print('Synthetic exact model copy, standalone raw inference, score/class equivalence, invalid inputs, unseen categories and checksum rejection: PASS')

if __name__=='__main__': main()
