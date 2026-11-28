"""Freeze the selected static model and validation-only screening threshold.
No test predictions, refitting, or operational warning threshold selection.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import train_static_baseline_models as b
import audit_static_model_robustness as r

MIN_RECALL = 0.90
ROBUST_FILES = ['complete.json', 'validation_threshold_diagnostics.csv',
                'paired_block_bootstrap_summary.csv', 'permutation_feature_importance.csv']


def choose(y, p, reported):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    b.require(len(y) == len(p) and set(y) == {0, 1} and np.isfinite(p).all()
              and ((p >= 0) & (p <= 1)).all(), 'Invalid validation input')
    tab = r.threshold_table(y, p)
    b.require(list(reported.columns) == list(tab.columns) and reported.shape == tab.shape
              and np.allclose(reported.to_numpy(float), tab.to_numpy(float), atol=1e-12, rtol=0),
              'Threshold report differs from recomputed predictions')
    eligible = tab[tab.recall.ge(MIN_RECALL)]
    b.require(not eligible.empty, 'No tested threshold meets recall requirement')
    # Highest specificity; highest threshold if specificity is tied.
    row = eligible.sort_values(['specificity', 'threshold'], ascending=False).iloc[0]
    return float(row.threshold), tab


def regional(va, p, t):
    rows = []
    for state, g in va.groupby('state', sort=True):
        y = g.provisional_target.to_numpy(int); pred = p[g.index.to_numpy()] >= t
        tp, fp, tn, fn = [int(z.sum()) for z in (pred & (y==1), pred & (y==0), ~pred & (y==0), ~pred & (y==1))]
        def div(a, d): return a/d if d else np.nan
        rows.append(dict(state=state, rows=len(y), blocks=g.block_id.nunique(), positive=tp+fn,
                         background=tn+fp, tp=tp, fp=fp, tn=tn, fn=fn,
                         recall=div(tp,tp+fn), specificity=div(tn,tn+fp), precision=div(tp,tp+fp),
                         flagged_fraction=div(tp+fp,len(y))))
    return pd.DataFrame(rows)


def freeze(va, q, report, out):
    y = va.provisional_target.to_numpy(int)
    t, tab = choose(y, q, report)
    comp = tab[tab.threshold.isin([t, .5])].copy()
    comp.insert(0, 'role', ['SELECTED' if v==t else 'DEFAULT_REFERENCE' for v in comp.threshold])
    b.write(out/'threshold_comparison.csv', comp)
    reg = regional(va, q, t)
    b.require(int(reg.rows.sum())==len(va), 'Regional accounting mismatch')
    selected = tab.loc[tab.threshold.eq(t)].iloc[0]
    for k in ['tp','fp','tn','fn']:
        b.require(int(reg[k].sum())==int(selected[k]), 'Regional confusion mismatch')
    b.write(out/'state_validation_at_threshold.csv', reg)
    metrics = {k: int(v) if k in ('tp','fp','tn','fn') else float(v) for k,v in selected.items()}
    print(comp.to_string(index=False), flush=True)
    return t, metrics


def self_test():
    y=np.array([1]*10+[0]*10)
    q=np.array([.8]*9+[.1]+[.15]*5+[.6]*5)
    tab=r.threshold_table(y,q)
    va=pd.DataFrame({'provisional_target':y,'state':['UK']*10+['HP']*10,'block_id':['a']*10+['b']*10})
    with TemporaryDirectory() as tmp:
        t,m=freeze(va,q,tab,Path(tmp)); b.require(t==.8 and m['recall']==.9 and m['specificity']==1,'Threshold choice mismatch')
        corrupt=tab.copy(); corrupt.loc[0,'tp']+=1
        try: choose(y,q,corrupt)
        except ValueError: pass
        else: raise AssertionError('Corrupt report accepted')
        zero=np.zeros_like(q)
        try: choose(y,zero,r.threshold_table(y,zero))
        except ValueError: pass
        else: raise AssertionError('Infeasible recall accepted')
    print('Synthetic threshold choice, tie-break, single-class regional support, CSV readback and corruption rejection: PASS')


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=b.ROOT); ap.add_argument('--jobs',type=int,default=4); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    if a.self_test: self_test(); return
    b.require(a.jobs>=1,'Invalid jobs')
    root=a.root; tr,va,h=b.load(root)
    robust=root/b.REL/'static_robustness_v1'; prior=root/b.REL/'static_augmentation_v1'
    mark=b.json_read(robust/'complete.json')
    b.require(mark['status']=='PASS' and mark['scope']=='VALIDATION_ONLY' and mark['validation_rows']==11744 and mark['validation_blocks']==167 and mark['bootstrap_valid']==500 and mark['permutation_groups']==16 and mark['thresholds_examined']==19 and not mark['threshold_selected'] and mark['test_predictions_generated']==0 and not mark['model_refitted'],'Unexpected robustness marker')
    out=root/b.REL/'static_threshold_freeze_v1'; stage=out.with_name(out.name+'.staging')
    b.require(not out.exists() and not stage.exists(),'Output/staging already exists; preserve existing freeze')
    with threadpool_limits(limits=a.jobs):
        p,q,model,c,h=r.verify(root,va,tr,h)
    b.require(mark['input_sha256']==h,'Robustness input fingerprint mismatch')
    h.update({str((robust/k).relative_to(root)):b.sha256(robust/k) for k in ROBUST_FILES})
    report=pd.read_csv(robust/'validation_threshold_diagnostics.csv')
    ci=pd.read_csv(robust/'paired_block_bootstrap_summary.csv').set_index('metric')
    a0=r.stats(va.provisional_target,p); a1=r.stats(va.provisional_target,q)
    b.require(ci.index.is_unique and set(ci.index)=={'baseline_ap','baseline_auc','augmented_ap','augmented_auc','delta_ap','delta_auc'},'Bootstrap report metric mismatch')
    b.require(np.allclose(ci.loc[['baseline_ap','baseline_auc','augmented_ap','augmented_auc','delta_ap','delta_auc'],'estimate'],np.r_[a0,a1,a1-a0],atol=1e-12,rtol=0) and ci.valid_draws.eq(500).all() and ci.blocks.eq(167).all(),'Bootstrap report mismatch')
    stage.mkdir(parents=True)
    t,metrics=freeze(va,q,report,stage)
    b.require(t==.35,'Threshold differs from reviewed 0.35; investigate before test evaluation')
    decision=dict(status='FROZEN',threshold=t,minimum_validation_recall=MIN_RECALL,
                  selection_rule='maximum specificity among the 19 tested thresholds meeting recall >= 0.90; highest threshold breaks ties',
                  scope='STATIC_SUSCEPTIBILITY_SCREENING_ONLY',score_meaning='relative mapped footprint versus sampled background score, not calibrated event probability',
                  experiment=c,algorithm='T3_LARGE_REGULARIZED',training_variant='AUGMENTED',training_rows=59303,
                  model_path=str((prior/'selected_model.joblib').relative_to(root)),model_sha256=b.sha256(prior/'selected_model.joblib'),
                  schema_path=str((prior/'selected_model_schema.json').relative_to(root)),schema_sha256=b.sha256(prior/'selected_model_schema.json'),
                  validation_metrics=metrics,validation_average_precision=float(a1[0]),validation_roc_auc=float(a1[1]),
                  test_rows_reserved=12351,test_predictions_generated=0,model_refitted=False,approved_training_labels=0,confirmed_absences=0)
    (stage/'decision_threshold.json').write_text(json.dumps(decision,indent=2),encoding='utf-8')
    b.require(all(b.sha256(root/k)==v for k,v in h.items()),'Input changed during freeze')
    result=dict(status='PASS',scope='VALIDATION_ONLY_FROZEN',threshold=t,selected_training_rows=59303,validation_rows=len(va),test_rows_reserved=12351,test_predictions_generated=0,model_refitted=False,approved_training_labels=0,confirmed_absences=0,decision_sha256=b.sha256(stage/'decision_threshold.json'),input_sha256=h)
    (stage/'complete.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); stage.rename(out)
    print(json.dumps({k:v for k,v in result.items() if k!='input_sha256'},indent=2)); print('Output:',out,'| Model and threshold frozen; no test predictions.')

if __name__=='__main__': main()
