"""Freeze research-only model choices, then evaluate the reserved 2025 proxy holdout.
Run from the project root. Default (--lock) produces a pre-evaluation protocol.
--evaluate-final requires that protocol and refuses to overwrite an attempted test.
No threshold retuning, 2024 refitting, label changes, model export or operational approval.
"""
import argparse
import json
import platform
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
import train_dynamic_baselines as b
import optimize_dynamic_models as o
import explain_dynamic_models as ex
import analyze_dynamic_validation_errors as err
import compare_dynamic_models as comp

UID,TARGET=b.UID,b.TARGET
BASE=Path('data/processed/dynamic')
EXFILES=['explanation_score_replay.csv','explanation_block_permutation.csv','explanation_log_odds.csv','explanation_log_odds_summary.csv','priority_evidence_disposition.csv']
LOCKDIR='dynamic_final_protocol_v1'
TESTDIR='dynamic_final_evaluation_v1'
# Fixed now, before scoring any 2025 observation. Secondary results are descriptive.
CHOICES=[('PRIMARY_FORWARD_AP','gaussian_nb','compact_combined'),('SECONDARY_COMBINED_TREE','extra_trees','compact_combined'),('SECONDARY_2024_GROUP_AP','random_forest','rainfall'),('SECONDARY_RAINFALL_FALLBACK','gaussian_nb','compact_rain'),('SECONDARY_INTERPRETABLE','logistic','rainfall')]

def require(ok,msg): b.require(ok,msg)
def folder(root,flat,name): return flat or root/BASE/name

def versions(): return {'python':platform.python_version(),**{k:version(k) for k in ('numpy','pandas','scikit-learn','scipy','xgboost')}}
def code_hashes():
    # Record the local implementations used for fitting and scoring.
    modules=[b,o,ex,err,comp]
    paths=[Path(__file__)]+[Path(m.__file__) for m in modules]
    return {p.name:b.digest(p) for p in paths}

def load(root,flat):
    tr,va,short,p,misses,h=ex.load(root,flat)
    src=folder(root,flat,'dynamic_explainability_v1')
    m,mh=b.manifest(src,'explainability_complete.json','PASS_2024_PROXY_EXPLAINABILITY',EXFILES)
    require(all(m[k]==v for k,v in h.items()),'Explainability provenance mismatch')
    require(m['models_reproduced']==m['frozen_model_refits']==8 and m['test_predictions']==0 and m['test_rows_reserved']==516,'Explanation scope mismatch')
    require(not any(m[k] for k in ('thresholds_retuned','labels_changed','model_exported','selection_changed','operational_approval')),'Explanation changed frozen protocol')
    h['explainability_manifest_sha256']=mh
    rep=pd.read_csv(src/EXFILES[0]); pm=pd.read_csv(src/EXFILES[1]); loc=pd.read_csv(src/EXFILES[2]); sm=pd.read_csv(src/EXFILES[3]); disp=pd.read_csv(src/EXFILES[4])
    require(len(rep)==8 and rep.candidate.is_unique and set(rep.candidate)==set(short.candidate) and rep.reproduced.eq(True).all() and rep.decision_differences.eq(0).all() and np.isfinite(rep.max_abs_score_difference).all(),'Score replay check failed')
    require(len(pm)==17 and pm.repeats.eq(30).all() and not pm.duplicated(['candidate','block']).any(),'Permutation coverage mismatch')
    require(len(loc)==9628 and not loc.duplicated(['candidate',UID,'feature']).any(),'Contribution coverage mismatch')
    expected=short[short.model.isin(['gaussian_nb','logistic'])]
    for r in expected.itertuples(index=False):
        z=loc[loc.candidate.eq(r.candidate)]; cols=r.features.split(';')
        require(len(z)==len(va)*len(cols) and set(z[UID])==set(va.index) and set(z.feature)==set(cols) and z.groupby(UID).feature.nunique().eq(len(cols)).all(),'Contribution coverage mismatch')
        require(np.allclose(z.raw_value,[va.at[u,f] for u,f in zip(z[UID],z.feature)],atol=1e-12,rtol=1e-12),'Contribution raw value mismatch')
    g=loc.groupby(['candidate',UID]); total=g.log_odds_contribution.sum()+g.intercept_log_odds.first()
    require(len(total)==996 and np.allclose(total,g.total_log_odds.first(),atol=1e-10,rtol=1e-10),'Additive replay mismatch')
    saved=p.set_index(['candidate',UID]).score.reindex(total.index)
    require(np.allclose(expit(total),saved,atol=1e-10,rtol=1e-10),'Additive score mismatch')
    rebuilt=loc.groupby(['candidate','model','feature']).log_odds_contribution.agg(mean_abs_log_odds=lambda x:abs(x).mean(),mean_log_odds='mean').sort_index()
    require(np.allclose(rebuilt,sm.set_index(['candidate','model','feature']).sort_index()[rebuilt.columns],atol=1e-12,rtol=1e-12),'Contribution summary mismatch')
    require(len(disp)==4 and set(disp[UID])==set(misses[UID]) and disp.label_changed.eq(False).all() and disp.disposition.eq('RETAIN_ORIGINAL_PROXY_UNVERIFIED').all(),'Evidence disposition mismatch')
    vsrc=folder(root,flat,'dynamic_shortlist_validation_v1'); vm=json.loads((vsrc/'shortlist_validation_complete.json').read_text(encoding='utf-8-sig'))
    require(vm['threshold_qualified_candidates']==0 and vm['threshold_qualified_research_candidate'] is None,'Unexpected eligibility state')
    ranking=pd.read_csv(vsrc/'shortlist_validation_ranking.csv')
    require(len(ranking)==8 and ranking.candidate.is_unique and set(ranking.candidate)==set(short.candidate) and ranking.recall.lt(.8).all() and ranking.meets_research_recall_target.eq(False).all(),'Eligibility replay mismatch')
    return tr,va,short,p,ranking,h,vm

def selection(short,ranking,vm):
    chosen=[]
    for role,model,fs in CHOICES:
        z=short[short.model.eq(model)&short.feature_set.eq(fs)]
        require(len(z)==1,'Missing fixed candidate: '+role)
        row=z.iloc[0].to_dict(); row['research_role']=role
        chosen.append(row)
    c=pd.DataFrame(chosen)
    require(c.candidate.is_unique and c.iloc[0].candidate==vm['development_ap_leader'] and c.iloc[0]['rank']==1,'Primary development leader mismatch')
    require(c.iloc[2].candidate==ranking.sort_values(['average_precision','candidate'],ascending=[False,True]).iloc[0].candidate,'2024 group AP reference mismatch')
    require(c.iloc[3].candidate==short[short.feature_set.isin(['rainfall','compact_rain'])].sort_values('rank').iloc[0].candidate,'Rainfall reference mismatch')
    return c

def protocol(root,flat):
    tr,va,short,p,rank,h,vm=load(root,flat); c=selection(short,rank,vm)
    plan={'status':'PASS_FROZEN_FINAL_RESEARCH_PROTOCOL','scope':'RETROSPECTIVE_REPORTED_EVENT_PROXY_NOT_OPERATIONAL',**h,
          'primary_candidate':c.iloc[0].candidate,'secondary_candidates':c.candidate.iloc[1:].tolist(),
          'training_rows':689,'training_years':'2007-2023','validation_2024_rows':332,'test_rows_reserved':516,'test_year':2025,'test_predictions':0,
          'primary_metric':'row_level_average_precision','secondary_metrics':['equal_group_weight_AP','ROC_AUC','recall','precision','F1','background_FPR','matched_pair_concordance'],
          'thresholds_retuned':False,'threshold_qualified_candidates_2024':0,'threshold_qualified_research_candidate':None,
          'primary_selection_rule':'highest mean forward CV AP before 2024 shortlist evaluation; retain regardless of 2025 ranking',
          'secondary_selection_rule':'fixed descriptive comparators selected from frozen shortlist using development evidence only',
          'experimental_recall_target':0.8,'operational_approval':False,'labels_changed':False,'model_exported':False,
          'no_refit_on_2024':True,'no_test_based_selection':True,'versions':versions(),'code_sha256':code_hashes()}
    return tr,va,p,c,plan

def lock(root,flat):
    out=root/BASE/LOCKDIR; out.mkdir(parents=True,exist_ok=True)
    require(not (root/BASE/TESTDIR/'test_attempt_started.json').exists(),'Final evaluation already attempted; cannot relock')
    _,_,_,c,plan=protocol(root,flat)
    cp=out/'final_frozen_configurations.csv'; mp=out/'final_protocol_complete.json'
    require(not mp.exists(),'Protocol already frozen; preserve it and use --evaluate-final')
    c.to_csv(cp,index=False); plan['output_sha256']={cp.name:b.digest(cp)}
    mp.write_text(json.dumps(plan,indent=2)+'\n',encoding='utf-8')
    print(c[['research_role','model','feature_set','rank','threshold']].to_string(index=False)); print(json.dumps(plan,indent=2)); print('Output:',out)

def test_metrics(te,s,threshold,candidate,role):
    require(te.year.eq(2025).all(),'Only final test year permitted'); y=te[TARGET].to_numpy(int); pred=(s>=threshold).astype(int)
    w=o.weights(te); largest=te.dependence_group.value_counts().idxmax(); out=[]
    for subset,mask,ww in [('all',np.ones(len(te),bool),None),('equal_group_weight',np.ones(len(te),bool),w),('matched_only',te.matched_anchor.to_numpy(bool),None),('excluding_largest_group',te.dependence_group.ne(largest).to_numpy(),None)]:
        if not mask.any(): continue
        yy=y[mask]; weights=None if ww is None else ww[mask]; rb=te.evidence_class.eq('REPORT_QUEUE').to_numpy()&mask
        out.append(dict(candidate=candidate,research_role=role,subset=subset,rows=int(mask.sum()),events=int(yy.sum()),groups=te.loc[mask,'dependence_group'].nunique(),threshold=threshold,no_skill_ap=float(np.average(yy,weights=weights)),**b.metrics(yy,s[mask],pred[mask],True,weights),report_backed_rows=int(rb.sum()),report_backed_recall=float(pred[rb].mean()) if rb.any() else np.nan))
    preds=pd.DataFrame({UID:te.index,'candidate':candidate,'research_role':role,'score':s,'threshold':threshold,'predicted_proxy':pred,TARGET:y,'dependence_group':te.dependence_group.to_numpy(),'evidence_class':te.evidence_class.to_numpy()})
    groups=[]; pairs=[]
    for name,q in preds.groupby('dependence_group'):
        yy=q[TARGET].to_numpy(int); pp=q.predicted_proxy.to_numpy(int); ss=q.score.to_numpy(float)
        groups.append(dict(candidate=candidate,research_role=role,dependence_group=name,rows=len(q),events=int(yy.sum()),**b.metrics(yy,ss,pp,True)))
    indexed=preds.set_index(UID)
    for uid,anchor in te.anchor_unit_id.dropna().items():
        require(anchor in indexed.index and indexed.at[uid,TARGET]==0 and indexed.at[anchor,TARGET]==1,'Invalid test anchor')
        a=float(indexed.at[anchor,'score']); z=float(indexed.at[uid,'score'])
        pairs.append(dict(candidate=candidate,research_role=role,background_unit_id=uid,anchor_unit_id=anchor,dependence_group=indexed.at[uid,'dependence_group'],event_score=a,background_score=z,concordance=float(a>z)+.5*float(a==z)))
    return out,preds,groups,pairs

def evaluate(root,flat):
    require(flat is None,'Final test only permitted in local project directory')
    lockpath=root/BASE/LOCKDIR; m,lh=b.manifest(lockpath,'final_protocol_complete.json','PASS_FROZEN_FINAL_RESEARCH_PROTOCOL',['final_frozen_configurations.csv'])
    tr,va,p,c,plan=protocol(root,flat)
    require({k:v for k,v in m.items() if k!='output_sha256'}==plan,'Locked protocol differs from current inputs or environment')
    old=pd.read_csv(lockpath/'final_frozen_configurations.csv'); pd.testing.assert_frame_equal(old,c,check_exact=False,rtol=1e-12,atol=1e-12)
    out=root/BASE/TESTDIR; out.mkdir(parents=True,exist_ok=True); marker=out/'test_attempt_started.json'
    require(not marker.exists() and not (out/'final_evaluation_complete.json').exists(),'Test already attempted; preserve results and do not rerun for model selection')
    # Before test scoring, reproduce the locked validation scores in this environment.
    models=[]
    for r in c.itertuples(index=False):
        est,cols=ex.fitted(tr,r); score=ex.scores(est,va[cols].to_numpy(float),r.model); saved=p[p.candidate.eq(r.candidate)].set_index(UID).loc[va.index]
        require(np.allclose(score,saved.score,atol=1e-6,rtol=1e-6) and np.array_equal(score>=r.threshold,saved.predicted_proxy.to_numpy(bool)),'Frozen validation replay failed: '+r.candidate)
        models.append((r,est,cols))
    d,roles,h=o.load(root,None); require(all(plan[k]==v for k,v in h.items()),'Final input provenance mismatch')
    te=d.loc[roles.chronological_holdout.eq('test')]; require(len(te)==516 and te.year.eq(2025).all() and int(te[TARGET].sum())==172,'Final test mismatch')
    require(not set(te.index)&(set(tr.index)|set(va.index)) and not set(te.dependence_group)&(set(tr.dependence_group)|set(va.dependence_group)),'Holdout group leakage')
    # Attempt marker is written before any 2025 score is computed. Never delete it to tune/retry.
    with marker.open('x',encoding='utf-8') as f: json.dump({'status':'FINAL_TEST_ATTEMPT_STARTED','protocol_sha256':lh},f,indent=2)
    metrics=[]; preds=[]; groups=[]; pairs=[]
    for r,est,cols in models:
        s=ex.scores(est,te[cols].to_numpy(float),r.model)
        mm,pp,gg,aa=test_metrics(te,s,r.threshold,r.candidate,r.research_role); metrics.extend(mm);preds.append(pp);groups.extend(gg);pairs.extend(aa)
    # Constant training-prevalence reference; no fitted/test-tuned threshold.
    mm,pp,gg,aa=test_metrics(te,np.full(len(te),tr[TARGET].mean()),.5,'dummy_prior','REFERENCE_NO_SKILL');metrics.extend(mm);preds.append(pp);groups.extend(gg);pairs.extend(aa)
    mf=pd.DataFrame(metrics); pf=pd.concat(preds,ignore_index=True); gf=pd.DataFrame(groups); af=pd.DataFrame(pairs)
    require(len(pf)==3096 and not pf.duplicated(['candidate',UID]).any() and set(pf[UID])==set(te.index),'Test prediction coverage mismatch')
    summ=af.groupby(['candidate','research_role'],as_index=False).agg(pairs=('concordance','size'),pair_concordance=('concordance','mean'))
    gm=af.groupby(['candidate','research_role','dependence_group']).concordance.mean().groupby(level=[0,1]).mean().rename('group_mean_pair_concordance').reset_index();summ=summ.merge(gm,on=['candidate','research_role'])
    files={'final_test_metrics.csv':mf,'final_test_predictions.csv':pf,'final_test_group_metrics.csv':gf,'final_test_matched_pairs.csv':af,'final_test_pair_summary.csv':summ}
    for n,f in files.items(): f.to_csv(out/n,index=False)
    result={'status':'PASS_FINAL_2025_PROXY_EVALUATION','scope':plan['scope'],'protocol_sha256':lh,'primary_candidate':plan['primary_candidate'],'secondary_candidates':plan['secondary_candidates'],'model_fits':5,'reference_models':1,'training_rows':689,'test_rows':516,'test_groups':int(te.dependence_group.nunique()),'test_predictions':len(pf),'thresholds_retuned':False,'selection_changed':False,'labels_changed':False,'model_exported':False,'operational_approval':False,'threshold_qualified_candidates_2024':0,'output_sha256':{n:b.digest(out/n) for n in files}}
    (out/'final_evaluation_complete.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(mf[mf.subset.isin(['all','equal_group_weight'])][['research_role','subset','average_precision','recall','background_false_positive_rate']].to_string(index=False));print(json.dumps(result,indent=2));print('Output:',out)

def self_test():
    q=pd.DataFrame({UID:['a','b','c','d'],'year':[2025]*4,TARGET:[1,0,1,0],'dependence_group':['g1','g1','g2','g2'],'anchor_unit_id':[None,'a',None,'c'],'matched_anchor':[True]*4,'evidence_class':['REPORT_QUEUE','NO_REPORT_BACKGROUND','INVENTORY_ONLY','NO_REPORT_BACKGROUND']}).set_index(UID,drop=False)
    mm,p,g,a=test_metrics(q,np.array([.9,.1,.4,.4]),.5,'synthetic','PRIMARY')
    require(len(p)==4 and len(a)==2 and np.isclose(np.mean([r['concordance'] for r in a]),.75) and mm[0]['recall']==.5,'Metric/pair test failed')
    try: test_metrics(q.assign(year=2024),np.ones(4),.5,'synthetic','PRIMARY')
    except ValueError: pass
    else: raise AssertionError('Year guard failed')
    print('Synthetic final metrics, matched-pair ties and test-year guard: PASS')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--flat-inputs',type=Path); modes=ap.add_mutually_exclusive_group();modes.add_argument('--self-test',action='store_true');modes.add_argument('--lock',action='store_true');modes.add_argument('--evaluate-final',action='store_true');a=ap.parse_args()
    with threadpool_limits(limits=1):
        if a.self_test: self_test()
        elif a.evaluate_final: evaluate(a.root,a.flat_inputs)
        else: lock(a.root,a.flat_inputs)
