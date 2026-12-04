"""Read-only analysis of frozen 2024 proxy predictions. No model fitting, threshold
changes, test-year scoring, or label edits. Run from Landslide_ML project root.
Requires the existing training scripts and their manifests. --flat-inputs is for QA.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import train_dynamic_baselines as b
import optimize_dynamic_models as o

UID, TARGET = b.UID, b.TARGET
FILES = ['shortlist_frozen_configurations.csv','shortlist_validation_metrics.csv',
         'shortlist_validation_predictions.csv','shortlist_group_metrics.csv',
         'shortlist_validation_ranking.csv']
GROUP = 'dependence_group'


def require(condition, message):
    b.require(condition, message)


def compare_metrics(actual, expected, keys):
    for k in keys:
        require(np.isclose(float(actual[k]), float(expected[k]), atol=(1e-7 if k=='brier_proxy' else 1e-8), rtol=1e-8, equal_nan=True), f'Metric mismatch: {k}: {actual[k]} versus {expected[k]}')


def verify_predictions(p, va, short):
    require(va.year.eq(2024).all(), 'Only 2024 validation allowed')
    require(va.index.is_unique and short.candidate.is_unique, 'Duplicate input metadata')
    require(len(p)==len(va)*len(short) and not p.duplicated([UID,'candidate']).any(), 'Incomplete/duplicate predictions')
    require(set(p[UID])==set(va.index) and set(p.candidate)==set(short.candidate), 'Unexpected predictions')
    require(p.groupby('candidate')[UID].nunique().eq(len(va)).all(), 'Incomplete candidate predictions')
    for col in [TARGET, GROUP, 'evidence_class']:
        require(np.array_equal(p[col].to_numpy(), va.loc[p[UID],col].to_numpy()), f'Metadata mismatch: {col}')
    require(np.isfinite(p.score).all() and np.isfinite(p.threshold).all(), 'Nonfinite scores')
    require(p.score_kind.isin(['proxy_probability','decision_margin']).all(), 'Unknown score kind')
    prob=p.score_kind.eq('proxy_probability'); require(p.loc[prob,'score'].between(0,1).all(), 'Invalid proxy probability')
    require(p.predicted_proxy.isin([0,1]).all(), 'Invalid decisions')
    expected=short.set_index('candidate').loc[p.candidate,'threshold'].to_numpy()
    require(np.allclose(p.threshold,expected,atol=1e-12,rtol=0), 'Frozen threshold mismatch')
    # CSV decimal parsing can perturb exact ties by floating-point epsilon; fail on any mismatch.
    require(np.array_equal(p.predicted_proxy.to_numpy(),(p.score>=p.threshold).astype(int).to_numpy()), 'Frozen decision mismatch')


def pair_table(z):
    positives=z[z[TARGET].eq(1)].set_index(UID)
    backgrounds=z[z[TARGET].eq(0)].copy()
    require(backgrounds.anchor_unit_id.notna().all() and backgrounds.anchor_unit_id.isin(positives.index).all(), 'Invalid matched family')
    for col in ['rain_grid_id','soil_grid_id',GROUP]:
        require(np.array_equal(backgrounds[col].to_numpy(), positives.loc[backgrounds.anchor_unit_id,col].to_numpy()), 'Matched family metadata mismatch')
    out=backgrounds[[UID,'anchor_unit_id',GROUP,'score','predicted_proxy']].rename(columns={UID:'background_unit_id','score':'background_score','predicted_proxy':'background_predicted_proxy'})
    out['event_score']=positives.loc[out.anchor_unit_id,'score'].to_numpy()
    out['event_predicted_proxy']=positives.loc[out.anchor_unit_id,'predicted_proxy'].to_numpy()
    out['concordance']=np.where(out.event_score>out.background_score,1.,np.where(out.event_score==out.background_score,.5,0.))
    return out


def diagnostics(p,va,short,links,stored=None):
    verify_predictions(p,va,short)
    p=p.merge(va.drop(columns=[UID,TARGET,GROUP,'evidence_class']).reset_index(),on=UID,validate='many_to_one')
    require(p.year.eq(2024).all(), 'Forbidden year')
    counts=va.groupby(GROUP).size(); weights=1/va[GROUP].map(counts); positive=va[TARGET].eq(1)
    group_rows=[]; metric_rows=[]; pairs=[]; consensus=p.groupby(UID).predicted_proxy.sum().rename('positive_votes').to_frame().join(va.drop(columns=[UID]))
    consensus['positive_weight_share']=np.where(consensus[TARGET].eq(1),weights.reindex(consensus.index)/weights[positive].sum(),0.)
    consensus['negative_weight_share']=np.where(consensus[TARGET].eq(0),weights.reindex(consensus.index)/weights[~positive].sum(),0.)
    n=len(short); consensus['unanimous_missed_event']=consensus[TARGET].eq(1)&consensus.positive_votes.eq(0)
    consensus['unanimous_flagged_background']=consensus[TARGET].eq(0)&consensus.positive_votes.eq(n)
    consensus['disagreement']=consensus.positive_votes.between(1,n-1)
    for candidate,z in p.groupby('candidate',sort=True):
        kind=z.score_kind.unique(); require(len(kind)==1,'Inconsistent score kind')
        y=z[TARGET].to_numpy(int); s=z.score.to_numpy(float); pred=z.predicted_proxy.to_numpy(int); w=1/z[GROUP].map(counts).to_numpy(float)
        base={ 'candidate':candidate, 'model':short.set_index('candidate').loc[candidate,'model'] }
        largest=counts.idxmax(); rb=z.evidence_class.eq('REPORT_QUEUE').to_numpy(); matched=z.matched_anchor.to_numpy(bool); without=z[GROUP].ne(largest).to_numpy(); full=np.ones(len(z),bool)
        for name,mask,weight in [('all',full,None),('equal_group_weight',full,w),('matched_only',matched,None),('without_largest_group',without,None),('without_largest_group_equal_weight',without,w)]:
            met=b.metrics(y[mask],s[mask],pred[mask],kind[0]=='proxy_probability',None if weight is None else weight[mask])
            if stored is not None:
                expected=stored[(stored.candidate==candidate)&(stored.subset==name)]; require(len(expected)==1,'Missing stored metric'); compare_metrics(met,expected.iloc[0],met.keys())
            metric_rows.append(dict(**base,subset=name,rows=int(mask.sum()),**met))
        for group,q in z.groupby(GROUP):
            mask=z[GROUP].eq(group).to_numpy(); pos=mask&(y==1); neg=mask&(y==0); remaining=~mask
            # These leave-one-group-out summaries are sensitivity analysis, not new validation.
            group_rows.append(dict(**base,dependence_group=group,rows=int(mask.sum()),events=int(pos.sum()),backgrounds=int(neg.sum()),tp=int(pred[pos].sum()),fn=int(pos.sum()-pred[pos].sum()),fp=int(pred[neg].sum()),tn=int(neg.sum()-pred[neg].sum()),positive_weight_share=float(w[pos].sum()/w[y==1].sum()),negative_weight_share=float(w[neg].sum()/w[y==0].sum()),recall=float(pred[pos].mean()) if pos.any() else np.nan,background_fpr=float(pred[neg].mean()) if neg.any() else np.nan,recall_without_group=float(np.average(pred[remaining&(y==1)],weights=w[remaining&(y==1)])) if (remaining&(y==1)).any() else np.nan,background_fpr_without_group=float(np.average(pred[remaining&(y==0)],weights=w[remaining&(y==0)])) if (remaining&(y==0)).any() else np.nan))
        t=pair_table(z); t.insert(0,'candidate',candidate); pairs.append(t)
        # Threshold-free matched-pair discrimination; group weighted separately.
        family=t.groupby('anchor_unit_id').concordance.mean(); bygroup=t.groupby(GROUP).concordance.mean()
        metric_rows[-5].update(matched_pairs=len(t),pair_concordance=t.concordance.mean(),family_mean_concordance=family.mean(),group_mean_pair_concordance=bygroup.mean(),report_backed_events=int(rb.sum()),report_backed_detected=int(pred[rb].sum()))
    review=links[links[UID].isin(consensus.index[consensus.unanimous_missed_event])].copy()
    review=review.merge(consensus[['positive_votes','positive_weight_share','rain_sum_1d_mm','rain_sum_7d_mm','rain_sum_30d_mm','swvl1_latest','swvl2_latest']].reset_index(),on=UID,validate='many_to_one'); review['review_status']='REVIEW_SOURCE_DATE_TRIGGER_NOT_RELABELLED'
    return {'error_consensus.csv':consensus.reset_index(),'error_group_influence.csv':pd.DataFrame(group_rows),'error_candidate_metrics.csv':pd.DataFrame(metric_rows),'error_matched_pairs.csv':pd.concat(pairs,ignore_index=True),'error_priority_source_review.csv':review}


def run(root,flat):
    base=root/'data/processed/dynamic'
    def folder(name): return flat or base/name
    d,roles,h=o.load(root,flat)
    opt,oh=b.manifest(folder('dynamic_model_optimization_v1'),'optimization_complete.json','PASS_DYNAMIC_PROXY_OPTIMIZATION',['optimization_'+s+'.csv' for s in ['configurations','fold_metrics','summary','validation_predictions','leaderboard','threshold_diagnostics','shortlist']]); require(all(opt[k]==v for k,v in h.items()),'Optimization provenance mismatch'); h['optimization_manifest_sha256']=oh
    src=folder('dynamic_shortlist_validation_v1'); m,mh=b.manifest(src,'shortlist_validation_complete.json','PASS_FROZEN_2024_PROXY_VALIDATION',FILES)
    require(all(m[k]==v for k,v in h.items()),'Shortlist provenance mismatch'); require(m['test_predictions']==0 and not m['thresholds_retuned'] and not m['model_exported'],'Unexpected shortlist protocol')
    require(b.digest(src/FILES[0])==b.digest(folder('dynamic_model_optimization_v1')/'optimization_shortlist.csv'),'Frozen shortlist changed')
    va=d.loc[roles.chronological_holdout.eq('validation')].copy(); require(len(va)==332 and roles.chronological_holdout.eq('test').sum()==516,'Unexpected holdout sizes')
    short=pd.read_csv(src/FILES[0]); p=pd.read_csv(src/FILES[2]); stored=pd.read_csv(src/FILES[1]); links=pd.read_csv(folder('dynamic_research_dataset_v1')/'candidate_source_links.csv')
    require(len(short)==8 and len(stored)==40,'Unexpected shortlist dimensions')
    results=diagnostics(p,va,short,links,stored)
    g=results['error_group_influence.csv']; prev=pd.read_csv(src/FILES[3]); require(len(prev)==len(g),'Group count mismatch')
    merged=g.merge(prev,on=['candidate',GROUP],validate='one_to_one'); require(len(merged)==len(g),'Missing group metrics')
    for key in ['rows','events','backgrounds','tp','fn','fp','tn','recall']:
        require(np.allclose(merged[key+'_x'],merged[key+'_y'],equal_nan=True),'Group metric mismatch '+key)
    require(np.allclose(merged.background_fpr,merged.background_false_positive_rate,equal_nan=True),'Group FPR mismatch')
    q=results['error_consensus.csv']; metrics=results['error_candidate_metrics.csv']; pair=metrics[metrics.subset.eq('all')]
    out=base/'dynamic_validation_error_analysis_v1'; out.mkdir(parents=True,exist_ok=True); manifest=out/'error_analysis_complete.json'; manifest.unlink(missing_ok=True)
    for name,frame in results.items(): frame.to_csv(out/name,index=False)
    info=dict(status='PASS_2024_PROXY_ERROR_ANALYSIS',scope='DESCRIPTIVE_2024_DEVELOPMENT_DIAGNOSTICS_ONLY',**h,shortlist_manifest_sha256=mh,validation_rows=len(va),candidates=len(short),prediction_rows=len(p),metric_records_replayed=len(stored),group_records_replayed=len(prev),unanimous_missed_event_rows=int(q.unanimous_missed_event.sum()),unanimous_flagged_background_rows=int(q.unanimous_flagged_background.sum()),source_review_links=len(results['error_priority_source_review.csv']),matched_pairs_per_candidate=int(pair.matched_pairs.iloc[0]),test_rows_reserved=516,test_predictions=0,model_fits=0,thresholds_retuned=False,labels_changed=False,model_exported=False,output_sha256={name:b.digest(out/name) for name in results})
    manifest.write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8'); print('Integrity, 2024-only prediction coverage, frozen thresholds and metric replay: PASS'); print(pair[['model','candidate','pair_concordance','family_mean_concordance','group_mean_pair_concordance']].to_string(index=False)); print(json.dumps(info,indent=2)); print('Output:',out)


def self_test():
    z=pd.DataFrame({UID:['e','b','c'],TARGET:[1,0,0],'anchor_unit_id':[None,'e','e'],GROUP:['g']*3,'rain_grid_id':[1]*3,'soil_grid_id':[2]*3,'score':[.5,.2,.5],'predicted_proxy':[1,0,1]})
    require(pair_table(z).concordance.tolist()==[1.,.5],'Tie handling failed')
    va=z.set_index(UID,drop=False).assign(year=2024,evidence_class=['INVENTORY_ONLY','NO_REPORT_BACKGROUND','NO_REPORT_BACKGROUND']); short=pd.DataFrame({'candidate':['a'],'threshold':[.5]}); p=va[[UID,TARGET,GROUP,'evidence_class','score','predicted_proxy']].reset_index(drop=True).assign(candidate='a',score_kind='proxy_probability',threshold=.5)
    verify_predictions(p,va,short)
    for bad in [p.assign(threshold=.6),pd.concat([p,p.iloc[:1]]),p.assign(predicted_proxy=0)]:
        try: verify_predictions(bad,va,short)
        except ValueError: pass
        else: raise AssertionError('Invalid predictions accepted')
    try: verify_predictions(p,va.assign(year=2025),short)
    except ValueError: pass
    else: raise AssertionError('Test-year guard failed')
    print('Synthetic matched-pair ties, frozen decisions, duplicate rejection and test-year guard: PASS')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--root',type=Path,default=Path.cwd()); parser.add_argument('--flat-inputs',type=Path); parser.add_argument('--self-test',action='store_true'); a=parser.parse_args()
    if a.self_test: self_test()
    else: run(a.root,a.flat_inputs)
