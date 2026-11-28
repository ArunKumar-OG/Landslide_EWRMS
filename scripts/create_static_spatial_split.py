"""Freeze a spatial development split for the provisional static dataset.
No fitting, feature removal, or training-label approval. Uses the validated
feature CSVs and keeps all exclusions in an auditable manifest.
"""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree
from audit_static_ml_dataset import (ROOT, REL, BASE, BG, EXTRA, COUNTS, DIST,
    require, load_csv, write, validate, reconcile, unit_xyz, km)

SEED = 42
BLOCK_M = 20000
BUFFER_M = 2000.0
FOLDS = ('TRAIN', 'VALIDATION', 'TEST')
FRACTIONS = np.array([.70, .15, .15])
ATTEMPTS = 256


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def add_blocks(f):
    f = f.copy().sort_values('sample_id').reset_index(drop=True)
    x, y = Transformer.from_crs(4326, 6933, always_xy=True).transform(
        f.longitude.to_numpy(), f.latitude.to_numpy())
    require(np.isfinite(x).all() and np.isfinite(y).all(), 'Invalid block coordinates')
    f['block_x'] = np.floor(np.asarray(x)/BLOCK_M).astype('int64')
    f['block_y'] = np.floor(np.asarray(y)/BLOCK_M).astype('int64')
    f['block_id'] = f.block_x.astype(str) + ':' + f.block_y.astype(str)
    return f


def allocate(eligible):
    # Stratification objective uses only provisional targets and state metadata,
    # never environmental predictor values or fitted-model scores.
    groups = sorted(eligible.block_id.unique())
    n = len(groups)
    require(n >= 3, 'Not enough spatial blocks')
    tab = pd.crosstab(eligible.block_id, eligible.provisional_target).reindex(
        index=groups, columns=[0,1], fill_value=0).to_numpy(dtype=float)
    require((tab.sum(axis=0)>0).all(), 'Both classes required')
    # Count major-state class representation too, without forcing tiny states
    # to appear in all partitions. This is balance, not model selection.
    major = sorted(eligible.state.value_counts().loc[lambda s:s>=500].index)
    strata = pd.crosstab(eligible.block_id, [eligible.state, eligible.provisional_target])
    strata = strata.reindex(index=groups, columns=pd.MultiIndex.from_product([major,[0,1]],names=strata.columns.names),fill_value=0).to_numpy(dtype=float)
    if strata.size:
        strata = strata[:,strata.sum(axis=0)>0]
    rng = np.random.default_rng(SEED)
    # Round the number of holdout blocks; score candidate allocations on rows.
    nv = max(1, round(n*FRACTIONS[1])); nt = max(1, round(n*FRACTIONS[2]))
    require(n-nv-nt>=1, 'Not enough training blocks')
    best = None; best_score = np.inf
    for _ in range(ATTEMPTS):
        perm = rng.permutation(n)
        idx = (perm[nv+nt:], perm[:nv], perm[nv:nv+nt])
        counts = np.stack([tab[i].sum(axis=0) for i in idx])
        if (counts==0).any(): continue
        share = counts/tab.sum(axis=0)
        score = float(np.sum((share-FRACTIONS[:,None])**2))
        if strata.size:
            st = np.stack([strata[i].sum(axis=0) for i in idx])/strata.sum(axis=0)
            score += .25*float(np.mean(np.sum((st-FRACTIONS[:,None])**2,axis=0)))
        if score < best_score:
            best_score = score; best = idx
    require(best is not None,'No block allocation with both classes in each fold')
    mapping = {groups[i]:fold for fold, ix in zip(FOLDS,best) for i in ix}
    return mapping, best_score


def distances(q, r):
    if q.empty: return np.empty(0)
    if r.empty: return np.full(len(q),np.inf)
    chord = cKDTree(unit_xyz(r)).query(unit_xyz(q),k=1)[0]
    return km(chord)*1000


def assign(f, mapping):
    f = f.copy()
    f['initial_block_fold'] = f.block_id.map(mapping).fillna('NO_BASELINE_BLOCK')
    f['split_status'] = 'UNASSIGNED'
    f['nearest_protected_m'] = np.nan
    review = f.lithology.isin([14,15])
    baseline = f.sample_kind.ne(EXTRA)
    f.loc[review,'split_status'] = 'REVIEW_LITHOLOGY_14_15'
    eligible = baseline & ~review
    require(f.loc[eligible,'initial_block_fold'].isin(FOLDS).all(),'Unallocated baseline block')
    f.loc[eligible,'split_status'] = f.loc[eligible,'initial_block_fold']
    # Retain the test set; remove validation near test, then training near
    # either retained holdout. Never move samples to another block/fold.
    test = f[f.split_status.eq('TEST')]
    for fold, protected in [('VALIDATION', test)]:
        ix = f.index[f.split_status.eq(fold)]
        d = distances(f.loc[ix], protected)
        f.loc[ix,'nearest_protected_m'] = d
        f.loc[ix[d<BUFFER_M],'split_status'] = 'BUFFER_EXCLUDED_VALIDATION'
    protected = f[f.split_status.isin(['TEST','VALIDATION'])]
    ix = f.index[f.split_status.eq('TRAIN')]
    d = distances(f.loc[ix], protected)
    f.loc[ix,'nearest_protected_m'] = d
    f.loc[ix[d<BUFFER_M],'split_status'] = 'BUFFER_EXCLUDED_TRAIN'
    # Extra positives can only be considered for a later training sensitivity
    # experiment in TRAIN blocks, and cannot approach the fixed holdouts.
    extra = f.sample_kind.eq(EXTRA) & ~review
    f.loc[extra,'split_status'] = 'SENSITIVITY_NOT_TRAIN_BLOCK'
    ix = f.index[extra & f.initial_block_fold.eq('TRAIN')]
    d = distances(f.loc[ix],protected)
    f.loc[ix,'nearest_protected_m'] = d
    f.loc[ix,'split_status'] = 'SENSITIVITY_TRAIN_ELIGIBLE'
    f.loc[ix[d<BUFFER_M],'split_status'] = 'SENSITIVITY_BUFFER_EXCLUDED'
    require(not f.split_status.eq('UNASSIGNED').any(),'Unassigned row')
    return f


def audit(f):
    retained=f[f.split_status.isin(FOLDS)]
    require(retained.groupby('block_id').split_status.nunique().le(1).all(),'Block leakage')
    require(retained.initial_block_fold.eq(retained.split_status).all(),'Fold reassignment')
    require(retained.sample_kind.ne(EXTRA).all(),'Sensitivity sample in baseline folds')
    require(not retained.lithology.isin([14,15]).any(),'Review rows leaked')
    rows=[]
    for fold in FOLDS:
        g=retained[retained.split_status.eq(fold)]
        require(set(g.provisional_target)=={0,1},f'{fold}: missing class after buffer')
        rows.append(dict(fold=fold,rows=len(g),positive=int(g.provisional_target.sum()),background=int(g.provisional_target.eq(0).sum()),blocks=g.block_id.nunique(),districts=g.groupby(DIST).ngroups,states=g.state.nunique()))
    sep=[]
    for a,b in [('TRAIN','VALIDATION'),('TRAIN','TEST'),('VALIDATION','TEST'),('SENSITIVITY_TRAIN_ELIGIBLE','VALIDATION'),('SENSITIVITY_TRAIN_ELIGIBLE','TEST')]:
        g=f[f.split_status.eq(a)]; h=f[f.split_status.eq(b)]
        d=distances(g,h)
        require((d>=BUFFER_M-1e-6).all(),f'{a}/{b}: separation failure')
        sep.append(dict(query_fold=a,reference_fold=b,query_rows=len(g),reference_rows=len(h),minimum_m=float(d.min()) if len(d) else None,under_buffer=int((d<BUFFER_M-1e-6).sum())))
    sens=f[f.split_status.eq('SENSITIVITY_TRAIN_ELIGIBLE')]
    require(sens.initial_block_fold.eq('TRAIN').all() and sens.sample_kind.eq(EXTRA).all(),'Sensitivity block mismatch')
    return pd.DataFrame(rows),pd.DataFrame(sep)


def run(f,out,hashes):
    f=add_blocks(f)
    eligible=f[f.sample_kind.ne(EXTRA)&~f.lithology.isin([14,15])]
    mapping,score=allocate(eligible)
    f=assign(f,mapping); folds,sep=audit(f)
    cols=['sample_id','state','district','row','col','epsg','longitude','latitude','sample_kind','provisional_target','source','qa_record_id','background_id','lithology','block_x','block_y','block_id','initial_block_fold','split_status','nearest_protected_m','approved_training_label']
    manifest=f[cols]; require(manifest.sample_id.is_unique,'Manifest duplicate ID')
    write(out/'split_manifest.csv',manifest)
    write(out/'block_assignments.csv',pd.DataFrame(sorted(mapping.items()),columns=['block_id','initial_block_fold']))
    write(out/'split_counts.csv',folds); write(out/'cross_split_distance_audit.csv',sep)
    for keys,name in [(['state'],'state_split_counts.csv'),(DIST,'district_split_counts.csv')]:
        write(out/name,f.groupby(keys+['split_status','sample_kind']).size().rename('records').reset_index())
    write(out/'split_status_counts.csv',f.groupby(['split_status','sample_kind']).size().rename('records').reset_index())
    for fold in FOLDS:
        # Only ID lists; immutable raw feature table remains source of values.
        write(out/f'{fold.lower()}_ids.csv',f.loc[f.split_status.eq(fold),['sample_id']])
    write(out/'sensitivity_train_ids.csv',f.loc[f.split_status.eq('SENSITIVITY_TRAIN_ELIGIBLE'),['sample_id']])
    n=int(f.split_status.isin(FOLDS).sum()); base=int(f.sample_kind.ne(EXTRA).sum())
    result=dict(status='PASS',baseline_rows=base,overlap25_rows=int(f.sample_kind.eq(EXTRA).sum()),manifest_rows=len(f),eligible_baseline_before_buffer=len(eligible),retained_baseline_rows=n,baseline_review_rows=int((f.sample_kind.ne(EXTRA)&f.split_status.eq('REVIEW_LITHOLOGY_14_15')).sum()),baseline_buffer_excluded=int(f.split_status.str.startswith('BUFFER_EXCLUDED').sum()),sensitivity_train_eligible=int(f.split_status.eq('SENSITIVITY_TRAIN_ELIGIBLE').sum()),block_crs='EPSG:6933',block_size_projected_m=BLOCK_M,minimum_cross_fold_great_circle_m=BUFFER_M,seed=SEED,allocation_attempts=ATTEMPTS,allocation_score=score,target_fractions=dict(zip(FOLDS,FRACTIONS.tolist())),initial_blocks=len(mapping),split_status_counts={str(k):int(v) for k,v in f.split_status.value_counts().items()},input_sha256=hashes,approved_training_labels=0,confirmed_absences=0,model_trained=False,feature_selection_performed=False)
    require(result['retained_baseline_rows']+result['baseline_review_rows']+result['baseline_buffer_excluded']==base,'Baseline accounting mismatch')
    (out/'complete.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(folds.to_string(index=False)); print(sep.to_string(index=False)); print(json.dumps(result,indent=2))
    return result


def self_test():
    rows=[]
    for i in range(18):
        for j in range(2):
            rows.append(dict(sample_id=f'b{i}_{j}',state='UK',district='Test',row=2*i+j,col=0,epsg=32643,longitude=76+i*.4+j*.0004,latitude=30.,sample_kind=BASE if j else BG,provisional_target=j,source='GSI' if j else '',qa_record_id=f'p{i}' if j else '',background_id=f'n{i}' if not j else '',lithology=2,approved_training_label='False'))
    f=pd.DataFrame(rows); f=add_blocks(f)
    mapping,_=allocate(f); require(mapping==allocate(f.sample(frac=1,random_state=4))[0],'Allocation not reproducible')
    # Explicit adjacent-block coordinates: test/val/train within 2km, plus
    # distant points to verify retained classes and a train-only extra.
    g=pd.DataFrame(dict(sample_id=['a','b','c','d','e','f','g'],block_id=['t','v','r','v','r','r','t'],longitude=[78.,78.001,78.002,78.2,78.4,78.4002,78.0002],latitude=[30.]*7,lithology=[2]*7,sample_kind=[BASE]*5+[EXTRA,EXTRA]))
    h=assign(g,{'t':'TEST','v':'VALIDATION','r':'TRAIN'})
    require(h.split_status.tolist()==['TEST','BUFFER_EXCLUDED_VALIDATION','BUFFER_EXCLUDED_TRAIN','VALIDATION','TRAIN','SENSITIVITY_TRAIN_ELIGIBLE','SENSITIVITY_NOT_TRAIN_BLOCK'],'Buffer/sensitivity guard failed')
    f.loc[f.index[0],'lithology']=14
    extra=f.iloc[1].copy(); extra['sample_id']='extra'; extra['sample_kind']=EXTRA
    f=pd.concat([f,pd.DataFrame([extra])],ignore_index=True)
    with TemporaryDirectory() as t:
        r=run(f,Path(t),{}); require(r['baseline_review_rows']==1 and r['manifest_rows']==37,'Synthetic accounting mismatch')
    print('Synthetic deterministic blocks, cross-fold buffer, lithology review, sensitivity isolation and CSV readback: PASS')


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=ROOT); ap.add_argument('--self-test',action='store_true'); args=ap.parse_args()
    if args.self_test: self_test(); return
    folder=args.root/REL/'static_feature_extraction_batch_v1'; eda=args.root/REL/'static_ml_descriptive_audit_v1'
    marker=json.loads((folder/'complete.json').read_text(encoding='utf-8-sig')); m=json.loads((eda/'complete.json').read_text(encoding='utf-8-sig'))
    require(marker['status']=='PASS' and marker['scope']=='ALL_DISTRICTS' and marker['pilot_value_crosscheck']=='PASS','Extraction incomplete')
    require(m['status']=='PASS' and m['scope']=='DESCRIPTIVE_ALL_DATA_ONLY' and m['baseline_rows']==83768 and m['overlap25_rows']==6133 and m['lithology_water_ice_review_rows']==26 and not m['model_trained'] and not m['feature_selection_performed'],'EDA marker mismatch')
    names=['baseline_features.csv','overlap25_features.csv']; hashes={name:sha256(folder/name) for name in names}
    f=validate(load_csv(folder/names[0]),load_csv(folder/names[1]),COUNTS); reconcile(f,folder)
    require(int(f.lithology.isin([14,15]).sum())==26 and f.loc[f.lithology.isin([14,15]),'sample_kind'].eq(BG).all(),'Lithology review mismatch')
    out=args.root/REL/'static_spatial_split_v1'; stage=out.with_name(out.name+'.staging')
    require(not out.exists() and not stage.exists(),'Output/staging exists; preserve or rename before rerun')
    stage.mkdir(parents=True); run(f,stage,hashes)
    require(all(sha256(folder/name)==hashes[name] for name in names),'Input changed during split')
    stage.rename(out); print('Output:',out,'| Inputs unchanged; no model trained or labels approved.')

if __name__=='__main__': main()
