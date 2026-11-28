"""Descriptive audit of extracted static features; no feature selection or model fitting.
Run from project scripts directory. Full-data statistics are descriptive only;
freeze spatial holdouts before any fitted preprocessing or model selection.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parent.parent
REL=Path('data/processed/landslides')
BASE='CENTER_BASELINE'; BG='BACKGROUND_UNVERIFIED'; EXTRA='OVERLAP_25_SENSITIVITY'
CONT=['elevation','slope','aspect','plan_curvature','profile_curvature','tangential_curvature','tri','tpi','upa','log_upa','hand','hydro_slope','twi','spi','log_spi','distance_upa_5km2']
CAT=['lithology','landcover']; FEATURES=CONT+CAT
DIST=['state','district']; CELL=DIST+['row','col']
META=['sample_id']+CELL+['epsg','x','y','longitude','latitude','sample_kind','source','qa_record_id','background_id','overlap_fraction','exclusion_buffer_m','provisional_target','approved_training_label']
COUNTS={BASE:41884,BG:41884,EXTRA:6133}
LC={10,20,30,40,50,60,90,95,100}

def require(ok,msg):
    if not bool(ok): raise ValueError(msg)

def load_csv(p):
    return pd.read_csv(p, dtype=str, keep_default_na=False)

def write(p,df):
    df.to_csv(p,index=False,encoding='utf-8')
    got=load_csv(p)
    require(list(got)==list(df) and len(got)==len(df),f'{p.name}: shape readback mismatch')
    # compare to the same CSV serialization, preserving empty strings and IDs
    import io
    expected=pd.read_csv(io.StringIO(df.to_csv(index=False)),dtype=str,keep_default_na=False)
    require(got.equals(expected),f'{p.name}: CSV readback mismatch')

def validate(a,e,counts):
    for f,allowed in [(a,{BASE,BG}),(e,{EXTRA})]:
        require(set(META+FEATURES)<=set(f), 'Required columns missing')
        require(set(f.sample_kind)==allowed,'Unexpected sample kinds')
    f=pd.concat([a,e],ignore_index=True)
    require(f.sample_kind.value_counts().to_dict()==counts,'Sample counts differ')
    require(f.sample_id.ne('').all() and not f.sample_id.duplicated().any(),'Duplicate/blank ID')
    require(f[DIST].ne('').all().all(),'Blank district')
    require(f.approved_training_label.str.lower().eq('false').all(),'Unexpected approved label')
    for k in FEATURES+['row','col','epsg','x','y','longitude','latitude','provisional_target']:
        f[k]=pd.to_numeric(f[k],errors='raise')
    require(np.isfinite(f[FEATURES+['x','y','longitude','latitude','row','col','epsg','provisional_target']].to_numpy(dtype=float)).all(),'Nonfinite value')
    for k in ['row','col','epsg','provisional_target']+CAT:
        require(f[k].eq(np.floor(f[k])).all(),f'Noninteger {k}'); f[k]=f[k].astype('int64')
    require((f[['row','col']]>=0).all().all() and f.epsg.between(32601,32660).all(),'Bad grid index/CRS')
    require(f.longitude.between(-180,180).all() and f.latitude.between(-90,90).all(),'Bad lon/lat')
    require(not f.duplicated(CELL).any() and not f.assign(x=f.x.round(6),y=f.y.round(6)).duplicated(['epsg','x','y']).any(),'Duplicate grid cell/centre')
    require(f.provisional_target.eq(f.sample_kind.ne(BG).astype(int)).all(),'Target mismatch')
    pos=f[f.sample_kind.ne(BG)]; bg=f[f.sample_kind.eq(BG)]
    require(pos[['source','qa_record_id']].ne('').all().all() and not pos.duplicated(['source','qa_record_id']).any(),'Positive provenance mismatch')
    require(bg.background_id.ne('').all() and not bg.background_id.duplicated().any() and pd.to_numeric(bg.exclusion_buffer_m,errors='raise').eq(300).all(),'Background metadata mismatch')
    ov=pd.to_numeric(pos.overlap_fraction,errors='raise'); require(ov.gt(0).all() and ov.le(1).all() and ov[pos.sample_kind.eq(EXTRA)].ge(.25).all(),'Bad overlap')
    require(f.lithology.isin(range(1,16)).all() and f.landcover.isin(LC).all(),'Invalid categorical feature')
    require(f.slope.between(0,90).all() and f.hydro_slope.between(0,90).all() and f.aspect.ge(0).all() and f.aspect.lt(360).all(),'Angle range violation')
    for k in ['tri','upa','hand','spi','log_upa','log_spi','distance_upa_5km2']:
        require(f[k].ge(0).all(),f'Negative {k}')
    require(f.distance_upa_5km2.le(10000.01).all(),'Drainage distance exceeds cap')
    for k in ['upa','spi']:
        require(np.allclose(f['log_'+k],np.log1p(f[k]),atol=5e-6,rtol=2e-6),f'log1p relation mismatch: {k}')
    require(f[f.sample_kind.eq(BASE)].groupby(DIST).size().equals(bg.groupby(DIST).size()),'District class imbalance')
    return f

def summaries(f):
    rows=[]; cats=[]
    for kind,g in f.groupby('sample_kind'):
        for k in CONT:
            v=g[k]; rows.append(dict(sample_kind=kind,feature=k,count=len(v),minimum=v.min(),p01=v.quantile(.01),median=v.median(),p99=v.quantile(.99),maximum=v.max(),mean=v.mean(),std=v.std(ddof=0)))
        for k in CAT:
            for c,n in g[k].value_counts().sort_index().items(): cats.append(dict(sample_kind=kind,feature=k,category=int(c),count=int(n)))
    return pd.DataFrame(rows),pd.DataFrame(cats)

def reconcile(f,folder):
    s,c=summaries(f)
    old=pd.read_csv(folder/'continuous_feature_summary.csv'); keys=['sample_kind','feature']
    s=s.sort_values(keys).reset_index(drop=True); old=old.sort_values(keys).reset_index(drop=True)
    require(list(s)==list(old) and len(s)==len(old) and s[keys].equals(old[keys]),'Continuous summary keys mismatch')
    require(np.allclose(s.drop(columns=keys),old.drop(columns=keys),rtol=1e-8,atol=1e-9),'Continuous summary values mismatch')
    old=pd.read_csv(folder/'categorical_feature_counts.csv'); keys+=['category']
    require(c.sort_values(keys).reset_index(drop=True).equals(old.sort_values(keys).reset_index(drop=True)),'Categorical summary mismatch')

def unit_xyz(g):
    lon=np.deg2rad(g.longitude.to_numpy()); lat=np.deg2rad(g.latitude.to_numpy())
    return np.column_stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])

def km(chord): return 6371.0088*2*np.arcsin(np.clip(chord/2,0,1))

def nearest(f):
    rows=[]
    groups={k:g.reset_index(drop=True) for k,g in f.groupby('sample_kind')}
    for a,b in [(BASE,BASE),(BG,BG),(BASE,BG),(BG,BASE),(EXTRA,BASE),(EXTRA,BG),(EXTRA,EXTRA)]:
        g,h=groups[a],groups[b]
        if a==b and len(h)<2: continue
        tree=cKDTree(unit_xyz(h)); d,i=tree.query(unit_xyz(g),k=2 if a==b else 1)
        if a==b: d=d[:,1]; i=i[:,1]
        dist=km(d); other=h.iloc[i].reset_index(drop=True)
        cross=(g.state.ne(other.state)|g.district.ne(other.district)).to_numpy()
        rows.append(dict(query_kind=a,reference_kind=b,count=len(g),min_m=dist.min()*1000,p01_m=np.quantile(dist,.01)*1000,median_m=np.median(dist)*1000,p95_m=np.quantile(dist,.95)*1000,under_30m=int((dist<.03).sum()),under_100m=int((dist<.1).sum()),under_300m=int((dist<.3).sum()),under_1km=int((dist<1).sum()),under_5km=int((dist<5).sum()),nearest_other_district=int(cross.sum())))
    return pd.DataFrame(rows)

def reports(f,out):
    s,c=summaries(f); write(out/'continuous_summary_recomputed.csv',s); write(out/'categorical_counts_recomputed.csv',c)
    base=f[f.sample_kind.ne(EXTRA)].copy(); x=base[CONT].copy(); radians=np.deg2rad(x.pop('aspect')); x['aspect_sin']=np.sin(radians); x['aspect_cos']=np.cos(radians)
    pairs=[]
    for scope,g in [('BASELINE_ALL',x),('CENTER_BASELINE',x.loc[base.sample_kind.eq(BASE)]),('BACKGROUND_UNVERIFIED',x.loc[base.sample_kind.eq(BG)])]:
        for method in ('pearson','spearman'):
            corr=g.corr(method=method); write(out/f'correlation_{scope.lower()}_{method}.csv',corr.rename_axis('feature').reset_index())
            for i,a in enumerate(corr.columns):
                for b in corr.columns[i+1:]:
                    r=corr.loc[a,b]
                    if pd.notna(r) and abs(r)>=.85: pairs.append(dict(scope=scope,method=method,feature_a=a,feature_b=b,correlation=r))
    write(out/'high_correlation_pairs.csv',pd.DataFrame(pairs,columns=['scope','method','feature_a','feature_b','correlation']))
    stats=[]
    for k in x:
        p=x.loc[base.sample_kind.eq(BASE),k]; n=x.loc[base.sample_kind.eq(BG),k]
        pooled=np.sqrt((p.var(ddof=0)+n.var(ddof=0))/2)
        stats.append(dict(feature=k,positive_mean=p.mean(),background_mean=n.mean(),positive_median=p.median(),background_median=n.median(),standardized_mean_difference=(p.mean()-n.mean())/pooled if pooled>0 else np.nan,positive_skew=p.skew(),background_skew=n.skew()))
    write(out/'continuous_class_differences.csv',pd.DataFrame(stats))
    catrows=[]
    for k in CAT:
        for code in sorted(f[k].unique()):
            row=dict(feature=k,category=code)
            for kind,prefix in [(BASE,'positive'),(BG,'background'),(EXTRA,'overlap25')]:
                g=f[f.sample_kind.eq(kind)]; n=int(g[k].eq(code).sum()); row[prefix+'_count']=n; row[prefix+'_share']=n/len(g)
            row['rare_baseline_class']=row['positive_count']+row['background_count']<30; catrows.append(row)
    write(out/'categorical_class_differences.csv',pd.DataFrame(catrows))
    for keys,name in [(DIST,'district'),(['state'],'state')]:
        tab=f.groupby(keys+['sample_kind']).size().unstack(fill_value=0).reset_index(); write(out/f'{name}_sample_counts.csv',tab)
    d=nearest(f); write(out/'nearest_sample_distance_summary.csv',d)
    # Geographic distances are great-circle approximations, not exact geodesics.
    # Flag unexpected categorical/land disagreements rather than delete.
    flags=f[f.lithology.isin([14,15])][['sample_id','state','district','sample_kind','lithology','landcover']].copy()
    write(out/'lithology_water_ice_review.csv',flags)
    return dict(status='PASS',baseline_rows=len(base),overlap25_rows=int(f.sample_kind.eq(EXTRA).sum()),raw_features=len(FEATURES),districts_with_baseline=base.groupby(DIST).ngroups,high_correlation_evidence_rows=len(pairs),lithology_water_ice_review_rows=len(flags),missing_feature_values=0,approved_training_labels=0,confirmed_absences=0,feature_selection_performed=False,model_trained=False,scope='DESCRIPTIVE_ALL_DATA_ONLY')

def self_test():
    rows=[]
    for kind,n in [(BASE,4),(BG,4),(EXTRA,2)]:
        for j in range(n):
            i=len(rows); r={k:float(i+1) for k in CONT}; r.update(sample_id=f'id{i}',state='UK',district='Test',row=i,col=0,epsg=32643,x=500015.,y=3300000.-30*i,longitude=78.,latitude=30.+.003*i,sample_kind=kind,source='GSI' if kind!=BG else '',qa_record_id=str(i) if kind!=BG else '',background_id=str(i) if kind==BG else '',overlap_fraction='.3' if kind!=BG else '',exclusion_buffer_m='300' if kind==BG else '',provisional_target=int(kind!=BG),approved_training_label='False',lithology=2 if i%2 else 4,landcover=10 if i%2 else 30,log_upa=np.log1p(i+1),log_spi=np.log1p(i+1)); rows.append(r)
    f=pd.DataFrame(rows).astype(str); a=f[f.sample_kind.ne(EXTRA)]; e=f[f.sample_kind.eq(EXTRA)]; counts={BASE:4,BG:4,EXTRA:2}
    v=validate(a,e,counts)
    with TemporaryDirectory() as tmp:
        p=Path(tmp); s,c=summaries(v); write(p/'continuous_feature_summary.csv',s); write(p/'categorical_feature_counts.csv',c); reconcile(v,p); result=reports(v,p); require(result['baseline_rows']==8,'Bad synthetic output')
        bad=a.copy(); bad.loc[bad.index[0],'log_spi']='99'
        try: validate(bad,e,counts)
        except ValueError: pass
        else: raise AssertionError('Bad log relation not rejected')
        bad=a.copy(); bad.loc[bad.index[0],'sample_id']=bad.iloc[1].sample_id
        try: validate(bad,e,counts)
        except ValueError: pass
        else: raise AssertionError('Duplicate ID not rejected')
        s.loc[0,'mean']+=100; write(p/'continuous_feature_summary.csv',s)
        try: reconcile(v,p)
        except ValueError: pass
        else: raise AssertionError('Corrupt summary not rejected')
    print('Synthetic feature validation, summary reconciliation, cyclic aspect, correlations, nearest distance and corruption rejection: PASS')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=ROOT); ap.add_argument('--self-test',action='store_true'); args=ap.parse_args()
    if args.self_test: self_test(); return
    folder=args.root/REL/'static_feature_extraction_batch_v1'; m=json.loads((folder/'complete.json').read_text(encoding='utf-8-sig'))
    require(m['status']=='PASS' and m['scope']=='ALL_DISTRICTS' and m['pilot_value_crosscheck']=='PASS' and m['baseline_rows']==83768 and m['overlap25_rows']==6133 and m['raw_features']==18 and m['missing_feature_values']==m['approved_training_labels']==m['confirmed_absences']==0,'Extraction marker mismatch')
    f=validate(load_csv(folder/'baseline_features.csv'),load_csv(folder/'overlap25_features.csv'),COUNTS); require(f[f.sample_kind.ne(EXTRA)].groupby(DIST).ngroups==90,'Baseline district count mismatch'); reconcile(f,folder)
    print('Input sample validation and extraction-summary reconciliation: PASS',flush=True)
    out=args.root/REL/'static_ml_descriptive_audit_v1'; stage=out.with_name(out.name+'.staging'); require(not out.exists() and not stage.exists(),'Output/staging already exists; preserve before rerun'); stage.mkdir(parents=True)
    result=reports(f,stage); (stage/'complete.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); stage.rename(out); print(json.dumps(result,indent=2)); print('Output:',out,'| Descriptive only; no labels approved or features removed.')

if __name__=='__main__': main()
