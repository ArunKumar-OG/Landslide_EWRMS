"""Development-only feature engineering for the frozen V1 proxy dataset.
No new labels, no fitting, no new validation/test features or predictions.
Run from Landslide_ML with existing weather audit helpers in scripts/.
"""
import argparse
import hashlib
import json
from pathlib import Path, PureWindowsPath
import numpy as np
import pandas as pd
import audit_dynamic_weather_extremes as rain
import audit_dynamic_soil_moisture as soil

BASE = Path('data/processed/dynamic')
UID = 'weather_unit_id'
PIN = {
    'dataset': '14949fab6a5c23524dc4963acff7b0016d35fc7dc53fe977e49a1ec063c8cd2b',
    'split': '00e7da7928661d10094223c7ed714c43ec0426c3ebdd71d0d95f298b0c8ca91a',
    'soil': '6595731107e9e612aa19aa8c3e063f1bc8bdc4850a7c15ac665d8a6fc8c1e126',
    'rain_helper': '70dd2dd148b414d7ec56cf81802462e4226ac964aab310cbbfb13440a30c2cd2',
    'soil_helper': 'e42d0d4ec28bd84b58cc09b2f95d7071f8580fde43104b322f26859340bf1767',
}

def require(ok, msg):
    if not bool(ok):
        raise ValueError(msg)

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def checked(p, h):
    require(p.is_file() and digest(p)==h, f'Missing or changed input: {p}')
    return p

def load_manifest(p, key, status):
    m=json.loads(checked(p,PIN[key]).read_text(encoding='utf-8-sig'))
    require(m['status']==status, f'Unexpected manifest status: {p}')
    return m

def development(d, roles):
    q=roles.loc[roles.evaluation.eq('chronological_holdout')]
    require(d[UID].is_unique and q[UID].is_unique and set(q[UID])==set(d[UID]),'Invalid split membership')
    ids=set(q.loc[q.role.eq('train'),UID])
    tr=d.loc[d[UID].isin(ids)].sort_values(UID).reset_index(drop=True)
    require(len(tr)==689 and tr.year.between(2007,2023).all() and tr.target_reported_event_proxy.sum()==235,'Unexpected development membership')
    require(tr.approved_training_label.eq(False).all(),'Unexpected approved labels')
    days=pd.to_datetime(tr.day,format='%Y-%m-%d')
    require(pd.to_datetime(tr.window_start).eq(days-pd.Timedelta(days=31)).all() and pd.to_datetime(tr.window_end).eq(days-pd.Timedelta(days=2)).all(),'Invalid cutoff')
    return tr

def soil_windows(tr, daily):
    q=daily.loc[daily[UID].isin(tr[UID])].copy()
    require(not q.duplicated([UID,'date']).any() and len(q)==len(tr)*30,'Invalid soil replay row count or duplicates')
    q['date']=pd.to_datetime(q.date,format='%Y-%m-%d')
    q=q.sort_values([UID,'date'])
    require(np.array_equal(q[UID].to_numpy(),np.repeat(tr[UID].to_numpy(),30)),'Soil IDs mismatch')
    dates=pd.to_datetime(tr.day).to_numpy(dtype='datetime64[D]')[:,None]-np.arange(31,1,-1).astype('timedelta64[D]')
    require(np.array_equal(q.date.to_numpy(dtype='datetime64[D]'),dates.ravel()),'Soil dates mismatch')
    require(np.array_equal(q.soil_grid_id.to_numpy(),np.repeat(tr.soil_grid_id.to_numpy(),30)),'Soil grids mismatch')
    a=q[['swvl1','swvl2']].to_numpy(float).reshape(len(tr),30,2)
    require(np.isfinite(a).all() and ((a>=0)&(a<=1)).all(),'Invalid soil values')
    return a

def extra_features(r,s):
    r=np.asarray(r,float); s=np.asarray(s,float)
    require(r.ndim==2 and r.shape[1]==30 and s.shape==(len(r),30,2),'Invalid window shapes')
    require(np.isfinite(r).all() and (r>=0).all() and np.isfinite(s).all() and ((s>=0)&(s<=1)).all(),'Invalid weather values')
    f={}
    # Fixed, prespecified decay, newest daily value has weight 1.
    for decay in (.85,.95):
        f[f'api30_decay_{int(decay*100)}_mm']=r @ decay**np.arange(29,-1,-1)
    for n in (2,3):
        f[f'rain_max_rolling_{n}d_in30d_mm']=np.lib.stride_tricks.sliding_window_view(r,n,axis=1).sum(axis=-1).max(axis=1)
    streak=np.zeros(len(r),int); longest=streak.copy()
    for j in range(30):
        streak=np.where(r[:,j]>=1,streak+1,0); longest=np.maximum(longest,streak)
    f['rain_longest_wet_streak_30d']=longest
    f['rain_trailing_dry_streak_30d']=(np.cumprod(r[:,::-1]<1,axis=1)).sum(axis=1)
    for j,name in enumerate(('swvl1','swvl2')):
        f[f'{name}_mean_30d']=s[:,:,j].mean(axis=1)
        f[f'{name}_std_30d']=s[:,:,j].std(axis=1,ddof=0)
        f[f'{name}_change_29d']=s[:,-1,j]-s[:,0,j]
    f['surface_minus_subsurface_latest']=s[:,-1,0]-s[:,-1,1]
    result=pd.DataFrame(f)
    require(np.isfinite(result.to_numpy()).all(),'Nonfinite feature')
    return result

def run(root):
    b=root/BASE; ds=b/'dynamic_research_dataset_v1'; sp=b/'dynamic_training_splits_v1'; so=b/'dynamic_soil_moisture_audit_v1'
    out=b/'dynamic_v2_development_features_v1'
    require(not out.exists(),f'Output directory already exists: {out}; preserve it and investigate before rerunning')
    checked(Path(rain.__file__),PIN['rain_helper']); checked(Path(soil.__file__),PIN['soil_helper'])
    m=load_manifest(ds/'complete.json','dataset','PASS_RESEARCH_DATASET')
    sm=load_manifest(sp/'split_complete.json','split','PASS_PROXY_RESEARCH_SPLITS')
    am=load_manifest(so/'soil_audit_complete.json','soil','PASS_SOIL_MOISTURE_REPLAY')
    require(sm['dataset_manifest_sha256']==am['dataset_manifest_sha256']==PIN['dataset'] and m['lag_days']==2 and m['lookback_days']==30,'Manifest chain or window mismatch')
    d=pd.read_csv(checked(ds/'dynamic_research_features.csv',m['output_sha256']['dynamic_research_features.csv']))
    roles=pd.read_csv(checked(sp/'split_assignments.csv',sm['output_sha256']['split_assignments.csv']))
    tr=development(d,roles)
    s=soil_windows(tr,pd.read_csv(checked(so/'soil_daily_replay.csv',am['output_sha256']['soil_daily_replay.csv'])))
    sf=soil.calculate(s,'seven_elapsed_days')
    require(np.isclose(tr[soil.FEATURES].to_numpy(float),sf.to_numpy(),atol=soil.ATOL,rtol=soil.RTOL).all(),'Soil feature replay mismatch')
    flat=(pd.to_datetime(tr.day).to_numpy(dtype='datetime64[D]')[:,None]-np.arange(31,1,-1).astype('timedelta64[D]')).ravel()
    grids=np.repeat(tr.rain_grid_id.to_numpy(int),30)
    years=pd.DatetimeIndex(flat).year.to_numpy(); v=np.full(len(flat),np.nan); raw={}
    for y in sorted(set(years)):
        require(y<=2023,'Protected weather year requested')
        key=f'RF25_ind{y}_rfp25.nc'
        matches=[(p,h) for p,h in m['weather_input_sha256'].items() if PureWindowsPath(p).name==key]
        require(len(matches)==1,f'Ambiguous or absent frozen raw input: {key}')
        rel,h=matches[0]; pp=PureWindowsPath(rel)
        require(not pp.is_absolute() and '..' not in pp.parts and not pp.drive,'Invalid raw input path')
        p=checked(root.joinpath(*pp.parts),h); mask=years==y
        v[mask],_=rain.read_year(p,int(y),flat[mask],grids[mask]); raw[rel]=h
        print(f'Rain {y}: hash and date/grid checks PASS',flush=True)
    r=v.reshape(len(tr),30)
    ok,err=rain.compare(tr,rain.features(r)); require(ok.all(),'Rain feature replay mismatch')
    extra=extra_features(r,s)
    require(not set(extra.columns)&set(tr.columns),'Feature name collision')
    result=pd.concat([tr[[UID]],extra],axis=1)
    out.mkdir(parents=True,exist_ok=False)
    fn='development_extra_features.csv'; result.to_csv(out/fn,index=False)
    summary=extra.agg(['min','max','mean','std']).T.reset_index(names='feature')
    sn='development_feature_summary.csv'; summary.to_csv(out/sn,index=False)
    info={'status':'PASS_DEVELOPMENT_FEATURE_EXPANSION','scope':'V1_PROXY_DEVELOPMENT_ONLY_NOT_APPROVED_LABELS',
          'development_rows':len(tr),'positive_proxies':235,'backgrounds':454,'new_predictors':list(extra.columns),
          'window':'D-31 through D-2 inclusive','rain_replayed_values':int(ok.size),'soil_replayed_values':len(tr)*len(soil.FEATURES),
          'validation_or_test_feature_rows_generated':0,'new_test_predictions':0,'model_fits':0,'labels_changed':False,'splits_changed':False,
          'operational_availability_verified':False,'input_manifest_and_helper_sha256':PIN,'raw_rain_sha256':raw,
          'output_sha256':{n:digest(out/n) for n in (fn,sn)}}
    (out/'development_features_complete.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(info,indent=2)); print('Output:',out)

def self_test():
    r=np.zeros((2,30)); r[0,-4:]=[1,3,0,2]; s=np.full((2,30,2),.3); s[0,-1]=[.5,.4]
    f=extra_features(r,s)
    require(f.shape==(2,13),'Wrong number of features')
    require(np.isclose(f.iloc[0].api30_decay_85_mm,2+3*.85**2+.85**3),'API direction error')
    require(f.iloc[0].rain_max_rolling_2d_in30d_mm==4 and f.iloc[0].rain_max_rolling_3d_in30d_mm==5,'Rolling rainfall error')
    require(f.iloc[0].rain_longest_wet_streak_30d==2 and f.iloc[1].rain_trailing_dry_streak_30d==30,'Streak error')
    require(np.isclose(f.iloc[0].swvl1_change_29d,.2),'Soil change error')
    try: extra_features(r,s*10)
    except ValueError: pass
    else: raise AssertionError('Invalid soil not rejected')
    print('Synthetic API, rolling rainfall, wet/dry streaks, soil change and invalid-input checks: PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path.cwd()); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test: self_test()
    else: run(a.root.resolve())
