"""Independent soil moisture replay for the retrospective research dataset.
Run from the Landslide_ML root. Does not change inputs or train any model.
Dependencies: numpy, pandas, xarray, existing NetCDF backend.
"""
import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path, PureWindowsPath
import numpy as np
import pandas as pd
import xarray as xr

DYNAMIC = Path('data/processed/dynamic')
DATASET = DYNAMIC/'dynamic_research_dataset_v1'
OUTPUT = DYNAMIC/'dynamic_soil_moisture_audit_v1'
UID = 'weather_unit_id'
LAYERS = ('swvl1', 'swvl2')
FEATURES = [f'{v}_{s}' for v in LAYERS for s in ('latest','mean_3d','mean_7d','mean_14d','change_7d')]
ATOL, RTOL = 1e-6, 1e-7
WIDTH = 261
LAT0, LON0 = 21.0, 72.0
RULES = {'within_7_daily_values': 7, 'seven_elapsed_days': 8}


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify(path, expected):
    require(path.is_file(), f'Missing file: {path}')
    require(digest(path) == expected, f'SHA-256 mismatch: {path}')


def manifest(folder, name, status, files):
    path = folder/name
    m = json.loads(path.read_text(encoding='utf-8-sig'))
    require(m['status']==status, f'Unexpected status in {path}')
    require(set(m['output_sha256'])==set(files), f'Unexpected output list in {path}')
    for f,h in m['output_sha256'].items():
        verify(folder/f,h)
    return m,digest(path)


def preflight(folder):
    m,mh=manifest(folder,'complete.json','PASS_RESEARCH_DATASET',[
        'candidate_source_links.csv','inventory_proxy_screen.csv','background_sampling_coverage.csv',
        'dynamic_research_features.csv','annual_evidence_counts.csv'])
    d=pd.read_csv(folder/'dynamic_research_features.csv')
    l=pd.read_csv(folder/'candidate_source_links.csv')
    require(m['lag_days']==2 and m['lookback_days']==30,'Unexpected window definition')
    require(set(FEATURES)=={f for f in m['predictors'] if f.startswith('swvl')},'Soil schema mismatch')
    require(len(d)==m['case_grid_days']+m['background_grid_days'] and len(l)==m['source_links'],'Row count mismatch')
    require(d[UID].notna().all() and d[UID].is_unique,'Duplicate/missing unit ID')
    require(set(d.target_reported_event_proxy)=={0,1} and d.target_reported_event_proxy.sum()==m['case_grid_days'],'Unexpected proxy targets')
    require(d.approved_training_label.eq(False).all(),'Unexpected approved labels')
    require(d.soil_grid_id.notna().all() and (d.soil_grid_id>=0).all() and (d.soil_grid_id%1==0).all(),'Invalid grid ID')
    dates=pd.DatetimeIndex(pd.to_datetime(d.day,format='%Y-%m-%d'))
    require((pd.to_datetime(d.window_start).to_numpy()==(dates-pd.Timedelta(days=31)).to_numpy()).all(),'Window start mismatch')
    require((pd.to_datetime(d.window_end).to_numpy()==(dates-pd.Timedelta(days=2)).to_numpy()).all(),'Window end mismatch')
    old=d[FEATURES].to_numpy(float)
    require(np.isfinite(old).all(),'Non-finite stored soil predictors')
    for f in FEATURES:
        lo=-1 if 'change' in f else 0
        require(d[f].between(lo,1).all(),f'Stored predictor outside physical bounds: {f}')
    pos=d.loc[d.target_reported_event_proxy.eq(1)].set_index(UID)
    require(set(l[UID])==set(pos.index),'Source coverage mismatch')
    # Inferred independently from the source links; every monthly raw grid is
    # checked against this actual coordinate origin/spacing before reading.
    y=(l.latitude.to_numpy(float)-LAT0)*10
    x=(l.longitude.to_numpy(float)-LON0)*10
    require(np.isfinite(y).all() and np.isfinite(x).all(),'Non-finite source coordinates')
    iy,ix=np.rint(y).astype(int),np.rint(x).astype(int)
    require((np.abs(y-iy)<.5-1e-9).all() and (np.abs(x-ix)<.5-1e-9).all(),'Ambiguous source grid midpoint')
    require((iy>=0).all() and ((ix>=0)&(ix<WIDTH)).all(),'Source outside inferred grid')
    require(np.array_equal(iy*WIDTH+ix,l.soil_grid_id.to_numpy(int)),'Source soil grid mapping mismatch')
    for col in ('day','rain_grid_id','soil_grid_id'):
        require(np.array_equal(l[col].to_numpy(),pos.loc[l[UID],col].to_numpy()),f'Source link mismatch: {col}')
    neg=d.loc[d.target_reported_event_proxy.eq(0)]
    require(neg.anchor_unit_id.isin(pos.index).all(),'Missing background anchor')
    for col in ('year','rain_grid_id','soil_grid_id'):
        require(np.array_equal(neg[col].to_numpy(),pos.loc[neg.anchor_unit_id,col].to_numpy()),f'Background anchor mismatch: {col}')
    return d,dates,m,mh


def axis(ds, names):
    a=[v for v in ds.coords if v.lower() in names and ds[v].ndim==1]
    require(len(a)==1,f'Cannot uniquely identify {names}: {list(ds.coords)}')
    return a[0]


def units_ok(units):
    u=str(units).lower().replace(' ','').replace('³','3').replace('−','-').replace('**','').replace('^','')
    return u in {'m3m-3','m3/m3','m3m3-1','1','dimensionless','m3m−3','m3m3'} - {'m3m3'}


def read_month(path, month, days, ids, expected_lat=None):
    with xr.open_dataset(path,decode_times=True,mask_and_scale=True) as ds:
        t=axis(ds,{'time','valid_time','date','day'})
        lat=axis(ds,{'latitude','lat'}); lon=axis(ds,{'longitude','lon'})
        dims=[ds[v].dims[0] for v in (t,lat,lon)]
        require(len(set(dims))==3,'Non-independent coordinates')
        yy=np.asarray(ds[lat].values,dtype=float); xx=np.asarray(ds[lon].values,dtype=float)
        sy,sx=np.argsort(yy),np.argsort(xx)
        require(len(xx)==WIDTH and np.allclose(xx[sx],LON0+np.arange(WIDTH)*.1,rtol=0,atol=2e-5),f'Unexpected longitude grid: {path}')
        require(np.allclose(yy[sy],LAT0+np.arange(len(yy))*.1,rtol=0,atol=2e-5),f'Unexpected latitude grid: {path}')
        require(expected_lat is None or len(yy)==expected_lat,f'Latitude grid size changed: {path}')
        ids=np.asarray(ids,dtype=np.int64)
        require(((ids>=0)&(ids<len(yy)*WIDTH)).all(),f'Soil grid ID out of bounds: {path}')
        raw=ds[t].values
        require(np.issubdtype(raw.dtype,np.datetime64),f'Unsupported decoded time: {path}')
        raw_dates=pd.DatetimeIndex(raw); dates=raw_dates.normalize()
        p=pd.Period(month,freq='M'); expected=pd.date_range(p.start_time,p.end_time.normalize(),freq='D')
        require(dates.is_unique and dates.sort_values().equals(expected),f'Expected one daily record per calendar day: {path}')
        ix=dates.get_indexer(pd.DatetimeIndex(days))
        require((ix>=0).all(),f'Required date missing: {path}')
        values=[]; metadata={}
        for layer in LAYERS:
            names=[v for v in ds.data_vars if v.lower()==layer]
            require(len(names)==1,f'Missing/ambiguous {layer}: {path}')
            var=ds[names[0]]
            # Do not silently average extra dimensions. A singleton may be
            # removed without changing measurements.
            for dim in set(var.dims)-set(dims):
                require(var.sizes[dim]==1,f'Non-singleton extra dimension {dim}: {path}')
                var=var.isel({dim:0},drop=True)
            require(set(var.dims)==set(dims),f'Unexpected variable dimensions: {path}')
            units=var.attrs.get('units','')
            require(units_ok(units),f'Unrecognized units {units!r} for {layer}: {path}')
            a=np.asarray(var.transpose(*dims).values)
            v=np.asarray(a[ix,sy[ids//WIDTH],sx[ids%WIDTH]],dtype=np.float64)
            require(np.isfinite(v).all() and ((v>=0)&(v<=1)).all(),f'Invalid sampled {layer}: {path}')
            values.append(v); metadata[layer]={'variable':names[0],'units':str(units)}
        return np.column_stack(values),{'latitude_count':len(yy),'longitude_count':len(xx),
            'latitude_native_ascending':bool(yy[0]<yy[-1]),'longitude_native_ascending':bool(xx[0]<xx[-1]),
            'time_coordinate':t,'time_first_raw':str(raw[0]),'time_last_raw':str(raw[-1]),'layers':metadata}


def calculate(daily, rule):
    a=np.asarray(daily,dtype=np.float64)
    require(a.ndim==3 and a.shape[1:]==(30,2),'Expected n x 30 x 2 daily values')
    require(np.isfinite(a).all() and ((a>=0)&(a<=1)).all(),'Missing or invalid soil moisture')
    f={}
    for j,v in enumerate(LAYERS):
        f[f'{v}_latest']=a[:,-1,j]
        for n in (3,7,14): f[f'{v}_mean_{n}d']=a[:,-n:,j].mean(axis=1)
        f[f'{v}_change_7d']=a[:,-1,j]-a[:,-RULES[rule],j]
    return pd.DataFrame(f,columns=FEATURES)


def compare(d,daily):
    old=d[FEATURES].to_numpy(float)
    results={}
    for rule in RULES:
        replay=calculate(daily,rule)
        new=replay.to_numpy(float)
        ok=np.isclose(old,new,atol=ATOL,rtol=RTOL)
        results[rule]=(replay,ok,np.abs(old-new))
    # Only a single globally consistent definition may pass. No per-row or
    # per-layer choice, tolerance widening, or silent changes to predictors.
    passing=[r for r,(_,ok,_) in results.items() if ok.all()]
    chosen=passing[0] if len(passing)==1 else min(RULES,key=lambda r:int((~results[r][1]).sum()))
    return chosen,len(passing)==1,results


def audit(root,out):
    d,dates,m,mh=preflight(root/DATASET)
    print(f'Dataset checksums, windows and source/anchor grid mapping: PASS ({len(d)} rows)',flush=True)
    a,ah=manifest(root/DYNAMIC/'dynamic_weather_audit_v1','audit_complete.json','PASS_RAINFALL_REPLAY',[
        'rainfall_replay_audit.csv','extreme_weather_audit.csv','extreme_daily_rainfall.csv'])
    require(a['dataset_manifest_sha256']==mh and a['rows']==len(d) and a['failed_feature_values']==0 and a['failed_rows']==0,'Rainfall audit mismatch')
    flat_dates=(dates.to_numpy(dtype='datetime64[D]')[:,None]-np.arange(31,1,-1).astype('timedelta64[D]')).reshape(-1)
    flat_ids=np.repeat(d.soil_grid_id.to_numpy(int),30)
    months=pd.DatetimeIndex(flat_dates).strftime('%Y-%m').to_numpy()
    daily=np.full((len(flat_dates),2),np.nan)
    raw_hashes=m['weather_input_sha256']; metadata={}; nlat=None
    for month in sorted(set(months)):
        name=f'edh_soil_{month.replace("-","_")}.nc'
        matches=[(k,h) for k,h in raw_hashes.items() if PureWindowsPath(k).name==name]
        require(len(matches)==1,f'Missing/ambiguous raw hash: {name}')
        rel,h=matches[0]; path=root.joinpath(*PureWindowsPath(rel).parts)
        verify(path,h)
        mask=months==month
        daily[mask],meta=read_month(path,month,flat_dates[mask],flat_ids[mask],nlat)
        nlat=meta['latitude_count']; metadata[month]=meta
        require(int(d.soil_grid_id.max())<nlat*WIDTH,'Dataset contains grid ID outside raw latitude extent')
        print(f'Soil month {month}: SHA-256 and grid/date checks PASS; {int(mask.sum())} paired daily selections',flush=True)
    daily=daily.reshape(len(d),30,2)
    rule,unique,results=compare(d,daily)
    replay,ok,errors=results[rule]
    result=d[[UID,'day','soil_grid_id','rain_grid_id','window_start','window_end','target_reported_event_proxy']].copy()
    result['soil_features_pass']=ok.all(axis=1)
    result['failed_predictors']=[';'.join(f for f,valid in zip(FEATURES,row) if not valid) for row in ok]
    result['max_absolute_feature_difference']=errors.max(axis=1)
    for f in FEATURES:
        result[f'stored_{f}']=d[f]; result[f'replayed_{f}']=replay[f]
    per=pd.DataFrame([{'predictor':f,'failed_values':int((~ok[:,j]).sum()),'max_absolute_difference':float(errors[:,j].max())} for j,f in enumerate(FEATURES)])
    detail=pd.DataFrame({UID:np.repeat(d[UID].to_numpy(),30),'date':pd.to_datetime(flat_dates),
        'soil_grid_id':flat_ids,'swvl1':daily[:,:,0].reshape(-1),'swvl2':daily[:,:,1].reshape(-1)})
    files={'soil_moisture_replay_audit.csv':result,'soil_predictor_summary.csv':per,'soil_daily_replay.csv':detail}
    for f,frame in files.items(): frame.to_csv(out/f,index=False)
    passed=unique and bool(ok.all())
    report={'status':'PASS_SOIL_MOISTURE_REPLAY' if passed else 'FAIL_SOIL_MOISTURE_REPLAY',
        'dataset_manifest_sha256':mh,'rainfall_audit_manifest_sha256':ah,'rows':len(d),'predictors':FEATURES,
        'feature_values_checked':int(ok.size),'daily_layer_values_checked':int(daily.size),
        'failed_feature_values':int((~ok).sum()),'failed_rows':int((~ok.all(axis=1)).sum()),
        'maximum_absolute_difference':float(errors.max()),'absolute_tolerance_m3_m3':ATOL,'relative_tolerance':RTOL,
        'raw_soil_files_verified':len(metadata),'raw_soil_metadata':metadata,
        'change_7d_rule':rule,'change_definition_uniquely_reproduced':unique,
        'change_rule_diagnostics':{r:{'failed_feature_values':int((~o).sum()),'max_absolute_difference':float(e.max())} for r,(_,o,e) in results.items()},
        'soil_moisture_replayed':passed,'weather_date_label_convention_verified':False,'operational_availability_verified':False,
        'approved_training_labels':0,'model_trained_in_this_audit':False,
        'output_sha256':{f:digest(out/f) for f in files}}
    (out/'soil_audit_complete.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='raw_soil_metadata'},indent=2)); print('Output:',out)
    return passed


def self_test():
    a=np.stack([np.arange(30)/100,np.arange(30)/200],axis=-1)[None,:,:]
    f=calculate(a,'within_7_daily_values')
    require(np.isclose(f.swvl1_latest.iloc[0],.29) and np.isclose(f.swvl1_mean_3d.iloc[0],.28) and np.isclose(f.swvl1_mean_14d.iloc[0],.225),'Feature calculation failed')
    require(np.isclose(f.swvl1_change_7d.iloc[0],.06),'Change calculation failed')
    rule,unique,_=compare(f,a); require(unique and rule=='within_7_daily_values','Change convention detection failed')
    g=calculate(a,'seven_elapsed_days'); require(compare(g,a)[:2]==('seven_elapsed_days',True),'Elapsed convention detection failed')
    g.loc[0,'swvl1_latest']=.9; require(not compare(g,a)[1],'Mismatch not rejected')
    for invalid in (np.nan,-.1,1.1):
        bad=a.copy(); bad[0,0,0]=invalid
        try: calculate(bad,'within_7_daily_values')
        except ValueError: pass
        else: raise AssertionError('Invalid values not rejected')
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'test.nc'; days=pd.date_range('2020-02-01','2020-02-29')
        yy=LAT0+np.arange(2)[::-1]*.1; xx=LON0+np.arange(WIDTH)[::-1]*.1
        data=np.zeros((WIDTH,29,2),dtype=np.float32); data[WIDTH-1-10,28,0]=.375
        ds=xr.Dataset({v:(('longitude','valid_time','latitude'),data*(1 if v=='swvl1' else .5),{'units':'m**3 m**-3'}) for v in LAYERS},coords={'valid_time':days,'latitude':yy,'longitude':xx})
        ds.to_netcdf(path); ds.close()
        v,_=read_month(path,'2020-02',['2020-02-29','2020-02-28'],[WIDTH+10,WIDTH+10])
        require(np.array_equal(v,[[.375,.1875],[0,0]]),'Reversed-grid or leap-day selection failed')
        verify(path,digest(path))
        try: verify(path,'0'*64)
        except ValueError: pass
        else: raise AssertionError('Hash mismatch not rejected')
    print('Synthetic soil features, change definitions, reversed grid, leap day, physical bounds and hash checks: PASS')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--self-test',action='store_true');args=p.parse_args()
    if args.self_test: self_test(); return 0
    root=args.root.resolve();out=root/OUTPUT;out.mkdir(parents=True,exist_ok=True)
    status=out/'soil_audit_complete.json';status.write_text(json.dumps({'status':'RUNNING_OR_INCOMPLETE'})+'\n',encoding='utf-8')
    try: return 0 if audit(root,out) else 1
    except Exception as e:
        status.write_text(json.dumps({'status':'FAIL_AUDIT','error':str(e)},indent=2)+'\n',encoding='utf-8');print('AUDIT FAILED:',e);return 1

if __name__=='__main__': raise SystemExit(main())
