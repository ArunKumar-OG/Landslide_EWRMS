"""Read-only weather content preflight. No event extraction or weather coverage approval.
NetCDF classic: scipy; NetCDF4/HDF5: optional netCDF4. Parquet: optional pyarrow.
"""
import argparse, json, re, calendar, hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from scipy.io import netcdf_file
from audit_dynamic_data_readiness import require, read, export, marker, sha
ROOT=Path(__file__).resolve().parent.parent

def txt(x):
    if isinstance(x,bytes): return x.decode('utf8','replace')
    return str(x)
def attrs(v):
    return {k:txt(v.getncattr(k)) for k in v.ncattrs()} if hasattr(v,'ncattrs') else {k:txt(x) for k,x in v._attributes.items()}
def array(v):
    a=np.ma.asarray(v[:]); return np.asarray(a.astype(float).filled(np.nan))
def coordinate(v):
    a=array(v).ravel(); dif=np.diff(a)
    return dict(count=len(a),minimum=float(np.nanmin(a)),maximum=float(np.nanmax(a)),step_min=float(dif.min()) if len(dif) else '',step_max=float(dif.max()) if len(dif) else '',unique=len(np.unique(a)),units=attrs(v).get('units',''))
def time_axis(v,year):
    a=array(v).ravel(); at=attrs(v); unit=at.get('units',''); cal=at.get('calendar','standard').lower()
    r=dict(time_units=unit,calendar=cal,time_count=len(a),time_first_raw=float(a[0]),time_last_raw=float(a[-1]),time_start='',time_end='',full_calendar_year=False,time_status='REVIEW_TIME_ENCODING')
    m=re.fullmatch(r'(days?|hours?|minutes?|seconds?)\s+since\s+(.+)',unit.strip(),re.I)
    if not m or cal not in ('standard','gregorian','proleptic_gregorian'): return r
    try:
        origin=pd.Timestamp(m[2]); u={'day':'D','hour':'h','minute':'min','second':'s'}[m[1].lower().rstrip('s')]
        dates=pd.DatetimeIndex(origin+pd.to_timedelta(a,unit=u)); expected=pd.date_range(f'{year}-01-01',f'{year}-12-31',freq='D')
        normalized=dates.tz_localize(None).normalize() if dates.tz is not None else dates.normalize()
        r.update(time_start=str(dates[0]),time_end=str(dates[-1]),full_calendar_year=bool(normalized.equals(expected) and (len(dates)<2 or np.all(np.diff(dates.asi8)==np.diff(dates.asi8)[0]))),time_status='DECODED_REVIEW_ACCUMULATION_CONVENTION')
    except (ValueError,TypeError,OverflowError): pass
    return r

def inspect_nc(p,rel,year):
    with p.open('rb') as f: magic=f.read(8)
    if magic.startswith(b'CDF'):
        ds=netcdf_file(p,'r',mmap=False); backend='scipy_classic'
    else:
        try: import netCDF4
        except ImportError as e: raise RuntimeError('Non-classic NetCDF; netCDF4 dependency needed') from e
        ds=netCDF4.Dataset(p); backend='netCDF4'; ds.set_auto_maskandscale(False)
    with ds:
        vs=ds.variables; names={k.lower():k for k in vs}
        def find(*keys): return next((names[k] for k in keys if k in names),None)
        t=find('time','day'); lat=find('lat','latitude'); lon=find('lon','longitude'); rain=find('rainfall','rain','rf','precipitation','precip','pr')
        r=dict(relative_path=rel,year=year,backend=backend,status='METADATA_REVIEW',variables='|'.join(vs),global_attributes=json.dumps(attrs(ds)),rain_variable=rain or '')
        for key,n in [('latitude',lat),('longitude',lon)]:
            if n: r.update({key+'_'+k:v for k,v in coordinate(vs[n]).items()})
        if t: r.update(time_axis(vs[t],year))
        if rain:
            v=vs[rain]; at=attrs(v); r.update(rain_dimensions='|'.join(v.dimensions),rain_shape=str(tuple(v.shape)),rain_units=at.get('units',''),rain_attributes=json.dumps(at))
            # Sample three raw slices, not a full weather-value scan. No assumptions about fill or scaling.
            if t and t in v.dimensions:
                axis=v.dimensions.index(t); n=v.shape[axis]; vals=[]
                for i in sorted(set([0,n//2,n-1])):
                    ix=[slice(None)]*len(v.shape); ix[axis]=i
                    a=np.ma.asarray(v[tuple(ix)]).astype(float).filled(np.nan).ravel(); vals.append(a)
                a=np.concatenate(vals); finite=a[np.isfinite(a)]; r.update(sample_raw_count=len(a),sample_raw_finite=len(finite),sample_raw_min=float(finite.min()) if len(finite) else '',sample_raw_max=float(finite.max()) if len(finite) else '')
        if not all([t,lat,lon,rain]): r['status']='REVIEW_VARIABLE_NAMES'
        return r

def time_profile(df):
    rows=[]
    for name in df.columns:
        if not re.search(r'date|time|timestamp|datetime',str(name),re.I): continue
        s=df[name]; nonempty=s.notna() & s.astype(str).str.strip().ne(''); z=s[nonempty]
        # Numeric timestamps require metadata establishing units; do not guess.
        numeric=pd.to_numeric(z,errors='coerce').notna().all() if len(z) else False
        d=pd.to_datetime(z,errors='coerce',utc=True,format='mixed') if len(z) and not numeric else pd.Series([],dtype='datetime64[ns, UTC]')
        valid=d.dropna(); ordered=valid.sort_values(); diff=ordered.diff().dropna().dt.total_seconds()
        rows.append(dict(column=name,nonempty=int(nonempty.sum()),parsed_dates=len(valid),numeric_encoding_review=bool(numeric),first=str(valid.min()) if len(valid) else '',last=str(valid.max()) if len(valid) else '',duplicate_timestamps=int(valid.duplicated().sum()),median_step_seconds=float(diff.median()) if len(diff) else '',max_step_seconds=float(diff.max()) if len(diff) else '',timezone_note='UTC parser; naive timestamps NOT independently verified'))
    return rows

def run(root,out):
    ready=root/'data/processed/dynamic/dynamic_data_readiness_v1'; m=marker(ready/'complete.json'); require(m['status']=='PASS' and m['scope']=='READINESS_ONLY','Readiness marker invalid')
    old=read(ready/'weather_file_candidates.csv'); require(len(old)==m['weather_file_candidates'] and old.bytes.astype(int).sum()==m['weather_candidate_bytes'],'Readiness inventory mismatch')
    raw=root/'data/raw'; nc=[]; grd=[]; soil=[]; dates=[]; previews=[]
    files=sorted((raw/'imd_nc').glob('*.nc'))
    for p in files:
        match=re.fullmatch(r'RF25_ind(\d{4})_rfp25\.nc',p.name,re.I); year=int(match[1]) if match else 0
        try: r=inspect_nc(p,p.relative_to(raw).as_posix(),year)
        except Exception as e: r=dict(relative_path=p.relative_to(raw).as_posix(),year=year,status='READ_ERROR',error=str(e))
        r['bytes']=p.stat().st_size; nc.append(r); print('NC',p.name,r['status'],r.get('time_start',''),r.get('time_end',''),flush=True)
    for p in sorted((raw/'rainfall/rain').glob('*.grd')):
        y=int(p.stem) if p.stem.isdigit() else 0; expected=(365+calendar.isleap(y))*129*135*4 if y else 0
        grd.append(dict(relative_path=p.relative_to(raw).as_posix(),year=y,bytes=p.stat().st_size,expected_bytes_float32_129x135=expected,size_matches=bool(expected and expected==p.stat().st_size),status='SIZE_ONLY_NOT_DECODED'))
    csvs={p.stem:p for p in (raw/'soil_moisture').glob('*.csv') if re.fullmatch(r'\d+_\d+',p.stem)}
    pqs={p.stem:p for p in (raw/'soil_moisture/hourly').glob('*.parquet') if re.fullmatch(r'\d+_\d+',p.stem)}
    ids=sorted(csvs.keys()|pqs.keys()); sample=set(ids[i] for i in np.linspace(0,len(ids)-1,min(6,len(ids)),dtype=int)) if ids else set()
    try: import pyarrow.parquet as pq
    except ImportError: pq=None
    for j,k in enumerate(ids):
        for fmt,paths in [('CSV',csvs),('PARQUET',pqs)]:
            if k not in paths: continue
            p=paths[k]; rel=p.relative_to(raw).as_posix(); r=dict(cell_id=k,format=fmt,relative_path=rel,bytes=p.stat().st_size,paired=k in csvs and k in pqs,sampled=k in sample)
            try:
                if fmt=='CSV':
                    # Audit full CSVs for date range and gaps, not soil moisture units.
                    d=pd.read_csv(p,low_memory=False); r.update(rows=len(d),columns='|'.join(map(str,d.columns)),status='READ_OK')
                elif pq is not None:
                    pf=pq.ParquetFile(p); r.update(rows=pf.metadata.num_rows,columns='|'.join(pf.schema_arrow.names),schema=str(pf.schema_arrow),status='METADATA_OK'); d=pf.read().to_pandas() if k in sample else None
                else:
                    r['status']='PYARROW_NOT_INSTALLED'; d=None
                if d is not None:
                    dates.extend(dict(cell_id=k,format=fmt,**v) for v in time_profile(d))
                    if k in sample:
                        for _,row in d.head(3).iterrows(): previews.append(dict(cell_id=k,format=fmt,row_json=json.dumps({str(a):txt(b) for a,b in row.items()},ensure_ascii=False)))
            except Exception as e: r.update(status='READ_ERROR',error=str(e))
            soil.append(r)
        if (j+1)%100==0: print(f'Soil cell metadata {j+1}/{len(ids)}',flush=True)
    frames={'rainfall_netcdf_metadata.csv':pd.DataFrame(nc),'rainfall_grd_size_audit.csv':pd.DataFrame(grd),'soil_file_metadata.csv':pd.DataFrame(soil),'soil_time_axis_audit.csv':pd.DataFrame(dates),'soil_sample_previews.csv':pd.DataFrame(previews)}
    for n,f in frames.items():
        if f.empty and len(f.columns)==0: f=pd.DataFrame(columns=['status'])
        export(out,n,f)
    summary=dict(status='PASS_AUDIT_COMPLETED',scope='METADATA_AND_TIME_AXIS_REVIEW_ONLY',netcdf_files=len(nc),netcdf_read_errors=sum(r['status']=='READ_ERROR' for r in nc),netcdf_full_year_coordinate_matches=[r['year'] for r in nc if r.get('full_calendar_year')],grd_files=len(grd),paired_soil_ids=len(csvs.keys()&pqs.keys()),csv_only_ids=len(csvs.keys()-pqs.keys()),parquet_only_ids=len(pqs.keys()-csvs.keys()),soil_status_counts=pd.Series([r['status'] for r in soil]).value_counts().to_dict(),parquet_backend_available=pq is not None,sampled_cell_ids=sorted(sample),weather_coverage_verified=False,weather_values_extracted_for_events=0,approved_training_labels=0,output_sha256={n:sha(out/n) for n in frames})
    (out/'complete.json').write_text(json.dumps(summary,indent=2),encoding='utf8'); print(json.dumps(summary,indent=2))

def self_test():
    with TemporaryDirectory() as tmp:
        p=Path(tmp)/'test.nc'
        with netcdf_file(p,'w') as f:
            for name,n in [('time',366),('lat',2),('lon',2)]: f.createDimension(name,n)
            t=f.createVariable('time','i',('time',)); t[:]=np.arange(366); t.units='days since 2020-01-01'
            for name in ['lat','lon']:
                v=f.createVariable(name,'f', (name,)); v[:]=[20,20.25]
            r=f.createVariable('rainfall','f',('time','lat','lon')); r[:]=np.ones((366,2,2)); r.units='mm'
        a=inspect_nc(p,'test.nc',2020); assert a['full_calendar_year'] and a['sample_raw_min']==1 and a['rain_units']=='mm'
        assert not inspect_nc(p,'test.nc',2021)['full_calendar_year']
        d=pd.DataFrame({'date':['2020-01-01','2020-01-02','2020-01-02'],'timestamp':[1,2,3],'moisture':[.1,.2,.3]}); t=time_profile(d); assert t[0]['duplicate_timestamps']==1 and t[1]['numeric_encoding_review']
        export(Path(tmp),'check.csv',pd.DataFrame([a])); print('Synthetic NetCDF date/grid metadata, leap-year check, soil timestamp profile and CSV readback: PASS')

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path,default=ROOT); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    if a.self_test: self_test(); return
    out=a.root/'data/processed/dynamic/dynamic_weather_content_audit_v1'; stage=out.with_name(out.name+'.staging'); require(not out.exists() and not stage.exists(),'Output/staging exists; no overwrite'); stage.mkdir(parents=True); run(a.root,stage); stage.rename(out); print('Output:',out,'| Metadata review only; raw data unchanged')
if __name__=='__main__': main()
