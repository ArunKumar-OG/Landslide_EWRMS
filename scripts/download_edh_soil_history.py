"""Resumable EDH ERA5-Land daily UTC soil moisture acquisition, 2006–2025.
Run from scripts/ beside validate_era5_land_soil_pilot_fixed.py and compare_edh_soil_pilot.py.
No credentials are written; no event labels, static models or CDS archives are changed.
"""
import argparse
import calendar
import json
from pathlib import Path
import shutil
import tempfile
import time
import numpy as np
import pandas as pd
import xarray as xr
import validate_era5_land_soil_pilot_fixed as ref
import compare_edh_soil_pilot as pilot

ROOT=ref.ROOT
URL=pilot.URL
RAW=Path('data/raw/soil_moisture/edh_era5_land_daily')
OUT=Path('data/processed/dynamic/edh_soil_acquisition_v1')
PILOT_MONTH='2023-07'
PILOT_SHA='00b2f491c7fa4abff20cbdff6d1226c7649c30bf7d0f5514db0557c0da7ee94c'
REPORT_SHA='932239e68fc6a0dffdc03176f87922266211b36a3c3a4ea48f97f18928c22a3a'
ACCEPT_TOL=5e-5
MONTHS=[f'{y}-{m:02d}' for y in range(2006,2026) for m in range(1,13)]
NAMES=pilot.NAMES
require=ref.require
sha=ref.sha


def dates(month):
    require(month in MONTHS, f'Month outside acquisition scope: {month}')
    y,m=map(int,month.split('-'))
    return pd.date_range(f'{month}-01',periods=calendar.monthrange(y,m)[1],freq='D')


def extract(ds,name,month,local=False):
    v=ds[name]; axes=[]; expected_dates=dates(month)
    for aliases,expected in [(('valid_time','time'),expected_dates),(('latitude','lat'),ref.LAT),(('longitude','lon'),ref.LON)]:
        found=[n for n in aliases if n in v.dims and n in v.coords]
        require(len(found)==1,f'{name}: missing/ambiguous axis {aliases}')
        n=found[0]; c=v[n]; require(c.dims==(n,),f'{n}: not 1D')
        if n in ('valid_time','time'):
            require(np.issubdtype(c.dtype,np.datetime64),'Time not decoded datetime64')
            ix=pd.DatetimeIndex(c.values)
            require(ix.is_unique and ix.is_monotonic_increasing,'Invalid time axis')
            idx=ix.get_indexer(expected)
            if local: require(ix.equals(expected),'Local month contains wrong dates')
        else:
            x=np.asarray(c.values,dtype=float)
            require(np.isfinite(x).all() and (np.all(np.diff(x)>0) or np.all(np.diff(x)<0)),f'{n}: invalid coordinates')
            idx=pd.Index(x).get_indexer(expected,method='nearest',tolerance=ref.TOL)
            if local: require(len(x)==len(expected) and np.array_equal(x,expected),f'{n}: local grid mismatch')
        require((idx>=0).all() and len(np.unique(idx))==len(expected),f'{n}: requested grid/dates missing')
        v=v.isel({n:idx}); axes.append(n)
    require(v.ndim==3 and set(v.dims)==set(axes),f'{name}: unexpected dimensions')
    require(ref.check_units(v.attrs.get('units','')),f'{name}: incompatible units')
    a=np.asarray(v.transpose(*axes).values,dtype=np.float64)
    require(a.shape==(len(expected_dates),171,261) and not np.isinf(a).any(),f'{name}: shape/infinity failure')
    mask=np.isfinite(a); require(mask.any(axis=(1,2)).all(),f'{name}: empty day')
    z=a[mask]; require(z.min()>=-ref.VALUE_TOL and z.max()<=1+ref.VALUE_TOL,f'{name}: material range violation {z.min()}, {z.max()}')
    if local: require(z.min()>=0 and z.max()<=1,'Local file not normalized')
    meta={'raw_min':float(z.min()),'raw_max':float(z.max()),'normalized_below_zero':int((z<0).sum()),'normalized_above_one':int((z>1).sum())}
    return np.clip(a,0,1),meta


def stats(arrays):
    a,b=[arrays[n] for n in NAMES]; va,vb=np.isfinite(a),np.isfinite(b); joint=va&vb
    require(joint.any(axis=(1,2)).all(),'No paired coverage on at least one day')
    out={'days':len(a),'grid_cells':44631,'joint_valid_values':int(joint.sum()),'joint_valid_cells_every_day':int(joint.all(axis=0).sum()),'min_joint_valid_cells_per_day':int(joint.sum(axis=(1,2)).min()),'layer_mask_mismatches':int((va^vb).sum())}
    for n in NAMES:
        z=arrays[n][np.isfinite(arrays[n])]
        out.update({f'{n}_valid_values':int(z.size),f'{n}_min':float(z.min()),f'{n}_max':float(z.max()),f'{n}_mean':float(z.mean())})
    return out


def filepaths(root,month):
    return root/RAW/month[:4]/f'edh_soil_{month.replace("-","_")}.nc',root/OUT/'months'/f'{month}.json'


def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.json.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8'); tmp.replace(path)


def read_local(path,month):
    with xr.open_dataset(path,engine='scipy') as ds:
        require(ds.attrs.get('source')==URL,'Local source mismatch')
        require(ds.attrs.get('aggregation')=='UTC daily mean, as documented by provider','Local aggregation mismatch')
        require(set(ds.data_vars)==set(NAMES),'Local variables mismatch')
        arrays={n:extract(ds,n,month,local=True)[0] for n in NAMES}
    return arrays


def verify_checkpoint(root,month):
    path,marker=filepaths(root,month)
    if not path.exists() and not marker.exists(): return None
    require(path.is_file() and marker.is_file(),f'Incomplete checkpoint {month}: preserve/move orphan file or marker aside before retrying: {path} | {marker}')
    r=json.loads(marker.read_text(encoding='utf8'))
    require(r['status']=='PASS_MONTH' and r['month']==month and r['source']==URL and r['days']==len(dates(month)) and r['grid_cells']==44631,'Checkpoint metadata mismatch')
    require(r['sha256']==sha(path) and r['bytes']==path.stat().st_size,f'Checksum mismatch {path}; do not overwrite automatically')
    return r


def commit(root,month,arrays,meta,reuse=None):
    path,marker=filepaths(root,month); require(not path.exists() and not marker.exists(),'Refusing overwrite')
    st=stats(arrays); path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        stage=Path(tmp)/path.name
        if reuse is not None: shutil.copyfile(reuse,stage)
        else:
            local=xr.Dataset({n:(('valid_time','latitude','longitude'),arrays[n],{'units':'m3 m-3'}) for n in NAMES},coords={'valid_time':dates(month),'latitude':('latitude',ref.LAT,{'units':'degrees_north'}),'longitude':('longitude',ref.LON,{'units':'degrees_east'})},attrs={'source':URL,'aggregation':'UTC daily mean, as documented by provider','boundary_roundoff_tolerance':ref.VALUE_TOL})
            local.to_netcdf(stage,engine='scipy')
        check=read_local(stage,month)
        for n in NAMES: require(np.array_equal(arrays[n],check[n],equal_nan=True),f'{n}: output readback mismatch')
        r=dict(status='PASS_MONTH',month=month,source=URL,origin='PILOT_REUSED' if reuse else 'EDH_DOWNLOAD',bytes=stage.stat().st_size,sha256=sha(stage),**st)
        for n in NAMES: r.update({f'{n}_{k}':v for k,v in meta[n].items()})
        stage.replace(path)
        write_json(marker,r)
    return r


def reuse_pilot(root):
    old=verify_checkpoint(root,PILOT_MONTH)
    if old is not None: return old
    base=root/pilot.OUT; src=base/'edh_soil_2023_07.nc'; report=base/'cross_source_comparison.csv'
    require(src.is_file() and report.is_file(),'Existing EDH pilot output missing')
    require(sha(src)==PILOT_SHA and sha(report)==REPORT_SHA,'EDH pilot fingerprints differ from reviewed production run')
    require(sha(root/ref.ARCHIVE)==pilot.REFERENCE_SHA,'CDS pilot fingerprint differs')
    rec=json.loads((base/'complete.json').read_text(encoding='utf8'))
    require(rec['source']==URL and rec['scope']=='JULY_2023_ONLY' and rec['output_sha256'][src.name]==PILOT_SHA and rec['output_sha256'][report.name]==REPORT_SHA,'Pilot marker mismatch')
    f=pd.read_csv(report); require(len(f)==2 and set(f.variable)==set(NAMES),'Pilot report schema mismatch')
    require((f.missing_mask_mismatches==0).all() and (f.common_valid==1366108).all() and (f.max_abs_difference<=ACCEPT_TOL).all() and np.isfinite(f.max_abs_difference).all(),'Pilot not within revised acceptance criterion')
    arrays=read_local(src,PILOT_MONTH); require(stats(arrays)['joint_valid_values']==1366108,'Pilot coverage mismatch')
    meta={n:{k:(int(f.set_index('variable').loc[n,k]) if k.startswith('normalized') else float(f.set_index('variable').loc[n,k])) for k in ('raw_min','raw_max','normalized_below_zero','normalized_above_one')} for n in NAMES}
    r=commit(root,PILOT_MONTH,arrays,meta,reuse=src)
    write_json(root/OUT/'pilot_acceptance.json',dict(original_status=rec['status'],original_tolerance=rec['comparison_tolerance'],revised_tolerance=ACCEPT_TOL,decision='ACCEPT_JULY_ONLY_FOR_CONSISTENT_EDH_ACQUISITION',pilot_sha256=PILOT_SHA,report_sha256=REPORT_SHA,cds_sha256=pilot.REFERENCE_SHA))
    return r


def summarize(root,records):
    out=root/OUT; out.mkdir(parents=True,exist_ok=True)
    f=pd.DataFrame([records[m] for m in MONTHS if m in records]); target=out/'monthly_acquisition_summary.csv'; tmp=target.with_suffix('.csv.tmp'); f.to_csv(tmp,index=False); tmp.replace(target)
    days=sum(r['days'] for r in records.values()); done=len(records)==240
    require(not done or days==7305,'Historical date count mismatch')
    s=dict(status='PASS_FULL_ACQUISITION' if done else 'PARTIAL_ACQUISITION',source=URL,months_validated=len(records),months_remaining=240-len(records),days_validated=days,bytes_validated=sum(r['bytes'] for r in records.values()),approved_training_labels=0,event_coverage_verified=False,summary_sha256=sha(target))
    write_json(out/'progress.json',s)
    if done: write_json(out/'complete.json',s)
    return s


def download(ds,root,month):
    arrays={}; meta={}
    for n in NAMES:
        print(f'  Reading {n} for {month}',flush=True)
        arrays[n],meta[n]=extract(ds,n,month)
    return commit(root,month,arrays,meta)


def run(root,selected,status_only=False):
    root=Path(root).resolve(); require(root.is_dir(),'Project root missing')
    records={}
    for m in MONTHS:
        r=verify_checkpoint(root,m)
        if r is not None: records[m]=r
    if status_only:
        print(json.dumps(dict(months_validated=len(records),months_remaining=240-len(records),days_validated=sum(r['days'] for r in records.values())),indent=2)); return
    if PILOT_MONTH not in records: records[PILOT_MONTH]=reuse_pilot(root)
    require((root/OUT/'pilot_acceptance.json').is_file(),'Pilot acceptance record missing; review checkpoint')
    todo=[m for m in selected if m not in records]
    print(f'Validated existing months: {len(records)}; requested missing months: {len(todo)}',flush=True)
    needed=sum(len(dates(m))*44631*2*8+65536 for m in todo)
    require(shutil.disk_usage(root).free>needed+1024**3,'Insufficient free space for requested months plus 1 GiB margin')
    summarize(root,records)
    if todo:
        import dask
        # Same authenticated Zarr interface as the successful July comparison.
        # Synchronous scheduler limits Dask task concurrency; remote client may still batch reads.
        with dask.config.set(scheduler='synchronous'):
            with xr.open_dataset(URL,engine='zarr',zarr_format=3,chunks={},storage_options={'client_kwargs':{'trust_env':True}}) as ds:
                for i,m in enumerate(todo,1):
                    print(f'[{i}/{len(todo)}] {m}',flush=True)
                    # Do not blindly retry authentication, quota or scientific failures.
                    # If a network error occurs, rerun the same command after checking it.
                    r=download(ds,root,m); records[m]=r; summarize(root,records)
                    print(f'  PASS | {r["days"]} days | {r["joint_valid_values"]:,} paired values | {r["bytes"]:,} bytes',flush=True)
    print(json.dumps(summarize(root,records),indent=2)); print('Output:',root/RAW)


def self_test():
    month='2024-02'; t=dates(month); require(len(t)==29 and len(dates('2023-02'))==28 and sum(len(dates(m)) for m in MONTHS)==7305,'Calendar failure')
    a=np.full((29,171,261),.3); a[:,0,0]=np.nan; a[0,1,1]=-1e-20
    ds=xr.Dataset({n:(('time','lat','lon'),a[:,::-1,:],{'units':'m3 m-3'}) for n in NAMES},coords={'time':t,'lat':ref.LAT[::-1],'lon':ref.LON})
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); r=download(ds,root,month); require(r['days']==29 and r['swvl1_normalized_below_zero']==1 and r['joint_valid_values']==29*44630,'Synthetic statistics failure')
        require(verify_checkpoint(root,month)==r,'Resume verification failed')
        require(summarize(root,{month:r})['status']=='PARTIAL_ACQUISITION','Progress failure')
        path,_=filepaths(root,month)
        with path.open('ab') as f: f.write(b'bad')
        try: verify_checkpoint(root,month)
        except ValueError: pass
        else: raise AssertionError('Corruption accepted')
    for bad in (ds.isel(time=slice(1,None)),ds.assign_coords(lon=ref.LON+.02),ds.assign(swvl2=ds.swvl2.assign_attrs(units='percent'))):
        try: extract(bad,'swvl2',month)
        except ValueError: pass
        else: raise AssertionError('Invalid dataset accepted')
    print('Synthetic calendar, grid/date/unit rejection, normalization, paired mask, NetCDF readback, checkpoint resume and checksum rejection: PASS')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=ROOT)
    g=p.add_mutually_exclusive_group(required=True); g.add_argument('--self-test',action='store_true'); g.add_argument('--month',choices=MONTHS); g.add_argument('--year',type=int,choices=range(2006,2026)); g.add_argument('--all',action='store_true'); g.add_argument('--status',action='store_true')
    a=p.parse_args()
    if a.self_test: return self_test()
    selected=MONTHS if a.all else [a.month] if a.month else [m for m in MONTHS if m.startswith(str(a.year))] if a.year else []
    run(a.root,selected,a.status)

if __name__=='__main__': main()
