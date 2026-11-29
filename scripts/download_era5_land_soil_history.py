"""Resumable monthly ERA5-Land retrieval and validation, 2006–2025. Run one instance only."""
import argparse
import calendar
import time
from datetime import date
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import zipfile
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = Path('data/raw/soil_moisture/era5_land_daily/2023/era5_land_sm_2023_07.zip')
OUT = Path('data/processed/dynamic/era5_land_soil_pilot_v1')
EXPECTED = {'swvl1': 1, 'swvl2': 2}

LAT = np.linspace(21, 38, 171)
LON = np.linspace(72, 98, 261)
TOL = 5e-5
VALUE_TOL = 1e-7  # Absolute m3/m3 tolerance for tiny boundary roundoff only.


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def choose_engine(path):
    with path.open('rb') as f:
        magic = f.read(8)
    if magic.startswith(b'CDF'):
        return 'scipy'
    if magic == b'\x89HDF\r\n\x1a\n':
        require(importlib.util.find_spec('netCDF4') is not None,
                'HDF5/NetCDF4 file: netCDF4 is required in this environment')
        return 'netcdf4'
    raise ValueError('Unrecognized NetCDF signature')


def coord(ds, aliases, expected, units):
    names = [n for n in aliases if n in ds.coords]
    require(len(names) == 1, f'Expected one coordinate among {aliases}; found {names}')
    name = names[0]
    c = ds[name]
    require(c.ndim == 1 and c.dims == (name,), f'{name}: expected 1D dimension coordinate')
    v = np.asarray(c.values, dtype=float)
    require(np.isfinite(v).all() and len(v) == len(expected), f'{name}: wrong grid size or nonfinite coordinates')
    require(np.all(np.diff(v) > 0) or np.all(np.diff(v) < 0), f'{name}: nonmonotone coordinate')
    require(np.allclose(np.sort(v), expected, atol=TOL, rtol=0), f'{name}: extent/resolution mismatch')
    u = str(c.attrs.get('units', '')).lower().strip()
    require(u in units, f'{name}: unexpected coordinate units {u!r}')
    return name, v


def check_units(u):
    # ERA/CF spellings of volumetric water fraction; do not silently convert percent.
    x = str(u).lower().replace('³', '3').replace('⁻', '-').replace('−', '-').replace('**', '').replace('^', '').replace('{', '').replace('}', '').replace(' ', '')
    return x in {'m3m-3', 'm3/m3', 'm3.m-3', 'm3·m-3'}


def inspect_nc(p, member, dates):
    engine = choose_engine(p)
    with xr.open_dataset(p, engine=engine, decode_times=True, mask_and_scale=True) as ds:
        vs = [n for n in EXPECTED if n in ds.data_vars]
        require(len(vs) == 1, f'{member}: expected exactly one of {list(EXPECTED)}, found {vs}; variables={list(ds.data_vars)}')
        name = vs[0]
        v = ds[name]
        units = str(v.attrs.get('units', ''))
        require(check_units(units), f'{name}: unexpected/missing soil water units {units!r}')
        la, lat = coord(ds, ('latitude', 'lat'), LAT, {'degrees_north','degree_north','degrees_n','degree_n','degreesn','degreen'})
        lo, lon = coord(ds, ('longitude', 'lon'), LON, {'degrees_east','degree_east','degrees_e','degree_e','degreese','degreee'})
        ts = [n for n in ('valid_time','time','date') if n in ds.coords and n in v.dims]
        require(len(ts) == 1, f'{name}: ambiguous or missing time dimension: {ts}')
        t = ts[0]
        require(ds[t].dims == (t,), f'{name}: non-1D time coordinate')
        require(set(v.dims) == {t,la,lo} and v.ndim == 3, f'{name}: unexpected dimensions {v.dims}; inspect rather than silently squeeze')
        require(np.issubdtype(ds[t].dtype, np.datetime64), f'{name}: time coordinate not decoded to datetime64')
        times = pd.DatetimeIndex(ds[t].values)
        require(times.normalize().equals(dates), f'{name}: missing, duplicate, disordered or out-of-month dates')
        require((times == times.normalize()).all(), f'{name}: inconsistent timestamp hour')
        # Canonical south-to-north/west-to-east ordering for layer comparisons.
        a = np.asarray(v.transpose(t,la,lo).sortby(la).sortby(lo).values, dtype=np.float64)
        require(a.shape == (len(dates),171,261), f'{name}: incorrect shape {a.shape}')
        require(not np.isinf(a).any(), f'{name}: infinite values')
        valid = np.isfinite(a)
        require(valid.any(axis=(1,2)).all(), f'{name}: at least one day has no valid cells')
        z = a[valid]
        raw_min, raw_max = float(z.min()), float(z.max())
        require(raw_min >= -VALUE_TOL and raw_max <= 1 + VALUE_TOL,
                f'{name}: values outside 0–1 m3/m3 beyond tolerance {VALUE_TOL} (min={raw_min}, max={raw_max})')
        low = valid & (a < 0)
        high = valid & (a > 1)
        a[low] = 0.0
        a[high] = 1.0
        z = a[valid]
        counts = valid.sum(axis=(1,2))
        rows = []
        for i, d in enumerate(times):
            vals = a[i][valid[i]]
            rows.append(dict(variable=name, date=str(d.date()), timestamp=str(d), valid_cells=int(counts[i]), missing_cells=int(a[i].size-counts[i]), valid_percent=100*float(counts[i])/a[i].size, minimum=float(vals.min()), maximum=float(vals.max()), mean=float(vals.mean()), normalized_below_zero=int(low[i].sum()), normalized_above_one=int(high[i].sum())))
        meta = dict(variable=name, layer=EXPECTED[name], member=member, member_sha256=sha(p), backend=engine, units=units,
                    time_coordinate=t, first_timestamp=str(times[0]), last_timestamp=str(times[-1]), days=len(times),
                    latitude_count=len(lat), longitude_count=len(lon), latitude_min=float(lat.min()), latitude_max=float(lat.max()),
                    longitude_min=float(lon.min()), longitude_max=float(lon.max()), resolution_degrees=0.1,
                    total_values=int(a.size), valid_values=int(valid.sum()), missing_values=int(a.size-valid.sum()),
                    raw_min_valid=raw_min, raw_max_valid=raw_max, value_tolerance=VALUE_TOL,
                    normalized_below_zero=int(low.sum()), normalized_above_one=int(high.sum()),
                    min_valid=float(z.min()), max_valid=float(z.max()), mean_valid=float(z.mean()),
                    cells_valid_every_day=int(valid.all(axis=0).sum()), cells_valid_any_day=int(valid.any(axis=0).sum()),
                    cell_methods=str(v.attrs.get('cell_methods','')), long_name=str(v.attrs.get('long_name','')),
                    variable_attributes_json=json.dumps(v.attrs, default=str), global_attributes_json=json.dumps(ds.attrs, default=str))
        return meta, rows, valid, times, np.sort(lat), np.sort(lon)


def validate(archive, dates):
    require(archive.is_file(), f'Missing archive: {archive}')
    digest = sha(archive)
    results = {}
    with TemporaryDirectory(prefix='era5_soil_pilot_') as tmp, zipfile.ZipFile(archive) as z:
        require(z.testzip() is None, 'ZIP CRC check failed')
        members = [i for i in z.infolist() if not i.is_dir() and i.filename.lower().endswith('.nc')]
        require(len(members)==2 and len({i.filename for i in members})==2, 'Expected exactly two distinct .nc members')
        require(all(0<i.file_size<200*1024**2 for i in members), 'Unexpected member size')
        for i,m in enumerate(members):
            # Never extract using archive-provided paths.
            p=Path(tmp)/f'layer_{i}.nc'
            with z.open(m) as src, p.open('wb') as dst:
                shutil.copyfileobj(src,dst)
            r=inspect_nc(p,m.filename,dates)
            name=r[0]['variable']
            require(name not in results, f'Duplicate variable {name}')
            results[name]=r
    require(set(results)==set(EXPECTED), 'Missing soil layer')
    a,b=(results[n] for n in EXPECTED)
    require(a[3].equals(b[3]), 'Layer timestamps differ')
    require(np.allclose(a[4],b[4],atol=TOL,rtol=0) and np.allclose(a[5],b[5],atol=TOL,rtol=0), 'Layer coordinate grids differ')
    joint=a[2]&b[2]
    require(joint.any(axis=(1,2)).all(), 'At least one day has no joint valid cells')
    require(sha(archive)==digest,'Archive changed during validation')
    meta=pd.DataFrame([a[0],b[0]])
    day=pd.DataFrame(a[1]+b[1])
    jointday=pd.DataFrame({'date':dates.strftime('%Y-%m-%d'),'joint_valid_cells':joint.sum(axis=(1,2)), 'joint_missing_cells':171*261-joint.sum(axis=(1,2))})
    summary=dict(status='PASS_MONTH_CONTENT',scope='MONTH_ARCHIVE_ONLY',archive_sha256=digest,archive_bytes=archive.stat().st_size,
                 variables=list(EXPECTED),days=len(dates),latitude_points=171,longitude_points=261,grid_cells=171*261,
                 layer_grid_time_match=True, value_tolerance=VALUE_TOL,
                 normalized_below_zero={n:int(results[n][0]['normalized_below_zero']) for n in EXPECTED},
                 normalized_above_one={n:int(results[n][0]['normalized_above_one']) for n in EXPECTED},
                 joint_valid_values=int(joint.sum()), joint_valid_cells_every_day=int(joint.all(axis=0).sum()),
                 joint_valid_cells_any_day=int(joint.any(axis=0).sum()), layer_validity_mismatch_values=int((a[2]^b[2]).sum()),
                 district_coverage_verified=False, event_coverage_verified=False, request_timezone_independently_verified=False,
                 request_sampling_frequency_independently_verified=False, approved_training_labels=0)
    return {'layer_metadata.csv':meta,'daily_value_audit.csv':day,'joint_daily_coverage.csv':jointday},summary


DATASET = 'derived-era5-land-daily-statistics'
RAW = Path('data/raw/soil_moisture/era5_land_daily')
REPORT = Path('data/processed/dynamic/era5_land_soil_acquisition_v1')
PILOT = (2023, 7)
PILOT_SHA = 'd0bcbd9482d2b09089d61a40a5b1ab9b334ba439a107a95d84393293c2d1e04b'
MONTHS = [(y,m) for y in range(2006,2026) for m in range(1,13)]


def month_dates(y,m):
    return pd.date_range(date(y,m,1),periods=calendar.monthrange(y,m)[1],freq='D')


def request_for(y,m):
    return dict(variable=['volumetric_soil_water_layer_1','volumetric_soil_water_layer_2'],
                year=str(y), month=[f'{m:02}'], day=[f'{d:02}' for d in range(1,calendar.monthrange(y,m)[1]+1)],
                daily_statistic='daily_mean', time_zone='utc+00:00', frequency='1_hourly', area=[38,72,21,98])


def paths(root,y,m):
    arc=root/RAW/str(y)/f'era5_land_sm_{y}_{m:02}.zip'
    rec=root/REPORT/'months'/f'{y}_{m:02}.json'
    return arc,rec,arc.with_suffix('.zip.part')


def atomic_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(path)


def verify_pilot(root):
    p=root/OUT/'complete.json'
    require(p.is_file(),'Missing validated July 2023 pilot completion record')
    r=json.loads(p.read_text(encoding='utf8'))
    require(r['status']=='PASS_PILOT_CONTENT' and r['archive_sha256']==PILOT_SHA,'Pilot validation fingerprint differs')
    for n,h in r['output_sha256'].items():
        require(sha(root/OUT/n)==h,f'Pilot report changed: {n}')
    require(sha(root/ARCHIVE)==PILOT_SHA,'Pilot archive changed')


def checkpoint(root,y,m):
    arc,rec,part=paths(root,y,m)
    if not rec.exists(): return None
    r=json.loads(rec.read_text(encoding='utf8'))
    require(r['dataset']==DATASET and r['request']==request_for(y,m),f'Request mismatch {rec}')
    require(r['summary']['status']=='PASS_MONTH_CONTENT' and r['summary']['days']==len(month_dates(y,m)),f'Invalid checkpoint {rec}')
    digest=r['summary']['archive_sha256']
    # Recover a validated download interrupted between checkpoint and final rename.
    if not arc.exists():
        require(part.is_file() and sha(part)==digest,f'Checkpoint without matching archive/partial: {rec}')
        part.rename(arc)
    require(sha(arc)==digest,f'Archive checksum mismatch: {arc}; do not overwrite')
    return r


def inspect_month(root,y,m,source,archive):
    frames,s=validate(archive,month_dates(y,m))
    meta=frames['layer_metadata.csv']
    # Preserve metadata; check any explicit processing history in the expected format.
    for attrs in meta.global_attributes_json:
        hist=str(json.loads(attrs).get('history',''))
        if 'daily_reduce(' in hist:
            require('how=mean' in hist and "'hours': 0" in hist,'Unexpected daily aggregation history; review manually')
    return dict(dataset=DATASET,request=request_for(y,m),source=source,summary=s,
                layers=json.loads(meta.to_json(orient='records')))


def acquire(root,y,m,retrieve,attempts=3,wait=20):
    arc,rec,part=paths(root,y,m)
    existing=checkpoint(root,y,m)
    if existing: return existing,'REUSED_VERIFIED'
    if (y,m)==PILOT:
        require(sha(arc)==PILOT_SHA,'Pilot archive checksum mismatch')
        r=inspect_month(root,y,m,'MANUAL_PILOT_REQUEST_REPORTED',arc)
        atomic_json(rec,r); return r,'PILOT_REUSED'
    require(not arc.exists(),f'Untracked final archive {arc}; refusing overwrite')
    arc.parent.mkdir(parents=True,exist_ok=True)
    require(shutil.disk_usage(arc.parent).free>=5*1024**3,'Less than 5 GiB free; stop and free space')
    for i in range(attempts):
        # A partial from an uncommitted attempt is expendable, not an original archive.
        if part.exists(): part.unlink()
        try:
            retrieve(DATASET,request_for(y,m),str(part))
        except Exception as e:
            # Do not print credentials or request headers. Preserve finished months.
            print(f'Retrieval failed ({type(e).__name__}), attempt {i+1}/{attempts}',flush=True)
            if i+1==attempts: raise RuntimeError('CDS retrieval failed; check CDS request history, credentials, licence and service status.') from None
            time.sleep(wait*(i+1)); continue
        # Content errors stop rather than retry blindly; keep partial for inspection.
        r=inspect_month(root,y,m,'CDS_API_REQUEST',part)
        atomic_json(rec,r)
        require(not arc.exists(),f'Unexpected destination {arc}')
        part.rename(arc)
        return r,'DOWNLOADED_VALIDATED'
    raise AssertionError('Unreachable')


def summarize(root):
    rows=[]
    for y,m in MONTHS:
        r=checkpoint(root,y,m)
        if r is None: continue
        s=r['summary']; rows.append(dict(year=y,month=m,source=r['source'],days=s['days'],archive_sha256=s['archive_sha256'],archive_bytes=s['archive_bytes'],joint_valid_values=s['joint_valid_values'],joint_valid_cells_every_day=s['joint_valid_cells_every_day'],layer_validity_mismatch_values=s['layer_validity_mismatch_values'],swvl1_normalized_below_zero=s['normalized_below_zero']['swvl1'],swvl2_normalized_below_zero=s['normalized_below_zero']['swvl2']))
    out=root/REPORT; out.mkdir(parents=True,exist_ok=True)
    frame=pd.DataFrame(rows); tmp=out/'monthly_acquisition_summary.csv.tmp'; frame.to_csv(tmp,index=False); tmp.replace(out/'monthly_acquisition_summary.csv')
    total=dict(status='PASS_ALL_MONTHS' if len(rows)==240 else 'PARTIAL_ACQUISITION',months_validated=len(rows),months_remaining=240-len(rows),days_validated=sum(r['days'] for r in rows),archive_bytes=sum(r['archive_bytes'] for r in rows),district_coverage_verified=False,event_coverage_verified=False,approved_training_labels=0,summary_sha256=sha(out/'monthly_acquisition_summary.csv'))
    atomic_json(out/'progress.json',total)
    if len(rows)==240:
        require(total['days_validated']==7305,'Historical day count mismatch')
        atomic_json(out/'complete.json',total)
    print(json.dumps(total,indent=2))


def run(root,months):
    verify_pilot(root)
    # Lazy import and client construction; no API call when all requested files exist.
    client=None
    def retrieve(dataset,request,target):
        nonlocal client
        if client is None:
            import cdsapi
            client=cdsapi.Client(timeout=600,quiet=False)
        client.retrieve(dataset,request).download(target)
    acquire(root,*PILOT,retrieve)
    for i,(y,m) in enumerate(months,1):
        print(f'[{i}/{len(months)}] {y}-{m:02}',flush=True)
        r,status=acquire(root,y,m,retrieve)
        print(status,'joint valid grid-days:',r['summary']['joint_valid_values'],flush=True)
    summarize(root)


def self_test():
    with TemporaryDirectory() as tmp:
        root=Path(tmp); dates=month_dates(2008,2); assert len(dates)==29 and len(month_dates(2007,2))==28
        assert request_for(2008,2)['day'][-1]=='29' and request_for(2008,2)['area']==[38,72,21,98]
        fixture=root/'fixture.zip'
        with zipfile.ZipFile(fixture,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for name in EXPECTED:
                values=np.full((29,171,261),.3,dtype='float64'); values[:,0,0]=np.nan; values[0,1,1]=-1e-20
                ds=xr.Dataset({name:(('valid_time','latitude','longitude'),values,{'units':'m**3 m**-3'})},coords={'valid_time':dates,'latitude':('latitude',LAT[::-1],{'units':'degrees_north'}),'longitude':('longitude',LON,{'units':'degrees_east'})})
                p=root/f'{name}.nc'; ds.to_netcdf(p,engine='scipy'); z.write(p,p.name)
        calls=[]
        def mock(dataset,request,target):
            calls.append(request)
            if len(calls)==1: raise OSError('synthetic network failure')
            shutil.copyfile(fixture,target)
        r,status=acquire(root,2008,2,mock,wait=0)
        assert status=='DOWNLOADED_VALIDATED' and len(calls)==2 and r['summary']['joint_valid_values']==29*44630
        assert acquire(root,2008,2,mock)[1]=='REUSED_VERIFIED' and len(calls)==2
        arc,rec,part=paths(root,2008,2); arc.rename(part)
        assert checkpoint(root,2008,2) and arc.exists()
        try: validate(arc,month_dates(2008,3))
        except ValueError: pass
        else: raise AssertionError('Wrong month accepted')
        summarize(root)
        with arc.open('ab') as f: f.write(b'corrupt')
        try: checkpoint(root,2008,2)
        except ValueError: pass
        else: raise AssertionError('Corrupt checkpoint archive accepted')
    print('Synthetic leap-year, monthly content, mock retry, checkpoint resume, interrupted rename and corruption rejection: PASS')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path,default=ROOT)
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test',action='store_true'); mode.add_argument('--month',help='YYYY-MM'); mode.add_argument('--all',action='store_true'); mode.add_argument('--status',action='store_true')
    args=ap.parse_args()
    if args.self_test: self_test()
    elif args.status: summarize(args.root)
    elif args.all: run(args.root,MONTHS)
    else:
        y,m=map(int,args.month.split('-')); require((y,m) in MONTHS,'Month must be in 2006–2025'); run(args.root,[(y,m)])
