"""Read-only July 2023 ERA5-Land two-layer pilot validation. No event labels or downloads."""
import argparse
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
DATES = pd.date_range('2023-07-01', '2023-07-31', freq='D')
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


def inspect_nc(p, member):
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
        require(times.normalize().equals(DATES), f'{name}: missing, duplicate, disordered or out-of-month dates')
        require(len(set(times - times.normalize())) == 1, f'{name}: inconsistent timestamp hour')
        # Canonical south-to-north/west-to-east ordering for layer comparisons.
        a = np.asarray(v.transpose(t,la,lo).sortby(la).sortby(lo).values, dtype=np.float64)
        require(a.shape == (31,171,261), f'{name}: incorrect shape {a.shape}')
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


def validate(archive):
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
            r=inspect_nc(p,m.filename)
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
    jointday=pd.DataFrame({'date':DATES.strftime('%Y-%m-%d'),'joint_valid_cells':joint.sum(axis=(1,2)), 'joint_missing_cells':171*261-joint.sum(axis=(1,2))})
    summary=dict(status='PASS_PILOT_CONTENT',scope='JULY_2023_ARCHIVE_ONLY',archive_sha256=digest,archive_bytes=archive.stat().st_size,
                 variables=list(EXPECTED),days=31,latitude_points=171,longitude_points=261,grid_cells=171*261,
                 layer_grid_time_match=True, value_tolerance=VALUE_TOL,
                 normalized_below_zero={n:int(results[n][0]['normalized_below_zero']) for n in EXPECTED},
                 normalized_above_one={n:int(results[n][0]['normalized_above_one']) for n in EXPECTED},
                 joint_valid_values=int(joint.sum()), joint_valid_cells_every_day=int(joint.all(axis=0).sum()),
                 joint_valid_cells_any_day=int(joint.any(axis=0).sum()), layer_validity_mismatch_values=int((a[2]^b[2]).sum()),
                 district_coverage_verified=False, event_coverage_verified=False, request_timezone_independently_verified=False,
                 request_sampling_frequency_independently_verified=False, approved_training_labels=0)
    return {'layer_metadata.csv':meta,'daily_value_audit.csv':day,'joint_daily_coverage.csv':jointday},summary


def run(root):
    out=root/OUT
    require(not out.exists(), f'Output already exists: {out}; refusing overwrite')
    frames,summary=validate(root/ARCHIVE)
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='soil_pilot_',dir=out.parent) as tmp:
        stage=Path(tmp)/'result'; stage.mkdir()
        for name,frame in frames.items():
            frame.to_csv(stage/name,index=False)
            require(len(pd.read_csv(stage/name))==len(frame), f'CSV readback failed: {name}')
        summary['output_sha256']={name:sha(stage/name) for name in frames}
        (stage/'complete.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
        stage.rename(out)
    print(frames['layer_metadata.csv'][['variable','units','days','valid_values','missing_values','raw_min_valid','raw_max_valid','normalized_below_zero','normalized_above_one','min_valid','max_valid','mean_valid']].to_string(index=False))
    print(json.dumps(summary,indent=2))
    print('Output:',out,'| Raw archive unchanged; no event values extracted.')


def self_test():
    engine='netcdf4' if importlib.util.find_spec('netCDF4') else 'scipy'
    with TemporaryDirectory() as tmp:
        base=Path(tmp); paths=[]
        for n in EXPECTED:
            p=base/f'{n}.nc'; paths.append(p)
            values=np.full((31,171,261),.25 if n=='swvl1' else .4,dtype='float32'); values[:,0,0]=np.nan
            # Exercise both bounds; float64 preserves the small above-one deviation.
            values=values.astype('float64')
            values[0,1,1]=-1.2564325012848534e-20
            values[0,1,2]=1+VALUE_TOL/2
            ds=xr.Dataset({n:(('valid_time','latitude','longitude'),values,{'units':'m**3 m**-3'})},coords={'valid_time':DATES,'latitude':('latitude',LAT[::-1],{'units':'degrees_north'}),'longitude':('longitude',LON,{'units':'degrees_east'})})
            ds.to_netcdf(p,engine=engine)
        archive=base/ARCHIVE; archive.parent.mkdir(parents=True)
        def pack():
            with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
                for p in paths: z.write(p,p.name)
        pack(); run(base)
        m=json.loads((base/OUT/'complete.json').read_text()); assert m['joint_valid_values']==31*(171*261-1)
        assert all(v==1 for v in m['normalized_below_zero'].values())
        assert all(v==1 for v in m['normalized_above_one'].values())
        meta=pd.read_csv(base/OUT/'layer_metadata.csv'); assert (meta.min_valid==0).all() and (meta.max_valid==1).all()
        assert (meta.raw_min_valid<0).all() and (meta.raw_max_valid>1).all()
        # Verify invalid units, missing dates and out-of-range values are rejected.
        ds=xr.load_dataset(paths[1],engine=engine)
        for mode in ('units','dates','range','negative','grid'):
            bad=ds.copy(deep=True)
            if mode=='units': bad['swvl2'].attrs['units']='percent'
            if mode=='dates': bad=bad.isel(valid_time=slice(0,30))
            if mode=='negative': bad['swvl2'].values[0,1,1]=-0.01
            if mode=='range': bad['swvl2'].values[0,1,1]=1.2
            if mode=='grid': bad=bad.assign_coords(longitude=bad.longitude+.1); bad.longitude.attrs['units']='degrees_east'
            bad.to_netcdf(paths[1],engine=engine); pack()
            try: validate(archive)
            except ValueError as e: print('Expected rejection:',mode,str(e))
            else: raise AssertionError(f'Invalid archive accepted: {mode}')
        print(f'Synthetic ZIP/NetCDF ({engine}), calendar/grid/units/value checks, boundary roundoff normalization, joint mask, CSV readback and corruption rejection: PASS')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path,default=ROOT); ap.add_argument('--self-test',action='store_true'); args=ap.parse_args()
    if args.self_test: self_test()
    else: run(args.root)
