"""Download only the July 2023 EDH subset and compare with the validated CDS ZIP.
Uses the official EDH netrc authentication method. No secrets in output files.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile
import numpy as np
import pandas as pd
import xarray as xr
import validate_era5_land_soil_pilot_fixed as ref

URL = 'https://data.earthdatahub.destine.eu/era5/era5-land-daily-utc-v1.zarr'
OUT = Path('data/processed/dynamic/edh_soil_pilot_v1')
NAMES = ('swvl1', 'swvl2')
# Provisional cross-provider numerical equivalence criterion, not physical accuracy.
DIFF_TOL = 1e-5
REFERENCE_SHA = 'd0bcbd9482d2b09089d61a40a5b1ab9b334ba439a107a95d84393293c2d1e04b'


def canonical(ds, name):
    v = ds[name]
    axes = []
    for aliases, expected in [(('valid_time','time'), ref.DATES),
                              (('latitude','lat'), ref.LAT),
                              (('longitude','lon'), ref.LON)]:
        matches = [n for n in aliases if n in v.dims and n in v.coords]
        ref.require(len(matches)==1, f'{name}: ambiguous axis {aliases}')
        n = matches[0]; c = v[n]
        ref.require(c.dims==(n,), f'{n}: not 1D')
        if n in ('valid_time','time'):
            ref.require(np.issubdtype(c.dtype,np.datetime64), 'Expected datetime64 time')
            ix = pd.DatetimeIndex(c.values)
            ref.require(ix.is_unique and ix.is_monotonic_increasing, 'Invalid time axis')
            idx = ix.get_indexer(expected)
            ref.require((idx>=0).all(), 'Missing requested UTC dates')
        else:
            x = np.asarray(c.values,dtype=float)
            ref.require(np.isfinite(x).all() and (np.all(np.diff(x)>0) or np.all(np.diff(x)<0)), f'{n}: invalid coordinate axis')
            idx = pd.Index(x).get_indexer(expected,method='nearest',tolerance=ref.TOL)
            ref.require((idx>=0).all() and len(np.unique(idx))==len(expected),f'{n}: exact target grid not available')
        v = v.isel({n:idx}); axes.append(n)
    ref.require(v.ndim==3 and set(v.dims)==set(axes), f'{name}: unexpected dimensions {v.dims}')
    ref.require(ref.check_units(v.attrs.get('units','')),f'{name}: incompatible units {v.attrs.get("units", "")}')
    a = np.asarray(v.transpose(*axes).values,dtype=np.float64)
    ref.require(a.shape==(31,171,261) and not np.isinf(a).any(), 'Invalid subset shape or infinite values')
    mask = np.isfinite(a)
    ref.require(mask.any(axis=(1,2)).all(), f'{name}: empty daily coverage')
    vals = a[mask]
    ref.require(vals.min()>=-ref.VALUE_TOL and vals.max()<=1+ref.VALUE_TOL, f'{name}: material out-of-range values: {vals.min()}, {vals.max()}')
    meta = dict(raw_min=float(vals.min()),raw_max=float(vals.max()),normalized_below_zero=int((vals<0).sum()),normalized_above_one=int((vals>1).sum()))
    return np.clip(a,0,1),meta


def read_reference(path):
    arrays = {}
    with tempfile.TemporaryDirectory() as temp, zipfile.ZipFile(path) as z:
        ref.require(z.testzip() is None,'Reference CRC failure')
        members = [m for m in z.infolist() if not m.is_dir() and m.filename.lower().endswith('.nc')]
        ref.require(len(members)==2,'Reference must contain two NetCDF files')
        for i,m in enumerate(members):
            p = Path(temp)/f'{i}.nc'
            with z.open(m) as f,p.open('wb') as o: shutil.copyfileobj(f,o)
            with xr.open_dataset(p,engine=ref.choose_engine(p)) as ds:
                names = [n for n in NAMES if n in ds.data_vars]
                ref.require(len(names)==1 and names[0] not in arrays,'Reference layer mismatch')
                arrays[names[0]],_ = canonical(ds,names[0])
    return arrays


def compare(a,b,name,meta):
    va,vb = np.isfinite(a),np.isfinite(b)
    both = va & vb
    ref.require(both.any(axis=(1,2)).all(), 'No common valid observations on at least one day')
    d = b[both]-a[both]
    mismatch = int((va^vb).sum())
    maxerr = float(np.abs(d).max())
    return dict(variable=name,cds_valid=int(va.sum()),edh_valid=int(vb.sum()),common_valid=int(both.sum()),missing_mask_mismatches=mismatch,
                mean_bias=float(d.mean()),mae=float(np.abs(d).mean()),rmse=float(np.sqrt(np.mean(d*d))),max_abs_difference=maxerr,
                differences_above_tolerance=int((np.abs(d)>DIFF_TOL).sum()),tolerance=DIFF_TOL,
                status='MATCH' if mismatch==0 and maxerr<=DIFF_TOL else 'REVIEW_DIFFERENCES',**meta)


def process(ds, baseline, out):
    ref.require(not out.exists(), f'Output already exists: {out}')
    results=[]; arrays={}
    for n in NAMES:
        print('Reading and comparing',n,flush=True)
        arrays[n],meta=canonical(ds,n)
        results.append(compare(baseline[n],arrays[n],n,meta))
    frame=pd.DataFrame(results)
    status='PASS_PILOT_MATCH' if (frame.status=='MATCH').all() else 'REVIEW_DIFFERENCES'
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage=Path(temp)/'result'; stage.mkdir()
        # Store canonical subset, with missing values kept as NaN, not as zeros.
        local=xr.Dataset({n:(('valid_time','latitude','longitude'),arrays[n],{'units':'m3 m-3'}) for n in NAMES},coords={'valid_time':ref.DATES,'latitude':('latitude',ref.LAT,{'units':'degrees_north'}),'longitude':('longitude',ref.LON,{'units':'degrees_east'})},attrs={'source':URL,'aggregation':'UTC daily mean, as documented by provider','boundary_roundoff_tolerance':ref.VALUE_TOL})
        local.to_netcdf(stage/'edh_soil_2023_07.nc',engine='scipy')
        with xr.open_dataset(stage/'edh_soil_2023_07.nc',engine='scipy') as check:
            for n in NAMES: ref.require(np.array_equal(check[n].values,arrays[n],equal_nan=True),'NetCDF readback mismatch')
        frame.to_csv(stage/'cross_source_comparison.csv',index=False)
        summary=dict(status=status,scope='JULY_2023_ONLY',source=URL,days=31,grid_cells=44631,comparison_tolerance=DIFF_TOL,approved_training_labels=0,output_sha256={p.name:ref.sha(p) for p in stage.iterdir()})
        (stage/'complete.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
        stage.rename(out)
    print(frame.to_string(index=False)); print(json.dumps(summary,indent=2)); print('Output:',out)


def self_test():
    a=np.full((31,171,261),.3); a[:,0,0]=np.nan
    ds=xr.Dataset({n:(('valid_time','latitude','longitude'),a[:,::-1,:],{'units':'m3 m-3'}) for n in NAMES},coords={'valid_time':ref.DATES,'latitude':ref.LAT[::-1],'longitude':ref.LON})
    baseline={n:a for n in NAMES}
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)/'pilot'; process(ds,baseline,out)
        ref.require(json.loads((out/'complete.json').read_text())['status']=='PASS_PILOT_MATCH','Synthetic match failure')
    b=a.copy(); b[0,1,1]+=.001
    ref.require(compare(a,b,'swvl1',{})['status']=='REVIEW_DIFFERENCES','Mismatch not detected')
    b=a.copy(); b[0,1,1]=np.nan
    ref.require(compare(a,b,'swvl1',{})['missing_mask_mismatches']==1,'Mask mismatch not detected')
    print('Synthetic coordinate selection, numerical and mask comparison, NetCDF readback: PASS')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=ref.ROOT); p.add_argument('--self-test',action='store_true'); args=p.parse_args()
    if args.self_test: return self_test()
    path=args.root/ref.ARCHIVE
    ref.require(path.is_file() and ref.sha(path)==REFERENCE_SHA,'Expected validated July CDS ZIP missing or checksum changed')
    out=args.root/OUT; ref.require(not out.exists(),f'Output already exists: {out}')
    baseline=read_reference(path)
    print('Opening Earth Data Hub via HTTPS (only selected July subset will be loaded)...',flush=True)
    with xr.open_dataset(URL,engine='zarr',zarr_format=3,chunks={},storage_options={'client_kwargs':{'trust_env':True}}) as ds:
        process(ds,baseline,out)

if __name__=='__main__': main()
