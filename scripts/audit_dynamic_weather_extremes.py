"""Read-only rainfall replay audit for dynamic_research_dataset_v1.
Run from Landslide_ML root. Output is separate from the research dataset.
Does not validate IMD operational availability, occurrence labels, or soil moisture.
"""
import argparse
import calendar
import hashlib
import json
from pathlib import Path, PureWindowsPath
import tempfile

import numpy as np
import pandas as pd
import xarray as xr

DATASET = Path('data/processed/dynamic/dynamic_research_dataset_v1')
OUTPUT = Path('data/processed/dynamic/dynamic_weather_audit_v1')
SUM_WINDOWS = (1, 2, 3, 7, 10, 14, 30)
OTHER_WINDOWS = (3, 7, 14, 30)
FEATURES = [f'rain_sum_{w}d_mm' for w in SUM_WINDOWS] + [
    k for w in OTHER_WINDOWS for k in (f'rain_max_{w}d_mm', f'rain_wetdays_ge1mm_{w}d')]
ATOL = 1e-4  # mm; allows harmless floating-point accumulation differences
RTOL = 1e-7


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify(path, expected):
    require(path.is_file(), f'Missing required file: {path}')
    require(sha256(path) == expected, f'SHA-256 mismatch: {path}')


def features(values):
    a = np.asarray(values, dtype=np.float64)
    require(a.ndim == 2 and a.shape[1] == 30, 'Expected 30 daily measurements per row')
    require(np.isfinite(a).all() and (a >= 0).all(), 'Missing, nonfinite or negative rainfall in sampled windows')
    result = {f'rain_sum_{w}d_mm': a[:, -w:].sum(axis=1) for w in SUM_WINDOWS}
    for w in OTHER_WINDOWS:
        result[f'rain_max_{w}d_mm'] = a[:, -w:].max(axis=1)
        result[f'rain_wetdays_ge1mm_{w}d'] = (a[:, -w:] >= 1.0).sum(axis=1)
    return pd.DataFrame(result)


def find_axis(ds, aliases):
    found = [name for name in ds.coords if name.lower() in aliases and ds[name].ndim == 1]
    require(len(found) == 1, f'Cannot unambiguously identify axis {aliases}; coordinates: {list(ds.coords)}')
    return found[0]


def read_year(path, year, days, grid_ids):
    """Read paired day/grid selections, using verified ascending grid coordinates."""
    with xr.open_dataset(path, decode_times=True, mask_and_scale=True) as ds:
        t = find_axis(ds, {'time', 'date', 'day'})
        lat = find_axis(ds, {'lat', 'latitude'})
        lon = find_axis(ds, {'lon', 'longitude'})
        dims = [ds[v].dims[0] for v in (t, lat, lon)]
        require(len(set(dims)) == 3, f'Axes not independent: {path}')
        candidates = [v for v in ds.data_vars if set(ds[v].dims) == set(dims) and ds[v].ndim == 3]
        named = [v for v in candidates if v.lower() in {'rainfall','rain','rf','precip','precipitation','pr'}]
        require(len(named) == 1, f'Unrecognized/ambiguous rainfall variable in {path}: {candidates}')
        var = ds[named[0]]
        units = str(var.attrs.get('units', '')).lower().strip().replace(' ', '')
        require(units in {'mm','mm/day','mm/d','mmday-1','mmd-1','mm/day-1','millimeter','millimeters','millimetre','millimetres'},
                f'Rainfall units not recognized as daily mm: {var.attrs.get("units")} in {path}')
        latv = np.asarray(ds[lat].values, dtype=float)
        lonv = np.asarray(ds[lon].values, dtype=float)
        ilat, ilon = np.argsort(latv), np.argsort(lonv)
        require(len(latv) == 129 and np.allclose(latv[ilat], 6.5 + np.arange(129)*.25, rtol=0, atol=1e-5),
                f'Unexpected IMD latitude grid: {path}')
        require(len(lonv) == 135 and np.allclose(lonv[ilon], 66.5 + np.arange(135)*.25, rtol=0, atol=1e-5),
                f'Unexpected IMD longitude grid: {path}')
        tv = ds[t].values
        require(np.issubdtype(tv.dtype, np.datetime64), f'Time coordinate not decoded as datetime64: {path}')
        dates = pd.DatetimeIndex(tv).normalize()
        expected = pd.date_range(f'{year}-01-01', f'{year}-12-31', freq='D')
        require(dates.is_unique and len(dates) == 365 + calendar.isleap(year) and dates.sort_values().equals(expected),
                f'Expected one record per calendar day in {year}: {path}')
        ix = dates.get_indexer(pd.DatetimeIndex(days))
        require((ix >= 0).all(), f'Required date missing in {path}')
        grid_ids = np.asarray(grid_ids, dtype=np.int64)
        require(((grid_ids >= 0) & (grid_ids < 129*135)).all(), 'Rain grid ID outside verified lattice')
        # Load only one annual array; release it before the next file.
        arr = np.asarray(var.transpose(*dims).values)
        values = np.asarray(arr[ix, ilat[grid_ids//135], ilon[grid_ids%135]], dtype=np.float64)
        require(np.isfinite(values).all() and (values >= 0).all(), f'Invalid sampled rainfall: {path}')
        return values, {'variable': named[0], 'units': str(var.attrs.get('units')), 'time_coordinate': t,
                        'latitude_coordinate': lat, 'longitude_coordinate': lon,
                        'latitude_native_ascending': bool(latv[0] < latv[-1]),
                        'longitude_native_ascending': bool(lonv[0] < lonv[-1]),
                        'time_first_raw': str(tv[0]), 'time_last_raw': str(tv[-1])}


def validate_links(d, links):
    require(d.weather_unit_id.is_unique, 'Duplicate weather_unit_id')
    require(set(d.target_reported_event_proxy) == {0, 1}, 'Unexpected proxy labels')
    pos = d[d.target_reported_event_proxy == 1].set_index('weather_unit_id')
    require(set(links.weather_unit_id) == set(pos.index), 'Case/source link coverage differs')
    lat, lon = links.latitude.to_numpy(float), links.longitude.to_numpy(float)
    require(np.isfinite(lat).all() and np.isfinite(lon).all(), 'Invalid source coordinates')
    y, x = (lat-6.5)/.25, (lon-66.5)/.25
    iy, ix = np.rint(y).astype(int), np.rint(x).astype(int)
    require(((iy >= 0)&(iy < 129)&(ix >= 0)&(ix < 135)).all(), 'Source coordinate outside grid')
    require((np.abs(y-iy) < .5-1e-9).all() and (np.abs(x-ix) < .5-1e-9).all(), 'Ambiguous midpoint coordinates')
    require(np.array_equal(iy*135+ix, links.rain_grid_id.to_numpy(int)), 'Source coordinate/grid ID mismatch')
    for col in ('rain_grid_id', 'soil_grid_id', 'day'):
        require((links[col].astype(str).to_numpy() == pos.loc[links.weather_unit_id, col].astype(str).to_numpy()).all(),
                f'Case/source link {col} mismatch')
    neg = d[d.target_reported_event_proxy == 0]
    require(neg.anchor_unit_id.isin(pos.index).all(), 'Background missing valid anchor')
    for col in ('rain_grid_id', 'soil_grid_id', 'year'):
        require((neg[col].to_numpy() == pos.loc[neg.anchor_unit_id, col].to_numpy()).all(), f'Background anchor {col} mismatch')


def compare(observed, replay):
    old = observed[FEATURES].to_numpy(float)
    new = replay[FEATURES].to_numpy(float)
    require(np.isfinite(old).all(), 'Non-finite stored rainfall predictors')
    ok = np.isclose(old, new, atol=ATOL, rtol=RTOL)
    for j, f in enumerate(FEATURES):
        if 'wetdays' in f:
            ok[:, j] = old[:, j] == new[:, j]
    return ok, np.abs(old-new)


def audit(root, out):
    base = root / DATASET
    m = json.loads((base/'complete.json').read_text(encoding='utf-8-sig'))
    require(m['status'] == 'PASS_RESEARCH_DATASET' and m['lag_days'] == 2 and m['lookback_days'] == 30,
            'Unexpected dataset status or window definition')
    require(set(FEATURES).issubset(m['predictors']), 'Rainfall feature schema mismatch')
    for name, expected in m['output_sha256'].items():
        verify(base/name, expected)
    print('All dataset CSV checksums: PASS', flush=True)
    d = pd.read_csv(base/'dynamic_research_features.csv')
    links = pd.read_csv(base/'candidate_source_links.csv')
    require(len(d) == m['case_grid_days']+m['background_grid_days'] and len(links) == m['source_links'], 'Manifest row count mismatch')
    require(d.target_reported_event_proxy.sum() == m['case_grid_days'], 'Manifest case count mismatch')
    validate_links(d, links)
    dates = pd.DatetimeIndex(pd.to_datetime(d.day, format='%Y-%m-%d'))
    require((pd.to_datetime(d.window_start).to_numpy() == (dates-pd.Timedelta(days=31)).to_numpy()).all(), 'Window start mismatch')
    require((pd.to_datetime(d.window_end).to_numpy() == (dates-pd.Timedelta(days=2)).to_numpy()).all(), 'Window end mismatch')
    print(f'Grid/anchor checks: PASS ({len(links)} links)', flush=True)
    flat_dates = (dates.to_numpy(dtype='datetime64[D]')[:, None]-np.arange(31,1,-1).astype('timedelta64[D]')).reshape(-1)
    flat_grid = np.repeat(d.rain_grid_id.to_numpy(int), 30)
    years = pd.DatetimeIndex(flat_dates).year.to_numpy()
    values = np.full(len(flat_dates), np.nan)
    metadata = {}
    for year in sorted(set(years)):
        key = f'RF25_ind{year}_rfp25.nc'
        matches = [(k,v) for k,v in m['weather_input_sha256'].items() if PureWindowsPath(k).name == key]
        require(len(matches) == 1, f'Missing/ambiguous manifest hash for {key}')
        rel, h = matches[0]
        path = root.joinpath(*PureWindowsPath(rel).parts)
        verify(path, h)
        mask = years == year
        values[mask], metadata[str(year)] = read_year(path, int(year), flat_dates[mask], flat_grid[mask])
        print(f'Rain year {year}: SHA-256 and grid/date checks PASS; {int(mask.sum())} daily selections', flush=True)
    daily = values.reshape(len(d), 30)
    replay = features(daily)
    ok, errors = compare(d, replay)
    result = d[['weather_unit_id','day','rain_grid_id','soil_grid_id','target_reported_event_proxy','window_start','window_end']].copy()
    result['rainfall_features_pass'] = ok.all(axis=1)
    result['failed_predictors'] = [';'.join(f for f, valid in zip(FEATURES, row) if not valid) for row in ok]
    result['max_absolute_feature_difference'] = errors.max(axis=1)
    for f in FEATURES:
        result[f'stored_{f}'] = d[f]
        result[f'replayed_{f}'] = replay[f]
    top = sorted(set(d.nlargest(5,'rain_sum_1d_mm').index) | set(d.nlargest(5,'rain_sum_30d_mm').index))
    extreme = result.loc[top].copy()
    detail = pd.DataFrame({'weather_unit_id': np.repeat(d.loc[top,'weather_unit_id'].to_numpy(),30),
                           'date': pd.to_datetime(flat_dates.reshape(len(d),30)[top].reshape(-1)),
                           'rain_mm': daily[top].reshape(-1)})
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out/'rainfall_replay_audit.csv',index=False)
    extreme.to_csv(out/'extreme_weather_audit.csv',index=False)
    detail.to_csv(out/'extreme_daily_rainfall.csv',index=False)
    passed = bool(ok.all())
    report = {'status': 'PASS_RAINFALL_REPLAY' if passed else 'FAIL_RAINFALL_REPLAY',
              'dataset_manifest_sha256': sha256(base/'complete.json'),
              'rows': len(d), 'predictors': FEATURES, 'feature_values_checked': int(ok.size),
              'failed_feature_values': int((~ok).sum()), 'failed_rows': int((~ok.all(axis=1)).sum()),
              'maximum_absolute_difference': float(errors.max()), 'extreme_rows': len(top),
              'absolute_tolerance_mm': ATOL, 'relative_tolerance': RTOL, 'raw_rain_files_verified': len(metadata),
              'raw_rain_metadata': metadata, 'soil_moisture_replayed': False,
              'weather_date_label_convention_verified': False, 'operational_availability_verified': False,
              'approved_training_labels': 0, 'model_trained': False,
              'output_sha256': {n: sha256(out/n) for n in ('rainfall_replay_audit.csv','extreme_weather_audit.csv','extreme_daily_rainfall.csv')}}
    (out/'audit_complete.json').write_text(json.dumps(report, indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('raw_rain_metadata','predictors','output_sha256')},indent=2))
    print('Output:',out)
    return passed


def self_test():
    a = np.arange(30, dtype=float).reshape(1,30)
    f = features(a)
    require(f.rain_sum_1d_mm.iloc[0] == 29 and f.rain_sum_30d_mm.iloc[0] == 435, 'Sum test failed')
    require(f.rain_max_7d_mm.iloc[0] == 29 and f.rain_wetdays_ge1mm_30d.iloc[0] == 29, 'Max/wet days test failed')
    require(compare(f,f)[0].all(), 'Exact replay failed')
    g=f.copy(); g['rain_sum_1d_mm'] += 1
    require(not compare(g,f)[0].all(), 'Mismatch not detected')
    try:
        features(np.full((1,30),np.nan))
    except ValueError:
        pass
    else:
        raise AssertionError('Missing-value rejection failed')
    with tempfile.TemporaryDirectory() as tmp:
        # Reversed axes, leap year, different axis order, known values.
        path=Path(tmp)/'synthetic.nc'
        t=pd.date_range('2020-01-01','2020-12-31')
        lat=6.5+np.arange(129)[::-1]*.25; lon=66.5+np.arange(135)[::-1]*.25
        arr=np.zeros((135,366,129),dtype=np.float32)
        arr[134-97,59,128-75]=753.875
        ds=xr.Dataset({'RAINFALL':(('LONGITUDE','TIME','LATITUDE'),arr,{'units':'mm'})},
                      coords={'TIME':t,'LATITUDE':lat,'LONGITUDE':lon})
        ds.to_netcdf(path)
        ds.close()
        v,_=read_year(path,2020,['2020-02-29','2020-03-01'],[10222,10222])
        require(np.array_equal(v,[753.875,0]), 'Grid/date selection failed')
        verify(path,sha256(path))
        try:
            verify(path,'0'*64)
        except ValueError:
            pass
        else:
            raise AssertionError('Hash mismatch not rejected')
    print('Synthetic rainfall calculations, grid/date indexing, leap-year handling, reversed axes, missing-value rejection and hash checks: PASS')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd(),help='Landslide_ML project directory')
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test:
        self_test(); return 0
    root=args.root.resolve(); out=root/OUTPUT
    # A fresh run must not leave a stale success manifest after failure.
    out.mkdir(parents=True,exist_ok=True)
    status=out/'audit_complete.json'
    status.write_text(json.dumps({'status':'RUNNING_OR_INCOMPLETE'},indent=2)+'\n',encoding='utf-8')
    try:
        return 0 if audit(root,out) else 1
    except Exception as e:
        status.write_text(json.dumps({'status':'FAIL_AUDIT','error':str(e)},indent=2)+'\n',encoding='utf-8')
        print(f'AUDIT FAILED: {e}')
        return 1


if __name__=='__main__':
    raise SystemExit(main())
