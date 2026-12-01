"""IMD 0.25-degree rainfall full-value and district grid-support audit (read-only).
No interpolation, event extraction, rainfall-window creation, or label approval.
Grid support is based on positive-area intersections with nominal 0.25-degree
cell footprints; it is not an area-weighted coverage or station-density estimate.
"""
import argparse, json, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import shapely as sh
from audit_dynamic_data_readiness import require, sha, marker, export

ROOT = Path(__file__).resolve().parent.parent
LAT = np.arange(6.5,38.5+.125,.25)
LON = np.arange(66.5,100+.125,.25)
YEARS = range(2006,2026)
OUT = Path('data/processed/dynamic/imd_rainfall_value_audit_v1')
SOIL = Path('data/processed/dynamic/edh_soil_acquisition_v1')
BOUND = Path('data/processed/boundary/ihr_districts.gpkg')

def read_year(path, year, lat=LAT, lon=LON):
    # Read raw encoded values, allowing only the documented missing sentinel.
    with path.open('rb') as f: classic = f.read(3) == b'CDF'
    with xr.open_dataset(path,engine='scipy' if classic else 'netcdf4',mask_and_scale=False,decode_times=True) as ds:
        names={n.upper():n for n in ds.variables}
        require(all(n in names for n in ('TIME','LATITUDE','LONGITUDE','RAINFALL')),f'{path.name}: required variables missing')
        t,y,x,r=(names[n] for n in ('TIME','LATITUDE','LONGITUDE','RAINFALL'))
        v=ds[r]; at=v.attrs
        require(set(v.dims)=={t,y,x} and v.ndim==3,f'{path.name}: dimensions mismatch')
        require(at.get('units','').strip().lower()=='mm',f'{path.name}: rainfall unit mismatch')
        require('scale_factor' not in at and 'add_offset' not in at,f'{path.name}: unexpected packed rainfall; review decoding')
        fills=[float(z) for k in ('_FillValue','missing_value') if k in at for z in np.asarray(at[k]).ravel()]
        require(fills and all(z==-999 for z in fills),f'{path.name}: unexpected missing sentinel {fills}')
        dates=pd.DatetimeIndex(ds[t].values)
        expected=pd.date_range(f'{year}-01-01',f'{year}-12-31',freq='D')
        require(dates.equals(expected),f'{path.name}: incomplete, duplicate or unexpected daily timestamps')
        yy=np.asarray(ds[y].values); xx=np.asarray(ds[x].values)
        require(yy.ndim==xx.ndim==1 and len(yy)==len(lat) and len(xx)==len(lon),f'{path.name}: grid dimensions mismatch')
        iy=np.argsort(yy); ix=np.argsort(xx)
        require(np.allclose(yy[iy],lat,atol=1e-6,rtol=0) and np.allclose(xx[ix],lon,atol=1e-6,rtol=0),f'{path.name}: grid coordinate mismatch')
        a=np.asarray(v.transpose(t,y,x).values,dtype=np.float64)[:,iy,:][:,:,ix]
    require(not np.isinf(a).any(),f'{path.name}: infinite rainfall')
    sentinel=a==-999; nan=np.isnan(a)
    a[sentinel]=np.nan
    bad=np.isfinite(a)&(a<0)
    require(not bad.any(),f'{path.name}: {bad.sum()} unexpected negative rainfall values; min {np.nanmin(a)}')
    require(np.isfinite(a).any(),f'{path.name}: no valid rainfall')
    return a, dates, int(sentinel.sum()),int(nan.sum())

def links(d,lat=LAT,lon=LON):
    require(d.crs is not None,'Boundary CRS missing')
    d=d.to_crs(4326)
    require(not d.duplicated(['state','district']).any(),'Duplicate district keys')
    require(d.geometry.notna().all() and d.geometry.is_valid.all() and (~d.geometry.is_empty).all(),'Invalid/empty district geometry')
    Y,X=np.meshgrid(lat,lon,indexing='ij'); yf=Y.ravel(); xf=X.ravel()
    cells=sh.box(xf-.125,yf-.125,xf+.125,yf+.125); tree=sh.STRtree(cells)
    rows=[]; groups={}
    extent=sh.box(lon.min()-.125,lat.min()-.125,lon.max()+.125,lat.max()+.125)
    for r in d.itertuples():
        key=(str(r.state),str(r.district)); g=r.geometry
        require(sh.covers(extent,g),f'{key}: boundary extends beyond IMD nominal grid extent')
        ids=tree.query(g,predicate='intersects')
        ids=np.sort(ids[sh.area(sh.intersection(cells[ids],g))>0])
        require(len(ids)>0,f'{key}: no intersecting cells')
        groups[key]=ids
        for j in ids:
            rows.append(dict(state=key[0],district=key[1],grid_id=int(j),latitude=yf[j],longitude=xf[j],row=int(j//len(lon)),col=int(j%len(lon))))
    return groups,pd.DataFrame(rows),yf,xf

def compute(files,d,lat=LAT,lon=LON):
    groups,link,yf,xf=links(d,lat,lon); union=np.unique(np.concatenate(list(groups.values())))
    n=len(yf); count=np.zeros(n,dtype=np.int64); sums=np.zeros(n); maxima=np.full(n,-np.inf); totaldays=0
    annual=[]; daily=[]; dy=[]; accum={k:dict(days_no_valid=0,days_all_valid=0,days_partial=0) for k in groups}
    for year,p in sorted(files.items()):
        a,dates,sentinel,nan=read_year(p,year,lat,lon); a=a.reshape(len(dates),n); valid=np.isfinite(a); z=a[valid]; nz=a[:,union]; uv=valid[:,union]
        cnt=valid.sum(0); count+=cnt; sums+=np.nansum(a,axis=0); maxima=np.maximum(maxima,np.max(np.where(valid,a,-np.inf),axis=0)); totaldays+=len(dates)
        annual.append(dict(year=year,days=len(dates),grid_cells=n,valid_values=int(valid.sum()),missing_sentinel_values=sentinel,raw_nan_values=nan,zero_values=int((a==0).sum()),min_mm=float(z.min()),max_mm=float(z.max()),mean_mm=float(z.mean()),values_ge_500mm=int((a>=500).sum()),study_cells=len(union),study_valid_values=int(uv.sum()),study_missing_values=int(uv.size-uv.sum()),study_cells_valid_every_day=int(uv.all(0).sum()),study_cells_valid_any_day=int(uv.any(0).sum()),file_sha256=sha(p)))
        for i,t in enumerate(dates):
            zz=nz[i,uv[i]]; daily.append(dict(date=t.strftime('%Y-%m-%d'),study_cells=len(union),valid_cells=len(zz),missing_cells=len(union)-len(zz),max_mm=float(zz.max()) if len(zz) else np.nan,mean_mm=float(zz.mean()) if len(zz) else np.nan))
        for key,ids in groups.items():
            v=valid[:,ids]; day=v.sum(1); no=int((day==0).sum()); full=int((day==len(ids)).sum()); partial=len(dates)-no-full
            dy.append(dict(state=key[0],district=key[1],year=year,days=len(dates),intersecting_cells=len(ids),cells_valid_every_day=int(v.all(0).sum()),cells_valid_any_day=int(v.any(0).sum()),valid_cell_days=int(v.sum()),days_no_valid=no,days_all_valid=full,days_partial=partial))
            for k,val in [('days_no_valid',no),('days_all_valid',full),('days_partial',partial)]: accum[key][k]+=val
        print(f'{year} | {len(dates)} days | study grid cells {len(union)} | valid cell-days {int(uv.sum()):,} | max {z.max():.3f} mm',flush=True)
    gr=pd.DataFrame(dict(grid_id=union,latitude=yf[union],longitude=xf[union],valid_days=count[union],missing_days=totaldays-count[union],mean_mm=np.divide(sums[union],count[union],out=np.full(len(union),np.nan),where=count[union]>0),max_mm=np.where(count[union]>0,maxima[union],np.nan)))
    dr=[]
    for key,ids in groups.items():
        vc=int(count[ids].sum()); total=len(ids)*totaldays
        dr.append(dict(state=key[0],district=key[1],intersecting_cells=len(ids),days=totaldays,cells_valid_every_day=int((count[ids]==totaldays).sum()),cells_valid_any_day=int((count[ids]>0).sum()),valid_cell_days=vc,missing_cell_days=total-vc,valid_cell_day_percent=100*vc/total,**accum[key]))
    frames={'annual_rainfall_value_audit.csv':pd.DataFrame(annual),'daily_study_grid_coverage.csv':pd.DataFrame(daily),'study_grid_cell_coverage.csv':gr,'district_grid_links.csv':link,'district_annual_rainfall_coverage.csv':pd.DataFrame(dy),'district_rainfall_coverage.csv':pd.DataFrame(dr)}
    require(sum(len(v) for v in groups.values())==len(link),'Link accounting mismatch')
    require(len(daily)==totaldays and int(gr.valid_days.sum())==sum(r['valid_cells'] for r in daily),'Grid-day accounting mismatch')
    require(all(r['days_no_valid']+r['days_partial']+r['days_all_valid']==totaldays for r in dr),'District-day accounting mismatch')
    s=dict(days=totaldays,years=len(files),districts=len(groups),study_grid_cells=len(union),study_valid_cell_days=int(gr.valid_days.sum()),study_missing_cell_days=int(gr.missing_days.sum()),study_cells_valid_every_day=int((gr.valid_days==totaldays).sum()),study_cells_never_valid=int((gr.valid_days==0).sum()),districts_with_any_rainfall_support=int(sum(r['cells_valid_any_day']>0 for r in dr)),districts_with_no_support_days=int(sum(r['days_no_valid']>0 for r in dr)))
    return frames,s

def run(root):
    root=Path(root).resolve(); target=root/OUT; require(not target.exists(),f'Output exists: {target}; preserve it before rerunning')
    soil=root/SOIL; sm=marker(soil/'complete.json'); require(sm['status']=='PASS_FULL_ACQUISITION' and sm['months_validated']==240 and sm['days_validated']==7305 and sm['months_remaining']==0,'Soil acquisition incomplete')
    require(sha(soil/'monthly_acquisition_summary.csv')==sm['summary_sha256'],'Soil acquisition summary checksum mismatch')
    files={y:root/'data/raw/imd_nc'/f'RF25_ind{y}_rfp25.nc' for y in YEARS}
    require(all(p.is_file() for p in files.values()),f'Missing annual files: {[y for y,p in files.items() if not p.is_file()]}')
    d=gpd.read_file(root/BOUND); require(len(d)==137,'Expected 137 districts')
    frames,s=compute(files,d); require(s['days']==7305,'Date total mismatch')
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage=Path(tmp)/'report'; stage.mkdir()
        for name,f in frames.items(): export(stage,name,f)
        s.update(status='PASS_VALUE_AUDIT',scope='IMD_2006_2025_ONLY',coverage_definition='Nominal intersecting grid-cell days; not area-weighted coverage',rainfall_date_label_convention_verified=False,soil_summary_verified=True,soil_files_rehashed=False,event_coverage_verified=False,approved_training_labels=0,input_boundary_sha256=sha(root/BOUND),output_sha256={name:sha(stage/name) for name in frames})
        (stage/'complete.json').write_text(json.dumps(s,indent=2,allow_nan=False),encoding='utf8'); stage.rename(target)
    print(json.dumps(s,indent=2)); print('Output:',target)

def self_test():
    lat=np.array([30.,30.25]); lon=np.array([78.,78.25,78.5]); t=pd.date_range('2024-01-01','2024-12-31'); a=np.ones((366,2,3),dtype=np.float32); a[:,0,0]=-999; a[0,0,1]=-999; a[1,1,2]=600
    d=gpd.GeoDataFrame({'state':['UK','UK'],'district':['A','B']},geometry=[sh.box(77.95,29.95,78.30,30.05),sh.box(78.45,30.20,78.55,30.30)],crs=4326)
    ds=xr.Dataset({'RAINFALL':(('TIME','LATITUDE','LONGITUDE'),a,{'units':'mm','missing_value':-999.,'_FillValue':-999.})},coords={'TIME':t,'LATITUDE':lat,'LONGITUDE':lon})
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'test.nc'; ds.to_netcdf(p,engine='scipy'); f,s=compute({2024:p},d,lat,lon)
        require(s['days']==366 and s['study_grid_cells']==3 and s['study_cells_never_valid']==1 and s['study_cells_valid_every_day']==1,'Synthetic counts incorrect')
        r=f['district_rainfall_coverage.csv'].set_index('district'); require(r.loc['A','days_no_valid']==1 and r.loc['A','days_partial']==365 and r.loc['B','days_all_valid']==366,'Synthetic district coverage incorrect')
        require(f['annual_rainfall_value_audit.csv'].iloc[0].values_ge_500mm==1,'Extreme review failed')
        for n,fr in f.items(): export(Path(tmp),n,fr)
        bad=ds.copy(deep=True); bad.RAINFALL.values[0,0,0]=-1; bad.to_netcdf(p,engine='scipy')
        try: read_year(p,2024,lat,lon)
        except ValueError: pass
        else: raise AssertionError('Negative value accepted')
        for wrong in (ds.isel(TIME=slice(1,None)),ds.assign_coords(LONGITUDE=lon+.01),ds.assign(RAINFALL=ds.RAINFALL.assign_attrs(units='m'))):
            wrong.to_netcdf(p,engine='scipy')
            try: read_year(p,2024,lat,lon)
            except ValueError: pass
            else: raise AssertionError('Invalid metadata accepted')
    print('Synthetic leap-year dates, grid intersections, missing values, district coverage, extreme review, CSV readback and invalid input rejection: PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=ROOT); p.add_argument('--self-test',action='store_true'); a=p.parse_args(); self_test() if a.self_test else run(a.root)
