"""Read-only native-grid spatial support audit for IMD and EDH soil moisture.
Counts nominal positive-area cell intersections and shared date LABELS only.
Does not resample, impute, align observation cutoffs, or approve event labels.
Requires prior rainfall audit and full EDH acquisition, with original scripts.
"""
import argparse, json, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely as sh
import audit_imd_rainfall_values as rain
import download_edh_soil_history as soil
from audit_dynamic_data_readiness import require, sha, marker, export

ROOT=rain.ROOT
OUT=Path('data/processed/dynamic/joint_weather_support_v1')
AREA_TOL=1e-12 # square degrees; discard floating-point slivers, not an area estimate


def grid(lat,lon,step):
    y,x=np.meshgrid(lat,lon,indexing='ij'); y=y.ravel(); x=x.ravel()
    boxes=sh.box(x-step/2,y-step/2,x+step/2,y+step/2)
    return y,x,boxes,sh.STRtree(boxes)


def spatial(d, rainfall, slat, slon, rlat, rlon, sstep=.1, rstep=.25):
    """District x soil x rain nominal positive-area triple intersections."""
    require(d.crs is not None,'Boundary CRS missing')
    d=d.to_crs(4326)
    require(not d.duplicated(['state','district']).any(),'Duplicate district keys')
    require(d.geometry.notna().all() and d.geometry.is_valid.all() and (~d.geometry.is_empty).all(),'Invalid boundary')
    sy,sx,sbox,stree=grid(slat,slon,sstep); ry,rx,rbox,rtree=grid(rlat,rlon,rstep)
    require(set(rainfall.valid_days.unique()) <= {0,7305},'Rain mask is not time invariant')
    rain_days=dict(zip(rainfall.grid_id.astype(int),rainfall.valid_days.astype(int)))
    soil_extent=sh.box(slon.min()-sstep/2,slat.min()-sstep/2,slon.max()+sstep/2,slat.max()+sstep/2)
    groups={}; slinks=[]; pairs=[]
    for row in d.itertuples():
        k=(str(row.state),str(row.district)); geom=row.geometry
        require(sh.covers(soil_extent,geom),f'{k}: outside soil grid extent')
        ids=stree.query(geom,predicate='intersects'); clips=sh.intersection(sbox[ids],geom)
        keep=sh.area(clips)>AREA_TOL; ids=ids[keep]; clips=clips[keep]
        require(len(ids)>0,f'{k}: no soil cell intersections')
        ab=rtree.query(clips,predicate='intersects'); a,b=ab
        keep=sh.area(sh.intersection(clips[a],rbox[b]))>AREA_TOL; a,b=a[keep],b[keep]
        require(len(a)>0 and set(map(int,b))<=rain_days.keys(),f'{k}: unknown rain grid links')
        supported=np.array([rain_days[int(j)]==7305 for j in b],dtype=bool)
        eligible=np.unique(ids[a[supported]])
        groups[k]=(np.sort(ids),eligible)
        for j in sorted(ids):
            slinks.append(dict(state=k[0],district=k[1],soil_grid_id=int(j),latitude=sy[j],longitude=sx[j],has_supported_rain_overlap=bool(j in eligible)))
        for i,j,ok in zip(ids[a],b,supported):
            pairs.append(dict(state=k[0],district=k[1],soil_grid_id=int(i),rain_grid_id=int(j),rain_valid_all_dates=bool(ok)))
    return groups,pd.DataFrame(slinks),pd.DataFrame(pairs),sy,sx


def accumulate(groups, months, n):
    """Each month yields flattened boolean paired soil validity, in calendar order."""
    counts=np.zeros(n,np.int64); total=0; monthly=[]
    union=np.unique(np.concatenate([a for a,b in groups.values()]))
    daily_counters={k:[0,0,0] for k in groups} # no soil, no joint, all soil
    for m,mask in months:
        require(mask.ndim==2 and mask.shape[1]==n and mask.dtype==bool,'Bad soil mask')
        counts+=mask.sum(0); total+=len(mask)
        v=mask[:,union]
        monthly.append(dict(month=m,days=len(mask),study_soil_cells=len(union),valid_study_soil_cell_days=int(v.sum()),missing_study_soil_cell_days=int(v.size-v.sum()),valid_box_cell_days=int(mask.sum())))
        for k,(a,b) in groups.items():
            p=mask[:,a]; q=mask[:,b]
            c=daily_counters[k]; c[0]+=int((~p.any(1)).sum()); c[1]+=int((~q.any(1)).sum()); c[2]+=int(p.all(1).sum())
        print(f'{m} | {len(mask)} days | valid study soil cell-days {int(v.sum()):,}',flush=True)
    require(total>0,'No dates')
    rows=[]
    for k,(a,b) in groups.items():
        c=daily_counters[k]; v=int(counts[a].sum()); j=int(counts[b].sum())
        rows.append(dict(state=k[0],district=k[1],days=total,soil_intersecting_cells=len(a),soil_cells_valid_every_day=int((counts[a]==total).sum()),soil_cells_never_valid=int((counts[a]==0).sum()),soil_valid_cell_days=v,soil_missing_cell_days=len(a)*total-v,soil_valid_cell_day_percent=100*v/(len(a)*total),soil_cells_overlapping_supported_rain=len(b),joint_supported_soil_cells_every_day=int((counts[b]==total).sum()),joint_supported_soil_cell_days=j,joint_support_percent_of_nominal_soil_cell_days=100*j/(len(a)*total),days_no_soil_support=c[0],days_no_joint_support=c[1],days_all_soil_cells_valid=c[2]))
    return counts,total,pd.DataFrame(monthly),pd.DataFrame(rows),union


def run(root):
    root=Path(root).resolve(); out=root/OUT; require(not out.exists(),f'Output already exists: {out}')
    rd=root/rain.OUT; rm=marker(rd/'complete.json'); require(rm['status']=='PASS_VALUE_AUDIT' and rm['days']==7305 and rm['districts']==137,'Rain audit incomplete')
    require(sha(root/rain.BOUND)==rm['input_boundary_sha256'],'Boundary checksum mismatch')
    for name,h in rm['output_sha256'].items(): require(sha(rd/name)==h,f'Rain report changed: {name}')
    annual=pd.read_csv(rd/'annual_rainfall_value_audit.csv'); require(set(annual.year)==set(rain.YEARS) and len(annual)==20,'Annual rain report mismatch')
    for r in annual.itertuples(): require(sha(root/'data/raw/imd_nc'/f'RF25_ind{r.year}_rfp25.nc')==r.file_sha256,f'Rain raw file changed: {r.year}')
    rg=pd.read_csv(rd/'study_grid_cell_coverage.csv'); require(len(rg)==1029 and rg.grid_id.is_unique and (rg.valid_days+rg.missing_days==7305).all() and (rg.valid_days==7305).sum()==966 and (rg.valid_days==0).sum()==63,'Rain cell report mismatch')
    require(np.allclose(rg.latitude,rain.LAT[rg.grid_id.to_numpy()//len(rain.LON)],atol=1e-6,rtol=0) and np.allclose(rg.longitude,rain.LON[rg.grid_id.to_numpy()%len(rain.LON)],atol=1e-6,rtol=0),'Rain coordinate identity mismatch')
    sd=root/soil.OUT; sm=marker(sd/'complete.json'); require(sm['status']=='PASS_FULL_ACQUISITION' and sm['source']==soil.URL and sm['months_validated']==240 and sm['days_validated']==7305 and sm['months_remaining']==0,'Soil acquisition incomplete')
    summary=sd/'monthly_acquisition_summary.csv'; require(sha(summary)==sm['summary_sha256'],'Soil summary changed')
    mf=pd.read_csv(summary,dtype={'month':str,'sha256':str}); require(len(mf)==240 and mf.month.is_unique and set(mf.month)==set(soil.MONTHS),'Soil month list mismatch'); mf=mf.set_index('month')
    d=gpd.read_file(root/rain.BOUND); require(len(d)==137,'District count mismatch')
    groups,links,pairs,sy,sx=spatial(d,rg,soil.ref.LAT,soil.ref.LON,rain.LAT,rain.LON)
    def masks():
        for m in soil.MONTHS:
            r=soil.verify_checkpoint(root,m); require(r is not None,f'Missing {m}')
            sr=mf.loc[m]; require(r['sha256']==sr.sha256 and r['bytes']==int(sr.bytes) and r['days']==int(sr.days) and r['joint_valid_values']==int(sr.joint_valid_values),f'Soil checkpoint summary mismatch {m}')
            arr=soil.read_local(soil.filepaths(root,m)[0],m); a,b=[np.isfinite(arr[n]) for n in soil.NAMES]; mask=a&b
            require(int(mask.sum())==r['joint_valid_values'] and int((a^b).sum())==r['layer_mask_mismatches'],f'Soil mask changed {m}')
            yield m,mask.reshape(len(mask),-1)
    counts,days,monthly,dr,union=accumulate(groups,masks(),len(sy)); require(days==7305,'Date total mismatch')
    require(int(monthly.valid_box_cell_days.sum())==int(mf.joint_valid_values.sum()),'Historical paired count mismatch')
    require(int(monthly.valid_study_soil_cell_days.sum())==int(counts[union].sum()),'Study paired count mismatch')
    jointids=np.unique(np.concatenate([b for a,b in groups.values()]))
    g=pd.DataFrame(dict(soil_grid_id=union,latitude=sy[union],longitude=sx[union],valid_days=counts[union],missing_days=days-counts[union],has_supported_rain_overlap_in_study=np.isin(union,jointids)))
    frames={'soil_grid_cell_coverage.csv':g,'district_soil_grid_links.csv':links,'district_weather_pair_links.csv':pairs,'monthly_soil_coverage.csv':monthly,'district_joint_weather_coverage.csv':dr}
    s=dict(status='PASS_SPATIAL_SUPPORT_AUDIT',scope='NATIVE_GRID_SPATIAL_SUPPORT_AND_SHARED_DATE_LABELS_ONLY',districts=len(d),days=days,months_verified=240,rain_files_rehashed=20,soil_files_rehashed=240,study_soil_cells=len(union),study_soil_cells_valid_every_day=int((counts[union]==days).sum()),study_soil_cells_never_valid=int((counts[union]==0).sum()),study_soil_valid_cell_days=int(counts[union].sum()),study_soil_cells_with_supported_rain_overlap=len(jointids),joint_supported_study_soil_cells_every_day=int((counts[jointids]==days).sum()),joint_supported_study_soil_cell_days=int(counts[jointids].sum()),districts_with_joint_support_every_date=int((dr.days_no_joint_support==0).sum()),districts_with_joint_support_gaps=int((dr.days_no_joint_support>0).sum()),rainfall_date_label_convention_verified=False,temporal_cutoffs_aligned=False,event_coverage_verified=False,approved_training_labels=0,coverage_definition='Nominal soil cells with positive-area overlap inside district and at least one supported rain cell; not area coverage or exact point support',input_sha256={'boundary':sha(root/rain.BOUND),'rain_completion':sha(rd/'complete.json'),'soil_completion':sha(sd/'complete.json'),'soil_summary':sha(summary)})
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/'report'; stage.mkdir()
        for n,f in frames.items(): export(stage,n,f)
        s['output_sha256']={n:sha(stage/n) for n in frames}; (stage/'complete.json').write_text(json.dumps(s,indent=2,allow_nan=False),encoding='utf8'); stage.rename(out)
    print(dr.sort_values('joint_support_percent_of_nominal_soil_cell_days').head(10).to_string(index=False)); print(json.dumps(s,indent=2)); print('Output:',out)


def self_test():
    # Soil cell at x=.1 crosses nominal rain boundary x=.125. District clips it
    # so only missing rain is present in one district, supported rain in another.
    d=gpd.GeoDataFrame({'state':['A','A'],'district':['left','right']},geometry=[sh.box(.06,-.04,.12,.04),sh.box(.13,-.04,.145,.04)],crs=4326)
    rg=pd.DataFrame({'grid_id':[0,1],'valid_days':[0,7305]})
    groups,links,pairs,sy,sx=spatial(d,rg,np.array([0.]),np.array([.1]),np.array([0.]),np.array([0.,.25]))
    require(len(groups[('A','left')][1])==0 and len(groups[('A','right')][1])==1,'Triple intersection test failed')
    c,days,m,dr,u=accumulate(groups,[('synthetic',np.array([[True],[False],[True]]))],1)
    f=dr.set_index('district'); require(days==3 and c.tolist()==[2] and f.loc['left','days_no_joint_support']==3 and f.loc['right','days_no_joint_support']==1 and f.loc['right','joint_supported_soil_cell_days']==2,'Joint daily accounting failed')
    with tempfile.TemporaryDirectory() as tmp:
        for n,z in [('links.csv',links),('pairs.csv',pairs),('district.csv',dr),('month.csv',m)]: export(Path(tmp),n,z)
    try: spatial(d,rg.assign(valid_days=[1,7305]),np.array([0.]),np.array([.1]),np.array([0.]),np.array([0.,.25]))
    except ValueError: pass
    else: raise AssertionError('Accepted time varying rain mask')
    print('Synthetic district-clipped triple intersections, missing rain/soil, daily support accounting, CSV readback and inconsistent rain mask rejection: PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=ROOT); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test: self_test()
    else: run(a.root)
