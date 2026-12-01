"""Extract retrospective weather features for the frozen GSI report review queue.
Requires prior IMD and joint weather audits and EDH acquisition scripts in scripts/.
Does not approve labels, sample negatives, train, or alter existing inputs.
"""
import argparse, json, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from audit_dynamic_data_readiness import require, sha, marker, read, export
import audit_imd_rainfall_values as rain
import download_edh_soil_history as soil
from prepare_dynamic_event_weather_review import calendar
ROOT=Path(__file__).resolve().parent.parent
QUEUE=Path('data/processed/dynamic/gsi_report_evidence_v1/gsi_consolidated_provisional_event_queue_v1.csv')
QUEUE_SHA='221b7fcaf5bc6ab9ca6c775007397894ab513300bf50190f19a85bcb4d3153d9'
OUT=Path('data/processed/dynamic/gsi_provisional_weather_features_v1')

def cells(x,y,lat,lon,step,rounding=0):
    # Reject a reported point whose coordinate rounding interval touches multiple cells.
    iy=np.flatnonzero(abs(lat-y)<=step/2+rounding+1e-9)
    ix=np.flatnonzero(abs(lon-x)<=step/2+rounding+1e-9)
    return [int(i*len(lon)+j) for i in iy for j in ix]

def features(r,a,b):
    r,a,b=[np.asarray(z,dtype=float) for z in (r,a,b)]
    require(all(z.shape==(30,) and np.isfinite(z).all() for z in (r,a,b)), 'Incomplete weather window')
    require((r>=0).all() and ((a>=0)&(a<=1)).all() and ((b>=0)&(b<=1)).all(),'Weather values out of range')
    f={f'rain_sum_{w}d_mm':float(r[-w:].sum()) for w in (1,2,3,7,10,14,30)}
    for w in (3,7,14,30):
        f[f'rain_max_{w}d_mm']=float(r[-w:].max());f[f'rain_wetdays_ge1mm_{w}d']=int((r[-w:]>=1).sum())
    for name,z in [('swvl1',a),('swvl2',b)]:
        f[name+'_latest']=float(z[-1])
        for w in (3,7,14):f[f'{name}_mean_{w}d']=float(z[-w:].mean())
        f[name+'_change_7d']=float(z[-1]-z[-8])
    return f

def run(root):
    import geopandas as gpd
    root=root.resolve(); out=root/OUT; require(not out.exists(),f'Output exists: {out}; preserve before rerun')
    queue=root/QUEUE;require(sha(queue)==QUEUE_SHA,'Queue checksum changed; use original downloaded CSV')
    q=read(queue); require(len(q)==343 and q.candidate_id.is_unique and q.approved_training_label.str.lower().eq('false').all(),'Queue count/label mismatch')
    dyn=root/'data/processed/dynamic';rd=root/rain.OUT; jd=dyn/'joint_weather_support_v1'; sd=root/soil.OUT
    rm,jm,sm=[marker(p/'complete.json') for p in (rd,jd,sd)]
    require(rm['status']=='PASS_VALUE_AUDIT' and jm['status']=='PASS_SPATIAL_SUPPORT_AUDIT' and sm['status']=='PASS_FULL_ACQUISITION','Required audits/acquisition not complete')
    require(sha(rd/'complete.json')==jm['input_sha256']['rain_completion'] and sha(sd/'complete.json')==jm['input_sha256']['soil_completion'],'Audit dependencies changed')
    for folder,m,names in [(rd,rm,['annual_rainfall_value_audit.csv','study_grid_cell_coverage.csv']),(jd,jm,['soil_grid_cell_coverage.csv','district_weather_pair_links.csv'])]:
        for n in names:require(sha(folder/n)==m['output_sha256'][n],f'Changed audit report: {n}')
    summary=sd/'monthly_acquisition_summary.csv'; require(sha(summary)==sm['summary_sha256'] and sha(summary)==jm['input_sha256']['soil_summary'],'Soil manifest changed')
    mf=read(summary).set_index('month'); annual=read(rd/'annual_rainfall_value_audit.csv').set_index('year')
    bp=root/rain.BOUND; require(sha(bp)==jm['input_sha256']['boundary'],'Boundary changed')
    d=gpd.read_file(bp).to_crs(4326);require(len(d)==137 and not d.duplicated(['state','district']).any(),'Unexpected district boundaries')
    require(d.geometry.is_valid.all() and (~d.geometry.is_empty).all(),'Invalid district geometry')
    rg=read(rd/'study_grid_cell_coverage.csv');sg=read(jd/'soil_grid_cell_coverage.csv'); pairs=read(jd/'district_weather_pair_links.csv')
    slat,slon=soil.ref.LAT,soil.ref.LON
    for f,idcol,lat,lon in [(rg,'grid_id',rain.LAT,rain.LON),(sg,'soil_grid_id',slat,slon)]:
        ids=f[idcol].astype(int).to_numpy();require(f[idcol].is_unique and (ids>=0).all() and (ids<len(lat)*len(lon)).all(),'Grid identifiers invalid')
        require(np.allclose(f.latitude.astype(float),lat[ids//len(lon)],atol=1e-6,rtol=0) and np.allclose(f.longitude.astype(float),lon[ids%len(lon)],atol=1e-6,rtol=0),'Grid coordinates changed')
    rv=rg.set_index('grid_id').valid_days.astype(int).to_dict();sv=sg.set_index('soil_grid_id').valid_days.astype(int).to_dict();pkeys=set(map(tuple,pairs[['state','district','rain_grid_id','soil_grid_id']].values))
    points=gpd.GeoDataFrame(q[['candidate_id']],geometry=gpd.points_from_xy(q.reported_longitude.astype(float),q.reported_latitude.astype(float)),crs=4326)
    joined=gpd.sjoin(points,d[['state','district','geometry']],how='left',predicate='intersects'); links={k:list(zip(g.state.dropna(),g.district.dropna())) for k,g in joined.groupby('candidate_id')}
    rows=[]
    for r in q.to_dict('records'):
        x,y=float(r['reported_longitude']),float(r['reported_latitude']); pad=.0005 if r['evidence_tier']=='PROVISIONAL_REMAL_GRID_DAY_REVIEW' else 0
        ri=cells(x,y,rain.LAT,rain.LON,.25,pad);si=cells(x,y,slat,slon,.1,pad);ds=links.get(r['candidate_id'],[]);cal=calendar(r['provisional_occurrence_day'])
        rr,ss=str(ri[0]) if len(ri)==1 else '',str(si[0]) if len(si)==1 else ''
        st='SUPPORTED_REPORTED_POINT'
        if cal['calendar_status']!='DATE_WINDOW_AVAILABLE':st='CALENDAR_REVIEW'
        elif len(ds)!=1:st='OUTSIDE_OR_AMBIGUOUS_DISTRICT'
        elif len(ri)!=1 or len(si)!=1:st='GRID_BOUNDARY_OR_ROUNDING_REVIEW'
        elif rv.get(rr)!=7305 or sv.get(ss)!=7305:st='WEATHER_SUPPORT_REVIEW'
        elif (*ds[0],rr,ss) not in pkeys:st='DISTRICT_GRID_PAIR_REVIEW'
        elif (r['prior_rain_grid_id'] and r['prior_rain_grid_id']!=rr) or (r['prior_soil_grid_id'] and r['prior_soil_grid_id']!=ss):st='PRIOR_GRID_ID_CONFLICT'
        rows.append(r|cal|dict(matched_districts=json.dumps(ds),rain_grid_id=rr,soil_grid_id=ss,point_support=st,rounding_pad_deg=pad))
    f=pd.DataFrame(rows);s=f[f.point_support=='SUPPORTED_REPORTED_POINT'].copy(); require(len(s)>0,'No supported provisional candidates')
    keys=['provisional_occurrence_day','rain_grid_id','soil_grid_id']; s['weather_unit_id']=s[keys].agg('|'.join,axis=1); f=f.merge(s[['candidate_id','weather_unit_id']],on='candidate_id',how='left',validate='one_to_one')
    units=s.drop_duplicates(keys).copy(); dates=pd.DatetimeIndex(sorted({t for r in units.itertuples() for t in pd.date_range(r.provisional_weather_first_date,r.provisional_weather_last_date)})); rid=sorted(s.rain_grid_id.astype(int).unique());sid=sorted(s.soil_grid_id.astype(int).unique());
    R=pd.DataFrame(index=dates,columns=rid,dtype=float); A=pd.DataFrame(index=dates,columns=sid,dtype=float);B=A.copy(); inputs={}
    for year in sorted(set(dates.year)):
        p=root/'data/raw/imd_nc'/f'RF25_ind{year}_rfp25.nc';h=sha(p);require(h==annual.loc[str(year),'file_sha256'],f'Rain raw changed {year}');z,dt,_,_=rain.read_year(p,year); take=dates[dates.year==year];ix=dt.get_indexer(take);require((ix>=0).all(),'Rain dates missing');R.loc[take,:]=z.reshape(len(dt),-1)[np.ix_(ix,rid)]; inputs[str(p.relative_to(root))]=h;print('Rain year',year,flush=True)
    for month in sorted(set(dates.strftime('%Y-%m'))):
        p,_=soil.filepaths(root,month);check=soil.verify_checkpoint(root,month);require(check and check['sha256']==mf.loc[month,'sha256'],f'Soil checkpoint mismatch {month}');z=soil.read_local(p,month);dt=soil.dates(month);take=dates[dates.strftime('%Y-%m')==month];ix=dt.get_indexer(take);require((ix>=0).all(),'Soil dates missing');
        for dest,name in [(A,'swvl1'),(B,'swvl2')]:dest.loc[take,:]=z[name].reshape(len(dt),-1)[np.ix_(ix,sid)]
        inputs[str(p.relative_to(root))]=check['sha256']; print('Soil month',month,flush=True)
    result=[]
    for r in units.itertuples():
        t=pd.date_range(r.provisional_weather_first_date,r.provisional_weather_last_date); require(len(t)==30 and t[-1]==pd.Timestamp(r.provisional_occurrence_day)-pd.Timedelta(days=2),'Window alignment failure')
        v=features(R.loc[t,int(r.rain_grid_id)],A.loc[t,int(r.soil_grid_id)],B.loc[t,int(r.soil_grid_id)])
        result.append(dict(weather_unit_id=r.weather_unit_id,provisional_occurrence_day=r.provisional_occurrence_day,rain_grid_id=r.rain_grid_id,soil_grid_id=r.soil_grid_id,window_start=t[0].date().isoformat(),window_end=t[-1].date().isoformat(),candidate_count=int((s.weather_unit_id==r.weather_unit_id).sum()),approved_training_label=False,**v))
    result=pd.DataFrame(result);require(result.weather_unit_id.is_unique and result.candidate_count.sum()==len(s),'Unit accounting mismatch')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        p=Path(tmp)/'report';p.mkdir();frames={'candidate_weather_support.csv':f,'provisional_weather_grid_day_features.csv':result,'weather_support_counts.csv':f.groupby('point_support').size().rename('records').reset_index()}
        for n,v in frames.items():export(p,n,v)
        meta=dict(status='PASS_PROVISIONAL_FEATURE_EXTRACTION',scope='RETROSPECTIVE_REVIEW_FEATURES_ONLY',candidates=len(q),supported_candidates=len(s),weather_units=len(result),distinct_dates=int(result.provisional_occurrence_day.nunique()),distinct_rain_grid_days=len(result.drop_duplicates(['provisional_occurrence_day','rain_grid_id'])),approved_training_labels=0,lag_days=2,lookback_days=30,weather_date_label_convention_verified=False,operational_availability_verified=False,queue_sha256=QUEUE_SHA,weather_input_sha256=inputs,output_sha256={n:sha(p/n) for n in frames});(p/'complete.json').write_text(json.dumps(meta,indent=2),encoding='utf8');p.rename(out)
    print(json.dumps({k:v for k,v in meta.items() if k!='weather_input_sha256'},indent=2));print('Output:',out)

def self_test():
    lat=np.array([0.,.1]);lon=np.array([0.,.1]); assert cells(.01,.01,lat,lon,.1)==[0];assert cells(.05,.01,lat,lon,.1)==[0,1];assert cells(.0498,.01,lat,lon,.1,.0005)==[0,1]
    r=np.arange(1.,31.);a=np.linspace(.1,.4,30);b=a+.1;f=features(r,a,b);assert f['rain_sum_30d_mm']==465 and f['rain_sum_3d_mm']==87 and f['rain_wetdays_ge1mm_7d']==7 and f['swvl1_latest']==.4;assert abs(f['swvl2_change_7d']-(b[-1]-b[-8]))<1e-12
    assert calendar('2006-02-01')['calendar_status']=='DATE_WINDOW_AVAILABLE'
    assert calendar('2006-01-31')['calendar_status']!='DATE_WINDOW_AVAILABLE'
    try: features(np.full(30,np.nan),a,b)
    except ValueError:pass
    else:raise AssertionError('Missing values accepted')
    print('Synthetic grid ambiguity, rounding interval, antecedent windows, feature calculations and missing-value rejection: PASS')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--self-test',action='store_true');a=p.parse_args();self_test() if a.self_test else run(a.root)
