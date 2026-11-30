"""Review reported landslide locations against native weather grids, without label approval.
Requires completed dynamic readiness, unified inventory and joint weather audit.
No weather observations extracted, dates corrected, polygons reduced to points, or events merged.
"""
import argparse, json, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely as sh
from audit_dynamic_data_readiness import require, sha, marker, read, export, KEY, RAIN, COARSE, profile
from audit_gsi_candidates import geometry_key
import audit_imd_rainfall_values as rain
from validate_era5_land_soil_pilot_fixed import LAT as SLAT, LON as SLON

ROOT=rain.ROOT
OUT=Path('data/processed/dynamic/dynamic_event_weather_review_v1')
START=pd.Timestamp('2006-01-01'); END=pd.Timestamp('2025-12-31')

def locate(x,y,lat,lon,step):
    # All candidate nominal grid cells at the reported point. Do not break edge ties.
    iy=np.flatnonzero(np.abs(lat-y)<=step/2+1e-9)
    ix=np.flatnonzero(np.abs(lon-x)<=step/2+1e-9)
    return [int(i*len(lon)+j) for i in iy for j in ix]

def calendar(day):
    d=pd.Timestamp(day); last=d-pd.Timedelta(days=2); first=last-pd.Timedelta(days=29)
    status='DATE_WINDOW_AVAILABLE' if START<=d<=END and first>=START and last<=END else 'OUTSIDE_2006_2025_OR_LOOKBACK'
    return dict(provisional_weather_last_date=last.date().isoformat(),provisional_weather_first_date=first.date().isoformat(),calendar_status=status)

def review(c,geo,d,rg,sg,pairs,rlat=rain.LAT,rlon=rain.LON,slat=SLAT,slon=SLON):
    require(not c.duplicated(KEY).any() and not geo.duplicated(KEY).any(),'Duplicate review keys')
    require(set(map(tuple,c[KEY].values))==set(map(tuple,geo[KEY].values)),'Review geometry keys differ')
    require(geo.crs.to_epsg()==4326 and d.crs.to_epsg()==4326,'CRS mismatch')
    require(geo.geometry.is_valid.all() and not geo.geometry.is_empty.any(),'Invalid review geometry')
    require(d.geometry.is_valid.all() and not d.geometry.is_empty.any(),'Invalid districts')
    require(not rg.grid_id.duplicated().any() and not sg.soil_grid_id.duplicated().any(),'Duplicate grid identities')
    rd=rg.set_index('grid_id').valid_days.astype(int).to_dict(); sd=sg.set_index('soil_grid_id').valid_days.astype(int).to_dict()
    require(set(rd.values())<={0,7305} and set(sd.values())<={0,7305},'Unexpected temporal masks')
    pairset=set(map(tuple,pairs[['state','district','soil_grid_id','rain_grid_id']].values))
    # Join the exact reported geometry to original district boundaries, including edge ties.
    join=gpd.sjoin(geo[KEY+['geometry']],d[['state','district','geometry']],how='left',predicate='intersects')
    links={k:list(zip(v.state.dropna(),v.district.dropna())) for k,v in join.groupby(KEY,sort=False)}
    geom=geo.set_index(KEY).geometry
    rows=[]
    for r in c.to_dict('records'):
        k=tuple(r[n] for n in KEY); g=geom.loc[k]; ds=links.get(k,[])
        require(geometry_key(g)==r['geometry_hash'],f'Geometry fingerprint mismatch {k}')
        require((g.geom_type=='Point' and r['geometry_kind']=='POINT') or (g.geom_type in ('Polygon','MultiPolygon') and r['geometry_kind']=='POLYGON'),f'Geometry kind mismatch {k}')
        a=dict(reported_longitude='',reported_latitude='',district_matches=len(ds),district_candidates=json.dumps(ds,ensure_ascii=False),rain_grid_candidates='',soil_grid_candidates='',rain_grid_id='',soil_grid_id='',rain_valid_days='',soil_valid_days='',point_support='POLYGON_LOCATION_REVIEW')
        if g.geom_type=='Point':
            ri=locate(g.x,g.y,rlat,rlon,.25); si=locate(g.x,g.y,slat,slon,.1)
            a.update(reported_longitude=g.x,reported_latitude=g.y,rain_grid_candidates=';'.join(map(str,ri)),soil_grid_candidates=';'.join(map(str,si)))
            if not ds: st='NO_DISTRICT_MATCH'
            elif len(ds)!=1: st='DISTRICT_BOUNDARY_REVIEW'
            elif not ri or not si: st='OUTSIDE_GRID_EXTENT'
            elif len(ri)!=1 or len(si)!=1: st='GRID_BOUNDARY_REVIEW'
            else:
                i,j=ri[0],si[0]; rv,sv=rd.get(i),sd.get(j)
                a.update(rain_grid_id=i,soil_grid_id=j,rain_valid_days=rv,soil_valid_days=sv)
                if rv is None or sv is None: st='GRID_NOT_IN_STUDY_AUDIT'
                elif rv!=7305: st='RAIN_UNSUPPORTED'
                elif sv!=7305: st='SOIL_UNSUPPORTED'
                elif (*ds[0],j,i) not in pairset: st='PAIR_LINK_REVIEW'
                else: st='REPORTED_POINT_JOINT_SUPPORT'
            a['point_support']=st
        cal=calendar(r['start_date']); eligible=a['point_support']=='REPORTED_POINT_JOINT_SUPPORT' and cal['calendar_status']=='DATE_WINDOW_AVAILABLE'
        # Prioritize evidence review, not automatic label acceptance. Reported accuracy is unverified.
        if not eligible: queue='SPATIAL_OR_CALENDAR_REVIEW'
        elif r['dynamic_screen']==COARSE: queue='COARSE_LOCATION_UNCERTAINTY_REVIEW'
        elif r['spatial_status']=='POINT_REPORTED_FINE_REVIEW': queue='FINE_REPORTED_LOCATION_PRIORITY'
        else: queue='UNCONFIRMED_LOCATION_REVIEW'
        rows.append(r|a|cal|dict(review_priority=queue,reported_point_and_calendar_supported=eligible,approved_training_label=False))
    f=pd.DataFrame(rows)
    return f

def checked_reports(folder,m):
    for n,h in m['output_sha256'].items(): require(sha(folder/n)==h,f'Changed report: {n}')

def run(root):
    root=root.resolve(); out=root/OUT; require(not out.exists(),'Output already exists; no overwrite')
    base=root/'data/processed/landslides'; dyn=root/'data/processed/dynamic'
    ready=dyn/'dynamic_data_readiness_v1'; rm=marker(ready/'complete.json'); require(rm['status']=='PASS' and rm['approved_training_labels']==0,'Readiness marker mismatch')
    cs=base/'candidate_selection_v1'; cm=marker(cs/'complete.json')
    names=['candidate_selection_flags.csv','dynamic_rain_day_review_records.csv','dynamic_review_units.csv']
    for n in names: require(sha(cs/n)==rm['input_sha256'][n],f'Changed review input: {n}')
    c,*_=profile(*(read(cs/n) for n in names),cm)
    require(len(c)==5095 and c.dynamic_screen.eq(RAIN).sum()==1605,'Unexpected review record count')
    j=dyn/'joint_weather_support_v1'; jm=marker(j/'complete.json'); require(jm['status']=='PASS_SPATIAL_SUPPORT_AUDIT' and jm['days']==7305 and jm['districts']==137,'Joint support audit mismatch')
    checked_reports(j,jm); rd=root/rain.OUT; ra=marker(rd/'complete.json'); require(sha(rd/'complete.json')==jm['input_sha256']['rain_completion'],'Rain audit changed'); checked_reports(rd,ra)
    require(sha(root/rain.BOUND)==jm['input_sha256']['boundary'],'Boundary changed')
    d=gpd.read_file(root/rain.BOUND).to_crs(4326); require(len(d)==137 and not d.duplicated(['state','district']).any(),'District key mismatch')
    rg=pd.read_csv(rd/'study_grid_cell_coverage.csv'); sg=pd.read_csv(j/'soil_grid_cell_coverage.csv'); pairs=pd.read_csv(j/'district_weather_pair_links.csv')
    for f,idcol,lat,lon,n in [(rg,'grid_id',rain.LAT,rain.LON,1029),(sg,'soil_grid_id',SLAT,SLON,5653)]:
        ids=f[idcol].to_numpy(dtype=int); require(len(f)==n and (ids>=0).all() and (ids<len(lat)*len(lon)).all(),'Grid ID range mismatch')
        require(np.allclose(f.latitude,lat[ids//len(lon)],atol=1e-6,rtol=0) and np.allclose(f.longitude,lon[ids%len(lon)],atol=1e-6,rtol=0),'Grid ID coordinate mismatch')
    inv=base/'unified_inventory_v1'; im=marker(inv/'complete.json'); require(im['status']=='PASS' and im['records']==128846 and im['approved_training_labels']==0,'Unified inventory marker mismatch')
    gp=inv/'unified_landslide_inventory.gpkg'; gs=[]
    for layer,kind in [('inventory_points','POINT'),('inventory_polygons','POLYGON')]:
        wanted=c.loc[c.geometry_kind.eq(kind),KEY]; g=gpd.read_file(gp,layer=layer,columns=KEY)
        require(g.crs.to_epsg()==4326,'Inventory CRS mismatch'); g=g.merge(wanted,on=KEY,validate='one_to_one'); gs.append(g)
    geo=gpd.GeoDataFrame(pd.concat(gs,ignore_index=True),geometry='geometry',crs=4326)
    f=review(c,geo,d,rg,sg,pairs)
    primary=f[f.dynamic_screen.eq(RAIN)].copy(); coarse=f[f.dynamic_screen.eq(COARSE)].copy()
    units=primary.groupby('dynamic_review_unit').agg(records=('qa_record_id','size'),date=('start_date','first'),supported_reported_points=('reported_point_and_calendar_supported','sum'),point_statuses=('point_support',lambda s:';'.join(sorted(set(s))))) .reset_index()
    unique_pairs=primary.loc[primary.reported_point_and_calendar_supported,['dynamic_review_unit','rain_grid_id','soil_grid_id']].drop_duplicates()
    units['distinct_supported_grid_pairs']=units.dynamic_review_unit.map(unique_pairs.groupby('dynamic_review_unit').size()).fillna(0).astype(int)
    require(len(units)==1273 and units.records.sum()==1605,'Review unit accounting mismatch')
    counts=f.groupby(['dynamic_screen','source','point_support','calendar_status']).size().rename('records').reset_index()
    # Human-editable evidence worksheet, separate from generated source records.
    fields=KEY+['dynamic_review_unit','event_review_group','start_date','source_link','original_dataset','original_id','reported_longitude','reported_latitude','spatial_status','accuracy_tier','reported_accuracy_m','date_status','date_role','trigger_raw','type_group','point_support','review_priority']
    worksheet=primary[fields].copy()
    for n in ['review_decision','verified_occurrence_date','verified_longitude','verified_latitude','verified_uncertainty_m','verified_event_id','evidence_reference','review_notes']: worksheet[n]=''
    frames={'primary_event_review.csv':primary,'coarse_location_review.csv':coarse,'review_unit_weather_summary.csv':units,'event_weather_support_counts.csv':counts,'primary_event_evidence_worksheet.csv':worksheet}
    summary=dict(status='PASS_REVIEW_QUEUE',scope='REPORTED_LOCATION_AND_CALENDAR_ONLY',records=len(f),primary_records=len(primary),coarse_records=len(coarse),primary_units=len(units),primary_supported_reported_points=int(primary.reported_point_and_calendar_supported.sum()),coarse_supported_reported_points=int(coarse.reported_point_and_calendar_supported.sum()),primary_units_with_supported_point=int(units.supported_reported_points.gt(0).sum()),primary_units_multiple_supported_pairs=int(units.distinct_supported_grid_pairs.gt(1).sum()),weather_values_extracted=0,approved_training_labels=0,events_merged=0,temporal_cutoffs_aligned=False,reported_location_accuracy_verified=False,provisional_lag_days=2,lookback_days=30,input_sha256={'readiness':sha(ready/'complete.json'),'joint_support':sha(j/'complete.json'),'inventory_gpkg':sha(gp),'candidate_flags':sha(cs/names[0])})
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        p=Path(tmp)/'report'; p.mkdir()
        for n,v in frames.items(): export(p,n,v)
        summary['output_sha256']={n:sha(p/n) for n in frames}; (p/'complete.json').write_text(json.dumps(summary,indent=2),encoding='utf8'); p.rename(out)
    print(counts.to_string(index=False)); print(json.dumps(summary,indent=2)); print('Output:',out)

def self_test():
    from shapely.geometry import Point, box
    d=gpd.GeoDataFrame(dict(state=['A'],district=['D']),geometry=[box(-.1,-.1,.4,.4)],crs=4326)
    gs=[Point(0,0),Point(.125,0),Point(.24,0),box(.01,.01,.02,.02),Point(0,0)]
    geo=gpd.GeoDataFrame(dict(source=['GSI']*5,qa_record_id=list('abcde')),geometry=gs,crs=4326)
    c=pd.DataFrame([dict(source='GSI',qa_record_id=k,geometry_hash=geometry_key(g),geometry_kind='POINT' if g.geom_type=='Point' else 'POLYGON',start_date='2026-01-01' if k=='e' else '2023-07-01',dynamic_screen=RAIN,spatial_status='POINT_ACCURACY_UNCONFIRMED') for k,g in zip('abcde',gs)])
    rg=pd.DataFrame(dict(grid_id=[0,1],valid_days=[7305,0])); sg=pd.DataFrame(dict(soil_grid_id=[0,1,2,3],valid_days=[7305]*4)); pairs=pd.DataFrame(dict(state=['A'],district=['D'],soil_grid_id=[0],rain_grid_id=[0]))
    f=review(c,geo,d,rg,sg,pairs,np.array([0.]),np.array([0.,.25]),np.array([0.]),np.array([0.,.1,.2,.3]))
    assert f.point_support.tolist()==['REPORTED_POINT_JOINT_SUPPORT','GRID_BOUNDARY_REVIEW','RAIN_UNSUPPORTED','POLYGON_LOCATION_REVIEW','REPORTED_POINT_JOINT_SUPPORT'],f.point_support.tolist()
    assert f.reported_point_and_calendar_supported.tolist()==[True,False,False,False,False]
    assert not f.approved_training_label.any(); assert calendar('2006-02-01')['calendar_status']=='DATE_WINDOW_AVAILABLE'; assert calendar('2006-01-31')['calendar_status']!='DATE_WINDOW_AVAILABLE'
    bad=c.copy(); bad.loc[0,'geometry_hash']='bad'
    try: review(bad,geo,d,rg,sg,pairs,np.array([0.]),np.array([0.,.25]),np.array([0.]),np.array([0.,.1,.2,.3]))
    except ValueError: pass
    else: raise AssertionError('Bad geometry hash accepted')
    with tempfile.TemporaryDirectory() as tmp: export(Path(tmp),'test.csv',f)
    print('Synthetic exact point support, boundary ambiguity, polygon deferral, calendar cutoff, geometry fingerprint and CSV readback: PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=ROOT); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test: self_test()
    else: run(a.root)
