"""Batch 01 spatial/weather review only. Run from Landslide_ML root.
No label approval, model scoring, training or modification of V1 inputs.
Requires existing numpy, pandas, geopandas, shapely, pyproj, xarray backend.
"""
import argparse, hashlib, json, math, sys
from pathlib import Path, PureWindowsPath
import numpy as np
import pandas as pd
from pyproj import Geod, CRS, Transformer
from shapely.geometry import Point, box
from shapely.ops import transform

LAND=Path('data/processed/landslides'); DYN=Path('data/processed/dynamic')
DS=DYN/'dynamic_research_dataset_v1'; SPL=DYN/'dynamic_training_splits_v1'
OUT=LAND/'gsi_batch_01_spatial_audit_v1'
INPUTS={
 'review':(LAND/'gsi_event_evidence_review_v2/gsi_batch_01_consolidated_review.csv','1411489c268543f05d724a09c2ff8d1e9e0c74c18e7a78092fceaffd837bdf17'),
 'reports':(LAND/'gsi_report_evidence_triage_v1/report_inventory.csv','4323a788bfc40e8d56ca55c7652dcd0e8e0bb8856f1b9de1d211f44ec0692630'),
 'groups':(SPL/'weather_group_metadata.csv','a796b34bb8ab2130cc9463e7baa0a79ffc84968739d80da07672720e44d17ee4'),
 'roles':(SPL/'split_assignments.csv','a3eb207d98ca19c514b933ca0b7c8292da76563788fab836595b5c846483a630'),
 'links':(DS/'candidate_source_links.csv','ff049f08b07727dcd3738907122162c970a5195501e95dabb78e91b472f09bfa'),
 'static':(LAND/'static_spatial_split_v1/split_manifest.csv','8c5ce5caadae4e46bfd3c6c1bc827a2e3d1a44a55a9207b6478299491284cb8a'),
 'selected':(LAND/'static_augmentation_v1/selected_training_ids.csv','1179e463aa6362269339306e307bc59d4bc0bf3c360ed7922239f61909a076b2'),
}
DATASET_HASH='14949fab6a5c23524dc4963acff7b0016d35fc7dc53fe977e49a1ec063c8cd2b'
HELPERS={'audit_dynamic_weather_extremes.py':'70dd2dd148b414d7ec56cf81802462e4226ac964aab310cbbfb13440a30c2cd2','audit_dynamic_soil_moisture.py':'e42d0d4ec28bd84b58cc09b2f95d7071f8580fde43104b322f26859340bf1767'}
G=Geod(ellps='WGS84'); UID='weather_unit_id'; REVIEW='REVIEW_SPATIAL_AND_EVENT_IDENTITY'

def req(ok,msg):
    if not bool(ok): raise ValueError(msg)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def verify(p,h):
    req(p.is_file(),f'Missing file: {p}'); req(sha(p)==h,f'Checksum mismatch: {p}')
def load(p): return pd.read_csv(p,keep_default_na=False,low_memory=False,encoding='utf-8-sig')
def write(out,name,d):
    d.to_csv(out/name,index=False,encoding='utf-8')
def date(s):
    return pd.to_datetime(s,format='%Y-%m-%d',errors='raise')
def gid(lat,lon,soil=False):
    y0,x0,step,ny,nx=(21,72,.1,171,261) if soil else (6.5,66.5,.25,129,135)
    y,x=(lat-y0)/step,(lon-x0)/step; i,j=int(np.rint(y)),int(np.rint(x))
    req(0<=i<ny and 0<=j<nx and abs(y-i)<.5-1e-9 and abs(x-j)<.5-1e-9,'Outside grid or ambiguous midpoint')
    cy,cx=y0+i*step,x0+j*step
    # Spherical-cell boundary distance approximated by ellipsoidal cardinal distances.
    dist=min(abs(G.inv(lon,lat,xx,yy)[2]) for xx,yy in [(cx-step/2,lat),(cx+step/2,lat),(lon,cy-step/2),(lon,cy+step/2)])
    return i*nx+j,dist

def distances(lat,lon,lats,lons):
    return G.inv(np.full(len(lats),lon),np.full(len(lats),lat),np.asarray(lons,float),np.asarray(lats,float))[2]

def tabular(tables):
    r,rep,d,roles,l,s,sel=(tables[k] for k in ('review','reports','groups','roles','links','static','selected'))
    req(len(r)==117 and not r.duplicated(['report_path','event_id']).any(),'Unexpected review register')
    req(r.approved_for_training.astype(str).str.lower().eq('false').all(),'Review contains approved label')
    req(rep.report_path.is_unique,'Duplicate report path')
    req(r.pdf_sha256.eq(r.report_path.map(rep.set_index('report_path').pdf_sha256)).all(),'Report checksum linkage mismatch')
    c=r[r.decision.eq(REVIEW)].copy();req(len(c)==38,'Expected 38 shortlisted records')
    c['candidate_id']=c.report_path+'::'+c.event_id.astype(str)
    c['day']=date(c.recorded_date);req(c.day.dt.year.between(2007,2023).all(),'Protected year or invalid date')
    req(len(d)==1612 and d[UID].is_unique and len(l)==1547,'Unexpected V1 dynamic data')
    rr=roles[roles.evaluation.eq('chronological_holdout')][[UID,'role']]
    req(rr[UID].is_unique and set(rr[UID])==set(d[UID]),'Chronological roles mismatch')
    d=d.merge(rr,on=UID,validate='one_to_one'); d['day']=date(d.day)
    req(d.role.value_counts().to_dict()=={'train':689,'test':516,'validation':332,'excluded':75},'Frozen role counts mismatch')
    req(set(l[UID])==set(d.loc[d.target_reported_event_proxy.eq(1),UID]),'Source link coverage mismatch')
    req(len(s)==89901 and s.sample_id.is_unique and len(sel)==59303 and sel.sample_id.is_unique,'Static counts mismatch')
    req(set(sel.sample_id)<=set(s.sample_id),'Selected static ID missing')
    s=s.copy();s['selected_train']=s.sample_id.isin(sel.sample_id)
    req(s.loc[s.selected_train,'split_status'].isin(['TRAIN','SENSITIVITY_TRAIN_ELIGIBLE']).all(),'Protected static row selected')
    req(s[['latitude','longitude']].apply(pd.to_numeric,errors='raise').notna().all().all(),'Invalid static coordinates')
    l=l.merge(d[[UID,'role','dependence_group']],on=UID,validate='many_to_one');l['day']=date(l.day)
    rows=[]; overlaps=[]; near=[]; static=[]
    for a in c.itertuples(index=False):
        lat,lon=float(a.latitude_review),float(a.longitude_review)
        ri,rb=gid(lat,lon);si,sb=gid(lat,lon,True); day=a.day
        uid=f'{day:%Y-%m-%d}|{ri}|{si}'
        req(uid==a.nominal_weather_unit,'Nominal assignment differs: '+a.candidate_id)
        dd=(d.day-day).dt.days.abs();rn=(abs(d.rain_grid_id//135-ri//135)<=1)&(abs(d.rain_grid_id%135-ri%135)<=1); same_soil=d.soil_grid_id.eq(si)
        hit=(dd<=29)&(rn|same_soil);bg=(dd<=31)&rn&d.target_reported_event_proxy.eq(0)
        for h in d[hit|bg].itertuples(index=False):
            k=abs((h.day-day).days); nr=abs(h.rain_grid_id//135-ri//135)<=1 and abs(h.rain_grid_id%135-ri%135)<=1
            overlaps.append(dict(candidate_id=a.candidate_id,existing_unit=h.weather_unit_id,role=h.role,dependence_group=h.dependence_group,target=h.target_reported_event_proxy,day_difference=k,window_overlap=k<=29 and (nr or h.soil_grid_id==si),background_exclusion_conflict=k<=31 and nr and h.target_reported_event_proxy==0,exact_unit=h.weather_unit_id==uid))
        ds=distances(lat,lon,l.latitude,l.longitude); delta=(l.day-day).dt.days.abs()
        for j in np.flatnonzero((ds<=5000)&(delta<=31)):
            h=l.iloc[j];near.append(dict(candidate_id=a.candidate_id,source=h.source,record_id=h.record_id,slide_id=h.slide_id,source_reference=h.source_reference,existing_unit=h[UID],role=h.role,day_difference=int(delta.iloc[j]),distance_m=float(ds[j])))
        sd=distances(lat,lon,s.latitude,s.longitude)
        for role,mask in [('selected_train',s.selected_train),('validation',s.split_status.eq('VALIDATION')),('test',s.split_status.eq('TEST'))]:
            for target in (0,1):
                ids=np.flatnonzero(mask & s.provisional_target.eq(target))
                if len(ids):
                    j=ids[np.argmin(sd[ids])];h=s.iloc[j]; static.append(dict(candidate_id=a.candidate_id,static_role=role,target=target,nearest_sample_id=h.sample_id,nearest_state=h.state,nearest_district=h.district,nearest_distance_m=float(sd[j]),within_100m=int((sd[ids]<=100).sum()),within_1km=int((sd[ids]<=1000).sum())))
        rows.append(dict(candidate_id=a.candidate_id,report_path=a.report_path,event_id=a.event_id,recorded_date=a.recorded_date,latitude=lat,longitude=lon,nominal_weather_unit=uid,rain_grid_id=ri,soil_grid_id=si,rain_edge_distance_m=rb,soil_edge_distance_m=sb,edge_sensitive_100m=min(rb,sb)<=100,edge_sensitive_500m=min(rb,sb)<=500,edge_sensitive_1000m=min(rb,sb)<=1000,exact_v1_unit=uid in set(d[UID]),direct_window_overlap_rows=int(hit.sum()),background_conflict_rows=int(bg.sum()),protected_window_overlap_rows=int((hit&d.role.isin(['validation','test','excluded'])).sum()),same_day_source_links_within_5km=int(((ds<=5000)&(delta==0)).sum()),approved_for_training=False))
    q=pd.DataFrame(rows);req(q.nominal_weather_unit.nunique()==7,'Unexpected weather-unit count')
    return q,pd.DataFrame(overlaps,columns=['candidate_id','existing_unit','role','dependence_group','target','day_difference','window_overlap','background_exclusion_conflict','exact_unit']),pd.DataFrame(near,columns=['candidate_id','source','record_id','slide_id','source_reference','existing_unit','role','day_difference','distance_m']),pd.DataFrame(static)

def candidate_dependence(q):
    units=q.drop_duplicates('nominal_weather_unit').reset_index(drop=True)
    parent=list(range(len(units))); pairs=[]
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,a in enumerate(units.itertuples(index=False)):
        for j in range(i):
            b=units.iloc[j];days=abs((pd.Timestamp(a.recorded_date)-pd.Timestamp(b.recorded_date)).days)
            adjacent=abs(a.rain_grid_id//135-b.rain_grid_id//135)<=1 and abs(a.rain_grid_id%135-b.rain_grid_id%135)<=1
            if days<=29 and (adjacent or a.soil_grid_id==b.soil_grid_id):
                parent[find(i)]=find(j)
                pairs.append(dict(unit_a=a.nominal_weather_unit,unit_b=b.nominal_weather_unit,day_difference=days,adjacent_rain_grid=adjacent,same_soil_grid=a.soil_grid_id==b.soil_grid_id))
    groupmap={u:f'B01-{find(i):02d}' for i,u in enumerate(units.nominal_weather_unit)}
    q=q.copy();q['nominal_candidate_dependence_cluster']=q.nominal_weather_unit.map(groupmap)
    return q,pd.DataFrame(pairs,columns=['unit_a','unit_b','day_difference','adjacent_rain_grid','same_soil_grid'])

def geometry_review(root,q):
    import geopandas as gp
    path=root/LAND/'unified_inventory_v1/unified_landslide_inventory.gpkg';req(path.is_file(),f'Missing unified inventory: {path}')
    results=[]; log=[]
    cols=['source','qa_record_id','original_id','date_status','date_precision','start_date','end_date','trigger_group','type_group','accuracy_tier','record_deleted']
    for layer in ('inventory_points','inventory_polygons'):
        g=gp.read_file(path,layer=layer,columns=cols);req(g.crs is not None,f'Missing CRS in {layer}')
        req(set(cols)<=set(g.columns),f'Missing inventory attributes: {layer}')
        g=g.to_crs(4326);ok=g.geometry.notna() & ~g.geometry.is_empty & g.geometry.is_valid
        log.append(dict(layer=layer,rows=len(g),valid_geometry=int(ok.sum()),invalid_or_missing=int((~ok).sum())))
        g=g[ok].reset_index(drop=True);idx=g.sindex
        for a in q.itertuples(index=False):
            # 0.15 degrees is a deliberately generous search envelope for 5 km at study latitudes.
            cand=idx.query(box(a.longitude-.15,a.latitude-.15,a.longitude+.15,a.latitude+.15))
            crs=CRS.from_proj4(f'+proj=aeqd +lat_0={a.latitude} +lon_0={a.longitude} +datum=WGS84 +units=m +no_defs')
            tf=Transformer.from_crs(4326,crs,always_xy=True).transform
            for j in cand:
                h=g.iloc[int(j)];dist=transform(tf,h.geometry).distance(Point(0,0))
                if dist<=5000:
                    row=dict(candidate_id=a.candidate_id,inventory_layer=layer,distance_m=dist,coordinate_intersects_geometry=bool(h.geometry.covers(Point(a.longitude,a.latitude))))
                    row.update({k:h[k] for k in cols});results.append(row)
    return pd.DataFrame(results,columns=['candidate_id','inventory_layer','distance_m','coordinate_intersects_geometry']+cols),pd.DataFrame(log),sha(path)

def district_review(root,q,path=None,layer=None):
    import geopandas as gp
    if path is None:
        paths=[p for p in (root/'data').rglob('*') if p.is_file() and p.suffix.lower() in {'.gpkg','.shp','.geojson','.json'} and 'district' in p.stem.lower() and not any(x in p.parts for x in ('landslides','dynamic'))]
        if len(paths)!=1:
            return pd.DataFrame([dict(candidate_id=a.candidate_id,status='DISTRICT_FILE_NOT_UNAMBIGUOUS',candidate_paths=';'.join(str(p.relative_to(root)) for p in paths)) for a in q.itertuples(index=False)]),None
        path=paths[0]
    else: path=(root/Path(path)).resolve()
    if path.suffix.lower()=='.gpkg' and not layer:
        layers=gp.list_layers(path); names=layers.loc[layers.geometry_type.str.contains('Polygon',case=False,na=False),'name'].tolist()
        if len(names)!=1:
            return pd.DataFrame([dict(candidate_id=a.candidate_id,status='DISTRICT_LAYER_NOT_UNAMBIGUOUS',candidate_paths=';'.join(names)) for a in q.itertuples(index=False)]),None
        layer=names[0]
    g=gp.read_file(path,layer=layer) if layer else gp.read_file(path)
    req(g.crs is not None,'District file CRS missing');g=g.to_crs(4326)
    names={str(k).lower():k for k in g.columns}
    district=next((names[k] for k in ('district','district_name','dist_name','distname','dtname','dt_name','name_2','district_n','dist_name_') if k in names),None)
    state=next((names[k] for k in ('state','state_name','stname','st_name','name_1','state_ut') if k in names),None)
    req(district is not None,f'Could not identify district name field; columns={list(g.columns)}')
    rows=[];g=g[g.geometry.notna()&~g.geometry.is_empty&g.geometry.is_valid]
    for a in q.itertuples(index=False):
        p=Point(a.longitude,a.latitude);h=g[g.geometry.covers(p)]
        rows.append(dict(candidate_id=a.candidate_id,status='ONE_POLYGON_MATCH' if len(h)==1 else 'NO_OR_MULTIPLE_POLYGON_MATCHES',match_count=len(h),district_names=';'.join(h[district].astype(str)),state_names=';'.join(h[state].astype(str)) if state else '',boundary_path=str(path),boundary_layer=layer or '',boundary_source_independently_verified=False))
    return pd.DataFrame(rows),sha(path)

def weather_review(root,q,dm):
    import audit_dynamic_weather_extremes as rain
    import audit_dynamic_soil_moisture as soil
    raw=dm['weather_input_sha256'];cache={}; logs=[];rows=[]
    def resolve(name):
        if name in cache:return cache[name]
        matches=[(k,h) for k,h in raw.items() if PureWindowsPath(k).name==name]
        if len(matches)==1:
            rel,expected=matches[0];p=root.joinpath(*PureWindowsPath(rel).parts)
            if not p.is_file(): info=(None,'FROZEN_FILE_MISSING',expected,'')
            else:
                actual=sha(p);info=(p,'FROZEN_HASH_MATCH' if actual==expected else 'FROZEN_HASH_MISMATCH',expected,actual)
        elif len(matches)>1:info=(None,'AMBIGUOUS_FROZEN_FILE','','')
        else:
            found=list((root/'data/raw').rglob(name))
            info=(found[0],'NOT_IN_V1_MANIFEST','',sha(found[0])) if len(found)==1 else (None,'UNPINNED_MISSING_OR_AMBIGUOUS','','')
        cache[name]=info;logs.append(dict(filename=name,path=str(info[0] or ''),provenance=info[1],expected_sha256=info[2],actual_sha256=info[3]));return info
    for a in q.drop_duplicates('nominal_weather_unit').itertuples(index=False):
        day=pd.Timestamp(a.recorded_date);days=pd.date_range(day-pd.Timedelta(days=31),day-pd.Timedelta(days=2));rv=sv=0;issues=[];unpinned=False
        for typ,groups in [('rain',pd.Series(days,index=days).groupby(days.year)),('soil',pd.Series(days,index=days).groupby(days.strftime('%Y-%m')))]:
            for key,dd in groups:
                name=f'RF25_ind{key}_rfp25.nc' if typ=='rain' else f'edh_soil_{str(key).replace("-","_")}.nc'
                p,status,_,_=resolve(name)
                if status not in ('FROZEN_HASH_MATCH','NOT_IN_V1_MANIFEST'):
                    issues.append(f'{name}:{status}');continue
                unpinned|=status=='NOT_IN_V1_MANIFEST'
                try:
                    if typ=='rain':
                        vals,_=rain.read_year(p,int(key),dd.values,np.full(len(dd),a.rain_grid_id));rv+=len(vals)
                    else:
                        vals,_=soil.read_month(p,str(key),dd.values,np.full(len(dd),a.soil_grid_id),171);sv+=len(vals)
                except Exception as e:issues.append(f'{name}:{type(e).__name__}:{e}')
        rows.append(dict(nominal_weather_unit=a.nominal_weather_unit,window_start=str(days[0].date()),window_end=str(days[-1].date()),rain_days_valid=rv,soil_days_both_layers_valid=sv,all_30_days_available=rv==sv==30,uses_unpinned_raw_file=unpinned,issues='; '.join(issues),operational_availability_verified=False,approved_for_training=False))
    return pd.DataFrame(rows),pd.DataFrame(logs)

def selftest():
    assert gid(27.0258055556,88.2484722222)[0]==11157
    assert gid(27.0258055556,88.2484722222,True)[0]==15822
    try:gid(27.125,88.25)
    except ValueError:pass
    else:raise AssertionError('midpoint accepted')
    assert gid(27.05001,88.27,True)[1]<2
    assert abs(distances(27,88,[27],[88])[0])<1e-6
    assert 1000<distances(27,88,[27.01],[88])[0]<1200
    print('Synthetic grid IDs, midpoint rejection, boundary sensitivity and geodesic distances: PASS')

def main():
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--root',default='.');p.add_argument('--district-file');p.add_argument('--district-layer');args=p.parse_args()
    if args.self_test:selftest();return
    root=Path(args.root).resolve();out=root/OUT
    req(not out.exists(),f'Output already exists; preserve previous run: {out}')
    tables={}; hashes={}
    for k,(rel,h) in INPUTS.items():verify(root/rel,h);tables[k]=load(root/rel);hashes[k]=h
    dm_path=root/DS/'complete.json';verify(dm_path,DATASET_HASH);dm=json.loads(dm_path.read_text(encoding='utf-8-sig'));hashes['dataset_manifest']=DATASET_HASH
    for name,h in HELPERS.items():verify(root/'scripts'/name,h)
    # Verify the six original report files, not just their register references.
    for path,h in tables['review'][['report_path','pdf_sha256']].drop_duplicates().itertuples(index=False,name=None):
        verify(root/'data/raw/landslides/GSI_evidence_reports'/path,h)
    print('Frozen input hashes and six original PDF checksums: PASS',flush=True)
    q,overlap,near,static=tabular(tables)
    q,pairs=candidate_dependence(q)
    print(f'{len(q)} candidates; {q.nominal_weather_unit.nunique()} nominal grid-days; V1 overlap checks complete',flush=True)
    inventory,geomlog,ih=geometry_review(root,q);hashes['unified_inventory']=ih
    # Link proximity hits to the exact V1 inventory source keys, without inferring identities.
    st=tables['static']; st=st[st.provisional_target.eq(1)][['source','qa_record_id','sample_id','split_status']].copy()
    st['static_selected_train']=st.sample_id.isin(tables['selected'].sample_id)
    req(not st.duplicated(['source','qa_record_id']).any(),'Nonunique static source key')
    dy=tables['links'];dy=dy[dy.origin.eq('INVENTORY_PROXY')][['source','record_id',UID]].rename(columns={'record_id':'qa_record_id','weather_unit_id':'v1_dynamic_unit'})
    req(not dy.duplicated(['source','qa_record_id']).any(),'Nonunique dynamic source key')
    for col in ('source','qa_record_id'):
        inventory[col]=inventory[col].astype(str);st[col]=st[col].astype(str);dy[col]=dy[col].astype(str)
    inventory=inventory.merge(st,on=['source','qa_record_id'],how='left',validate='many_to_one').merge(dy,on=['source','qa_record_id'],how='left',validate='many_to_one')
    print(f'Inventory geometry scan: {len(inventory)} proximity links (not duplicate identities)',flush=True)
    try:district,dh=district_review(root,q,args.district_file,args.district_layer)
    except Exception as e:district=pd.DataFrame([dict(candidate_id=a.candidate_id,status='DISTRICT_REVIEW_ERROR',candidate_paths=str(e)) for a in q.itertuples(index=False)]);dh=None
    if dh:hashes['district_boundary_file']=dh
    weather,raw=weather_review(root,q,dm)
    print(weather[['nominal_weather_unit','rain_days_valid','soil_days_both_layers_valid','uses_unpinned_raw_file']].to_string(index=False),flush=True)
    files={'candidate_spatial_review.csv':q,'candidate_dependence_links.csv':pairs,'v1_dynamic_overlap.csv':overlap,'v1_nearby_source_links.csv':near,'static_sample_proximity.csv':static,'inventory_geometry_proximity.csv':inventory,'inventory_geometry_scan.csv':geomlog,'district_review.csv':district,'weather_coverage.csv':weather,'weather_input_provenance.csv':raw}
    out.mkdir(parents=True,exist_ok=False)
    for name,d in files.items():write(out,name,d)
    complete={'status':'PASS_SPATIAL_REVIEW_AUDIT','scope':'REVIEW_ONLY_NO_LABEL_OR_TRAINING_APPROVAL','candidate_records':len(q),'nominal_weather_units':int(q.nominal_weather_unit.nunique()),'nominal_candidate_dependence_clusters':int(q.nominal_candidate_dependence_cluster.nunique()),'grid_edge_sensitive_100m':int(q.edge_sensitive_100m.sum()),'grid_edge_sensitive_500m':int(q.edge_sensitive_500m.sum()),'grid_edge_sensitive_1000m':int(q.edge_sensitive_1000m.sum()),'exact_v1_unit_records':int(q.exact_v1_unit.sum()),'direct_window_overlap_records':int(q.direct_window_overlap_rows.gt(0).sum()),'background_conflict_records':int(q.background_conflict_rows.gt(0).sum()),'protected_window_overlap_records':int(q.protected_window_overlap_rows.gt(0).sum()),'inventory_proximity_links':len(inventory),'invalid_or_missing_inventory_geometries':int(geomlog.invalid_or_missing.sum()),'district_single_polygon_matches':int(district.status.eq('ONE_POLYGON_MATCH').sum()),'weather_units_complete':int(weather.all_30_days_available.sum()),'weather_units_complete_frozen_raw':int((weather.all_30_days_available&~weather.uses_unpinned_raw_file).sum()),'approved_for_training':0,'coordinate_accuracy_verified':False,'event_dates_verified':False,'event_identity_verified':False,'labels_changed':False,'splits_changed':False,'model_fits':0,'new_test_predictions':0,'input_sha256':hashes,'helper_sha256':HELPERS,'output_sha256':{n:sha(out/n) for n in files}}
    (out/'spatial_audit_complete.json').write_text(json.dumps(complete,indent=2)+'\n',encoding='utf-8');print(json.dumps(complete,indent=2));print('Output:',out)
if __name__=='__main__':main()
