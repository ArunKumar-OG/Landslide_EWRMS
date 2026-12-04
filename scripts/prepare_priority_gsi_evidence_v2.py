"""Extract original GSI attributes for nine diagnostic records. Read-only source data.
Run from project root. No model fitting, test scoring, or label edits.
"""
import argparse, hashlib, json, math, tempfile, zipfile
from pyproj import CRS, Transformer
from pathlib import Path
import pandas as pd
import geopandas as gpd
import pyogrio

FILES=['error_consensus.csv','error_group_influence.csv','error_candidate_metrics.csv','error_matched_pairs.csv','error_priority_source_review.csv']
EXPECTED=['MIZ/KOL/2024/'+str(i) for i in (815,816,817,818,820,837)]+['MIZ/AZL/2024/'+str(i) for i in (570,770,771)]
def check(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def verify(folder):
    p=folder/'error_analysis_complete.json'; m=json.loads(p.read_text(encoding='utf-8-sig'))
    check(m['status']=='PASS_2024_PROXY_ERROR_ANALYSIS' and m['test_predictions']==0 and not m['labels_changed'],'Unexpected error analysis protocol')
    for n in FILES: check(sha(folder/n)==m['output_sha256'][n],f'Checksum mismatch: {n}')
    q=pd.read_csv(folder/FILES[-1],dtype={'slide_id':str,'record_id':str}); c=pd.read_csv(folder/FILES[0])
    check(len(q)==9 and q.record_id.is_unique and set(q.slide_id)==set(EXPECTED),'Unexpected priority IDs')
    check(q.day.str.startswith('2024-').all() and q.source.eq('GSI').all() and q.positive_votes.eq(0).all() and q.approved_training_label.eq(False).all(),'Unexpected review labels')
    check(set(q.weather_unit_id)==set(c.loc[c.unanimous_missed_event,'weather_unit_id']),'Missed unit mismatch')
    return q,sha(p)
def discover(raw):
    # Only the two source states in the verified review queue are needed.
    base=raw/'landslides'/'GSI'
    check(base.is_dir(),f'GSI directory not found: {base}; use --inventory with explicit paths')
    result=[]
    for state in ('MIZORAM','MANIPUR'):
        found=sorted(p for p in base.rglob('*') if p.is_file() and p.suffix.lower()=='.zip' and f'STATE_{state}' in p.name.upper())
        check(bool(found),f'No GSI {state} ZIP found under {base}; use --inventory')
        result.extend(found)
    return sorted(set(result))

def layers(path):
    if path.suffix.lower() in {'.csv','.xlsx','.xls','.parquet'}: return [None]
    return [str(x[0]) for x in pyogrio.list_layers(path)]
def read(path,layer):
    s=path.suffix.lower()
    if s=='.csv': return pd.read_csv(path,low_memory=False)
    if s in {'.xlsx','.xls'}: return pd.read_excel(path)
    if s=='.parquet':
        try: return gpd.read_parquet(path)
        except Exception: return pd.read_parquet(path)
    return pyogrio.read_dataframe(path,layer=layer,fid_as_index=True)
def distance(lat,lon,lat2,lon2):
    a,b=math.radians(lat),math.radians(lat2); x=math.sin((b-a)/2)**2+math.cos(a)*math.cos(b)*math.sin(math.radians(lon2-lon)/2)**2
    return 6371000*2*math.asin(min(1,math.sqrt(x)))
def matches(df,q,path,layer):
    # Match exact slide ID in any text-like field, not guessed row numbers.
    ids=set(q.slide_id); hits={}
    for col in df.columns:
        if col=='geometry' or pd.api.types.is_numeric_dtype(df[col]): continue
        try: v=df[col].astype('string').str.strip().str.upper(); idx=v[v.isin(ids)]
        except (TypeError,ValueError): continue
        for i,x in idx.items(): hits.setdefault((i,x),[]).append(str(col))
    rows=[]; lookup=q.set_index('slide_id'); geo=isinstance(df,gpd.GeoDataFrame) and df.crs is not None
    if geo and hits: geo_df=df.loc[list(dict.fromkeys(i for i,x in hits))].to_crs(4326)
    for (i,x),cols in hits.items():
        r=df.loc[i]; ref=lookup.loc[x]; lat=lon=dist=None; geomtype=None
        if geo:
            g=geo_df.loc[i].geometry
            if g is not None and not g.is_empty:
                geomtype=g.geom_type
                if geomtype=='Point': lon,lat=float(g.x),float(g.y); dist=distance(ref.latitude,ref.longitude,lat,lon)
        attrs={str(k): None if v is None or (pd.api.types.is_scalar(v) and pd.isna(v)) else str(v) for k,v in r.items() if k!='geometry'}
        rows.append(dict(slide_id=x,record_id=ref.record_id,weather_unit_id=ref.weather_unit_id,inventory_path=str(path),layer=layer,source_fid=str(i),id_fields=';'.join(cols),source_crs=str(df.crs) if isinstance(df,gpd.GeoDataFrame) else None,geometry_type=geomtype,source_latitude=lat,source_longitude=lon,distance_to_stored_point_m=dist,point_within_50m=dist<=50 if dist is not None else None,original_attributes_json=json.dumps(attrs,ensure_ascii=False,sort_keys=True)))
    return rows

def geojson_matches(obj,q,path,member):
    check(isinstance(obj,dict) and obj.get('type')=='FeatureCollection' and isinstance(obj.get('features'),list),'Not a GeoJSON FeatureCollection')
    # GeoJSON coordinates default to longitude/latitude WGS84. If a legacy
    # explicit CRS exists, honor it rather than silently guessing.
    crs=CRS.from_epsg(4326)
    if obj.get('crs') is not None:
        decl=obj['crs']; props=decl.get('properties',{})
        if decl.get('type')=='name': crs=CRS.from_user_input(props['name'])
        elif decl.get('type','').lower()=='epsg': crs=CRS.from_epsg(int(props['code']))
        else: raise ValueError(f'Unsupported declared CRS: {decl}')
    transform=Transformer.from_crs(crs,4326,always_xy=True)
    lookup=q.set_index('slide_id'); ids=set(lookup.index); rows=[]
    for idx,feature in enumerate(obj['features']):
        check(isinstance(feature,dict) and feature.get('type')=='Feature',f'Invalid feature at index {idx}')
        attrs=feature.get('properties') or {}; check(isinstance(attrs,dict),'Invalid properties')
        hits={}
        for field,value in attrs.items():
            if isinstance(value,str) and value.strip().upper() in ids:
                hits.setdefault(value.strip().upper(),[]).append(str(field))
        fid=feature.get('id')
        if isinstance(fid,str) and fid.strip().upper() in ids:
            hits.setdefault(fid.strip().upper(),[]).append('GeoJSON.id')
        for sid,cols in hits.items():
            ref=lookup.loc[sid]; geom=feature.get('geometry') or {}; kind=geom.get('type'); lat=lon=dist=None
            if kind=='Point':
                xy=geom.get('coordinates',[]); check(len(xy)>=2,'Invalid point coordinates')
                lon,lat=map(float,transform.transform(float(xy[0]),float(xy[1])))
                check(math.isfinite(lat) and math.isfinite(lon) and -90<=lat<=90 and -180<=lon<=180,'Invalid transformed point')
                dist=distance(ref.latitude,ref.longitude,lat,lon)
            rows.append(dict(slide_id=sid,record_id=ref.record_id,weather_unit_id=ref.weather_unit_id,inventory_path=str(path),layer=member,source_fid=str(idx),id_fields=';'.join(cols),source_crs=crs.to_string(),geometry_type=kind,source_latitude=lat,source_longitude=lon,distance_to_stored_point_m=dist,point_within_50m=dist<=50 if dist is not None else None,original_attributes_json=json.dumps(attrs,ensure_ascii=False,sort_keys=True),geojson_feature_id_json=json.dumps(fid,ensure_ascii=False),archive_member=member))
    return rows,len(obj['features'])

def scan_zip(path,q):
    rows=[]; log=[]; scanned=0
    try:
        with zipfile.ZipFile(path,'r') as z:
            members=[i for i in z.infolist() if not i.is_dir() and Path(i.filename).suffix.lower() in {'.geojson','.json'}]
            check(bool(members),'No GeoJSON/JSON members found in ZIP')
            for info in members:
                member=info.filename
                try:
                    # Read the actual member, not the archive as a GDAL dataset.
                    # No extraction to disk, no path traversal, original ZIP unchanged.
                    with z.open(info) as f: obj=json.loads(f.read().decode('utf-8-sig'))
                    if Path(member).suffix.lower()=='.json' and (not isinstance(obj,dict) or obj.get('type')!='FeatureCollection'):
                        log.append(dict(path=str(path),layer=member,status='SKIPPED_NON_GEOJSON_JSON',detail='Not a FeatureCollection')); continue
                    found,n=geojson_matches(obj,q,path,member); rows.extend(found); scanned+=1
                    log.append(dict(path=str(path),layer=member,status='SCANNED',detail=f'{n} features; {len(found)} exact ID hits; ZIP CRC verified on read'))
                    print(f'{path.name} / {member}: {len(found)} hits')
                except Exception as e: log.append(dict(path=str(path),layer=member,status='READ_ERROR',detail=str(e)))
            check(scanned>0,'No readable GeoJSON FeatureCollection in ZIP')
    except Exception as e: log.append(dict(path=str(path),layer='',status='ZIP_ERROR',detail=str(e)))
    return rows,log

def scan(paths,q,explicit):
    rows=[]; log=[]
    for path in paths:
        if path.suffix.lower()=='.zip':
            found,entries=scan_zip(path,q); rows.extend(found); log.extend(entries); continue
        try: ls=layers(path)
        except Exception as e:
            log.append(dict(path=str(path),layer='',status='LAYER_LIST_ERROR',detail=str(e))); continue
        for layer in ls:
            name=(str(path)+' '+str(layer)).lower()
            if not explicit and not (('landslide' in name or 'gsi' in name) and ('point' in name or 'inventory' in name or 'mizoram' in name or 'manipur' in name or 'gsi' in name)):
                continue
            try:
                df=read(path,layer); found=matches(df,q,path,layer); rows.extend(found)
                log.append(dict(path=str(path),layer=layer,status='SCANNED',detail=f'{len(df)} rows; {len(found)} exact ID hits'))
                print(f'{path.name} / {layer}: {len(found)} hits')
            except Exception as e:
                log.append(dict(path=str(path),layer=layer,status='READ_ERROR',detail=str(e)))
    return rows,log

COLS=['slide_id','record_id','weather_unit_id','inventory_path','layer','source_fid','id_fields','source_crs','geometry_type','source_latitude','source_longitude','distance_to_stored_point_m','point_within_50m','original_attributes_json','geojson_feature_id_json','archive_member']
def run(root,flat,inventory,no_scan,out):
    folder=flat or root/'data/processed/dynamic/dynamic_validation_error_analysis_v1'; q,h=verify(folder)
    paths=[] if no_scan else ([Path(x).resolve() for x in inventory] if inventory else discover(root/'data/raw'))
    for p in paths: check(p.exists(),f'Inventory not found: {p}')
    hits,log=scan(paths,q,bool(inventory)); raw=pd.DataFrame(hits,columns=COLS)
    counts=raw.groupby('slide_id').size(); near=raw[raw.point_within_50m.eq(True)].groupby('slide_id').size()
    review=q.copy(); review['exact_id_hits']=review.slide_id.map(counts).fillna(0).astype(int); review['near_point_hits']=review.slide_id.map(near).fillna(0).astype(int)
    review['raw_lookup_status']=review.apply(lambda r:'NO_RAW_MATCH' if r.exact_id_hits==0 else 'MULTIPLE_RAW_MATCHES' if r.exact_id_hits>1 else 'ID_AND_POINT_MATCH' if r.near_point_hits==1 else 'ID_MATCH_POINT_NOT_CONFIRMED',axis=1)
    for col in ['original_date_field','original_date_value','date_semantics','original_trigger_field','original_trigger_value','original_movement_type','original_locality','evidence_url_or_file','evidence_page_or_excerpt','reviewer_notes']:
        review[col]=''
    review['evidence_disposition']='UNRESOLVED'; review['label_change_authorized']=False
    check(not out.exists() or not any(out.iterdir()),f'Output folder is not empty: {out}. Choose --output to preserve previous reviews.')
    out.mkdir(parents=True,exist_ok=True)
    tables={'priority_gsi_review_queue.csv':review,'priority_gsi_raw_matches.csv':raw,'priority_gsi_scan_log.csv':pd.DataFrame(log,columns=['path','layer','status','detail'])}
    for n,t in tables.items(): t.to_csv(out/n,index=False)
    errors=sum(x['status'] in {'READ_ERROR','LAYER_LIST_ERROR','ZIP_ERROR'} for x in log)
    m=dict(status='PASS_PRIORITY_REVIEW_PACKET' if review.exact_id_hits.gt(0).all() and errors==0 else 'REVIEW_PACKET_INCOMPLETE_RAW_LOOKUP',scope='DIAGNOSTIC_ONLY_NO_LABEL_CHANGES',error_analysis_manifest_sha256=h,priority_records=len(q),priority_weather_units=q.weather_unit_id.nunique(),records_with_raw_match=int(review.exact_id_hits.gt(0).sum()),records_with_near_point=int(review.near_point_hits.gt(0).sum()),records_with_multiple_matches=int(review.exact_id_hits.gt(1).sum()),scan_errors=errors,inventory_sha256={str(p):sha(p) for p in paths if p.is_file()},geojson_members_scanned=sum(x['status']=='SCANNED' and '.zip' in x['path'].lower() for x in log),date_verified=0,trigger_verified=0,labels_changed=False,test_predictions=0,model_fits=0,output_sha256={n:sha(out/n) for n in tables})
    (out/'priority_gsi_review_complete.json').write_text(json.dumps(m,indent=2),encoding='utf-8'); print(json.dumps(m,indent=2)); print('Output:',out)
def self_test():
    from shapely.geometry import Point
    q=pd.DataFrame(dict(slide_id=['MIZ/AZL/2024/770'],record_id=['layer:1'],weather_unit_id=['2024-11-28|9152|6215'],latitude=[23.258286],longitude=[93.152883]))
    df=gpd.GeoDataFrame({'Slide_ID':[' MIZ/AZL/2024/770 ','MIZ/AZL/2024/770','OTHER'],'EventDate':['2024-11-28','2024-11-29','2024-11-28']},geometry=[Point(93.152883,23.258286),Point(94,24),Point(93,23)],crs=4326)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'synthetic.gpkg'; df.to_file(p,layer='LANDSLIDE_POINT_STATE_MIZORAM',engine='pyogrio'); h,l=scan([p],q,True)
        check(len(h)==2 and sum(x['point_within_50m'] is True for x in h)==1,'Exact ID/coordinate test failed'); check('EventDate' in json.loads(h[0]['original_attributes_json']),'Missing raw fields')
        zpath=Path(tmp)/'STATE_MIZORAM synthetic.zip'
        obj=json.loads(df.to_json()); poly={'type':'FeatureCollection','features':[{'type':'Feature','id':'poly-1','properties':{'Slide_ID':'MIZ/AZL/2024/770','EventDate':None},'geometry':{'type':'Polygon','coordinates':[[[93,23],[94,23],[94,24],[93,23]]]}}]}
        with zipfile.ZipFile(zpath,'w',compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr('nested/POINT.GEOJSON',json.dumps(obj)); z.writestr('nested/POLYGON.geojson',json.dumps(poly)); z.writestr('metadata.json','{"description":"synthetic"}')
        h,l=scan([zpath],q,True)
        check(len(h)==3 and sum(x['point_within_50m'] is True for x in h)==1,'ZIP multi-member/duplicate/point test failed')
        check(sum(x['status']=='SCANNED' for x in l)==2 and sum(x['status']=='SKIPPED_NON_GEOJSON_JSON' for x in l)==1,'ZIP member log failed')
        check(any(x['geometry_type']=='Polygon' and json.loads(x['original_attributes_json'])['EventDate'] is None for x in h),'Raw attribute preservation failed')
        bad=Path(tmp)/'bad.zip'; bad.write_bytes(b'not a zip'); h,l=scan([bad],q,True); check(not h and l[0]['status']=='ZIP_ERROR','Bad archive rejection failed')
    print('Synthetic ZIP member reading, exact IDs, duplicates, point/polygon distinction, raw attributes and bad ZIP rejection: PASS')
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path,default=Path.cwd()); ap.add_argument('--flat-inputs',type=Path); ap.add_argument('--inventory',action='append',default=[]); ap.add_argument('--no-scan',action='store_true'); ap.add_argument('--output',type=Path); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    if a.self_test: self_test()
    else: run(a.root,a.flat_inputs,a.inventory,a.no_scan,a.output or a.root/'data/processed/dynamic/dynamic_priority_gsi_review_v2')
