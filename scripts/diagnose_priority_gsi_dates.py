"""Retrospective priority event diagnostics. No labels, models, or split changes.
Run from project root; requires audit_dynamic_weather_extremes.py alongside.
"""
import argparse, json, re, tempfile
from pathlib import Path, PureWindowsPath
import numpy as np
import pandas as pd
from audit_dynamic_weather_extremes import sha256, verify, require, read_year, features, compare

BASE=Path('data/processed/dynamic')
REVIEW=BASE/'dynamic_priority_gsi_review_v3'
DATA=BASE/'dynamic_research_dataset_v1'
ERROR=BASE/'dynamic_validation_error_analysis_v1'
SPLIT=BASE/'dynamic_training_splits_v1'
OUT=BASE/'dynamic_priority_date_diagnostics_v1'
FILES=['priority_source_attributes.csv','priority_daily_rainfall.csv','priority_cutoff_diagnostics.csv','priority_report_text_hits.csv','priority_report_scan_log.csv']

def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def checked_manifest(folder,name,status):
    m=load(folder/name); require(m['status']==status,f'Unexpected status: {folder/name}')
    for fn,h in m['output_sha256'].items(): verify(folder/fn,h)
    return m

def preflight(root):
    r=root/REVIEW; d=root/DATA; e=root/ERROR; s=root/SPLIT
    m=checked_manifest(r,'priority_gsi_review_complete.json','PASS_PRIORITY_REVIEW_PACKET')
    verify(e/'error_analysis_complete.json',m['error_analysis_manifest_sha256'])
    em=checked_manifest(e,'error_analysis_complete.json','PASS_2024_PROXY_ERROR_ANALYSIS')
    verify(d/'complete.json',em['dataset_manifest_sha256'])
    verify(s/'split_complete.json',em['split_manifest_sha256'])
    dm=checked_manifest(d,'complete.json','PASS_RESEARCH_DATASET')
    checked_manifest(s,'split_complete.json','PASS_PROXY_RESEARCH_SPLITS')
    q=pd.read_csv(r/'priority_gsi_review_queue.csv'); raw=pd.read_csv(r/'priority_gsi_raw_matches.csv')
    original=pd.read_csv(e/'error_priority_source_review.csv')
    require(len(q)==len(raw)==len(original)==9 and q.record_id.is_unique and raw.record_id.is_unique,'Unexpected review coverage')
    keys=['record_id','slide_id','weather_unit_id']
    require(set(map(tuple,q[keys].to_numpy()))==set(map(tuple,raw[keys].to_numpy()))==set(map(tuple,original[keys].to_numpy())),'Review identity mismatch')
    a=pd.read_csv(s/'split_assignments.csv'); v=a[(a.evaluation=='chronological_holdout') & (a.role=='validation')]
    ids=sorted(q.weather_unit_id.unique()); require(len(ids)==4 and set(ids)<=set(v.weather_unit_id),'Nonvalidation priority ID')
    df=pd.read_csv(d/'dynamic_research_features.csv').set_index('weather_unit_id').loc[ids].reset_index()
    require((df.year==2024).all() and (df.target_reported_event_proxy==1).all(),'Non-2024 or non-event record')
    attrs=[]
    for _,x in raw.iterrows():
        p=json.loads(x.original_attributes_json)
        require(p['slide_no']==x.slide_id and x.point_within_50m==True,'Source record identity/coordinate mismatch')
        attrs.append({'record_id':x.record_id,'slide_id':x.slide_id,'weather_unit_id':x.weather_unit_id,'archive_state':x.source_state,'latitude':x.source_latitude,'longitude':x.source_longitude,**{k:p.get(k) for k in ['state','district','history','triggering','activity','movement_t','movement_r','failure_me','hydrologic','geo_scient','remarks','preliminar']},'date_semantics':'UNVERIFIED','trigger_independently_verified':False})
    return dm,df,pd.DataFrame(attrs)

def summarize(df,values):
    values=np.asarray(values,dtype=float)
    require(values.shape==(len(df),32) and np.isfinite(values).all() and (values>=0).all(),'Invalid rainfall window')
    ok,err=compare(df,features(values[:,:30])); require(ok.all(),'Historical D-31..D-2 replay mismatch')
    daily=[]; summary=[]
    for i,x in df.reset_index(drop=True).iterrows():
        day=pd.Timestamp(x.day); row=values[i]; gid=int(x.rain_grid_id)
        for offset,val in zip(range(-31,1),row):
            daily.append({'weather_unit_id':x.weather_unit_id,'rain_grid_id':gid,'date':(day+pd.Timedelta(days=offset)).date().isoformat(),'relative_day':offset,'rain_mm':val,'within_original_feature_window':offset<=-2})
        summary.append({'weather_unit_id':x.weather_unit_id,'day':x.day,'rain_grid_id':gid,'soil_grid_id':x.soil_grid_id,'grid_latitude':6.5+(gid//135)*.25,'grid_longitude':66.5+(gid%135)*.25,'original_1d_mm':row[-3],'original_7d_mm':row[-9:-2].sum(),'original_30d_mm':row[:30].sum(),'D_minus_1_mm':row[-2],'D_mm':row[-1],'D_minus_1_plus_D_mm':row[-2:].sum(),'retrospective_7d_through_D_mm':row[-7:].sum(),'historical_replay_max_error_mm':err[i].max(),'date_semantics_verified':False,'post_cutoff_values_for_diagnostics_only':True})
    return pd.DataFrame(daily),pd.DataFrame(summary)

def coord_tokens(value):
    deg=int(abs(value)); minutes=(abs(value)-deg)*60; minute=int(minutes); second=(minutes-minute)*60
    # Source report coordinates may be rounded or truncated; search these candidate strings only.
    rounded=round(abs(value)*3600)
    return [(deg,minute,int(second)),(rounded//3600,(rounded%3600)//60,rounded%60)]

def dms_pattern(value):
    options=[]
    for d,m,s in set(coord_tokens(value)):
        options.append(rf'(?<!\d){d}\s*[°º˚]\s*0?{m}\s*[\'′’]\s*0?{s}(?:\.\d+)?\s*(?:["″”]|[\'′’]{{2}})?(?!\d)')
    return '(?:'+'|'.join(options)+')'

def scan_reports(folder,attrs):
    hits=[]; logs=[]
    # Restrict to previously extracted Mizoram/Manipur text packets, never 2025 reports.
    for f in sorted(folder.rglob('*.txt')):
        if not re.search(r'mizoram|manipur|remal',f.name,re.I) or '2025' in f.name: continue
        text=f.read_text(encoding='utf-8-sig',errors='replace'); n=0
        for x in attrs.itertuples():
            patterns={'exact_id':r'(?<![\w/])'+r'\s*/\s*'.join(re.escape(t) for t in x.slide_id.split('/'))+r'(?!\d)', 'coordinate_dms_pair':dms_pattern(x.latitude)+r'[\sN,;:/-]{0,30}'+dms_pattern(x.longitude),'coordinate_decimal_pair':rf'(?<!\d){re.escape(f"{x.latitude:.4f}")}\d*\s*[,; /\t]+\s*{re.escape(f"{x.longitude:.4f}")}\d*(?!\d)'}
            # The 570 remarks identify a separate coordinate for an older Remal failure.
            # Search it explicitly but never treat it as the same location automatically.
            if x.slide_id=='MIZ/AZL/2024/570':
                patterns['remarks_older_failure_coordinate']=dms_pattern(23+40/60+54/3600)+r'[\sN,;:/-]{0,30}'+dms_pattern(92+51/60+28/3600)
            for kind,pattern in patterns.items():
                for match in re.finditer(pattern,text,re.I):
                    start=max(0,match.start()-350); end=min(len(text),match.end()+350)
                    hits.append({'slide_id':x.slide_id,'record_id':x.record_id,'report_file':f.name,'match_kind':kind,'line_number':text.count('\n',0,match.start())+1,'matched_text':match.group(),'context':text[start:end],'disposition':'CANDIDATE_ONLY_MANUAL_REVIEW_REQUIRED'}); n+=1
        logs.append({'report_file':f.name,'sha256':sha256(f),'candidate_hits':n,'status':'SCANNED'})
    if not logs: logs.append({'report_file':'','sha256':'','candidate_hits':0,'status':'NO_ELIGIBLE_LOCAL_TEXT_PACKETS'})
    return pd.DataFrame(hits,columns=['slide_id','record_id','report_file','match_kind','line_number','matched_text','context','disposition']),pd.DataFrame(logs)

def run(root):
    out=root/OUT; out.mkdir(parents=True,exist_ok=True); manifest=out/'date_diagnostics_complete.json'
    manifest.write_text(json.dumps({'status':'RUNNING_OR_INCOMPLETE'}))
    try:
        dm,df,attrs=preflight(root); print('Review, dataset, split and error-analysis integrity: PASS')
        matches=[(k,h) for k,h in dm['weather_input_sha256'].items() if PureWindowsPath(k).name=='RF25_ind2024_rfp25.nc']; require(len(matches)==1,'Missing/ambiguous 2024 rain hash')
        rel,h=matches[0]; path=root.joinpath(*PureWindowsPath(rel).parts); verify(path,h)
        dates=(pd.to_datetime(df.day).to_numpy(dtype='datetime64[D]')[:,None]+np.arange(-31,1).astype('timedelta64[D]')).reshape(-1)
        require((pd.DatetimeIndex(dates).year==2024).all(),'Diagnostic dates outside 2024')
        values,_=read_year(path,2024,dates,np.repeat(df.rain_grid_id.to_numpy(int),32))
        daily,summary=summarize(df,values.reshape(len(df),32))
        hits,logs=scan_reports(root/BASE/'gsi_text_packets_v1',attrs)
        for name,frame in zip(FILES,[attrs,daily,summary,hits,logs]): frame.to_csv(out/name,index=False)
        report={'status':'PASS_PRIORITY_DATE_DIAGNOSTICS','scope':'RETROSPECTIVE_2024_ONLY_NOT_PREDICTION_INPUT','review_manifest_sha256':sha256(root/REVIEW/'priority_gsi_review_complete.json'),'rainfall_file_sha256':h,'priority_records':len(attrs),'priority_weather_units':len(df),'daily_rainfall_rows':len(daily),'historical_features_replayed':len(df)*15,'candidate_report_hits':len(hits),'report_files_scanned':int((logs.status=='SCANNED').sum()),'date_verified':0,'trigger_independently_verified':0,'labels_changed':False,'model_fits':0,'test_predictions':0,'output_sha256':{f:sha256(out/f) for f in FILES}}
        manifest.write_text(json.dumps(report,indent=2)+'\n'); print(summary.to_string(index=False)); print(json.dumps(report,indent=2));print('Output:',out)
    except Exception as exc:
        manifest.write_text(json.dumps({'status':'FAIL_DATE_DIAGNOSTICS','error':str(exc)},indent=2)); raise

def self_test():
    a=np.arange(32,dtype=float)[None,:]; df=features(a[:,:30]); df['weather_unit_id']='2024-07-02|9557|8043';df['day']='2024-07-02';df['rain_grid_id']=9557;df['soil_grid_id']=8043
    daily,s=summarize(df,a); assert len(daily)==32 and s.D_minus_1_mm.iloc[0]==30 and s.D_mm.iloc[0]==31 and s.original_1d_mm.iloc[0]==29
    attrs=pd.DataFrame([{'slide_id':'MIZ/AZL/2024/570','record_id':'a','latitude':23.66194444,'longitude':92.85416667}])
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp);(p/'mizoram_2024.txt').write_text('MIZ/AZL/2024/570 and 23°39\'43" 92°51\'15"',encoding='utf-8');(p/'mizoram_2025.txt').write_text('MIZ/AZL/2024/570')
        hits,logs=scan_reports(p,attrs); assert 'exact_id' in set(hits.match_kind) and 'coordinate_dms_pair' in set(hits.match_kind) and len(logs)==1
    print('Synthetic cutoff separation, historical replay, report ID/coordinate search and 2025 report exclusion: PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--self-test',action='store_true');a=p.parse_args();self_test() if a.self_test else run(a.root.resolve())
