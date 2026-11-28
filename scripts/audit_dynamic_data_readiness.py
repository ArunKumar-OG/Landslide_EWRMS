"""Read-only readiness audit for daily rainfall-triggered landslide modelling.
No weather extraction, inferred occurrence dates, event merges or approved labels.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib, json, os, re
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
KEY = ['source', 'qa_record_id']
RAIN = 'RAIN_DAY_SPATIAL_AND_EVENT_REVIEW'
COARSE = 'COARSE_LOCATION_REVIEW'
WEATHER = re.compile(r'rainfall|(?:^|[/_ .-])rain(?:$|[/_ .-])|precip|imerg|gpm|chirps|era5|merra|smap|soil.?moist|smos|ascat|weather|climate|hydromet|(?:^|[/_ .-])imd(?:$|[/_ .-])', re.I)
FORMATS = {'.nc', '.nc4', '.cdf', '.grib', '.grib2', '.grb', '.grb2', '.hdf', '.hdf5', '.h5', '.he5'}

def require(ok, msg):
    if not ok: raise ValueError(msg)

def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8-sig')

def marker(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def export(out, name, frame):
    f = frame.fillna('').astype(str).reset_index(drop=True)
    p = out / name
    f.to_csv(p, index=False)
    require(read(p).equals(f), f'CSV readback mismatch: {name}')

def profile(flags, records, units, expected):
    require(len(flags)==expected['records'] and not flags.duplicated(KEY).any(), 'Inventory count/keys mismatch')
    require(flags.training_label_approved.str.lower().eq('false').all() and flags.record_deleted.str.lower().eq('false').all(), 'Unexpected approval/deletion')
    rain=flags[flags.dynamic_screen.eq(RAIN)].copy()
    require(len(rain)==len(records)==expected['rain_day_review_records'] and not records.duplicated(KEY).any(), 'Rain queue count/keys mismatch')
    r=rain.set_index(KEY).sort_index(); q=records.set_index(KEY).sort_index()
    require(r.index.equals(q.index), 'Rain queue keys mismatch')
    for c in ['start_date','end_date','date_status','spatial_status','trigger_group','date_precision']:
        require(r[c].equals(q[c]), f'Rain queue mismatch: {c}')
    require(r.dynamic_review_unit.equals(q.review_unit.rename('dynamic_review_unit')), 'Review unit mismatch')
    require(units.review_unit.is_unique and len(units)==expected['dynamic_review_units'], 'Review unit count mismatch')
    require(rain.dynamic_review_unit.ne('').all(), 'Blank review unit')
    require(rain.groupby('dynamic_review_unit').size().to_dict()==units.set_index('review_unit').rain_day_records.astype(int).to_dict(), 'Review unit membership mismatch')
    require(rain.groupby('dynamic_review_unit').start_date.nunique().eq(1).all(), 'Conflicting dates within review unit')
    require(rain.groupby('dynamic_review_unit').start_date.first().to_dict()==units.set_index('review_unit').start_date.to_dict(), 'Unit date mismatch')
    candidates=flags[flags.dynamic_screen.isin([RAIN,COARSE])].copy()
    require((candidates.start_date==candidates.end_date).all() and candidates.date_precision.eq('DAY').all() and candidates.trigger_group.eq('RAINFALL_REPORTED').all(), 'Unexpected rainfall/day screen')
    parsed=pd.to_datetime(candidates.start_date,format='%Y-%m-%d',errors='raise')
    candidates['year']=parsed.dt.year
    candidates['month']=parsed.dt.month
    coarse=candidates[candidates.dynamic_screen.eq(COARSE)]
    require(len(coarse)==expected['coarse_location_review_records'], 'Coarse review count mismatch')
    byyear=candidates.groupby(['year','dynamic_screen','source']).size().rename('records').reset_index()
    bymonth=candidates.groupby(['month','dynamic_screen']).size().rename('records').reset_index()
    byquality=candidates.groupby(['dynamic_screen','source','spatial_status','accuracy_tier','date_status']).size().rename('records').reset_index()
    u=units.copy(); u['year']=pd.to_datetime(u.start_date,format='%Y-%m-%d',errors='raise').dt.year
    uy=u.groupby('year').size().rename('review_units_not_verified_events').reset_index()
    return candidates, byyear, bymonth, byquality, uy

def scan_raw(raw):
    require(raw.is_dir(),f'Raw data directory missing: {raw}')
    rows=[]; totals={}
    for folder, dirs, files in os.walk(raw, followlinks=False):
        dirs.sort(); files.sort()
        for name in files:
            p=Path(folder)/name
            rel=p.relative_to(raw); top=rel.parts[0] if len(rel.parts)>1 else '(raw root)'
            if p.is_symlink(): continue
            size=p.stat().st_size
            key=(top,p.suffix.lower() or '(none)')
            t=totals.setdefault(key,[0,0]); t[0]+=1; t[1]+=size
            match=WEATHER.search(rel.as_posix())
            if match or p.suffix.lower() in FORMATS:
                rows.append(dict(relative_path=rel.as_posix(),top_folder=top,extension=p.suffix.lower(),bytes=size,reason='WEATHER_NAME_MATCH' if match else 'SCIENTIFIC_FORMAT_REVIEW'))
    return (pd.DataFrame(rows,columns=['relative_path','top_folder','extension','bytes','reason']),pd.DataFrame([dict(top_folder=k[0],extension=k[1],files=v[0],bytes=v[1]) for k,v in sorted(totals.items())],columns=['top_folder','extension','files','bytes']))

def run(root,out):
    mapping=root/'data/processed/susceptibility/static_mapping_batch_v1'
    mm=marker(mapping/'complete.json')
    require(mm['status']=='PASS' and mm['scope']=='ALL_DISTRICTS' and mm['districts']==137 and mm['model_refitted'] is False and mm['threshold_changed'] is False,'Static map marker mismatch')
    for n in ['district_mapping_summary.csv','state_mapping_summary.csv']:
        require(sha(mapping/n)==mm['output_sha256'][n],f'Mapping summary checksum mismatch: {n}')
    base=root/'data/processed/landslides/candidate_selection_v1'
    m=marker(base/'complete.json')
    require(m['status']=='PASS' and m['approved_training_labels']==m['records_deleted']==0,'Candidate marker mismatch')
    paths=[base/n for n in ['candidate_selection_flags.csv','dynamic_rain_day_review_records.csv','dynamic_review_units.csv']]
    c,y,mo,q,uy=profile(*(read(p) for p in paths),m)
    w,raw=scan_raw(root/'data/raw')
    for name,df in [('rainfall_candidate_year_counts.csv',y),('rainfall_candidate_month_counts.csv',mo),('rainfall_candidate_quality_counts.csv',q),('dynamic_review_unit_year_counts.csv',uy),('weather_file_candidates.csv',w),('raw_folder_inventory.csv',raw)]: export(out,name,df)
    # Preserve source provenance, never create accepted event labels here.
    fields=KEY+['layer','dynamic_screen','dynamic_review_unit','start_date','end_date','date_status','date_role','alternative_ist_day','sat_before','sat_after','sat_window_status','spatial_status','reported_accuracy_m','accuracy_tier','type_group','trigger_raw','original_dataset','original_id','source_link','event_review_group','event_review_status']
    export(out,'rainfall_event_review_index.csv',c[fields])
    strict=c[c.dynamic_screen.eq(RAIN)]
    report=dict(status='PASS',scope='READINESS_ONLY',mapping_districts=137,inventory_records=m['records'],rain_day_review_records=len(strict),dynamic_review_units=m['dynamic_review_units'],coarse_location_review_records=m['coarse_location_review_records'],review_day_min=strict.start_date.min(),review_day_max=strict.start_date.max(),all_rain_day_min=c.start_date.min(),all_rain_day_max=c.start_date.max(),weather_file_candidates=len(w),weather_candidate_bytes=int(w.bytes.sum()) if len(w) else 0,weather_coverage_verified=False,weather_values_extracted=0,approved_training_labels=0,confirmed_absences=0,input_sha256={p.name:sha(p) for p in paths})
    (out/'complete.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(y.to_string(index=False)); print(json.dumps(report,indent=2))

def self_test():
    common=dict(source='GSI',training_label_approved='False',record_deleted='False',start_date='2020-06-01',end_date='2020-06-01',date_status='DAY_CANDIDATE_UNVERIFIED',spatial_status='POINT_ACCURACY_UNCONFIRMED',trigger_group='RAINFALL_REPORTED',date_precision='DAY',accuracy_tier='UNKNOWN')
    f=pd.DataFrame([common|dict(qa_record_id='1',dynamic_screen=RAIN,dynamic_review_unit='u'),common|dict(qa_record_id='2',dynamic_screen=RAIN,dynamic_review_unit='u'),common|dict(qa_record_id='3',dynamic_screen=COARSE,dynamic_review_unit='')])
    r=f.iloc[:2].copy().rename(columns={'dynamic_review_unit':'review_unit'}); u=pd.DataFrame([dict(review_unit='u',start_date='2020-06-01',rain_day_records='2')]); m=dict(records=3,rain_day_review_records=2,dynamic_review_units=1,coarse_location_review_records=1)
    c,y,mo,q,uy=profile(f,r,u,m); assert len(c)==3 and int(uy.iloc[0,1])==1
    bad=u.copy(); bad['start_date']='2020-06-02'
    try: profile(f,r,bad,m)
    except ValueError: pass
    else: raise AssertionError('Corrupt date accepted')
    with TemporaryDirectory() as tmp:
        p=Path(tmp); (p/'rainfall').mkdir(); (p/'rainfall/a.nc').write_bytes(b'abc'); (p/'terrain.tif').write_bytes(b'abc'); (p/'mystery.grib').write_bytes(b'x')
        w,s=scan_raw(p); assert len(w)==2 and s.files.sum()==3; export(p,'test.csv',w)
    print('Synthetic event accounting, date mismatch rejection, raw file discovery and CSV readback: PASS')

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path,default=ROOT); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    if a.self_test: self_test(); return
    out=a.root/'data/processed/dynamic/dynamic_data_readiness_v1'; stage=out.with_name(out.name+'.staging')
    require(not out.exists() and not stage.exists(),'Output or staging exists; inspect before retrying; no overwrite')
    stage.mkdir(parents=True); run(a.root,stage); stage.rename(out); print('Output:',out,'| Inventory and static model unchanged; no event labels approved.')

if __name__=='__main__': main()
