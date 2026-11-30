"""Build a provisional weather-only case/background research dataset, not validated labels.
Keeps report evidence separate from source-reported inventory proxies. No model fitting.
Uses existing native grid IDs and D-31..D-2 feature definition. No raw edits.
"""
import argparse, json, tempfile
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from audit_dynamic_data_readiness import require, sha, marker, read, export, KEY
import extract_provisional_gsi_weather_features as old
import audit_imd_rainfall_values as rain
import download_edh_soil_history as soil
from prepare_dynamic_event_weather_review import calendar
ROOT=Path(__file__).resolve().parent.parent
REL=Path('data/processed/dynamic')
OUT=REL/'dynamic_research_dataset_v1'
REPORT=REL/'gsi_provisional_weather_features_v1'
REVIEW=REL/'dynamic_event_weather_review_v1'
EVIDENCE=REL/'dynamic_evidence_packets_v1'
SLIDES={'slide','rock slide','debris slide','earth slide','soil slide','shallow rotational','deep translational'}

def checked(folder, status, names):
    m=marker(folder/'complete.json'); require(m['status']==status and m['approved_training_labels']==0,f'Unexpected completion: {folder}')
    for n in names: require(sha(folder/n)==m['output_sha256'][n],f'Changed input: {folder/n}')
    return m

def key(day,r,s): return f'{day}|{int(r)}|{int(s)}'

def case_rows(report, primary, evidence):
    require(not primary.duplicated(KEY).any() and not evidence.duplicated(KEY).any(),'Duplicate inventory keys')
    ctx=['gsi_movement_raw','gsi_history_raw','gsi_slide_no','alternative_ist_day','sat_before','sat_after']
    p=primary.drop(columns=[c for c in ctx if c in primary],errors='ignore').merge(evidence[KEY+ctx],on=KEY,validate='one_to_one')
    require(len(p)==len(primary),'Incomplete original evidence join')
    rows=[]; review=[]
    for r in report.to_dict('records'):
        if r['point_support']!='SUPPORTED_REPORTED_POINT': continue
        rows.append(dict(origin='REPORT_QUEUE',record_id=r['candidate_id'],source='GSI_REPORT',evidence_tier=r['evidence_tier'],source_reference=r['source_report'],slide_id=r['slide_id'],day=r['provisional_occurrence_day'],rain_grid_id=int(r['rain_grid_id']),soil_grid_id=int(r['soil_grid_id']),latitude=r['reported_latitude'],longitude=r['reported_longitude']))
    for r in p.to_dict('records'):
        reason='INCLUDED_INVENTORY_PROXY'
        if r['reported_point_and_calendar_supported'].lower()!='true': reason='POINT_OR_CALENDAR_UNSUPPORTED'
        elif r['source']=='GSI' and r['gsi_movement_raw'].strip().lower() not in SLIDES: reason='MOVEMENT_REVIEW'
        elif r['source']!='GSI' and r['type_group']!='LANDSLIDE_OR_SLIDE': reason='MOVEMENT_REVIEW'
        elif r['alternative_ist_day'] and r['alternative_ist_day']!=r['start_date']: reason='ALTERNATIVE_DAY_REVIEW'
        elif r['sat_before'] or r['sat_after']: reason='SATELLITE_INTERVAL_REVIEW'
        review.append(dict(source=r['source'],qa_record_id=r['qa_record_id'],review_status=reason))
        if reason!='INCLUDED_INVENTORY_PROXY': continue
        rows.append(dict(origin='INVENTORY_PROXY',record_id=r['qa_record_id'],source=r['source'],evidence_tier='INVENTORY_REPORTED_DAY_UNVERIFIED',source_reference=r['source_link'],slide_id=r['gsi_slide_no'],day=r['start_date'],rain_grid_id=int(r['rain_grid_id']),soil_grid_id=int(r['soil_grid_id']),latitude=r['reported_latitude'],longitude=r['reported_longitude']))
    f=pd.DataFrame(rows); require(len(f)>0,'No candidates')
    f['weather_unit_id']=[key(r.day,r.rain_grid_id,r.soil_grid_id) for r in f.itertuples()]
    f['approved_training_label']=False
    units=[]
    for k,g in f.groupby('weather_unit_id',sort=True):
        r=g.iloc[0]; n=int(g.origin.eq('REPORT_QUEUE').sum()); m=len(g)-n
        units.append(dict(weather_unit_id=k,day=r.day,rain_grid_id=int(r.rain_grid_id),soil_grid_id=int(r.soil_grid_id),target_reported_event_proxy=1,evidence_class='REPORT_QUEUE' if n else 'INVENTORY_ONLY',report_records=n,inventory_records=m,anchor_unit_id='',approved_training_label=False))
    return f,pd.DataFrame(units),pd.DataFrame(review)

def blocked_dates(primary,coarse,report):
    # Conservative local buffer: all reported primary/coarse days (regardless of eligibility)
    # and all report-queue days. Include alternate day and available satellite bounds.
    # No geometry -> regional date exclusion, not a guessed point.
    local=defaultdict(set); global_days=set(); nlon=len(rain.LON)
    def add(x,y,days):
        dates=set()
        for day in days:
            t=pd.to_datetime(day,errors='coerce')
            if not pd.isna(t): dates.add(pd.Timestamp(t).normalize())
        if not dates:return
        try: x,y=float(x),float(y)
        except (ValueError,TypeError): x=y=np.nan
        if not np.isfinite([x,y]).all() or x<rain.LON[0]-.125 or x>rain.LON[-1]+.125 or y<rain.LAT[0]-.125 or y>rain.LAT[-1]+.125:
            global_days.update(dates);return
        for rid in old.cells(x,y,rain.LAT,rain.LON,.25):
            i,j=divmod(rid,nlon)
            for ii in range(max(0,i-1),min(len(rain.LAT),i+2)):
                for jj in range(max(0,j-1),min(nlon,j+2)):local[ii*nlon+jj].update(dates)
    for r in pd.concat([primary,coarse],ignore_index=True).to_dict('records'):
        ds=[r['start_date'],r.get('alternative_ist_day','')]
        a,b=[pd.to_datetime(r.get(c,''),errors='coerce') for c in ['sat_before','sat_after']]
        if pd.notna(a) and pd.notna(b) and a<=b:
            a=max(a,pd.Timestamp('2006-01-01')); b=min(b,pd.Timestamp('2025-12-31'))
            if a<=b:ds.extend(pd.date_range(a,b))
        add(r['reported_longitude'],r['reported_latitude'],ds)
    for r in report.itertuples(): add(r.reported_longitude,r.reported_latitude,[r.provisional_occurrence_day])
    return local,global_days

def sample_controls(cases,local,global_days,seed=42):
    # Same rain AND soil pair, same year, +/-90 days; exclude +/-31 days around
    # screened reports in same/adjacent rain cells. No selection on weather values.
    rng=np.random.default_rng(seed); used=set(cases.weather_unit_id); rows=[]; coverage=[]
    positive_days=defaultdict(set)
    for r in cases.itertuples(): positive_days[r.rain_grid_id].add(pd.Timestamp(r.day))
    cache={}
    for r in cases.sort_values(['evidence_class','weather_unit_id'],ascending=[False,True]).itertuples():
        d=pd.Timestamp(r.day)
        if r.rain_grid_id not in cache:
            blocked=local.get(r.rain_grid_id,set())|global_days|positive_days[r.rain_grid_id]
            cache[r.rain_grid_id]={t+pd.Timedelta(days=i) for t in blocked for i in range(-31,32)}
        forbidden=cache[r.rain_grid_id]
        pool=[]
        for t in pd.date_range(d-pd.Timedelta(days=90),d+pd.Timedelta(days=90)):
            day=t.date().isoformat(); k=key(day,r.rain_grid_id,r.soil_grid_id)
            if t.year!=d.year or t in forbidden or k in used or calendar(day)['calendar_status']!='DATE_WINDOW_AVAILABLE':continue
            pool.append((day,k))
        # Select up to two; keep a shortage rather than weaken exclusion rules.
        selected=[]
        for i in rng.permutation(len(pool))[:2]:
            day,k=pool[int(i)];used.add(k);selected.append(k)
            rows.append(dict(weather_unit_id=k,day=day,rain_grid_id=r.rain_grid_id,soil_grid_id=r.soil_grid_id,target_reported_event_proxy=0,evidence_class='NO_REPORT_BACKGROUND',report_records=0,inventory_records=0,anchor_unit_id=r.weather_unit_id,approved_training_label=False))
        coverage.append(dict(anchor_unit_id=r.weather_unit_id,eligible_unused_days=len(pool),selected_backgrounds=len(selected)))
    return pd.DataFrame(rows,columns=cases.columns),pd.DataFrame(coverage)

def extract(root, units):
    rd=root/rain.OUT; jd=root/REL/'joint_weather_support_v1'; sd=root/soil.OUT
    rm,jm,sm=[marker(p/'complete.json') for p in (rd,jd,sd)]
    require(rm['status']=='PASS_VALUE_AUDIT' and jm['status']=='PASS_SPATIAL_SUPPORT_AUDIT' and sm['status']=='PASS_FULL_ACQUISITION','Weather audits incomplete')
    require(sha(rd/'complete.json')==jm['input_sha256']['rain_completion'] and sha(sd/'complete.json')==jm['input_sha256']['soil_completion'],'Weather audit dependencies changed')
    for folder,m,names in [(rd,rm,['annual_rainfall_value_audit.csv','study_grid_cell_coverage.csv']),(jd,jm,['soil_grid_cell_coverage.csv'])]:
        for n in names:require(sha(folder/n)==m['output_sha256'][n],f'Changed {n}')
    summary=sd/'monthly_acquisition_summary.csv'; require(sha(summary)==sm['summary_sha256'] and sha(summary)==jm['input_sha256']['soil_summary'],'Soil manifest changed')
    annual=read(rd/'annual_rainfall_value_audit.csv').set_index('year'); mf=read(summary).set_index('month')
    rid=sorted(units.rain_grid_id.unique()); sid=sorted(units.soil_grid_id.unique())
    for folder,name,idcol,ids in [(rd,'study_grid_cell_coverage.csv','grid_id',rid),(jd,'soil_grid_cell_coverage.csv','soil_grid_id',sid)]:
        v=read(folder/name).set_index(idcol).valid_days.astype(int); require(all(v.get(str(i))==7305 for i in ids),'Unsupported grid')
    dates=pd.DatetimeIndex(sorted({t for day in units.day for t in pd.date_range(pd.Timestamp(day)-pd.Timedelta(days=31),pd.Timestamp(day)-pd.Timedelta(days=2))}))
    R=pd.DataFrame(index=dates,columns=rid,dtype=float); A=pd.DataFrame(index=dates,columns=sid,dtype=float); B=A.copy(); hashes={}
    for year in sorted(set(dates.year)):
        p=root/'data/raw/imd_nc'/f'RF25_ind{year}_rfp25.nc'; h=sha(p);require(h==annual.loc[str(year),'file_sha256'],f'Rain file changed {year}');z,dt,_,_=rain.read_year(p,year); take=dates[dates.year==year];ix=dt.get_indexer(take);require((ix>=0).all(),'Rain dates missing'); R.loc[take,:]=z.reshape(len(dt),-1)[np.ix_(ix,rid)];hashes[str(p.relative_to(root))]=h;print('Rain year',year,flush=True)
    for month in sorted(set(dates.strftime('%Y-%m'))):
        p,_=soil.filepaths(root,month); check=soil.verify_checkpoint(root,month);require(check and check['sha256']==mf.loc[month,'sha256'],f'Soil checkpoint mismatch {month}');z=soil.read_local(p,month);dt=soil.dates(month);take=dates[dates.strftime('%Y-%m')==month];ix=dt.get_indexer(take);require((ix>=0).all(),'Soil dates missing')
        for dest,name in [(A,'swvl1'),(B,'swvl2')]:dest.loc[take,:]=z[name].reshape(len(dt),-1)[np.ix_(ix,sid)]
        hashes[str(p.relative_to(root))]=check['sha256'];print('Soil month',month,flush=True)
    result=[]
    for r in units.to_dict('records'):
        d=pd.Timestamp(r['day']);t=pd.date_range(d-pd.Timedelta(days=31),d-pd.Timedelta(days=2)); v=old.features(R.loc[t,r['rain_grid_id']],A.loc[t,r['soil_grid_id']],B.loc[t,r['soil_grid_id']]);result.append(r|dict(window_start=t[0].date().isoformat(),window_end=t[-1].date().isoformat(),year=d.year)|v)
    return pd.DataFrame(result),hashes

def run(root):
    root=root.resolve();out=root/OUT;require(not out.exists(),'Output exists; preserve original output')
    rn=['candidate_weather_support.csv','provisional_weather_grid_day_features.csv'];pn=['primary_event_review.csv','coarse_location_review.csv'];en=['primary_evidence_context.csv']
    rm=checked(root/REPORT,'PASS_PROVISIONAL_FEATURE_EXTRACTION',rn); pm=checked(root/REVIEW,'PASS_REVIEW_QUEUE',pn); em=checked(root/EVIDENCE,'PASS_EVIDENCE_PACKETS',en)
    require(em['input_sha256']['previous_completion']==sha(root/REVIEW/'complete.json'),'Evidence review dependency changed')
    require(pm['input_sha256']['joint_support']==sha(root/REL/'joint_weather_support_v1/complete.json'),'Review weather support changed')
    report,prior=[read(root/REPORT/n) for n in rn]; primary,coarse=[read(root/REVIEW/n) for n in pn]; evidence=read(root/EVIDENCE/en[0]);require((len(report),len(prior),len(primary),len(coarse),len(evidence))==(343,103,1605,3490,1605),'Unexpected source counts')
    links,cases,review=case_rows(report,primary,evidence);require(set(prior.weather_unit_id)<=set(cases.weather_unit_id),'Report weather units lost')
    local,global_days=blocked_dates(primary,coarse,report); controls,coverage=sample_controls(cases,local,global_days); units=pd.concat([cases,controls],ignore_index=True);require(units.weather_unit_id.is_unique,'Duplicate case/background key')
    print('Provisional case grid-days:',len(cases),'background grid-days:',len(controls),flush=True)
    f,hashes=extract(root,units)
    names=list(old.features(np.zeros(30),np.zeros(30),np.zeros(30))); replay=prior.merge(f,on='weather_unit_id',suffixes=('_prior','_new'),validate='one_to_one');require(len(replay)==103,'Incomplete report feature replay')
    for n in names:require(np.allclose(replay[n+'_prior'].astype(float),replay[n+'_new'].astype(float),rtol=0,atol=1e-10),f'Report feature replay differs: {n}')
    summary=f.groupby(['year','evidence_class','target_reported_event_proxy']).size().rename('grid_days').reset_index()
    frames={'candidate_source_links.csv':links,'inventory_proxy_screen.csv':review,'background_sampling_coverage.csv':coverage,'dynamic_research_features.csv':f,'annual_evidence_counts.csv':summary}
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        p=Path(tmp)/'result';p.mkdir()
        for n,v in frames.items():export(p,n,v)
        meta=dict(status='PASS_RESEARCH_DATASET',scope='PROVISIONAL_REPORTED_EVENT_PROXY_NOT_CONFIRMED_LABELS',case_grid_days=len(cases),report_backed_grid_days=int(cases.evidence_class.eq('REPORT_QUEUE').sum()),inventory_only_grid_days=int(cases.evidence_class.eq('INVENTORY_ONLY').sum()),background_grid_days=len(controls),source_links=len(links),case_dates=int(cases.day.nunique()),case_rain_grid_days=len(cases.drop_duplicates(['day','rain_grid_id'])),anchors_without_background=int(coverage.selected_backgrounds.eq(0).sum()),predictors=names,report_replay_grid_days=103,approved_training_labels=0,confirmed_absences=0,model_trained=False,lag_days=2,lookback_days=30,weather_date_label_convention_verified=False,operational_availability_verified=False,background_seed=42,background_exclusion_days=31,background_match_days=90,background_exclusion_scope='PRIMARY_COARSE_RAIN_DAY_REVIEW_AND_REPORT_QUEUE_ONLY',input_sha256={str(x.relative_to(root)):sha(x) for x in [root/REPORT/'complete.json',root/REVIEW/'complete.json',root/EVIDENCE/'complete.json']},weather_input_sha256=hashes,output_sha256={n:sha(p/n) for n in frames});(p/'complete.json').write_text(json.dumps(meta,indent=2),encoding='utf8');p.rename(out)
    print(summary.to_string(index=False));print(json.dumps({k:v for k,v in meta.items() if k!='weather_input_sha256'},indent=2));print('Output:',out)

def self_test():
    old.self_test(); day='2019-07-01'; rid=10000; sid=123
    r=dict(candidate_id='Q1',point_support='SUPPORTED_REPORTED_POINT',evidence_tier='REPORT',source_report='test.pdf',slide_id='A',provisional_occurrence_day=day,rain_grid_id=str(rid),soil_grid_id=str(sid),reported_latitude='25',reported_longitude='80')
    p=dict(source='GSI',qa_record_id='A',reported_point_and_calendar_supported='True',type_group='UNKNOWN',start_date=day,rain_grid_id=str(rid),soil_grid_id=str(sid),reported_latitude='25',reported_longitude='80',source_link='')
    e=dict(source='GSI',qa_record_id='A',gsi_movement_raw='Slide',gsi_history_raw=day,gsi_slide_no='A',alternative_ist_day='',sat_before='',sat_after='')
    l,c,v=case_rows(pd.DataFrame([r]),pd.DataFrame([p]),pd.DataFrame([e]));assert len(l)==2 and len(c)==1 and c.iloc[0].report_records==1 and c.iloc[0].inventory_records==1
    bg,cov=sample_controls(c,{rid:{pd.Timestamp(day)}},set());assert len(bg)==2 and bg.weather_unit_id.is_unique and (pd.to_datetime(bg.day)-pd.Timestamp(day)).abs().dt.days.gt(31).all() and bg.rain_grid_id.eq(rid).all() and bg.soil_grid_id.eq(sid).all()
    bg2,_=sample_controls(c,{rid:{pd.Timestamp(day)}},set());assert bg.equals(bg2)
    none,_=sample_controls(c,{rid:set(pd.date_range('2019-01-01','2019-12-31'))},set());assert len(none)==0
    e['gsi_movement_raw']='Subsidence';l,c,v=case_rows(pd.DataFrame([r]),pd.DataFrame([p]),pd.DataFrame([e]));assert len(l)==1 and v.iloc[0].review_status=='MOVEMENT_REVIEW'
    print('Synthetic evidence-tier consolidation, background exclusion, deterministic sampling, shortage handling and movement screening: PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--self-test',action='store_true');a=p.parse_args();self_test() if a.self_test else run(a.root)
