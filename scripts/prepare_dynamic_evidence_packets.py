"""Recover original evidence for primary review candidates; never approve labels.
Run in scripts/ with the prior audit scripts. No network access or raw data edits.
"""
import argparse, json, re, tempfile
from pathlib import Path
from urllib.parse import urlsplit
import pandas as pd
import pyogrio
from audit_dynamic_data_readiness import ROOT, KEY, require, read, sha, marker, export
from standardize_landslide_quality import plan
from audit_gsi_candidates import geometry_key

REL=Path('data/processed/dynamic')
PRE=REL/'dynamic_event_weather_review_v1'
OUT=REL/'dynamic_evidence_packets_v1'
FINE='FINE_REPORTED_LOCATION_PRIORITY'
UNCONF='UNCONFIRMED_LOCATION_REVIEW'
DEFER='SPATIAL_OR_CALENDAR_REVIEW'
EDIT=['review_decision','verified_occurrence_date','verified_longitude','verified_latitude','verified_uncertainty_m','verified_event_id','evidence_reference','review_notes']

def link(s):
    # Only unwrap the exact UGLC source wrapper; do not merge differing URLs.
    m=re.fullmatch(r"Source:\s*'(.+)'",s.strip())
    s=m.group(1) if m else s.strip()
    try:
        u=urlsplit(s)
        return s if u.scheme in ('http','https') and u.netloc else ''
    except ValueError: return ''

def recover(base, p):
    rows=[]; fingerprints={}
    for s,l,path in plan(base,p[['source','layer']].to_dict('records')):
        w=p[(p.source==s)&(p.layer==l)].set_index('qa_record_id')
        g=pyogrio.read_dataframe(path,layer='candidates')
        g['qa_record_id']=g.qa_record_id.astype(str)
        require(g.qa_record_id.is_unique,f'Duplicate original keys {path}')
        g=g[g.qa_record_id.isin(w.index)]
        require(set(g.qa_record_id)==set(w.index),f'Incomplete original match {path}')
        require(g.crs.to_epsg()==4326,f'CRS mismatch {path}')
        fingerprints[str(path.relative_to(base))]=sha(path)
        for r in g.to_dict('records'):
            ident=r['qa_record_id']; geom=r.pop('geometry')
            require(geometry_key(geom)==w.loc[ident,'geometry_hash'],f'Geometry changed {s}/{ident}')
            attrs={k:('' if pd.isna(v) else str(v)) for k,v in r.items()}
            rows.append(dict(source=s,qa_record_id=ident,original_layer=l,source_file=str(path.relative_to(base)),original_attributes_json=json.dumps(attrs,ensure_ascii=False,sort_keys=True),gsi_history_raw=attrs.get('history','') if s=='GSI' else '',gsi_movement_raw=attrs.get('movement_t','') if s=='GSI' else '',gsi_trigger_raw=attrs.get('triggering','') if s=='GSI' else '',gsi_original_state=attrs.get('state','') if s=='GSI' else '',gsi_original_district=attrs.get('district','') if s=='GSI' else '',gsi_slide_no=attrs.get('slide_no','') if s=='GSI' else ''))
        print(f'{s} / {l}: {len(g)} original records recovered',flush=True)
    f=pd.DataFrame(rows); require(len(f)==len(p) and not f.duplicated(KEY).any(),'Original record accounting mismatch')
    return f,fingerprints

def packets(w,p,t,raw):
    for f in (w,p,t,raw): require(not f.duplicated(KEY).any(),'Duplicate evidence keys')
    def keyset(f): return set(map(tuple,f[KEY].values))
    require(keyset(w)==keyset(p)==keyset(t)==keyset(raw),'Evidence keys differ')
    require(w[EDIT].eq('').all().all(),'Generated worksheet already edited; preserve separate manual copy')
    for c in ['start_date','dynamic_review_unit','review_priority']:
        require(w.set_index(KEY)[c].sort_index().equals(p.set_index(KEY)[c].sort_index()),f'Review mismatch {c}')
    require(w.set_index(KEY).start_date.sort_index().equals(t.set_index(KEY).start_date.sort_index()),'Temporal date mismatch')
    tf=['raw_start','raw_end','raw_time','encoded_timestamp_utc','alternative_ist_day','sat_before_raw','sat_after_raw','sat_before','sat_after','sat_window_status']
    pf=['rain_grid_id','soil_grid_id','calendar_status','district_candidates','provisional_weather_first_date','provisional_weather_last_date']
    f=w.merge(p[KEY+pf],on=KEY,validate='one_to_one').merge(t[KEY+tf],on=KEY,validate='one_to_one').merge(raw,on=KEY,validate='one_to_one')
    f['evidence_url']=f.source_link.map(link)
    fine=set(f.loc[f.review_priority.eq(FINE),'dynamic_review_unit'])
    f['packet_priority']=f.review_priority.map({FINE:'01_FINE_LOCATION',UNCONF:'03_OTHER_UNCONFIRMED',DEFER:'04_DEFERRED'})
    require(f.packet_priority.notna().all(),'Unexpected priority')
    f.loc[f.source.eq('GSI') & f.review_priority.eq(UNCONF),'packet_priority']='02_GSI_SOURCE_CONTEXT'
    f=f.sort_values(['packet_priority','start_date','source','qa_record_id']).reset_index(drop=True)
    finef=f[f.dynamic_review_unit.isin(fine)].copy()
    # A URL is a review task, not an event identity. Include all rows from a shared URL.
    urls=f[f.evidence_url.ne('')].groupby('evidence_url').agg(records=('qa_record_id','size'),review_units=('dynamic_review_unit','nunique'),reported_dates=('start_date',lambda s:';'.join(sorted(set(s)))),sources=('source',lambda s:';'.join(sorted(set(s)))),fine_records=('review_priority',lambda s:int(s.eq(FINE).sum()))).reset_index().sort_values(['fine_records','records'],ascending=False)
    urls['evidence_task_status']='NOT_REVIEWED'
    gsi=f[f.source.eq('GSI')].copy()
    gsi_summary=gsi.groupby(['original_layer','gsi_movement_raw','review_priority'],dropna=False).size().rename('records').reset_index()
    supported=f[f.review_priority.ne(DEFER)]
    date=supported.groupby('start_date').agg(records=('qa_record_id','size'),provisional_review_units=('dynamic_review_unit','nunique'),sources=('source',lambda s:';'.join(sorted(set(s))))).reset_index().sort_values('provisional_review_units',ascending=False)
    return {'primary_evidence_context.csv':f,'fine_location_first_review.csv':finef,'source_url_review_tasks.csv':urls,'gsi_original_evidence.csv':gsi,'gsi_source_context_counts.csv':gsi_summary,'reported_date_clusters.csv':date}

def run(root):
    root=root.resolve(); pre=root/PRE; out=root/OUT; base=root/'data/processed/landslides'
    require(not out.exists(),f'Output exists: {out}; no overwrite')
    m=marker(pre/'complete.json'); require(m['status']=='PASS_REVIEW_QUEUE' and m['approved_training_labels']==0,'Review marker mismatch')
    for n,h in m['output_sha256'].items(): require(sha(pre/n)==h,f'Changed report {n}')
    w=read(pre/'primary_event_evidence_worksheet.csv'); p=read(pre/'primary_event_review.csv'); u=read(pre/'review_unit_weather_summary.csv')
    require(len(w)==len(p)==1605 and len(u)==1273,'Unexpected primary counts')
    require(w.dynamic_review_unit.nunique()==1273 and w.review_priority.value_counts().to_dict()=={UNCONF:1524,FINE:50,DEFER:31},'Unexpected priority counts')
    require(p.approved_training_label.str.lower().eq('false').all(),'Unexpected label approval')
    tp=base/'temporal_standardization_v1/temporal_candidates.csv'; t=read(tp)
    require(len(t)==128846 and not t.duplicated(KEY).any(),'Temporal source count mismatch')
    t=t.merge(w[KEY],on=KEY,validate='one_to_one')
    raw,hashes=recover(base,p); frames=packets(w,p,t,raw)
    out.mkdir(parents=True)
    for n,f in frames.items(): export(out,n,f)
    f=frames['primary_evidence_context.csv']; fine=frames['fine_location_first_review.csv']; dates=frames['reported_date_clusters.csv']
    summary=dict(status='PASS_EVIDENCE_PACKETS',scope='SOURCE_CONTEXT_ONLY',primary_records=len(f),primary_units=f.dynamic_review_unit.nunique(),fine_priority_records=int(f.review_priority.eq(FINE).sum()),fine_review_units=fine.dynamic_review_unit.nunique(),fine_packet_records=len(fine),gsi_records=int(f.source.eq('GSI').sum()),unique_source_urls=len(frames['source_url_review_tasks.csv']),supported_reported_dates=len(dates),approved_training_labels=0,events_merged=0,source_links_fetched=0,input_sha256={'previous_completion':sha(pre/'complete.json'),'temporal_candidates':sha(tp),'regional_sources':hashes},output_sha256={n:sha(out/n) for n in frames})
    (out/'complete.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(dates.head(10).to_string(index=False)); print(json.dumps(summary,indent=2)); print('Output:',out)

def self_test():
    import geopandas as gpd
    from shapely.geometry import Point
    with tempfile.TemporaryDirectory() as td:
        base=Path(td); path=base/'gsi_regional_v1/LANDSLIDE_POINT_TEST.gpkg'; path.parent.mkdir()
        geom=Point(78,30); pyogrio.write_dataframe(gpd.GeoDataFrame({'qa_record_id':['a'],'history':['1 July 2023'],'movement_t':['slide'],'triggering':['Rainfall']},geometry=[geom],crs=4326),path,layer='candidates')
        w=pd.DataFrame([dict(source='GSI',qa_record_id='a',start_date='2023-07-01',dynamic_review_unit='u',review_priority=FINE,source_link="Source: 'https://example.org/event'",**dict.fromkeys(EDIT,''))])
        p=w.assign(layer='LANDSLIDE_POINT_TEST',geometry_hash=geometry_key(geom),rain_grid_id='1',soil_grid_id='2',calendar_status='DATE_WINDOW_AVAILABLE',district_candidates='[]',provisional_weather_first_date='2023-05-31',provisional_weather_last_date='2023-06-29')
        t=w.assign(**dict.fromkeys(['raw_start','raw_end','raw_time','encoded_timestamp_utc','alternative_ist_day','sat_before_raw','sat_after_raw','sat_before','sat_after','sat_window_status'],''))
        raw,_=recover(base,p); f=packets(w,p,t,raw); assert f['gsi_original_evidence.csv'].iloc[0].gsi_history_raw=='1 July 2023'; assert f['source_url_review_tasks.csv'].iloc[0].records==1
        for n,x in f.items(): export(base,n,x)
        for bad in [w.assign(review_decision='APPROVE'),w.assign(start_date='2023-07-02')]:
            try: packets(bad,p,t,raw)
            except ValueError: pass
            else: raise AssertionError('Invalid worksheet accepted')
        try: recover(base,p.assign(geometry_hash='bad'))
        except ValueError: pass
        else: raise AssertionError('Invalid geometry accepted')
    print('Synthetic source recovery, geometry checksum, review joins, URL grouping, CSV readback and corruption rejection: PASS')

if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--root',type=Path,default=ROOT); a.add_argument('--self-test',action='store_true'); args=a.parse_args(); self_test() if args.self_test else run(args.root)
