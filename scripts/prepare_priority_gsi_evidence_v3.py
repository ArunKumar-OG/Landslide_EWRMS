"""Read nested GSI archives and cross-check processed GeoPackages.
Requires prepare_priority_gsi_evidence_v2.py in the same directory.
Run from project root. No source edits, training, or test scoring.
"""
import argparse
import io
import json
import tempfile
import zipfile
from pathlib import Path
from collections import Counter
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, Polygon
from prepare_priority_gsi_evidence_v2 import (check, sha, verify, geojson_matches, scan, COLS, distance)

STATES = ('MANIPUR', 'MIZORAM')
KINDS = ('POINT', 'POLYGON')
MAX_MEMBER = 128 * 1024 * 1024

def raw_scan(path, state, q):
    hits, log = [], []
    try:
        with zipfile.ZipFile(path) as outer:
            for kind in KINDS:
                stem = f'LANDSLIDE_{kind}_STATE_{state}'
                member = stem + '_geojson.zip'
                leaf = stem + '.geojson'
                chain = member + '!' + leaf
                try:
                    a = [i for i in outer.infolist() if not i.is_dir() and Path(i.filename).name.casefold() == member.casefold()]
                    check(len(a)==1, f'Expected exactly one {member}; found {len(a)}')
                    check(a[0].file_size <= MAX_MEMBER, 'Nested archive exceeds size limit')
                    with zipfile.ZipFile(io.BytesIO(outer.read(a[0]))) as inner:
                        b = [i for i in inner.infolist() if not i.is_dir() and Path(i.filename).name.casefold() == leaf.casefold()]
                        check(len(b)==1, f'Expected exactly one {leaf}; found {len(b)}')
                        check(b[0].file_size <= MAX_MEMBER, 'GeoJSON exceeds size limit')
                        chain = a[0].filename + '!' + b[0].filename
                        obj = json.loads(inner.read(b[0]).decode('utf-8-sig'))
                    found, n = geojson_matches(obj, q, path, chain)
                    for r in found:
                        r.update(source_state=state, source_kind=kind, source_stage='RAW_NESTED_ZIP')
                    hits.extend(found)
                    log.append(dict(path=str(path), layer=chain, status='SCANNED', detail=f'{n} features; {len(found)} exact ID hits; both ZIP member CRC checks passed'))
                    print(f'{state} {kind} raw: {n} features; {len(found)} hits')
                except Exception as e:
                    log.append(dict(path=str(path), layer=chain, status='READ_ERROR', detail=str(e)))
    except Exception as e:
        log.append(dict(path=str(path), layer='', status='ZIP_ERROR', detail=str(e)))
    return hits, log

def processed_scan(path, state, kind, q):
    if not path.is_file():
        return [], [dict(path=str(path), layer='', status='READ_ERROR', detail='Processed GeoPackage missing')]
    hits, log = scan([path], q, True)
    for r in hits:
        r.update(source_state=state, source_kind=kind, source_stage='PROCESSED_GPKG')
    return hits, log

def normalize(v):
    # The v2 processed reader stringifies scalars; this comparison is textual,
    # not a claim that storage types or date semantics are identical.
    if v is None: return None
    return str(v).strip()

def compare(raw, processed):
    rows = []
    for r in raw.to_dict('records'):
        same = processed[(processed.slide_id == r['slide_id']) & (processed.source_state == r['source_state']) & (processed.source_kind == r['source_kind'])]
        a = json.loads(r['original_attributes_json'])
        if same.empty:
            rows.append(dict(slide_id=r['slide_id'],record_id=r['record_id'],source_state=r['source_state'],source_kind=r['source_kind'],raw_feature_index=r['source_fid'],processed_fid='',status='NO_PROCESSED_COUNTERPART',point_distance_m=None,raw_only_fields_json=json.dumps(sorted(a)),processed_only_fields_json='[]',shared_field_differences_json='{}',shared_fields=0))
        for p in same.to_dict('records'):
            b = json.loads(p['original_attributes_json']); shared = sorted(a.keys() & b.keys())
            diffs = {k:{'raw':a[k],'processed_text':b[k]} for k in shared if normalize(a[k]) != normalize(b[k])}
            d = None
            if r['geometry_type']=='Point' and p['geometry_type']=='Point' and pd.notna(r['source_latitude']) and pd.notna(p['source_latitude']):
                d=distance(r['source_latitude'],r['source_longitude'],p['source_latitude'],p['source_longitude'])
            rows.append(dict(slide_id=r['slide_id'],record_id=r['record_id'],source_state=r['source_state'],source_kind=r['source_kind'],raw_feature_index=r['source_fid'],processed_fid=p['source_fid'],status='CANDIDATE_PAIR_NOT_UNIQUE' if len(same)>1 else 'SAME_ID_STATE_KIND',point_distance_m=d,raw_only_fields_json=json.dumps(sorted(a.keys()-b.keys())),processed_only_fields_json=json.dumps(sorted(b.keys()-a.keys())),shared_field_differences_json=json.dumps(diffs,ensure_ascii=False),shared_fields=len(shared)))
    return pd.DataFrame(rows,columns=['slide_id','record_id','source_state','source_kind','raw_feature_index','processed_fid','status','point_distance_m','raw_only_fields_json','processed_only_fields_json','shared_field_differences_json','shared_fields'])

HITCOLS = COLS + ['source_state','source_kind','source_stage']

def run(root, flat, out):
    q, h = verify(flat or root/'data/processed/dynamic/dynamic_validation_error_analysis_v1')
    check(not out.exists() or not any(out.iterdir()), f'Output not empty: {out}; choose --output to preserve prior review')
    paths=[]; rh=[]; ph=[]; logs=[]
    rawbase=root/'data/raw/landslides/GSI'; gpbase=root/'data/processed/landslides/gsi_regional_v1'
    for state in STATES:
        found=sorted(rawbase.glob(f'LANDSLIDE_POINT_LANDSLIDE_POLYGON_STATE_{state}_geojson_*.zip'))
        check(len(found)==1, f'Expected exactly one outer {state} archive, found {len(found)}')
        paths.extend(found)
        a,b=raw_scan(found[0],state,q); rh.extend(a); logs.extend(b)
        for kind in KINDS:
            p=gpbase/f'LANDSLIDE_{kind}_STATE_{state}.gpkg'
            if p.is_file(): paths.append(p)
            a,b=processed_scan(p,state,kind,q); ph.extend(a); logs.extend(b)
    raw=pd.DataFrame(rh,columns=HITCOLS); proc=pd.DataFrame(ph,columns=HITCOLS)
    cmp=compare(raw,proc); review=q.copy()
    for name,df in [('raw',raw),('processed',proc)]:
        review[name+'_exact_hits']=review.slide_id.map(df.groupby('slide_id').size()).fillna(0).astype(int)
        # Require original record state, POINT layer, and proximity; preserve other hits.
        state_expected=review.record_id.str.extract(r'STATE_([A-Z]+):',expand=False)
        review[name+'_near_source_point_hits']=[int(((df.slide_id==sid)&(df.source_state==st)&(df.source_kind=='POINT')&df.point_within_50m.eq(True)).sum()) for sid,st in zip(review.slide_id,state_expected)]
    review['evidence_disposition']='UNRESOLVED'; review['label_change_authorized']=False
    review['date_semantics']='UNVERIFIED'; review['trigger_verified']=False
    errors=sum(x['status'] in {'READ_ERROR','LAYER_LIST_ERROR','ZIP_ERROR'} for x in logs)
    out.mkdir(parents=True,exist_ok=True)
    tables={'priority_gsi_review_queue.csv':review,'priority_gsi_raw_matches.csv':raw,'priority_gsi_processed_matches.csv':proc,'priority_gsi_raw_processed_comparison.csv':cmp,'priority_gsi_scan_log.csv':pd.DataFrame(logs,columns=['path','layer','status','detail'])}
    for n,t in tables.items(): t.to_csv(out/n,index=False)
    rawnear=int(review.raw_near_source_point_hits.gt(0).sum()); procnear=int(review.processed_near_source_point_hits.gt(0).sum())
    m=dict(status='PASS_PRIORITY_REVIEW_PACKET' if rawnear==len(q) and procnear==len(q) and not errors else 'REVIEW_PACKET_INCOMPLETE_RAW_LOOKUP',scope='DIAGNOSTIC_ONLY_NO_LABEL_CHANGES',error_analysis_manifest_sha256=h,priority_records=len(q),priority_weather_units=q.weather_unit_id.nunique(),records_with_raw_match=int(review.raw_exact_hits.gt(0).sum()),records_with_near_raw_source_point=rawnear,records_with_near_processed_source_point=procnear,raw_hits=len(raw),processed_hits=len(proc),comparison_candidate_pairs=len(cmp),scan_errors=errors,geojson_members_scanned=sum(x['status']=='SCANNED' and x['path'].lower().endswith('.zip') for x in logs),gpkg_layers_scanned=sum(x['status']=='SCANNED' and x['path'].lower().endswith('.gpkg') for x in logs),inventory_sha256={str(p):sha(p) for p in paths},date_verified=0,trigger_verified=0,labels_changed=False,test_predictions=0,model_fits=0,output_sha256={n:sha(out/n) for n in tables})
    (out/'priority_gsi_review_complete.json').write_text(json.dumps(m,indent=2),encoding='utf-8'); print(json.dumps(m,indent=2)); print('Output:',out)

def self_test():
    q=pd.DataFrame(dict(slide_id=['MIZ/AZL/2024/770'],record_id=['LANDSLIDE_POINT_STATE_MIZORAM:1'],weather_unit_id=['2024-11-28|9152|6215'],latitude=[23.25],longitude=[93.15]))
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); p=root/'outer.zip'; dfs={}
        with zipfile.ZipFile(p,'w') as z:
            for kind,geom in [('POINT',Point(93.15,23.25)),('POLYGON',Polygon([(93,23),(94,23),(94,24),(93,23)]))]:
                stem=f'LANDSLIDE_{kind}_STATE_MIZORAM'; df=gpd.GeoDataFrame({'Slide_ID':['MIZ/AZL/2024/770'],'EventDate':['2024-11-28'],'Unknown':[None]},geometry=[geom],crs=4326); dfs[kind]=df
                buf=io.BytesIO()
                with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED) as inner: inner.writestr('nested/'+stem+'.geojson',df.to_json())
                z.writestr(stem+'_geojson.zip',buf.getvalue())
        hits,logs=raw_scan(p,'MIZORAM',q); check(len(hits)==2 and all(x['status']=='SCANNED' for x in logs),'Nested ZIP scan failed'); check(sum(x['point_within_50m'] is True for x in hits)==1,'Point match failed')
        check(json.loads(hits[0]['original_attributes_json'])['Unknown'] is None,'Null preservation failed')
        ph=[]
        for kind,df in dfs.items():
            g=root/(kind+'.gpkg'); df.to_file(g,engine='pyogrio'); a,b=processed_scan(g,'MIZORAM',kind,q); ph.extend(a); check(len(a)==1,'GPKG scan failed')
        c=compare(pd.DataFrame(hits,columns=HITCOLS),pd.DataFrame(ph,columns=HITCOLS)); check(len(c)==2 and c.point_distance_m.dropna().eq(0).all(),'Cross-check failed')
        bad=root/'bad.zip'; bad.write_bytes(b'bad'); a,b=raw_scan(bad,'MIZORAM',q); check(not a and b[0]['status']=='ZIP_ERROR','Bad archive test failed')
    print('Nested ZIP, raw properties, point/polygon, GeoPackage comparison and invalid archive tests: PASS')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path,default=Path.cwd()); ap.add_argument('--flat-inputs',type=Path); ap.add_argument('--output',type=Path); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    if a.self_test: self_test()
    else: run(a.root,a.flat_inputs,a.output or a.root/'data/processed/dynamic/dynamic_priority_gsi_review_v3')
