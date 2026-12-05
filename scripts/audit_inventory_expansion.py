"""Read-only inventory audit for Version 2 planning. No labels, splits or fits changed.
Exact source/qa_record_id linkage only; no inference of event identity or eligibility.
"""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd

LAND = Path('data/processed/landslides')
DYN = Path('data/processed/dynamic/dynamic_research_dataset_v1')
INPUTS = {
    'split': (LAND/'static_spatial_split_v1/split_manifest.csv', '8c5ce5caadae4e46bfd3c6c1bc827a2e3d1a44a55a9207b6478299491284cb8a'),
    'selected': (LAND/'static_augmentation_v1/selected_training_ids.csv', '1179e463aa6362269339306e307bc59d4bc0bf3c360ed7922239f61909a076b2'),
    'links': (DYN/'candidate_source_links.csv', 'ff049f08b07727dcd3738907122162c970a5195501e95dabb78e91b472f09bfa'),
    'screen': (DYN/'inventory_proxy_screen.csv', 'c51e720d90881f7065bb38f229e28a196fe0b22a77cecfed97c0d102396a0f69'),
    'quality': (LAND/'quality_standardization_v1/quality_candidates.csv', None),
}
KEY = ['source','qa_record_id']
QUALITY_COLS = KEY + ['layer','geometry_kind','mapping_method','accuracy_tier','spatial_status','type_group','trigger_group','date_status','date_precision','start_date','end_date','representation_status','dynamic_screen','training_label_approved','original_id','original_dataset']

def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def read(p,cols=None):
    return pd.read_csv(p,dtype=str,keep_default_na=False,encoding='utf-8-sig',usecols=cols)

def keycheck(d,label):
    require(set(KEY)<=set(d.columns),label+': key columns missing')
    require(d[KEY].ne('').all().all(),label+': blank keys')
    require(not d.duplicated(KEY).any(),label+': duplicate source/qa_record_id keys; inspect before joining')

def date_fields(q):
    q=q.copy()
    # Accept only complete ISO calendar dates (no inferred year/month or locale conversion).
    def parse(c):
        x=q[c].where(q[c].str.fullmatch(r'\d{4}-\d{2}-\d{2}'), '')
        return pd.to_datetime(x,format='%Y-%m-%d',errors='coerce')
    a,b=parse('start_date'),parse('end_date')
    valid=a.notna() & b.notna() & (a<=b)
    same=valid & (a.dt.year==b.dt.year)
    q['recorded_year']='UNRESOLVED'
    q.loc[valid & ~same,'recorded_year']='MULTI_YEAR_INTERVAL'
    q.loc[same,'recorded_year']=a[same].dt.year.astype(int).astype(str)
    q['date_bound_class']='UNPARSED_OR_MISSING'
    q.loc[a.notna() & b.notna() & (a>b),'date_bound_class']='REVERSED_BOUNDS'
    q.loc[valid & ~same,'date_bound_class']='MULTI_YEAR_INTERVAL'
    q.loc[same & (a!=b),'date_bound_class']='SAME_YEAR_INTERVAL'
    q.loc[valid & (a==b),'date_bound_class']='SAME_DAY_BOUNDS'
    q['period']='UNRESOLVED_OR_MULTI_YEAR'
    for lo,hi,label in [(1,2006,'PRE_2007'),(2007,2023,'2007_2023_DEVELOPMENT'),(2024,2024,'2024_ALREADY_EXAMINED'),(2025,2025,'2025_ALREADY_EXAMINED'),(2026,9999,'POST_2025_REVIEW_ONLY')]:
        q.loc[same & a.dt.year.between(lo,hi),'period']=label
    return q

def audit(q,s,t,l,r,production=True):
    keycheck(q,'Quality inventory')
    require(q.training_label_approved.str.lower().eq('false').all(),'Unexpected approved-label field; inspect source')
    require(s.sample_id.is_unique and t.sample_id.is_unique,'Duplicate static sample IDs')
    require(s.provisional_target.isin(['0','1']).all(),'Invalid static targets')
    selected=s.merge(t[['sample_id']],on='sample_id',how='inner',validate='one_to_one')
    require(len(selected)==len(t),'Selected static ID missing in split')
    require(selected.split_status.isin(['TRAIN','SENSITIVITY_TRAIN_ELIGIBLE']).all(),'Protected static row selected')
    pos=s[s.provisional_target=='1'].copy(); keycheck(pos,'Static positives')
    train=selected[selected.provisional_target=='1'].copy()
    if production:
        require(len(s)==89901 and len(selected)==59303 and len(train)==32012,'Frozen static counts differ')
    q=date_fields(q)
    sq=train.merge(q,on=KEY,how='left',validate='one_to_one',indicator=True)
    sq['inventory_join_status']=sq.pop('_merge').astype(str)
    sq['recorded_year']=sq.recorded_year.fillna('UNMATCHED_INVENTORY')
    sq['date_bound_class']=sq.date_bound_class.fillna('UNMATCHED_INVENTORY')
    sq['date_precision']=sq.date_precision.fillna('UNMATCHED_INVENTORY')
    sq['date_status']=sq.date_status.fillna('UNMATCHED_INVENTORY')
    sq['training_variant']=sq.split_status.map({'TRAIN':'BASELINE','SENSITIVITY_TRAIN_ELIGIBLE':'AUGMENTATION'})
    annual=sq.groupby(['recorded_year','date_bound_class','date_precision','date_status','training_variant'],dropna=False).size().rename('positive_training_samples').reset_index()
    annual_simple=sq.groupby('recorded_year').size().rename('positive_training_samples').reset_index()
    static_geo=sq.groupby(['state','district','recorded_year'],dropna=False).size().rename('positive_training_samples').reset_index()
    # All static split records, not only the selected model. No claim of independence for unused IDs.
    static=pos[KEY+['split_status']].copy(); static['static_selected']=static.set_index(KEY).index.isin(train.set_index(KEY).index)
    inv=l.loc[l.origin.eq('INVENTORY_PROXY'),['source','record_id']].rename(columns={'record_id':'qa_record_id'})
    keycheck(inv,'Dynamic inventory links'); keycheck(r,'Dynamic screen')
    require(set(inv.itertuples(index=False,name=None))==set(r.loc[r.review_status.eq('INCLUDED_INVENTORY_PROXY'),KEY].itertuples(index=False,name=None)),'Dynamic included links/screen mismatch')
    if production: require(len(inv)==1207 and len(r)==1605 and len(l)==1547,'Frozen dynamic counts differ')
    q=q.merge(static,on=KEY,how='left',validate='one_to_one').merge(r,on=KEY,how='left',validate='one_to_one')
    q['static_usage']=q.split_status.fillna('NO_EXACT_STATIC_SPLIT_LINK')
    q.loc[q.static_selected.eq(True),'static_usage']='SELECTED_STATIC_TRAIN'
    q['dynamic_usage']=q.review_status.fillna('NO_EXACT_DYNAMIC_SCREEN_LINK')
    # No exact link does not mean unused event: GSI reports and cross-source duplicates need spatial/event matching.
    pool=q[q.dynamic_usage.eq('NO_EXACT_DYNAMIC_SCREEN_LINK') & q.period.eq('2007_2023_DEVELOPMENT') & q.date_bound_class.eq('SAME_DAY_BOUNDS')].copy()
    # Preserve all quality strata rather than assuming undocumented category labels are eligibility rules.
    cols=['source','layer','geometry_kind','period','date_bound_class','date_precision','date_status','dynamic_screen','spatial_status','accuracy_tier','trigger_group','type_group','representation_status','mapping_method','static_usage']
    strata=pool.groupby(cols,dropna=False).size().rename('inventory_records').reset_index()
    dimensions=['geometry_kind','date_bound_class','date_precision','date_status','dynamic_screen','spatial_status','accuracy_tier','trigger_group','type_group','representation_status','mapping_method','static_usage','dynamic_usage']
    profile=pd.concat([q.groupby(['source','period',c],dropna=False).size().rename('inventory_records').reset_index().rename(columns={c:'value'}).assign(dimension=c) for c in dimensions],ignore_index=True)[['source','period','dimension','value','inventory_records']]
    cross=q.groupby(['source','geometry_kind','period','static_usage','dynamic_usage'],dropna=False).size().rename('inventory_records').reset_index()
    missing=[]
    for label,frame in [('static_positive_split',pos),('dynamic_screen',r),('dynamic_inventory_links',inv)]:
        missing.append(frame[KEY].merge(q[KEY],on=KEY,how='left',indicator=True).query('_merge == "left_only"')[KEY].assign(link_type=label))
    missing=pd.concat(missing,ignore_index=True)
    require(len(annual_simple)==0 or int(annual_simple.positive_training_samples.sum())==len(train),'Annual count mismatch')
    stats={'quality_records':len(q),'static_selected_training_rows':len(selected),'static_positive_training_rows':len(train),'static_background_training_rows':int((selected.provisional_target=='0').sum()),'static_positive_training_matched':int(sq.inventory_join_status.eq('both').sum()),'static_positive_training_unmatched':int(sq.inventory_join_status.ne('both').sum()),'static_positive_training_same_year_bounds':int(sq.recorded_year.str.fullmatch(r'\d{4}').sum()),'static_positive_training_year_unresolved_or_multiyear':int((~sq.recorded_year.str.fullmatch(r'\d{4}')).sum()),'dynamic_previously_screened_records':len(r),'dynamic_included_inventory_records':len(inv),'dynamic_report_links_not_joined_as_inventory':int(l.origin.ne('INVENTORY_PROXY').sum()),'dynamic_review_pool_same_day_2007_2023_no_exact_screen_link':len(pool),'unmatched_source_links':len(missing)}
    return {'static_training_year_counts.csv':annual_simple,'static_training_date_detail.csv':annual,'static_training_state_district_year.csv':static_geo,'inventory_quality_profile.csv':profile,'inventory_usage_counts.csv':cross,'dynamic_expansion_review_strata.csv':strata,'dynamic_expansion_review_pool.csv':pool[QUALITY_COLS+['recorded_year','date_bound_class','period','static_usage','dynamic_usage']],'unmatched_inventory_links.csv':missing},stats

def selftest():
    base={c:'x' for c in QUALITY_COLS}; base.update(source='GSI',geometry_kind='POINT',training_label_approved='False')
    def rec(i,a,b): return dict(base,qa_record_id=i,start_date=a,end_date=b)
    q=pd.DataFrame([rec('a','2010-01-01','2010-01-01'),rec('b','2012-01-01','2012-12-31'),rec('c','2012-01-01','2013-01-01'),rec('d','2020-02-30','2020-02-30'),rec('e','2023-01-01','2023-01-01'),rec('f','2025-01-01','2025-01-01'),rec('g','2023-01-02','2023-01-01')])
    s=pd.DataFrame([dict(sample_id='p',source='GSI',qa_record_id='a',provisional_target='1',split_status='TRAIN',state='X',district='Y'),dict(sample_id='b',source='',qa_record_id='',provisional_target='0',split_status='TRAIN',state='X',district='Y')]); t=s[['sample_id']]
    l=pd.DataFrame([dict(source='GSI',record_id='a',origin='INVENTORY_PROXY'),dict(source='GSI_REPORT',record_id='Q1',origin='REPORT_QUEUE')]); r=pd.DataFrame([dict(source='GSI',qa_record_id='a',review_status='INCLUDED_INVENTORY_PROXY')])
    o,st=audit(q,s,t,l,r,False)
    require(st['static_positive_training_matched']==1 and st['dynamic_review_pool_same_day_2007_2023_no_exact_screen_link']==1,'Synthetic count mismatch')
    require(o['dynamic_expansion_review_pool.csv'].qa_record_id.tolist()==['e'],'Screen/period filter failed')
    require(date_fields(q).date_bound_class.tolist()==['SAME_DAY_BOUNDS','SAME_YEAR_INTERVAL','MULTI_YEAR_INTERVAL','UNPARSED_OR_MISSING','SAME_DAY_BOUNDS','SAME_DAY_BOUNDS','REVERSED_BOUNDS'],'Date classification failed')
    try: audit(pd.concat([q,q.iloc[:1]]),s,t,l,r,False)
    except ValueError: pass
    else: raise AssertionError('Duplicate keys accepted')
    try: audit(q,s.assign(split_status='TEST'),t,l,r,False)
    except ValueError: pass
    else: raise AssertionError('Protected IDs accepted')
    print('Synthetic exact-key joins, date bounds, duplicate rejection and protected-split guards: PASS')

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path,default=Path.cwd()); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    if a.self_test: selftest(); return
    paths={k:a.root/p for k,(p,h) in INPUTS.items()}; hashes={k:sha(p) for k,p in paths.items()}
    for k,(_,expected) in INPUTS.items():
        if expected: require(hashes[k]==expected,k+' checksum differs from frozen Version 1 input')
    print('Frozen Version 1 input checksums: PASS',flush=True)
    q=read(paths['quality'],QUALITY_COLS); s=read(paths['split']); t=read(paths['selected']); l=read(paths['links']); r=read(paths['screen'])
    outputs,stats=audit(q,s,t,l,r)
    out=a.root/LAND/'inventory_expansion_audit_v1'; out.mkdir(parents=True,exist_ok=True)
    for name,df in outputs.items(): df.to_csv(out/name,index=False,encoding='utf-8')
    m=dict(status='PASS_INVENTORY_EXPANSION_AUDIT' if not stats['unmatched_source_links'] else 'REVIEW_UNMATCHED_INVENTORY_LINKS',scope='DESCRIPTIVE_REVIEW_ONLY_NO_TRAINING_ELIGIBILITY',**stats,labels_changed=False,splits_changed=False,model_fits=0,new_test_predictions=0,recorded_year_is_not_verified_occurrence_year=True,no_exact_link_is_not_event_independence=True,review_pool_not_approved_training_data=True,input_sha256=hashes,output_sha256={n:sha(out/n) for n in outputs})
    (out/'inventory_expansion_complete.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8')
    print(outputs['static_training_year_counts.csv'].to_string(index=False)); print(json.dumps(m,indent=2)); print('Output:',out)
if __name__=='__main__': main()
