"""Build reproducible proxy-research splits; no model fitting or input changes.
Run from project root, or pass --root. Requires pandas, numpy, scikit-learn.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED=42
TARGET='target_reported_event_proxy'
UID='weather_unit_id'
RAIN_NLON=135


def require(ok,msg):
    if not bool(ok): raise ValueError(msg)


def digest(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def read_manifest(folder,name):
    m=json.loads((folder/name).read_text(encoding='utf-8-sig'))
    for f,h in m['output_sha256'].items():
        require(Path(f).name==f, 'Invalid output filename')
        require(digest(folder/f)==h, f'Checksum mismatch: {folder/f}')
    return m


class Union:
    def __init__(self,n): self.p=list(range(n))
    def find(self,i):
        while self.p[i]!=i:
            self.p[i]=self.p[self.p[i]]; i=self.p[i]
        return i
    def join(self,i,j):
        a,b=self.find(i),self.find(j)
        if a!=b: self.p[max(a,b)]=min(a,b)


def groups(d,predictors):
    # Inputs sorted by day and UID. Connect overlapping input windows in
    # same/adjacent IMD cells or shared soil cell. Match anchors and exact
    # predictor duplicates as well. These are dependence proxies, not storms.
    n=len(d); u=Union(n); ix=dict(zip(d[UID],range(n)))
    days=d.day.to_numpy(dtype='datetime64[D]').astype('int64')
    lat=d.rain_grid_id.to_numpy()//RAIN_NLON
    lon=d.rain_grid_id.to_numpy()%RAIN_NLON
    soil=d.soil_grid_id.to_numpy()
    for i in range(n):
        j=np.arange(np.searchsorted(days,days[i]-29),i)
        near=(np.abs(lat[j]-lat[i])<=1)&(np.abs(lon[j]-lon[i])<=1)
        for k in j[near|(soil[j]==soil[i])]: u.join(i,int(k))
    for i,a in enumerate(d.anchor_unit_id):
        if pd.notna(a) and str(a): u.join(i,ix[a])
    for ids in d.groupby(predictors,sort=False,dropna=False).indices.values():
        if len(ids)>1:
            for j in ids[1:]: u.join(int(ids[0]),int(j))
    return np.array([f'G{u.find(i):05d}' for i in range(n)])


def check_anchor(d, roles):
    # An anchor and backgrounds may be jointly excluded; no active pair split.
    mapping=dict(zip(d[UID],roles))
    for a,r in zip(d.anchor_unit_id,roles):
        if pd.notna(a) and str(a) and r!='excluded':
            require(mapping[a]==r, f'Anchor separated: {a}')


def exclude_groups(d,roles,mask,role):
    g=set(d.loc[mask,'dependence_group'])
    roles[(roles==role)&d.dependence_group.isin(g).to_numpy()]='excluded'


def chronological(d,train_end,val_end,test_end=None):
    years=d.year.to_numpy(); roles=np.full(len(d),'excluded',dtype='<U12')
    roles[years<=train_end]='train'
    roles[(years>train_end)&(years<=val_end)]='validation'
    if test_end is not None: roles[(years>val_end)&(years<=test_end)]='test'
    # Later partitions have priority. Purge whole earlier-side dependence
    # groups shared across partitions, then whole anchor families with
    # actual calendar-window overlap. Avoid unnecessarily deleting an
    # entire seasonal group when only one family touches the boundary.
    for earlier,later in [('validation','test'),('train','test'),('train','validation')]:
        if not (roles==later).any(): continue
        later_groups=set(d.loc[roles==later,'dependence_group'])
        start=d.loc[roles==later,'window_start'].min()
        bad=(roles==earlier)&d.dependence_group.isin(later_groups).to_numpy()
        exclude_groups(d,roles,bad,earlier)
        families=d.anchor_unit_id.fillna(d[UID])
        bad=(roles==earlier)&(d.window_end>=start).to_numpy()
        roles[(roles==earlier)&families.isin(families[bad]).to_numpy()]='excluded'
    return roles


def validate(d,roles,chron=False,spatial=False):
    check_anchor(d,roles)
    active=[r for r in ['train','validation','test'] if (roles==r).any()]
    require('train' in active and 'validation' in active,'Empty train/validation')
    for i,r in enumerate(active):
        q=d.loc[roles==r]
        require(set(q[TARGET])=={0,1},f'One-class split: {r}')
        for s in active[i+1:]:
            z=d.loc[roles==s]
            require(not set(q.dependence_group)&set(z.dependence_group),'Group leakage')
            if chron: require(q.window_end.max()<z.window_start.min(),'Temporal window overlap')
            if spatial:
                require(not set(q.spatial_block)&set(z.spatial_block),'Spatial block overlap')
                require(not set(q.soil_grid_id)&set(z.soil_grid_id),'Shared soil grid')
                a=q.rain_grid_id.unique(); b=z.rain_grid_id.unique()
                require(not ((abs(a[:,None]//135-b[None,:]//135)<=1)&(abs(a[:,None]%135-b[None,:]%135)<=1)).any(),'Rain grid buffer violation')


def split_folds(d,main,spatial=False):
    eligible=np.flatnonzero(main=='train'); sub=d.iloc[eligible]
    key='spatial_block' if spatial else 'dependence_group'
    splitter=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=SEED)
    for k,(tr,va) in enumerate(splitter.split(sub,sub[TARGET],sub[key]),1):
        roles=np.full(len(d),'excluded',dtype='<U12'); roles[eligible[tr]]='train';roles[eligible[va]]='validation'
        if spatial:
            v=d.loc[roles=='validation']; a=d.rain_grid_id.to_numpy(); b=v.rain_grid_id.unique()
            near=((abs(a[:,None]//135-b[None,:]//135)<=1)&(abs(a[:,None]%135-b[None,:]%135)<=1)).any(axis=1)
            bad=(roles=='train')&(near|d.soil_grid_id.isin(v.soil_grid_id).to_numpy()|d.dependence_group.isin(v.dependence_group).to_numpy())
            exclude_groups(d,roles,bad,'train')
        validate(d,roles,spatial=spatial)
        yield k,roles


def prepare(d,predictors):
    require(len(predictors)==25 and len(set(predictors))==25,'Unexpected predictor schema')
    require(all(c.startswith(('rain_','swvl1_','swvl2_')) for c in predictors),'Unexpected predictor name')
    require(d[UID].is_unique and d[UID].notna().all(),'Duplicate/missing UID')
    require(set(d[TARGET])=={0,1},'Invalid target')
    require(np.isfinite(d[predictors].to_numpy(float)).all(),'Invalid predictors')
    for c in ['day','window_start','window_end']: d[c]=pd.to_datetime(d[c],format='%Y-%m-%d',errors='raise')
    require((d.day.dt.year==d.year).all(),'Year mismatch')
    require(((d.day-d.window_start).dt.days==31).all() and ((d.day-d.window_end).dt.days==2).all(),'Incorrect window')
    require(d.rain_grid_id.between(0,129*135-1).all(),'Invalid rainfall grid')
    require((d.rain_grid_id%1==0).all() and (d.soil_grid_id%1==0).all(),'Invalid grid index')
    d=d.sort_values(['day',UID]).reset_index(drop=True)
    cases=d[d[TARGET]==1].set_index(UID); back=d[d[TARGET]==0]
    require(cases.anchor_unit_id.isna().all() and back.anchor_unit_id.isin(cases.index).all(),'Invalid anchor link')
    for c in ['rain_grid_id','soil_grid_id','year']:
        require(np.array_equal(back[c],cases.loc[back.anchor_unit_id,c]),f'Anchor {c} mismatch')
    delta=(back.day.to_numpy()-cases.loc[back.anchor_unit_id,'day'].to_numpy())/np.timedelta64(1,'D')
    require(((abs(delta)>=32)&(abs(delta)<=90)).all(),'Anchor day mismatch')
    d['matched_anchor']=((d[TARGET]==0)|d[UID].isin(back.anchor_unit_id))
    d['dependence_group']=groups(d,predictors)
    d['spatial_block']=(d.rain_grid_id//135//4).astype(str)+'_'+(d.rain_grid_id%135//4).astype(str)
    return d


def run(root):
    base=root/'data/processed/dynamic'; src=base/'dynamic_research_dataset_v1'; aud=base/'dynamic_weather_audit_v1'
    m=read_manifest(src,'complete.json'); a=read_manifest(aud,'audit_complete.json')
    require(m['status']=='PASS_RESEARCH_DATASET' and a['status']=='PASS_RAINFALL_REPLAY','Input status not passed')
    require(a['dataset_manifest_sha256']==digest(src/'complete.json'),'Rain audit belongs to another dataset')
    require(a['failed_rows']==0 and a['failed_feature_values']==0,'Rain audit failure')
    raw=pd.read_csv(src/'dynamic_research_features.csv'); replay=pd.read_csv(aud/'rainfall_replay_audit.csv')
    require(len(raw)==m['case_grid_days']+m['background_grid_days']==a['rows'],'Count mismatch')
    require(raw[TARGET].sum()==m['case_grid_days'],'Case count mismatch')
    require(replay[UID].is_unique and set(replay[UID])==set(raw[UID]) and replay.rainfall_features_pass.eq(True).all(),'Replay row mismatch')
    require(a['feature_values_checked']==len(raw)*15,'Incomplete replay')
    rr=replay.set_index(UID).loc[raw[UID]]
    require(len(a['predictors'])==15 and set(a['predictors'])=={c for c in m['predictors'] if c.startswith('rain_')},'Rain predictor allowlist mismatch')
    for c in a['predictors']:
        require(np.allclose(raw[c],rr['stored_'+c],atol=1e-8,rtol=1e-12) and np.allclose(rr['stored_'+c],rr['replayed_'+c],atol=a['absolute_tolerance_mm'],rtol=a['relative_tolerance']),'Replay mismatch: '+c)
    d=prepare(raw,m['predictors'])
    main=chronological(d,2023,2024,2025); validate(d,main,chron=True)
    require((main=='test').sum()==(d.year==2025).sum(),'Final test year not intact')
    definitions=[('chronological_holdout',main)]
    for k,roles in split_folds(d,main): definitions.append((f'grouped_cv_{k}',roles))
    for k,roles in split_folds(d,main,spatial=True): definitions.append((f'spatial_cv_{k}',roles))
    # Optional rolling-year validation restricted to the primary training pool.
    for k,(te,ve) in enumerate([(2016,2019),(2019,2022),(2022,2023)],1):
        roles=chronological(d,te,ve); roles[main!='train']='excluded'
        validate(d,roles,chron=True); definitions.append((f'forward_cv_{k}',roles))
    out=base/'dynamic_training_splits_v1'; out.mkdir(parents=True,exist_ok=True)
    # Invalidate previous success manifest before rewriting.
    (out/'split_complete.json').unlink(missing_ok=True)
    metadata=[UID,'day','year','rain_grid_id','soil_grid_id',TARGET,'evidence_class','anchor_unit_id','matched_anchor','dependence_group','spatial_block','window_start','window_end']
    d[metadata].to_csv(out/'weather_group_metadata.csv',index=False)
    assigns=[]; summary=[]
    for name,roles in definitions:
        assigns.append(pd.DataFrame({'evaluation':name,UID:d[UID],'role':roles}))
        for role in ['train','validation','test','excluded']:
            q=d.loc[roles==role]; n=int(q[TARGET].sum())
            summary.append(dict(evaluation=name,role=role,rows=len(q),events=n,backgrounds=len(q)-n,report_backed=int(q.evidence_class.eq('REPORT_QUEUE').sum()),matched_rows=int(q.matched_anchor.sum()),dependence_groups=q.dependence_group.nunique()))
    pd.concat(assigns,ignore_index=True).to_csv(out/'split_assignments.csv',index=False)
    stats=pd.DataFrame(summary); stats.to_csv(out/'split_summary.csv',index=False)
    (out/'predictor_allowlist.json').write_text(json.dumps(m['predictors'],indent=2)+'\n',encoding='utf-8')
    manifest=dict(status='PASS_PROXY_RESEARCH_SPLITS',scope='PROVISIONAL_PROXY_NOT_OPERATIONAL',dataset_manifest_sha256=digest(src/'complete.json'),audit_manifest_sha256=digest(aud/'audit_complete.json'),rows=len(d),dependence_groups=d.dependence_group.nunique(),largest_dependence_group=int(d.groupby('dependence_group').size().max()),spatial_blocks=d.spatial_block.nunique(),seed=SEED,group_definition='overlapping_30d_windows_same_or_adjacent_rain_grid_or_same_soil_grid_plus_anchor_links_and_exact_predictor_duplicates',storm_identity_verified=False,chronological_purge='later partitions prioritized; exclude earlier shared dependence groups and earlier anchor families touching later weather windows',spatial_block_degrees=1,spatial_rain_buffer_cells=1,spatial_cv_training_years='2007-2023 after holdout purge',soil_moisture_replayed=a['soil_moisture_replayed'],approved_training_labels=m['approved_training_labels'],confirmed_absences=m['confirmed_absences'],operational_availability_verified=False,model_trained=False,output_sha256={f:digest(out/f) for f in ['weather_group_metadata.csv','split_assignments.csv','split_summary.csv','predictor_allowlist.json']})
    (out/'split_complete.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(stats[stats.rows>0].to_string(index=False)); print(json.dumps(manifest,indent=2));print('Output:',out)


def self_test():
    rows=[]; features=[f'rain_test_{i}' for i in range(25)]
    for i,(day,rain,soil,y,anchor) in enumerate([('2023-12-20',1000,1,1,None),('2024-01-01',1001,2,1,None),('2024-03-01',1001,2,0,'b'),('2024-06-01',2000,3,1,None),('2024-08-01',2000,3,0,'d')]):
        dt=pd.Timestamp(day); uid='abcde'[i]
        rows.append({UID:uid,'day':day,'year':dt.year,'rain_grid_id':rain,'soil_grid_id':soil,TARGET:y,'anchor_unit_id':anchor,'window_start':str((dt-pd.Timedelta(days=31)).date()),'window_end':str((dt-pd.Timedelta(days=2)).date()),**{f:float(i) for f in features}})
    d=prepare(pd.DataFrame(rows),features)
    assert d.dependence_group.iloc[0]==d.dependence_group.iloc[1]==d.dependence_group.iloc[2]
    assert d.dependence_group.iloc[3]==d.dependence_group.iloc[4]!=d.dependence_group.iloc[0]
    r=chronological(d,2023,2024); assert r[0]=='excluded' and (r[1:]=='validation').all()
    try: check_anchor(d,np.array(['excluded','train','validation','train','train']))
    except ValueError: pass
    else: raise AssertionError('Anchor leakage undetected')
    print('Synthetic overlap, anchor grouping, chronological purge and leakage rejection: PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--self-test',action='store_true');args=p.parse_args()
    if args.self_test: self_test()
    else: run(args.root)
