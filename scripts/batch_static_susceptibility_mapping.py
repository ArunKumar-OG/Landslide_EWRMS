"""Resumable 137-district mapping using the frozen, validated static v1 model.
Requires pilot_static_susceptibility_mapping.py and its original dependencies.
No refitting, threshold changes, or new test evaluation. Completed districts are
checksum-verified on resume; uncommitted work is quarantined, never overwritten.
"""
import argparse
import json
import shutil
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from threadpoolctl import threadpool_limits
import pilot_static_susceptibility_mapping as p

ROOT = p.ROOT
NAMES = ('susceptibility_score.tif','screening_class.tif','support_status.tif')
COUNT = ('rectangle_pixels','district_pixels','outside_pixels','missing_feature_pixels',
         'excluded_domain_pixels','unseen_category_pixels','predicted_pixels','flagged_pixels',
         'not_flagged_pixels','sample_rows','replayed_rows','withheld_rows','heldout_replayed')
require = p.require


def write_json(path, obj):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)


def sha_files(folder, names):
    return {n:p.sha(folder/n) for n in names}


def validate_counts(r):
    require(all(int(r[k])==r[k] and r[k]>=0 for k in COUNT),'Invalid counts')
    require(r['district_pixels']>0 and r['rectangle_pixels']==r['district_pixels']+r['outside_pixels'],'District pixel accounting')
    require(r['district_pixels']==sum(r[k] for k in ('missing_feature_pixels','excluded_domain_pixels','unseen_category_pixels','predicted_pixels')),'Support accounting')
    require(r['predicted_pixels']==r['flagged_pixels']+r['not_flagged_pixels'],'Prediction accounting')
    require(r['sample_rows']==r['replayed_rows']+r['withheld_rows'] and r['heldout_replayed']<=r['replayed_rows'] and 0<=r['max_score_error']<=1e-12,'Replay accounting')
    require(r['status']==('PASS' if r['predicted_pixels'] else 'NO_SUPPORTED_PIXELS'),'Unexpected mapping status')


def raster_audit(dst, refpath, geom, report, block):
    """Independent readback of reused pilot maps against the current district geometry."""
    counts=np.zeros(5,dtype=np.int64); flagged=0; total=0.; lo=np.inf; hi=-np.inf
    with ExitStack() as st:
        ref=st.enter_context(rasterio.open(refpath))
        a,c,s=[st.enter_context(rasterio.open(dst/n)) for n in NAMES]
        for ds,dt,nd in zip((a,c,s),('float64','uint8','uint8'),(-9999.,255,255)):
            require(ds.count==1 and ds.shape==ref.shape and ds.crs==ref.crs and ds.transform==ref.transform and ds.dtypes[0]==dt and ds.nodata==nd,'Reused map grid/dtype mismatch')
        for w in p.windows(ref,block):
            av,cv,sv=(ds.read(1,window=w) for ds in (a,c,s))
            inside=geometry_mask([geom],out_shape=sv.shape,transform=ref.window_transform(w),invert=True,all_touched=False)
            require(np.isin(sv,list(p.STATUS)).all() and np.array_equal(sv!=0,inside),'Reused map support mask mismatch')
            ok=sv==4; v=av[ok]
            require((av[~ok]==-9999).all() and (cv[~ok]==255).all(),'Unsupported pixel has prediction')
            require(np.isfinite(v).all() and ((v>=0)&(v<=1)).all() and np.array_equal(cv[ok],(v>=.35).astype(np.uint8)),'Reused score/class mismatch')
            counts+=np.bincount(sv.ravel(),minlength=5); flagged+=int((cv==1).sum())
            if len(v): total+=float(v.sum()); lo=min(lo,float(v.min())); hi=max(hi,float(v.max()))
    expected=[report[k] for k in ('outside_pixels','missing_feature_pixels','excluded_domain_pixels','unseen_category_pixels','predicted_pixels')]
    require(np.array_equal(counts,expected) and flagged==report['flagged_pixels'],'Reused pixel counts mismatch')
    if counts[4]:
        require(np.allclose([lo,hi,total/counts[4]],[report[k] for k in ('score_min','score_max','score_mean')],rtol=0,atol=1e-12),'Reused score statistics mismatch')


def checkpoint(dst, context, inputs, report):
    validate_counts(report)
    rec=dict(context=context,inputs=inputs,report=report,outputs=sha_files(dst,NAMES))
    write_json(dst/'district_complete.json',rec)
    return rec


def verify_checkpoint(dst, context, inputs):
    r=p.js(dst/'district_complete.json')
    require(r['context']==context and r['inputs']==inputs,'Completed district inputs changed: '+str(dst))
    require(r['outputs']==sha_files(dst,NAMES),'Completed district output checksum mismatch: '+str(dst))
    validate_counts(r['report']); return r['report']


def read_samples(path):
    # pandas 4 uses round-trip precision by default; older pandas needs explicit option.
    opts=dict(dtype={k:'string' for k in ('sample_id','source','qa_record_id','background_id')},low_memory=False)
    if int(pd.__version__.split('.')[0])<4: opts['float_precision']='round_trip'
    return pd.read_csv(path,**opts)


def lookup_hash(ledger, rel):
    matches=[v for k,v in ledger.items() if k.replace('\\','/')==rel.as_posix()]
    require(len(matches)==1,'Missing/ambiguous input fingerprint: '+str(rel))
    return matches[0]


def aggregate(df):
    rows=[]
    for s,g in df.groupby('state',sort=True):
        r=dict(state=s,districts=len(g),districts_predicted=int(g.predicted_pixels.gt(0).sum()),districts_without_training=int(g.training_samples.eq(0).sum()),training_samples=int(g.training_samples.sum()))
        r.update({k:int(g[k].sum()) for k in COUNT})
        r['predicted_percent']=100*r['predicted_pixels']/r['district_pixels']
        r['flagged_percent_of_predicted']=100*r['flagged_pixels']/r['predicted_pixels'] if r['predicted_pixels'] else None
        r['predicted_grid_area_km2']=r['predicted_pixels']*.0009; r['flagged_grid_area_km2']=r['flagged_pixels']*.0009
        rows.append(r)
    return pd.DataFrame(rows)


def run(root,jobs,block):
    folder=root/'models/static'; m=p.verify_package(folder); model=p.runtime(folder)
    base=root/'data/processed/landslides'; ext=base/'static_feature_extraction_batch_v1'; held_dir=base/'static_heldout_test_v1'
    em=p.js(held_dir/'complete.json'); require(em['status']=='PASS' and em['scope']=='FROZEN_HELDOUT_EVALUATION' and em['test_rows']==12351 and em['threshold']==.35,'Missing frozen evaluation')
    trainpath=base/'static_augmentation_v1/selected_training_ids.csv'; inputs=[ext/'baseline_features.csv',ext/'overlap25_features.csv',trainpath]
    for f in inputs: require(p.sha(f)==lookup_hash(em['input_sha256'],f.relative_to(root)),'Frozen input changed: '+str(f))
    hp=held_dir/'test_predictions.csv'; require(p.sha(hp)==em['output_sha256'][hp.name],'Held-out replay fingerprint mismatch')
    raw=pd.concat([read_samples(f) for f in inputs[:2]],ignore_index=True); held=read_samples(hp); ids=pd.read_csv(trainpath,dtype={'sample_id':'string'})
    require(len(raw)==89901 and raw.sample_id.is_unique and raw.sample_id.notna().all() and len(held)==12351 and held.sample_id.is_unique and len(ids)==59303 and ids.sample_id.is_unique,'Sample count mismatch')
    require(set(ids.sample_id)<=set(raw.sample_id) and set(held.sample_id)<=set(raw.sample_id) and not set(ids.sample_id)&set(held.sample_id),'Sample membership mismatch')
    train=raw[raw.sample_id.isin(ids.sample_id)]; ds=p.load_districts(root)
    keys=sorted(ds[['state','district']].itertuples(index=False,name=None)); require(len(keys)==137 and len(set(keys))==137,'District count mismatch')
    require(set(raw[['state','district']].itertuples(index=False,name=None))<=set(keys),'Sample district not found')
    parent=root/'data/processed/susceptibility'; pilot=parent/'static_mapping_pilot_v1'; pm=p.js(pilot/'complete.json')
    require(pm['status']=='PASS' and pm['scope']=='PILOT_ONLY' and pm['model_sha256']==p.MODEL_HASH and pm['threshold']==.35 and pm['districts']==3,'Pilot marker mismatch')
    for k,v in pm['output_sha256'].items(): require(p.sha(pilot/k)==v,'Pilot output changed: '+k)
    pdf=pd.read_csv(pilot/'district_mapping_summary.csv'); require(len(pdf)==3 and set(pdf[['state','district']].itertuples(index=False,name=None))==set(p.PILOTS),'Pilot districts mismatch')
    global_files=inputs+[hp,held_dir/'complete.json',folder/'complete.json',pilot/'complete.json',root/'data/processed/boundary/ihr_districts.gpkg']
    context=dict(model_sha256=p.MODEL_HASH,threshold=.35,block=block,inputs={f.relative_to(root).as_posix():p.sha(f) for f in global_files},pilot_script_sha256=p.sha(Path(p.__file__)),batch_script_sha256=p.sha(Path(__file__)))
    out=parent/'static_mapping_batch_v1'; stage=out.with_name(out.name+'.staging'); work=out.with_name(out.name+'.working')
    require(not out.exists(),'Final output already exists; no overwrite')
    if stage.exists(): require(p.js(stage/'run_context.json')==context,'Cannot resume: run context changed')
    else: stage.mkdir(parents=True); write_json(stage/'run_context.json',context)
    if work.exists():
        quarantine=out.with_name(out.name+'.interrupted-'+uuid4().hex[:10]); work.rename(quarantine); print('Preserved interrupted district work:',quarantine,flush=True)
    # Conservative estimate from remaining rectangular grids, uncompressed 8+1+1 bytes per cell.
    remaining=0
    for s,d in keys:
        dst=stage/s/d.replace(' ','_'); ref,files=p.paths(root,s,d)
        require(ref.is_file() and all(files[k].is_file() for k in p.RAW),'Missing input raster: '+s+'/'+d)
        if not dst.exists():
            with rasterio.open(ref) as r: remaining+=r.width*r.height*10
    free=shutil.disk_usage(parent).free; need=int(remaining*1.15)+1024**3
    require(free>=need,f'Conservative free-space check: need {need/1024**3:.2f} GiB, have {free/1024**3:.2f} GiB')
    print(f'Preflight PASS | free {free/1024**3:.2f} GiB | remaining uncompressed raster estimate {remaining/1024**3:.2f} GiB',flush=True)
    reports=[]
    with threadpool_limits(limits=jobs):
        for i,(s,d) in enumerate(keys,1):
            ref,files=p.paths(root,s,d); dst=stage/s/d.replace(' ','_')
            fingerprints={f.relative_to(root).as_posix():p.sha(f) for f in [ref]+[files[k] for k in p.RAW]}
            if dst.exists():
                report=verify_checkpoint(dst,context,fingerprints); action='RESUMED_VERIFIED'
            else:
                g=ds[(ds.state==s)&(ds.district==d)]
                with rasterio.open(ref) as r: geom=g.to_crs(r.crs).geometry.iloc[0]
                print(f'[{i}/137] {s}/{d} processing...',flush=True)
                if (s,d) in p.PILOTS:
                    for k,v in fingerprints.items(): require(lookup_hash(pm['input_raster_sha256'],Path(k))==v,'Pilot input raster changed: '+k)
                    src=pilot/s/d.replace(' ','_'); work.mkdir()
                    for n in NAMES: shutil.copy2(src/n,work/n); require(p.sha(work/n)==p.sha(src/n),'Pilot copy mismatch')
                    z=pdf[(pdf.state==s)&(pdf.district==d)].iloc[0].to_dict(); report={k:(v.item() if isinstance(v,np.generic) else v) for k,v in z.items()}
                    raster_audit(work,ref,geom,report,block); action='PILOT_REUSED_VERIFIED'
                else:
                    report=p.map_district(ref,files,geom,work,model,block); action='NEW_MAPPING'
                replay=p.replay(work,model,raw[(raw.state==s)&(raw.district==d)],held)
                if action.startswith('PILOT'):
                    require(all(report[k]==v for k,v in replay.items()),'Pilot replay changed')
                report.update(replay); report.update(state=s,district=d,training_samples=int(((train.state==s)&(train.district==d)).sum()),state_training_samples=int(train.state.eq(s).sum()))
                report['geographic_support']='NO_STATE_TRAINING' if report['state_training_samples']==0 else ('NO_DISTRICT_TRAINING' if report['training_samples']==0 else 'DISTRICT_TRAINING_PRESENT')
                report['mapping_origin']=action
                require(all(p.sha(root/k)==v for k,v in fingerprints.items()),'Raster changed during district mapping')
                checkpoint(work,context,fingerprints,report); dst.parent.mkdir(parents=True,exist_ok=True); work.rename(dst)
            require((report['state'],report['district'])==(s,d),'Checkpoint district mismatch')
            reports.append(report); print(f'[{i}/137] {s}/{d} | {action} | predicted {report["predicted_pixels"]:,} | flagged {report["flagged_pixels"]:,} | {report["status"]}',flush=True)
    df=pd.DataFrame(reports); require(len(df)==137 and not df.duplicated(['state','district']).any() and df.sample_rows.sum()==89901 and df.training_samples.sum()==59303,'Regional accounting mismatch')
    require(df.mapping_origin.eq('PILOT_REUSED_VERIFIED').sum()==3,'Pilot reuse accounting mismatch')
    state=aggregate(df); require(all(state[k].sum()==df[k].sum() for k in COUNT),'State totals mismatch')
    df.to_csv(stage/'district_mapping_summary.csv',index=False); state.to_csv(stage/'state_mapping_summary.csv',index=False)
    for name,expected in [('district_mapping_summary.csv',df),('state_mapping_summary.csv',state)]:
        chk=pd.read_csv(stage/name); require(len(chk)==len(expected) and all(chk[k].sum()==expected[k].sum() for k in COUNT),'CSV readback mismatch')
    require(p.verify_package(folder)==m and all(p.sha(root/k)==v for k,v in context['inputs'].items()),'Global inputs changed')
    totals={k:int(df[k].sum()) for k in COUNT}; result=dict(status='PASS',scope='ALL_DISTRICTS',districts=137,model_sha256=p.MODEL_HASH,threshold=.35,raw_features=len(p.RAW),support_codes=p.STATUS,unseen_categories_withheld=True,model_refitted=False,threshold_changed=False,pilot_crosschecks=3,districts_with_predictions=int(df.predicted_pixels.gt(0).sum()),districts_no_training=int(df.training_samples.eq(0).sum()),districts_no_state_training=int(df.state_training_samples.eq(0).sum()),**totals,predicted_percent=100*totals['predicted_pixels']/totals['district_pixels'],flagged_percent_of_predicted=100*totals['flagged_pixels']/totals['predicted_pixels'] if totals['predicted_pixels'] else None,max_score_error=float(df.max_score_error.max()),heldout_rows_withheld=12351-totals['heldout_replayed'],output_sha256=sha_files(stage,['district_mapping_summary.csv','state_mapping_summary.csv','run_context.json']))
    write_json(stage/'complete.json',result); stage.rename(out); print(json.dumps(result,indent=2)); print('Output:',out,'| Research susceptibility only; frozen model unchanged.')


def self_test():
    p.self_test()
    with TemporaryDirectory() as tmp:
        d=Path(tmp); report={k:0 for k in COUNT}; report.update(rectangle_pixels=10,district_pixels=8,outside_pixels=2,missing_feature_pixels=1,excluded_domain_pixels=1,unseen_category_pixels=1,predicted_pixels=5,flagged_pixels=2,not_flagged_pixels=3,status='PASS',max_score_error=0.,state='UK',district='test',training_samples=2)
        for n in NAMES: (d/n).write_bytes(b'test')
        context={'test':1}; inputs={'raster':'abc'}; checkpoint(d,context,inputs,report); require(verify_checkpoint(d,context,inputs)==report,'Checkpoint replay')
        (d/NAMES[0]).write_bytes(b'corrupt')
        try: verify_checkpoint(d,context,inputs)
        except ValueError: pass
        else: raise AssertionError('Corrupted checkpoint accepted')
        s=aggregate(pd.DataFrame([report])); require(s.predicted_pixels.iloc[0]==5 and s.flagged_pixels.iloc[0]==2,'State aggregation failed')
    # Exercise the pilot-reuse readback on a real, tiny raster triplet.
    from rasterio.transform import from_origin
    with TemporaryDirectory() as tmp:
        d=Path(tmp); tr=from_origin(500000,3000000,30,30)
        support=np.array([[4,4,1],[2,3,0]],dtype=np.uint8)
        # Use a rectangular district, with the bottom right corner clipped out.
        from shapely.geometry import Polygon
        geom=Polygon([(500000,3000000),(500090,3000000),(500090,2999970),(500060,2999970),(500060,2999940),(500000,2999940)])
        score=np.array([[.2,.7,-9999],[-9999,-9999,-9999]],dtype=np.float64)
        cls=np.array([[0,1,255],[255,255,255]],dtype=np.uint8)
        for n,a,nd in zip(NAMES,(score,cls,support),(-9999,255,255)):
            with rasterio.open(d/n,'w',driver='GTiff',height=2,width=3,count=1,dtype=a.dtype,crs='EPSG:32643',transform=tr,nodata=nd) as dst: dst.write(a,1)
        r=dict(outside_pixels=1,missing_feature_pixels=1,excluded_domain_pixels=1,unseen_category_pixels=1,predicted_pixels=2,flagged_pixels=1,score_min=.2,score_max=.7,score_mean=.45)
        raster_audit(d,d/NAMES[0],geom,r,2)
        try: raster_audit(d,d/NAMES[0],geom,dict(r,flagged_pixels=2),2)
        except ValueError: pass
        else: raise AssertionError('Incorrect pilot counts accepted')
    print('Synthetic checkpoint resume, corruption rejection, reused-map readback and state accounting: PASS')


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=ROOT); ap.add_argument('--jobs',type=int,default=4); ap.add_argument('--block',type=int,default=256); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    if a.self_test: self_test(); return
    require(a.jobs>=1 and 32<=a.block<=512,'Invalid jobs or block'); run(a.root.resolve(),a.jobs,a.block)

if __name__=='__main__': main()
