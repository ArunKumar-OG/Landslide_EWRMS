"""Windowed susceptibility mapping pilot for the frozen static research model.
No training, threshold changes, or operational alerts. Keep previous scripts.
"""
import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import Window
from rasterio.transform import from_origin
from shapely.geometry import box
from threadpoolctl import threadpool_limits
from audit_footprint_grid_batch import ROOT, FEATURES, paths, load_districts, require

PILOTS = [('UK','Haridwar'), ('AS','West Karbi Anglong'), ('SK','Mangan')]
RAW = [k for k in FEATURES if k not in ('upa','spi')]
MODEL_HASH = '4fba15427016cb8ffbdac5ee0fb178e28dc34025aa2308483f3f5a393085eb61'
STATUS = {0:'OUTSIDE_DISTRICT',1:'MISSING_REQUIRED_FEATURE',2:'EXCLUDED_OR_INVALID_DOMAIN',3:'UNSEEN_CATEGORY',4:'PREDICTED'}
SCORE_NODATA = -9999.0
CLASS_NODATA = 255


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def js(p): return json.loads(p.read_text(encoding='utf-8'))


def verify_package(folder):
    m=js(folder/'complete.json')
    require(m['status']=='PASS' and m['scope']=='STATIC_RESEARCH_EXPORT' and m['model_sha256']==MODEL_HASH and m['threshold']==.35 and m['test_replay_rows']==12351 and m['max_score_error']==0 and m['class_mismatches']==0 and not m['model_refitted'] and not m['threshold_changed'],'Unexpected export marker')
    require({'predict_static.py','model_schema.json','susceptibility_model.joblib','decision_threshold.json','model_metadata.json'}<=set(m['output_sha256']),'Export ledger incomplete')
    for name,digest in m['output_sha256'].items():
        require(Path(name).name==name and sha(folder/name)==digest,'Export checksum mismatch: '+name)
    return m


def runtime(folder):
    helper=folder/'predict_static.py'; ns={'__file__':str(helper),'__name__':'frozen_static_inference'}
    exec(compile(helper.read_text(encoding='utf-8'),str(helper),'exec'),ns)
    model=ns['StaticSusceptibility'](folder)
    require(set(model.raw_features)==set(RAW) and len(model.raw_features)==16 and model.threshold==.35,'Unexpected exported input schema')
    require(set(model.schema['training_categories'])=={'lithology','landcover'},'Missing training category schema')
    return model


def windows(src,block):
    for r in range(0,src.height,block):
        for c in range(0,src.width,block):
            yield Window(c,r,min(block,src.width-c),min(block,src.height-r))


def predict_window(srcs,w,inside,model):
    status=np.zeros(inside.shape,np.uint8); score=np.full(inside.shape,SCORE_NODATA,np.float64); cls=np.full(inside.shape,CLASS_NODATA,np.uint8)
    if not inside.any(): return score,cls,status
    data={}; valid=inside.copy()
    for name,src in srcs.items():
        a=src.read(1,window=w,masked=True); v=np.asarray(a.data,dtype=np.float64)
        good=~np.ma.getmaskarray(a)&np.isfinite(v)
        if src.nodata is not None: good &= v!=src.nodata
        valid &= good; data[name]=v
    status[inside&~valid]=1
    domain=(np.isin(data['lithology'],range(1,14)) & np.isin(data['landcover'],[10,20,30,40,50,60,90,95,100]) & (data['aspect']>=0)&(data['aspect']<360))
    for k in ('slope','hydro_slope'): domain &= (data[k]>=0)&(data[k]<=90)
    for k in ('log_upa','log_spi','distance_upa_5km2','tri','hand'): domain &= data[k]>=0
    domain &= data['distance_upa_5km2']<=10000.01
    status[valid&~domain]=2; eligible=valid&domain
    seen=np.ones(inside.shape,bool)
    for k,cats in model.schema['training_categories'].items(): seen &= np.isin(data[k],cats)
    status[eligible&~seen]=3; eligible &= seen
    if eligible.any():
        frame=pd.DataFrame({k:v[eligible] for k,v in data.items()})
        pred=model.predict(frame)
        require(not pred.unseen_category.any(),'Unexpected unseen category')
        score[eligible]=pred.susceptibility_score.to_numpy(); cls[eligible]=pred.screening_class.to_numpy(); status[eligible]=4
    return score,cls,status


def profile(ref,dtype,nodata):
    return dict(driver='GTiff',height=ref.height,width=ref.width,count=1,crs=ref.crs,transform=ref.transform,dtype=dtype,nodata=nodata,tiled=True,blockxsize=256,blockysize=256,compress='deflate',predictor=3 if dtype=='float64' else 2,BIGTIFF='IF_SAFER')


def map_district(refpath,files,district,out,model,block=256):
    out.mkdir(parents=True,exist_ok=False)
    outputs={'score':out/'susceptibility_score.tif','screening':out/'screening_class.tif','support':out/'support_status.tif'}
    counts=np.zeros(5,np.int64); flagged=0; total_score=0.; lo=np.inf; hi=-np.inf
    with ExitStack() as stack:
        ref=stack.enter_context(rasterio.open(refpath))
        require(ref.crs is not None and ref.crs.is_projected and ref.crs.linear_units.lower() in ('metre','meter','metres','meters') and np.allclose(ref.res,(30,30),rtol=0,atol=1e-7) and ref.transform.b==ref.transform.d==0 and ref.transform.a>0 and ref.transform.e<0,'Invalid reference grid')
        require(district.is_valid and not district.is_empty,'Invalid projected district')
        srcs={k:stack.enter_context(rasterio.open(files[k])) for k in RAW}
        for k,s in srcs.items(): require(s.count==1 and s.shape==ref.shape and s.crs==ref.crs and s.transform.almost_equals(ref.transform,precision=1e-7),'Grid mismatch: '+k)
        dest={k:stack.enter_context(rasterio.open(p,'w',**profile(ref,'float64' if k=='score' else 'uint8',SCORE_NODATA if k=='score' else CLASS_NODATA))) for k,p in outputs.items()}
        for k,d in dest.items(): d.update_tags(model_version='static_v1',threshold='0.35',research_only='true',score_meaning='relative footprint susceptibility; not event probability')
        dest['support'].update_tags(**{f'code_{k}':v for k,v in STATUS.items()})
        dest['screening'].update_tags(code_0='NOT_FLAGGED',code_1='FLAGGED',code_255='NO_PREDICTION')
        for w in windows(ref,block):
            inside=geometry_mask([district],out_shape=(int(w.height),int(w.width)),transform=ref.window_transform(w),invert=True,all_touched=False)
            score,cls,status=predict_window(srcs,w,inside,model)
            for k,a in [('score',score),('screening',cls),('support',status)]: dest[k].write(a,1,window=w)
            counts+=np.bincount(status.ravel(),minlength=5); flagged+=int((cls==1).sum())
            v=score[status==4]
            if len(v): total_score+=float(v.sum()); lo=min(lo,float(v.min())); hi=max(hi,float(v.max()))
        epsg=ref.crs.to_epsg(); rectangle=ref.width*ref.height
    # Independent windowed readback, including score / class / support consistency.
    with ExitStack() as stack:
        ref=stack.enter_context(rasterio.open(refpath)); rs={k:stack.enter_context(rasterio.open(p)) for k,p in outputs.items()}
        for k,s in rs.items(): require(s.crs==ref.crs and s.shape==ref.shape and s.transform==ref.transform and s.nodata==(SCORE_NODATA if k=='score' else CLASS_NODATA),'Output grid/nodata mismatch')
        check=np.zeros(5,np.int64); nflag=0
        for w in windows(ref,block):
            a,c,s=(rs[k].read(1,window=w) for k in ('score','screening','support'))
            require(np.isin(s,list(STATUS)).all(),'Unexpected support code')
            inside=geometry_mask([district],out_shape=s.shape,transform=ref.window_transform(w),invert=True,all_touched=False)
            require(np.array_equal(s!=0,inside),'District mask mismatch')
            ok=s==4
            require((a[~ok]==SCORE_NODATA).all() and (c[~ok]==CLASS_NODATA).all(),'Unsupported cell has prediction')
            require(np.isfinite(a[ok]).all() and ((a[ok]>=0)&(a[ok]<=1)).all() and np.array_equal(c[ok],(a[ok]>=model.threshold).astype(np.uint8)),'Invalid score or screening class')
            check+=np.bincount(s.ravel(),minlength=5); nflag+=int((c==1).sum())
        require(np.array_equal(check,counts) and nflag==flagged and counts.sum()==rectangle,'Raster readback accounting mismatch')
    n=int(counts[4]); interior=int(counts[1:].sum())
    require(interior>0,'District has no interior raster cells')
    return dict(epsg=epsg,rectangle_pixels=int(rectangle),district_pixels=interior,outside_pixels=int(counts[0]),missing_feature_pixels=int(counts[1]),excluded_domain_pixels=int(counts[2]),unseen_category_pixels=int(counts[3]),predicted_pixels=n,flagged_pixels=flagged,not_flagged_pixels=n-flagged,predicted_percent=100*n/interior,flagged_percent_of_predicted=100*flagged/n if n else None,predicted_grid_area_km2=n*.0009,flagged_grid_area_km2=flagged*.0009,score_min=lo if n else None,score_max=hi if n else None,score_mean=total_score/n if n else None,status='PASS' if n else 'NO_SUPPORTED_PIXELS')


def replay(out,model,rows,held):
    # Replay sampled locations for engineering equivalence only, not fresh evaluation.
    rows=rows.reset_index(drop=True); total=len(rows)
    if not total: return dict(sample_rows=0,replayed_rows=0,withheld_rows=0,heldout_replayed=0,max_score_error=0.)
    with ExitStack() as stack:
        rs={k:stack.enter_context(rasterio.open(out/p)) for k,p in [('score','susceptibility_score.tif'),('screening','screening_class.tif'),('support','support_status.tif')]}
        r=rows.row.to_numpy(int); c=rows.col.to_numpy(int); ref=rs['score']
        require(((r>=0)&(r<ref.height)&(c>=0)&(c<ref.width)).all() and rows.epsg.eq(ref.crs.to_epsg()).all(),'Replay grid mismatch')
        x=ref.transform.c+(c+.5)*ref.transform.a; y=ref.transform.f+(r+.5)*ref.transform.e
        require(np.allclose(x,rows.x,atol=1e-5,rtol=0) and np.allclose(y,rows.y,atol=1e-5,rtol=0),'Replay centre mismatch')
        pts=list(zip(x,y)); status=np.array([a[0] for a in rs['support'].sample(pts)])
        scores=np.array([a[0] for a in rs['score'].sample(pts)]); classes=np.array([a[0] for a in rs['screening'].sample(pts)])
    allowed=rows.lithology.isin(range(1,14)).to_numpy(); seen=np.ones(total,bool)
    for k,cats in model.schema['training_categories'].items(): seen &= rows[k].isin(cats).to_numpy()
    expected=np.where(~allowed,2,np.where(~seen,3,4))
    require(np.array_equal(status,expected),'Sample replay support mismatch')
    ok=status==4; err=0.; nh=0
    if ok.any():
        actual=model.predict(rows.loc[ok,RAW]); err=float(np.max(np.abs(actual.susceptibility_score.to_numpy()-scores[ok])))
        require(err<=1e-12 and np.array_equal(actual.screening_class,classes[ok]),'Sample replay prediction mismatch')
        j=pd.DataFrame(dict(sample_id=rows.loc[ok,'sample_id'].to_numpy(),map_score=scores[ok],map_class=classes[ok])).merge(held[['sample_id','score','screening_class']],on='sample_id',validate='one_to_one')
        nh=len(j); require(np.allclose(j.map_score,j.score,rtol=0,atol=1e-12) and j.map_class.eq(j.screening_class).all(),'Held-out map replay mismatch')
    return dict(sample_rows=total,replayed_rows=int(ok.sum()),withheld_rows=int((~ok).sum()),heldout_replayed=nh,max_score_error=err)


def run(root,jobs,block):
    folder=root/'models/static'; m=verify_package(folder); model=runtime(folder)
    base=root/'data/processed/landslides'; extraction=base/'static_feature_extraction_batch_v1'; held_dir=base/'static_heldout_test_v1'
    em=js(held_dir/'complete.json'); require(em['status']=='PASS' and em['test_rows']==12351,'Missing held-out evaluation')
    for name in ['baseline_features.csv','overlap25_features.csv']:
        require(sha(extraction/name)==em['input_sha256'][str((extraction/name).relative_to(root))],'Sample fingerprint mismatch')
    require(sha(held_dir/'test_predictions.csv')==em['output_sha256']['test_predictions.csv'],'Held-out predictions fingerprint mismatch')
    raw=pd.concat([pd.read_csv(extraction/name,float_precision='round_trip') for name in ('baseline_features.csv','overlap25_features.csv')],ignore_index=True)
    held=pd.read_csv(held_dir/'test_predictions.csv',float_precision='round_trip'); require(len(raw)==89901 and raw.sample_id.is_unique and len(held)==12351 and held.sample_id.is_unique,'Sample count mismatch')
    trainpath=base/'static_augmentation_v1'/'selected_training_ids.csv'
    require(sha(trainpath)==em['input_sha256'][str(trainpath.relative_to(root))],'Training ID fingerprint mismatch')
    trainids=pd.read_csv(trainpath); require(len(trainids)==59303 and trainids.sample_id.is_unique and set(trainids.sample_id)<=set(raw.sample_id),'Training ID accounting mismatch')
    train=raw[raw.sample_id.isin(trainids.sample_id)]
    ds=load_districts(root); out=root/'data/processed/susceptibility/static_mapping_pilot_v1'; stage=out.with_name(out.name+'.staging')
    require(not out.exists() and not stage.exists(),'Output or staging exists; preserve previous outputs'); stage.mkdir(parents=True)
    reports=[]; input_hashes={}
    with threadpool_limits(limits=jobs):
        for i,(s,d) in enumerate(PILOTS,1):
            ref,files=paths(root,s,d); g=ds[(ds.state==s)&(ds.district==d)]; require(len(g)==1,'District mismatch')
            with rasterio.open(ref) as r: geom=g.to_crs(r.crs).geometry.iloc[0]
            dst=stage/s/d.replace(' ','_'); print(f'[{i}/{len(PILOTS)}] {s}/{d} mapping...',flush=True)
            inputs=[ref]+[files[k] for k in RAW]; fingerprints={str(p.relative_to(root)):sha(p) for p in inputs}; input_hashes.update(fingerprints)
            report=map_district(ref,files,geom,dst,model,block)
            report.update(replay(dst,model,raw[(raw.state==s)&(raw.district==d)],held))
            require(all(sha(root/k)==v for k,v in fingerprints.items()),'Raster changed during mapping')
            report=dict(state=s,district=d,training_samples=int(((train.state==s)&(train.district==d)).sum()),state_training_samples=int((train.state==s).sum()),**report); reports.append(report); print(json.dumps(report,allow_nan=False),flush=True)
    pd.DataFrame(reports).to_csv(stage/'district_mapping_summary.csv',index=False)
    chk=pd.read_csv(stage/'district_mapping_summary.csv'); require(len(chk)==len(PILOTS) and chk.predicted_pixels.sum()==sum(r['predicted_pixels'] for r in reports),'Summary readback mismatch')
    require(verify_package(folder)==m,'Export changed during mapping')
    record=dict(status='PASS',scope='PILOT_ONLY',districts=len(PILOTS),model_sha256=m['model_sha256'],threshold=.35,raw_features=len(RAW),support_codes=STATUS,unseen_categories_withheld=True,model_refitted=False,threshold_changed=False,predicted_pixels=sum(r['predicted_pixels'] for r in reports),district_pixels=sum(r['district_pixels'] for r in reports),sample_rows_replayed=sum(r['replayed_rows'] for r in reports),heldout_rows_replayed=sum(r['heldout_replayed'] for r in reports),max_score_error=max(r['max_score_error'] for r in reports),input_raster_sha256=input_hashes,output_sha256={p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file()})
    (stage/'complete.json').write_text(json.dumps(record,indent=2,allow_nan=False),encoding='utf-8'); stage.rename(out)
    print(json.dumps({k:v for k,v in record.items() if k not in ('input_raster_sha256','output_sha256')},indent=2)); print('Output:',out,'| Research susceptibility only; model unchanged.')


def self_test():
    import joblib
    import train_static_baseline_models as b
    from train_static_gradient_boosting import build
    from export_static_susceptibility_model import make_package
    rng=np.random.default_rng(42); f=pd.DataFrame({k:rng.uniform(1,10,160) for k in FEATURES}); f['aspect']=rng.uniform(0,360,160); f['lithology']=rng.integers(1,4,160); f['landcover']=10*rng.integers(1,4,160)
    with TemporaryDirectory() as tmp,threadpool_limits(limits=1):
        p=Path(tmp); pkg=p/'package'; pkg.mkdir(); model=build('B','HGB_MEDIUM',True).fit(b.design(f.iloc[:120],'B'),(f.slope.iloc[:120]>5).astype(int)); source=p/'source.joblib'; joblib.dump(model,source)
        original=dict(experiment='B',algorithm='T3_LARGE_REGULARIZED',design_columns=b.CONFIGS['B'],categorical_columns=b.CAT)
        make_package(pkg,source,original,f.iloc[120:],model.predict_proba(b.design(f.iloc[120:],'B'))[:,1]); rt=runtime(pkg)
        tr=from_origin(500000,3000000,30,30); opts=dict(driver='GTiff',width=6,height=5,count=1,crs='EPSG:32643',transform=tr,dtype='float64',nodata=-9999.)
        files={}; g=f.iloc[:30].reset_index(drop=True).copy(); g.loc[0,'slope']=-9999; g.loc[1,'lithology']=14; g.loc[2,'landcover']=80; g.loc[3,'lithology']=13; g.loc[4,'aspect']=360
        for k in RAW:
            files[k]=p/(k+'.tif')
            with rasterio.open(files[k],'w',**opts) as s:s.write(g[k].to_numpy().reshape(5,6),1)
        district=box(500000,2999850,500150,3000000); out=p/'map'; report=map_district(files['elevation'],files,district,out,rt,block=3)
        require(report['district_pixels']==25 and report['outside_pixels']==5 and report['missing_feature_pixels']==1 and report['excluded_domain_pixels']==3 and report['unseen_category_pixels']==1 and report['predicted_pixels']==20,'Synthetic support counts mismatch')
        g['row']=np.arange(30)//6; g['col']=np.arange(30)%6; g['epsg']=32643; g['x']=500000+(g.col+.5)*30; g['y']=3000000-(g.row+.5)*30; g['sample_id']=g.index.astype(str)
        rows=g[(g.row>0)&(g.col<5)].copy(); pred=rt.predict(rows[RAW]); held=pd.DataFrame(dict(sample_id=rows.sample_id,score=pred.susceptibility_score,screening_class=pred.screening_class))
        rr=replay(out,rt,rows,held); require(rr['replayed_rows']==rr['heldout_replayed']==20 and rr['max_score_error']<=1e-12,'Synthetic replay failed')
        with rasterio.open(files['tri'],'r+') as s: s.transform=from_origin(500001,3000000,30,30)
        try: map_district(files['elevation'],files,district,p/'bad',rt,block=3)
        except ValueError: pass
        else: raise AssertionError('Shifted raster accepted')
    print('Synthetic exported inference, raster windows, missing/domain/unseen masks, district clipping, score/class readback, sample replay and shifted grid rejection: PASS')


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=ROOT); ap.add_argument('--jobs',type=int,default=4); ap.add_argument('--block',type=int,default=256); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    if a.self_test: self_test(); return
    require(a.jobs>=1 and 32<=a.block<=512,'Invalid jobs or block size'); run(a.root.resolve(),a.jobs,a.block)

if __name__=='__main__':main()
