"""Read-only input audit and development-only terrain feature pilot; no model fitting."""
import argparse, hashlib, json, math, re
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from pyproj import Transformer

PIN={'split':'8c5ce5caadae4e46bfd3c6c1bc827a2e3d1a44a55a9207b6478299491284cb8a',
     'selected':'1179e463aa6362269339306e307bc59d4bc0bf3c360ed7922239f61909a076b2'}
DISTRICTS=[('AR','Anjaw'),('HP','Chamba'),('UK','Uttar Kashi')]
RADII=(90,300)
FEATURES=[f'dem_{name}_r{r}m' for r in RADII for name in ('relief','std','tpi')]

def check(ok,msg):
    if not bool(ok): raise ValueError(msg)

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def pick(split,selected):
    check(split.sample_id.is_unique and selected.sample_id.is_unique,'Duplicate sample ID')
    d=selected.merge(split,on='sample_id',how='left',validate='one_to_one',indicator=True)
    check(len(d)==59303 and d._merge.eq('both').all(),'Selected training IDs do not reconcile')
    check(d.split_status.isin(['TRAIN','SENSITIVITY_TRAIN_ELIGIBLE']).all(),'Protected split in training IDs')
    check(d.provisional_target.isin([0,1]).all() and d.provisional_target.sum()==32012,'Unexpected target counts')
    check(d.approved_training_label.eq(False).all(),'Unexpected approved label')
    samples=[]
    for state,district in DISTRICTS:
        q=d.loc[(d.state==state)&(d.district==district)].copy()
        q['order']=q.sample_id.map(lambda x:hashlib.sha256(x.encode()).hexdigest())
        for target in (0,1):
            z=q.loc[q.provisional_target==target].sort_values('order').head(20)
            check(len(z)==20,f'Insufficient pilot records: {state}/{district}')
            samples.append(z)
    return pd.concat(samples,ignore_index=True)

def normalized(s): return re.sub(r'[^a-z0-9]','',s.casefold())

def terrain_path(base,state,district):
    files=[p for p in (base/state).glob('*.tif') if normalized(p.stem)==normalized(district)]
    check(len(files)==1,f'Expected unique buffered DEM for {state}/{district}, got {files}')
    return files[0]

def raster_check(ds,epsg):
    t=ds.transform
    check(ds.count==1 and ds.crs and ds.crs.is_projected and ds.crs.to_epsg()==int(epsg),'Unexpected DEM CRS or band count')
    check(ds.crs.linear_units.lower() in ('metre','meter','metres','meters'),'DEM CRS units are not metres')
    check(t.a>0 and t.e<0 and abs(t.b)<1e-9 and abs(t.d)<1e-9,'DEM is not north-up')
    check(math.isclose(t.a,-t.e,rel_tol=1e-6) and 25<=t.a<=35,'Expected approximately 30 m square pixels')
    check(ds.scales==(1.0,) and ds.offsets==(0.0,),'Unexpected DEM scale or offset')
    return t.a

def extract(ds,x,y):
    row,col=ds.index(x,y)
    cx,cy=ds.xy(row,col)
    result={'raster_row':row,'raster_col':col,'pixel_center_offset_m':math.hypot(x-cx,y-cy),
            'center_elevation_m':None,'status':'COMPLETE'}
    result.update({f:None for f in FEATURES})
    px=ds.transform.a
    # Pixel-centre square neighborhoods, not circular buffers. Actual radius recorded.
    for r in RADII: result[f'actual_halfwidth_r{r}m']=math.floor(r/px+1e-8)*px
    k=max(math.floor(r/px+1e-8) for r in RADII)
    if row-k<0 or col-k<0 or row+k>=ds.height or col+k>=ds.width:
        result['status']='EDGE_OR_OUTSIDE'; return result
    a=ds.read(1,window=Window(col-k,row-k,2*k+1,2*k+1),masked=True).astype('float64')
    if np.ma.getmaskarray(a).any() or not np.isfinite(a.data).all():
        result['status']='NODATA_IN_WINDOW'; return result
    v=a.data; center=float(v[k,k]); result['center_elevation_m']=center
    for r in RADII:
        n=math.floor(r/px+1e-8); w=v[k-n:k+n+1,k-n:k+n+1]
        result[f'dem_relief_r{r}m']=float(w.max()-w.min())
        result[f'dem_std_r{r}m']=float(w.std(ddof=0))
        result[f'dem_tpi_r{r}m']=float(center-w.mean())
    return result

def run(root):
    land=root/'data/processed/landslides'
    sp=land/'static_spatial_split_v1/split_manifest.csv'
    se=land/'static_augmentation_v1/selected_training_ids.csv'
    out=land/'static_v2_multiscale_pilot_v1'
    check(not out.exists(),f'Output exists: {out}; preserve it')
    for p,key in [(sp,'split'),(se,'selected')]: check(sha(p)==PIN[key],f'Changed input: {p}')
    q=pick(pd.read_csv(sp,low_memory=False),pd.read_csv(se))
    base=root/'data/processed/terrain_batch/district_dem_buffered_v2'
    rows=[]; prov=[]
    for (st,di),g in q.groupby(['state','district'],sort=False):
        p=terrain_path(base,st,di); h=sha(p)
        check(g.epsg.nunique()==1,'Inconsistent sample CRS')
        with rasterio.open(p) as ds:
            px=raster_check(ds,g.epsg.iloc[0]); tf=Transformer.from_crs(4326,ds.crs,always_xy=True)
            prov.append({'state':st,'district':di,'path':str(p.relative_to(root)),'sha256':h,'epsg':ds.crs.to_epsg(),'pixel_m':px,'width':ds.width,'height':ds.height,'nodata':ds.nodata,'transform':str(ds.transform)})
            for r in g.itertuples():
                check(np.isfinite([r.longitude,r.latitude]).all() and -180<=r.longitude<=180 and -90<=r.latitude<=90,'Invalid coordinates')
                x,y=tf.transform(r.longitude,r.latitude)
                rows.append({'sample_id':r.sample_id,'state':st,'district':di,**extract(ds,x,y)})
        check(sha(p)==h,f'DEM changed while reading: {p}')
        print(f'{st}/{di}: {len(g)} training samples inspected',flush=True)
    d=pd.DataFrame(rows); check(len(d)==120 and d.sample_id.is_unique,'Unexpected pilot output')
    summary=d.groupby(['state','district','status']).size().rename('rows').reset_index()
    out.mkdir(parents=True,exist_ok=False)
    files={'pilot_terrain_features.csv':d,'pilot_coverage_summary.csv':summary,'pilot_dem_provenance.csv':pd.DataFrame(prov)}
    for n,f in files.items(): f.to_csv(out/n,index=False)
    m={'status':'PASS_STATIC_TERRAIN_PILOT_REVIEW','scope':'DEVELOPMENT_PROXY_FEATURE_QA_ONLY','pilot_rows':len(d),'complete_rows':int(d.status.eq('COMPLETE').sum()),'districts':len(prov),'candidate_features':FEATURES,'nominal_square_halfwidth_m':list(RADII),'no_imputation':True,'input_sha256':PIN,'output_sha256':{n:sha(out/n) for n in files},'validation_or_test_rows_generated':0,'model_fits':0,'labels_changed':False,'splits_changed':False,'dem_acquisition_pre_event_verified':False}
    (out/'pilot_complete.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8')
    print(summary.to_string(index=False)); print(json.dumps(m,indent=2)); print('Output:',out)

def self_test():
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin
    a=np.tile(np.arange(41,dtype='float32'),(41,1))
    with MemoryFile() as mem:
        with mem.open(driver='GTiff',height=41,width=41,count=1,dtype='float32',crs='EPSG:32643',transform=from_origin(0,1230,30,30),nodata=-9999) as ds:
            ds.write(a,1); raster_check(ds,32643)
            x,y=ds.xy(20,20); z=extract(ds,x,y)
            check(z['status']=='COMPLETE' and z['dem_relief_r90m']==6 and z['dem_relief_r300m']==20 and z['dem_tpi_r300m']==0,'Synthetic terrain values wrong')
            check(extract(ds,*ds.xy(1,1))['status']=='EDGE_OR_OUTSIDE','Edge not detected')
            a[19,19]=-9999; ds.write(a,1)
            check(extract(ds,x,y)['status']=='NODATA_IN_WINDOW','NoData not rejected')
    print('Synthetic terrain values, metric CRS, edge and NoData checks: PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path.cwd()); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test: self_test()
    else: run(a.root.resolve())
