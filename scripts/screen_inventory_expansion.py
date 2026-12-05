"""Version 2 metadata screening, exact-key enrichment and coordinate-source discovery.
Read-only inputs; all outputs are review evidence, not approved training data.
"""
import argparse
import hashlib
import json
import sqlite3
from pathlib import Path
import pandas as pd

LAND = Path("data/processed/landslides")
AUDIT = LAND / "inventory_expansion_audit_v1"
QUALITY = LAND / "quality_standardization_v1/quality_candidates.csv"
SCREEN = Path("data/processed/dynamic/dynamic_research_dataset_v1/inventory_proxy_screen.csv")
KEY = ["source", "qa_record_id"]
EXTRA = ["original_secondary_id", "source_name", "source_link", "source_import_raw",
         "record_type_raw", "mapping_method_raw", "coordinate_agreement_raw",
         "accuracy_raw", "reported_accuracy_m", "reliability_raw", "type_raw",
         "trigger_raw", "physical_factors_raw", "legacy_trigger_raw"]

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def read(path, **kw):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig", **kw)

def check_keys(frame, name):
    require(frame[KEY].ne("").all().all() and not frame.duplicated(KEY).any(),
            name + ": duplicate or empty source key")

def triage(pool):
    check_keys(pool, "Review pool")
    require(pool.geometry_kind.eq("POINT").all(), "Unexpected geometry")
    require(pool.training_label_approved.str.lower().eq("false").all(), "Unexpected approved label")
    dates = pd.to_datetime(pool.start_date, format="%Y-%m-%d", errors="coerce")
    require(dates.notna().all() and pool.start_date.eq(pool.end_date).all()
            and dates.dt.year.between(2007,2023).all(), "Development date guard failed")
    require(pool.dynamic_usage.eq("NO_EXACT_DYNAMIC_SCREEN_LINK").all(), "Previously screened key in pool")
    r = pool.copy()
    r["review_priority"] = "P6_OTHER_TRIGGER_DEFER"
    r.loc[r.trigger_group.isin(["UNKNOWN","FACTOR_OR_COMPOUND_REVIEW","OTHER_OR_COMPOUND_REVIEW"]),
          "review_priority"] = "P5_UNKNOWN_OR_COMPOUND_TRIGGER"
    r.loc[r.trigger_group.eq("RAINFALL_TEXT_REVIEW"), "review_priority"] = "P4_RAINFALL_TEXT_REVIEW"
    rain = r.trigger_group.eq("RAINFALL_REPORTED")
    slide = r.type_group.eq("LANDSLIDE_OR_SLIDE")
    r.loc[rain, "review_priority"] = "P3_RAINFALL_MOVEMENT_OR_ACCURACY_REVIEW"
    r.loc[rain & slide & r.accuracy_tier.eq("GT_1000M"),
          "review_priority"] = "P2_RAIN_SLIDE_COARSER_LOCATION"
    r.loc[rain & slide & r.accuracy_tier.eq("GT_100_LE_1000M"),
          "review_priority"] = "P1_RAIN_SLIDE_100_TO_1000M"
    r["review_only"] = True
    r["approved_for_training"] = False
    return r

def crosslinks(pool, quality, screen):
    # Check original IDs only within the GLC/COOLR pair of catalogues.
    # A matched ID/date is a possible alias, NOT a confirmed event match.
    check_keys(screen, "Previous dynamic screening")
    check_keys(quality, "Quality")
    require(len(pool.merge(screen[KEY],on=KEY))==0,"Previously screened pool key")
    cols=KEY+["original_id","start_date","end_date"]
    x=quality[cols].merge(screen[KEY+["review_status"]],on=KEY,how="inner",validate="one_to_one")
    require(len(x)==len(screen),"Missing previously screened source keys")
    x=x.rename(columns={"review_status":"review_membership"})
    y=pool[cols].assign(review_membership="NEW_REVIEW_POOL")
    z=pd.concat([x,y],ignore_index=True)
    z=z[z.source.isin(["GLC","COOLR"]) & z.original_id.ne("")]
    g=z[z.source.eq("GLC")].drop(columns="source")
    c=z[z.source.eq("COOLR")].drop(columns="source")
    j=g.merge(c,on="original_id",suffixes=("_glc","_coolr"))
    j=j[j.review_membership_glc.eq("NEW_REVIEW_POOL") | j.review_membership_coolr.eq("NEW_REVIEW_POOL")].copy()
    j["recorded_bounds_equal"]=(j.start_date_glc.eq(j.start_date_coolr) &
                                  j.end_date_glc.eq(j.end_date_coolr) & j.start_date_glc.ne(""))
    j["link_status"]="POSSIBLE_ID_ALIAS_DATE_DISAGREEMENT"
    j.loc[j.recorded_bounds_equal,"link_status"]="POSSIBLE_ID_AND_DATE_ALIAS"
    j["event_identity_verified"]=False
    return j

def discover(root):
    # Header/schema only: no joblib loads, no predictions, no geometry modification.
    rows=[]
    base=root/LAND
    for f in sorted(base.rglob("*")):
        if not f.is_file() or f.suffix.lower() not in {".csv",".gpkg"}: continue
        if any(s.startswith("inventory_expansion_") for s in f.relative_to(base).parts): continue
        try:
            if f.suffix.lower()==".csv":
                layers=[("",list(pd.read_csv(f,nrows=0,encoding="utf-8-sig").columns),False)]
            else:
                with sqlite3.connect(f.resolve().as_uri()+"?mode=ro",uri=True) as db:
                    tables=db.execute("SELECT table_name FROM gpkg_contents WHERE data_type='features'").fetchall()
                    layers=[]
                    for (t,) in tables:
                        cols=[v[1] for v in db.execute('PRAGMA table_info("'+t.replace('"','""')+'")')]
                        layers.append((t,cols,True))
            for layer,cols,geom in layers:
                lower={str(c).lower() for c in cols}
                coords=(bool(lower & {"latitude","lat","latitude_deg","point_lat","latitude_wgs84","lat_wgs84","y"}) and
                        bool(lower & {"longitude","lon","lng","longitude_deg","point_lon","longitude_wgs84","lon_wgs84","x"}))
                if geom or coords or "qa_record_id" in lower:
                    rows.append(dict(path=str(f.relative_to(root)),layer=layer,has_geometry=geom,
                        coordinate_column_pair=coords,has_qa_record_id="qa_record_id" in lower,
                        has_source="source" in lower,has_original_id="original_id" in lower,
                        columns_json=json.dumps(cols),status="SCHEMA_ONLY_NOT_VALIDATED"))
        except Exception as e:
            rows.append(dict(path=str(f.relative_to(root)),layer="",status="SCHEMA_READ_ERROR: "+str(e)))
    return pd.DataFrame(rows,columns=["path","layer","has_geometry","coordinate_column_pair",
        "has_qa_record_id","has_source","has_original_id","columns_json","status"])

def selftest():
    base=dict(source="GLC",qa_record_id="a",original_id="1",geometry_kind="POINT",
        start_date="2011-01-01",end_date="2011-01-01",training_label_approved="False",
        dynamic_usage="NO_EXACT_DYNAMIC_SCREEN_LINK",trigger_group="RAINFALL_REPORTED",
        type_group="LANDSLIDE_OR_SLIDE",accuracy_tier="GT_100_LE_1000M")
    pool=pd.DataFrame([base,dict(base,source="COOLR",qa_record_id="b"),
                       dict(base,qa_record_id="c",original_id="2",accuracy_tier="GT_1000M")])
    quality=pd.concat([pool,pd.DataFrame([dict(base,source="COOLR",qa_record_id="d",original_id="2")])])
    screen=pd.DataFrame([dict(source="COOLR",qa_record_id="d",review_status="INCLUDED_INVENTORY_PROXY")])
    out=triage(pool); links=crosslinks(pool,quality,screen)
    require(out.review_priority.str.startswith("P1").sum()==2 and out.review_priority.str.startswith("P2").sum()==1,"Triage error")
    require(len(links)==2 and links.recorded_bounds_equal.all(),"Alias test failed")
    require(not out.approved_for_training.any() and not links.event_identity_verified.any(),"Review guard failed")
    for bad in [pool.assign(start_date="2025-01-01",end_date="2025-01-01"),pd.concat([pool,pool.iloc[:1]]),pool.assign(training_label_approved="True")]:
        try: triage(bad)
        except ValueError: pass
        else: raise AssertionError("Invalid pool accepted")
    print("Synthetic review tiers, cross-catalogue alias links and protected-date guards: PASS")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path.cwd())
    ap.add_argument("--self-test",action="store_true")
    a=ap.parse_args()
    if a.self_test: selftest(); return
    root=a.root.resolve()
    src=root/AUDIT
    mp=src/"inventory_expansion_complete.json"
    m=json.loads(mp.read_text(encoding="utf-8-sig"))
    require(m["status"]=="PASS_INVENTORY_EXPANSION_AUDIT" and not m["labels_changed"],"Invalid audit")
    for name,h in m["output_sha256"].items():
        require(sha(src/name)==h,"Audit checksum mismatch: "+name)
    require(sha(root/QUALITY)==m["input_sha256"]["quality"],"Quality inventory changed")
    require(sha(root/SCREEN)==m["input_sha256"]["screen"],"Screen changed")
    pool=read(src/"dynamic_expansion_review_pool.csv")
    quality=read(root/QUALITY)
    screen=read(root/SCREEN)
    check_keys(quality,"Quality inventory")
    require(len(quality)==128846 and len(pool)==4149 and len(screen)==1605,"Frozen counts changed")
    require(quality.training_label_approved.str.lower().eq("false").all(),"Unexpected label approval")
    common=[c for c in pool.columns if c in quality.columns and c not in KEY]
    enriched=pool.merge(quality[KEY+common+EXTRA],on=KEY,how="left",validate="one_to_one",
                        suffixes=("","_quality"),indicator=True)
    require(enriched["_merge"].eq("both").all(),"Missing source attributes")
    for c in common:
        require(enriched[c].eq(enriched[c+"_quality"]).all(),"Source field differs: "+c)
    enriched=enriched.drop(columns=["_merge"]+[c+"_quality" for c in common])
    out=triage(enriched)
    links=crosslinks(pool,quality,screen)
    summary=out.groupby(["review_priority","source","accuracy_tier"],dropna=False).size().rename("inventory_records").reset_index()
    print("Audit integrity, source attribute join and review-only guards: PASS",flush=True)
    print(out.review_priority.value_counts().to_string(),flush=True)
    locations=discover(root)
    outputs={"candidate_review_queue.csv":out,"candidate_review_counts.csv":summary,
             "possible_glc_coolr_links.csv":links,"coordinate_source_discovery.csv":locations}
    folder=root/LAND/"inventory_expansion_screening_v1"
    folder.mkdir(parents=True,exist_ok=True)
    for name,frame in outputs.items(): frame.to_csv(folder/name,index=False,encoding="utf-8")
    manifest=dict(status="PASS_METADATA_REVIEW_SCREENING",scope="REVIEW_ONLY_NO_TRAINING_ELIGIBILITY",
        audit_manifest_sha256=sha(mp),quality_sha256=sha(root/QUALITY),screen_sha256=sha(root/SCREEN),
        review_records=len(out),review_priority_counts={k:int(v) for k,v in out.review_priority.value_counts().items()},
        possible_glc_coolr_pairs=len(links),possible_equal_date_pairs=int(links.recorded_bounds_equal.sum()),
        possible_pool_to_previously_screened_pairs=int((links.review_membership_glc.ne("NEW_REVIEW_POOL")|links.review_membership_coolr.ne("NEW_REVIEW_POOL")).sum()),
        coordinate_schema_rows=len(locations),schema_read_errors=int(locations.status.str.startswith("SCHEMA_READ_ERROR").sum()),
        coordinate_assignments_verified=0,event_dates_verified=0,approved_for_training=0,
        labels_changed=False,splits_changed=False,model_fits=0,new_test_predictions=0,
        output_sha256={name:sha(folder/name) for name in outputs})
    (folder/"screening_complete.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(manifest,indent=2)); print("Output:",folder)

if __name__=="__main__":
    main()
