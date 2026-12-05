"""Resolve batch-01 district discovery without altering any existing data.
Run from Landslide_ML root. Review only: no training or label approval.
"""
import argparse, hashlib, json
from pathlib import Path
import pandas as pd
import geopandas as gp
from shapely.geometry import Point, box

AUD = Path("data/processed/landslides/gsi_batch_01_spatial_audit_v1")
OUT = Path("data/processed/landslides/gsi_batch_01_district_review_v1")
MANIFEST_HASH = "fa495462d5a212a5056efebf91a7f9ffeb50f4e7c6e2952db155e4e94e109f4f"
BOUNDARIES = {
    "study_area": Path("data/processed/boundary/ihr_districts.gpkg"),
    "raw_districts": Path("data/raw/district_nwic.GeoJSON"),
}

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def require(ok, message):
    if not ok:
        raise ValueError(message)

def overlay(q, g, name):
    require(g.crs is not None, f"{name}: no CRS")
    g = g.to_crs(4326)
    valid = (g.geometry.notna() & ~g.geometry.is_empty &
             g.geometry.is_valid & g.geom_type.isin(["Polygon", "MultiPolygon"]))
    v = g.loc[valid].copy()
    require(len(v) > 0, f"{name}: no valid polygons")
    district_alias = ("district", "district_name", "dist_name", "distname",
                      "dtname", "dt_name", "name_2", "district_n", "dist_name_",
                      "dt_nm", "dist_nm", "d_name", "districtname")
    state_alias = ("state", "state_name", "stname", "st_name", "name_1",
                   "state_ut", "st_nm", "state_name_", "statename")
    fields = {str(k).lower(): k for k in v.columns}
    district = next((fields[k] for k in district_alias if k in fields), None)
    state = next((fields[k] for k in state_alias if k in fields), None)
    rows = []
    for a in q.itertuples(index=False):
        matches = v[v.geometry.covers(Point(a.longitude, a.latitude))]
        attrs = matches.drop(columns=v.geometry.name).to_dict("records")
        rows.append({
            "candidate_id": a.candidate_id, "boundary": name,
            "match_count": len(matches),
            "status": ("SINGLE_POLYGON" if len(matches)==1 else
                       "NO_POLYGON" if len(matches)==0 else "MULTIPLE_POLYGONS"),
            "district": ";".join(matches[district].astype(str)) if district else "",
            "state": ";".join(matches[state].astype(str)) if state else "",
            "district_field": district or "", "state_field": state or "",
            "matching_attributes_json": json.dumps(attrs, default=str, ensure_ascii=False),
            "approved_for_training": False,
        })
    log = {"boundary": name, "total_rows": len(g), "valid_polygons": len(v),
           "excluded_invalid_or_nonpolygon": int((~valid).sum()),
           "columns": json.dumps(list(g.columns)), "district_field": district or "",
           "state_field": state or ""}
    return pd.DataFrame(rows), log

def selftest():
    q = pd.DataFrame({"candidate_id":["inside","outside","boundary"],
                      "longitude":[1,5,2],"latitude":[1,5,1]})
    g = gp.GeoDataFrame({"district":["A","B"],"state":["S","S"]},
                        geometry=[box(0,0,2,2),box(2,0,4,2)],crs=4326)
    result,log=overlay(q,g,"synthetic")
    require(result.match_count.tolist()==[1,0,2],"Overlay mismatch")
    require(result.district.tolist()==["A","","A;B"],"Attribute mismatch")
    require(not result.approved_for_training.any(),"Approval guard")
    print("Synthetic district inside/outside/shared-boundary checks: PASS")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=".")
    ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--study-layer")
    args=ap.parse_args()
    if args.self_test:
        selftest();return
    root=Path(args.root).resolve()
    src=root/AUD; out=root/OUT
    require(not out.exists(),f"Preserve existing output: {out}")
    manifest=src/"spatial_audit_complete.json"
    require(sha(manifest)==MANIFEST_HASH,"Spatial audit manifest checksum mismatch")
    m=json.loads(manifest.read_text(encoding="utf-8-sig"))
    require(m["status"]=="PASS_SPATIAL_REVIEW_AUDIT" and
            m["approved_for_training"]==0,"Unexpected audit status")
    for name,h in m["output_sha256"].items():
        require(sha(src/name)==h,f"Audit checksum mismatch: {name}")
    q=pd.read_csv(src/"candidate_spatial_review.csv")
    require(len(q)==38 and q.candidate_id.is_unique and
            q.nominal_weather_unit.nunique()==7 and
            q.approved_for_training.astype(str).str.lower().eq("false").all(),
            "Unexpected candidate set")
    require(pd.to_datetime(q.recorded_date,format="%Y-%m-%d").dt.year.between(2007,2023).all(),
            "Protected years found")
    tables=[];logs=[]
    for name,rel in BOUNDARIES.items():
        path=root/rel
        require(path.is_file(),f"Missing explicit boundary file: {path}")
        h=sha(path)
        layer=None
        if path.suffix.lower()==".gpkg":
            layers=gp.list_layers(path)
            options=layers.loc[layers.geometry_type.str.contains("Polygon",case=False,na=False),"name"].tolist()
            layer=args.study_layer
            if layer is None:
                require(len(options)==1,f"Specify --study-layer from {options}")
                layer=options[0]
            require(layer in options,f"Not a polygon layer: {layer}; options={options}")
        g=gp.read_file(path,layer=layer) if layer else gp.read_file(path)
        t,log=overlay(q,g,name)
        require(sha(path)==h,f"Boundary changed during read: {path}")
        log.update(path=str(rel),layer=layer or "",sha256=h)
        tables.append(t);logs.append(log)
        print(name, "rows:",len(g),"valid polygons:",log["valid_polygons"],
              "matches:",t.status.value_counts().to_dict(),flush=True)
        if not log["district_field"] or not log["state_field"]:
            print("Field names unresolved; all matched attributes retained:",list(g.columns))
    result=pd.concat(tables,ignore_index=True)
    require(len(result)==76 and not result.duplicated(["candidate_id","boundary"]).any(),
            "Unexpected result shape")
    summary=q[["candidate_id","recorded_date","nominal_weather_unit"]].copy()
    for name in BOUNDARIES:
        t=result[result.boundary.eq(name)][["candidate_id","match_count","status","state","district"]]
        summary=summary.merge(t.rename(columns={k:f"{name}_{k}" for k in t if k!="candidate_id"}),
                              on="candidate_id",validate="one_to_one")
    summary["approved_for_training"]=False
    out.mkdir(parents=True,exist_ok=False)
    result.to_csv(out/"district_overlay_detail.csv",index=False)
    summary.to_csv(out/"district_candidate_summary.csv",index=False)
    pd.DataFrame(logs).to_csv(out/"boundary_provenance.csv",index=False)
    completion={
        "status":"PASS_DISTRICT_OVERLAY_REVIEW", "scope":"REVIEW_ONLY",
        "spatial_audit_manifest_sha256":MANIFEST_HASH,
        "candidate_records":len(q),"boundary_layers_reviewed":len(logs),
        "single_study_area_matches":int(summary.study_area_match_count.eq(1).sum()),
        "single_raw_district_matches":int(summary.raw_districts_match_count.eq(1).sum()),
        "approved_for_training":0,"labels_changed":False,"splits_changed":False,
        "model_fits":0,"new_test_predictions":0,
        "boundary_source_independently_verified":False,
        "output_sha256":{name:sha(out/name) for name in
           ["district_overlay_detail.csv","district_candidate_summary.csv","boundary_provenance.csv"]}
    }
    (out/"district_review_complete.json").write_text(json.dumps(completion,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(completion,indent=2))
    print("Output:",out)

if __name__=="__main__":
    main()
