"""Expand the verified static terrain pilot to frozen V1 development IDs only.

No labels, split assignments, V1 data or models are modified. Missing windows
are recorded, never imputed. This is feature engineering, not label approval.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import shutil

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer

PILOT_CODE = "51504599e3ea368cf28a572b20e0258aef617b6f6fe55fcfcf986ac1d08d5efd"
PILOT_MANIFEST = "f76a90f201bbbe05c87f2278fb37d357f24be51705ec5be5395617a2f9683498"
PIN = {
    "split": "8c5ce5caadae4e46bfd3c6c1bc827a2e3d1a44a55a9207b6478299491284cb8a",
    "selected": "1179e463aa6362269339306e307bc59d4bc0bf3c360ed7922239f61909a076b2",
}
EXPECTED_ROWS = 59303
EXPECTED_POSITIVES = 32012
FEATURES = [f"dem_{name}_r{r}m" for r in (90, 300)
            for name in ("relief", "std", "tpi")]
NUMERIC_REPLAY = [
    "pixel_center_offset_m", "center_elevation_m", *FEATURES,
    "actual_halfwidth_r90m", "actual_halfwidth_r300m",
]
REPLAY_TOL = 1e-7


def check(ok, message):
    if not bool(ok):
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_pilot():
    path = Path(__file__).resolve().with_name("pilot_static_multiscale_terrain.py")
    check(sha(path) == PILOT_CODE, f"Pilot helper differs from reviewed version: {path}")
    spec = importlib.util.spec_from_file_location("verified_terrain_pilot", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    check(mod.FEATURES == FEATURES and mod.PIN == PIN, "Pilot contract changed")
    return mod


def training_only(split, selected, expected=EXPECTED_ROWS, positives=EXPECTED_POSITIVES):
    check(split.sample_id.is_unique and selected.sample_id.is_unique, "Duplicate sample IDs")
    check(list(selected.columns) == ["sample_id"], "Unexpected selected ID schema")
    d = selected.merge(split, on="sample_id", how="left", validate="one_to_one", indicator=True)
    check(len(d) == expected and d._merge.eq("both").all(), "Selected IDs do not reconcile")
    check(d.split_status.isin(["TRAIN", "SENSITIVITY_TRAIN_ELIGIBLE"]).all(),
          "Protected or ineligible sample in selected IDs")
    check(d.provisional_target.isin([0, 1]).all() and d.provisional_target.sum() == positives,
          "Unexpected provisional targets")
    check(d.approved_training_label.eq(False).all(), "Unexpected training label approval")
    check(d[["state", "district", "epsg", "longitude", "latitude"]].notna().all().all(),
          "Missing sample location metadata")
    check(np.isfinite(d[["longitude", "latitude", "epsg"]].to_numpy(float)).all()
          and d.longitude.between(-180, 180).all() and d.latitude.between(-90, 90).all(),
          "Invalid sample coordinates")
    return d.drop(columns="_merge")


def replay_pilot(actual, pilot):
    check(len(pilot) == 120 and pilot.sample_id.is_unique, "Unexpected pilot IDs")
    check(actual.sample_id.is_unique, "Duplicate output IDs")
    a = actual.set_index("sample_id").loc[pilot.sample_id]
    b = pilot.set_index("sample_id")
    check(a.status.eq("COMPLETE").all() and b.status.eq("COMPLETE").all(), "Pilot no longer complete")
    for col in ["state", "district", "raster_row", "raster_col"]:
        check(np.array_equal(a[col].to_numpy(), b[col].to_numpy()), f"Pilot replay differs: {col}")
    errors = {}
    for col in NUMERIC_REPLAY:
        diff = np.abs(a[col].to_numpy(float) - b[col].to_numpy(float))
        check(np.isfinite(diff).all() and diff.max() <= REPLAY_TOL, f"Pilot replay differs: {col}")
        errors[col] = float(diff.max())
    return pd.DataFrame({"feature_or_check": list(errors),
                         "max_absolute_difference": list(errors.values())})


def validate_rows(d):
    check(d.sample_id.is_unique, "Duplicate output sample IDs")
    check(d.status.isin(["COMPLETE", "EDGE_OR_OUTSIDE", "NODATA_IN_WINDOW"]).all(),
          "Unexpected extraction status")
    good = d.status.eq("COMPLETE")
    f = d.loc[good, FEATURES]
    check(np.isfinite(f.to_numpy(float)).all(), "Nonfinite completed features")
    check(d.loc[~good, FEATURES].isna().all().all(), "Incomplete rows contain feature values")
    for r in (90, 300):
        relief, std, tpi = [f[f"dem_{name}_r{r}m"] for name in ("relief", "std", "tpi")]
        check((relief >= 0).all() and (std >= 0).all()
              and (std <= relief / 2 + 1e-7).all()
              and (tpi.abs() <= relief + 1e-7).all(), f"Impossible terrain values at {r}m")
    check((f.dem_relief_r300m >= f.dem_relief_r90m - 1e-7).all(), "Nested relief inconsistent")
    check(np.isfinite(d.pixel_center_offset_m).all(), "Nonfinite pixel offsets")
    return good


def run(root):
    helper = load_pilot()
    land = root / "data/processed/landslides"
    sp = land / "static_spatial_split_v1/split_manifest.csv"
    se = land / "static_augmentation_v1/selected_training_ids.csv"
    prior = land / "static_v2_multiscale_pilot_v1"
    pm = prior / "pilot_complete.json"
    out = land / "static_v2_multiscale_development_v1"
    check(not out.exists(), f"Output already exists: {out}; preserve it")
    for path, key in [(sp, "split"), (se, "selected")]:
        check(sha(path) == PIN[key], f"Frozen input changed: {path}")
    check(sha(pm) == PILOT_MANIFEST, "Pilot completion manifest differs")
    m = json.loads(pm.read_text(encoding="utf-8"))
    check(m["status"] == "PASS_STATIC_TERRAIN_PILOT_REVIEW"
          and m["pilot_rows"] == m["complete_rows"] == 120
          and m["validation_or_test_rows_generated"] == 0
          and m["input_sha256"] == PIN, "Unexpected pilot manifest")
    for name, digest in m["output_sha256"].items():
        check(sha(prior / name) == digest, f"Pilot output changed: {name}")
    pilot = pd.read_csv(prior / "pilot_terrain_features.csv")
    pilot_prov = pd.read_csv(prior / "pilot_dem_provenance.csv")
    pilot_hashes = {(r.state, r.district): r.sha256 for r in pilot_prov.itertuples()}
    q = training_only(pd.read_csv(sp, low_memory=False), pd.read_csv(se))
    check(set(pilot.sample_id) <= set(q.sample_id), "Pilot outside selected training set")
    check(q.groupby(["state", "district"]).ngroups == 90, "Unexpected district count")
    base = root / "data/processed/terrain_batch/district_dem_buffered_v2"
    rows, prov = [], []
    for i, ((st, di), g) in enumerate(q.groupby(["state", "district"], sort=True), 1):
        path = helper.terrain_path(base, st, di)
        h = sha(path)
        if (st, di) in pilot_hashes:
            check(h == pilot_hashes[(st, di)], f"Pilot DEM changed: {path}")
        check(g.epsg.nunique() == 1, f"Inconsistent sample CRS: {st}/{di}")
        start = len(rows)
        with rasterio.open(path) as ds:
            px = helper.raster_check(ds, g.epsg.iloc[0])
            check(abs(px - 30.0) <= 1e-6, f"Expected 30m pixel size: {path}")
            tf = Transformer.from_crs(4326, ds.crs, always_xy=True)
            prov.append({
                "state": st, "district": di, "path": str(path.relative_to(root)), "sha256": h,
                "epsg": ds.crs.to_epsg(), "pixel_m": px, "width": ds.width,
                "height": ds.height, "nodata": ds.nodata, "transform": str(ds.transform),
                "pilot_hash_matched": (st, di) in pilot_hashes,
                "source_acquisition_pre_event_verified": False,
            })
            # Sort only for raster I/O locality; sample IDs preserve membership.
            for r in g.sort_values(["row", "col", "sample_id"]).itertuples():
                x, y = tf.transform(r.longitude, r.latitude)
                check(np.isfinite([x, y]).all(), f"Invalid projected coordinate: {r.sample_id}")
                vals = helper.extract(ds, x, y)
                rows.append({"sample_id": r.sample_id, "state": st, "district": di, **vals})
        check(sha(path) == h, f"DEM changed during extraction: {path}")
        n = sum(z["status"] == "COMPLETE" for z in rows[start:])
        print(f"[{i}/90] {st}/{di}: {n}/{len(g)} complete", flush=True)
    d = pd.DataFrame(rows)
    check(len(d) == EXPECTED_ROWS and set(d.sample_id) == set(q.sample_id),
          "Output membership differs from frozen selected IDs")
    good = validate_rows(d)
    replay = replay_pilot(d, pilot)
    # QA target counts only; targets are not added to feature file.
    meta = q[["sample_id", "provisional_target"]].merge(
        d[["sample_id", "state", "district", "status"]], on="sample_id", validate="one_to_one")
    coverage = meta.groupby(["state", "district", "provisional_target", "status"]).size().rename(
        "rows").reset_index()
    stats = d.loc[good, FEATURES].agg(["min", "max", "mean", "std"]).T.reset_index().rename(
        columns={"index": "feature"})
    files = {
        "development_terrain_features.csv": d,
        "development_terrain_coverage.csv": coverage,
        "development_dem_provenance.csv": pd.DataFrame(prov),
        "development_terrain_summary.csv": stats,
        "pilot_replay.csv": replay,
        "incomplete_terrain_samples.csv": d.loc[~good, ["sample_id", "state", "district", "status"]],
    }
    # Write to a temporary directory, publish only after all checks succeed.
    check(sha(sp) == PIN["split"] and sha(se) == PIN["selected"] and sha(pm) == PILOT_MANIFEST,
          "Frozen input changed during run")
    staging = Path(tempfile.mkdtemp(prefix=".terrain_development_", dir=land))
    try:
        for name, frame in files.items():
            frame.to_csv(staging / name, index=False)
        manifest = {
            "status": "PASS_STATIC_DEVELOPMENT_TERRAIN_REVIEW",
            "scope": "V1_PROXY_DEVELOPMENT_ONLY_NOT_APPROVED_LABELS",
            "development_rows": len(d), "complete_rows": int(good.sum()),
            "incomplete_rows": int((~good).sum()), "districts": len(prov),
            "positive_proxies": EXPECTED_POSITIVES,
            "backgrounds": EXPECTED_ROWS - EXPECTED_POSITIVES,
            "candidate_features": FEATURES, "nominal_square_halfwidth_m": [90, 300],
            "pilot_replayed_rows": len(pilot), "pilot_replay_max_abs_difference":
                float(replay.max_absolute_difference.max()),
            "no_imputation": True, "validation_or_test_rows_generated": 0,
            "labels_changed": False, "splits_changed": False, "model_fits": 0,
            "new_test_predictions": 0, "dem_acquisition_pre_event_verified": False,
            "input_sha256": {**PIN, "pilot_manifest": PILOT_MANIFEST, "pilot_helper": PILOT_CODE},
            "output_sha256": {name: sha(staging / name) for name in files},
        }
        (staging / "development_terrain_complete.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        check(not out.exists(), f"Output already exists: {out}")
        staging.rename(out)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(json.dumps(manifest, indent=2))
    print("Output:", out)


def self_test():
    helper = load_pilot()
    helper.self_test()
    split = pd.DataFrame({
        "sample_id": ["a", "b", "c"], "split_status": ["TRAIN", "SENSITIVITY_TRAIN_ELIGIBLE", "TEST"],
        "provisional_target": [1, 0, 1], "approved_training_label": [False]*3,
        "state": ["HP"]*3, "district": ["X"]*3, "epsg": [32643]*3,
        "longitude": [77.0]*3, "latitude": [31.0]*3,
    })
    check(len(training_only(split, pd.DataFrame({"sample_id": ["a", "b"]}), 2, 1)) == 2,
          "Training selection test failed")
    try:
        training_only(split, pd.DataFrame({"sample_id": ["a", "c"]}), 2, 2)
    except ValueError:
        pass
    else:
        raise AssertionError("Protected sample was accepted")
    row = {"state": "HP", "district": "X", "raster_row": 20, "raster_col": 20,
           "pixel_center_offset_m": 0., "center_elevation_m": 20.,
           "status": "COMPLETE", "actual_halfwidth_r90m": 90., "actual_halfwidth_r300m": 300.,
           "dem_relief_r90m": 6., "dem_std_r90m": 2., "dem_tpi_r90m": 0.,
           "dem_relief_r300m": 20., "dem_std_r300m": 6., "dem_tpi_r300m": 0.}
    fake = pd.DataFrame([{**row, "sample_id": f"s{i}"} for i in range(120)])
    check(validate_rows(fake).all(), "Feature validity test failed")
    check(replay_pilot(fake.copy(), fake).max_absolute_difference.max() == 0., "Replay test failed")
    bad = fake.copy()
    bad.loc[0, "dem_relief_r90m"] += 1
    try:
        replay_pilot(bad, fake)
    except ValueError:
        pass
    else:
        raise AssertionError("Altered pilot replay accepted")
    missing = fake.copy()
    missing.loc[0, "status"] = "NODATA_IN_WINDOW"
    missing.loc[0, FEATURES] = np.nan
    check(validate_rows(missing).sum() == 119, "Incomplete row test failed")
    print("Frozen helper, training-only selection, pilot replay and incomplete-row checks: PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        run(args.root.resolve())
