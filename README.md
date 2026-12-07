# Landslide Early Warning System

**Machine learning · Geospatial analysis · Environmental monitoring · ESP32 IoT**

![Status](https://img.shields.io/badge/status-research_prototype-blue) ![ML](https://img.shields.io/badge/models-v1_backed_up-success) ![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20ESP32-lightgrey)

A research-oriented landslide early warning system integrating historical landslide inventories, terrain characteristics, rainfall, soil moisture and local IoT sensing. The project aims to identify potentially hazardous conditions and communicate risk through an accessible warning interface.

> **Safety notice:** This is an academic research prototype, not a certified operational warning system. Its predictions must not be used as the sole basis for evacuation, travel or public-safety decisions. Follow official disaster-management advisories.

**Current decision (7 December 2026):** retain the frozen V1 models, defer further downloads and V2 retraining, and complete the offline inference and IoT research prototype. Expanded V2 features remain available for future experiments.

## Table of contents

- [Objectives](#objectives)
- [Study area](#study-area)
- [System architecture](#system-architecture)
- [Datasets](#datasets)
- [Machine learning pipeline](#machine-learning-pipeline)
- [Model preservation and evaluation](#model-preservation-and-evaluation)
- [V2 feature engineering and evidence audit](#v2-feature-engineering-and-evidence-audit)
- [Common V1 inference interface](#common-v1-inference-interface)
- [IoT prototype](#iot-prototype)
- [Project structure](#project-structure)
- [Installation and reproduction](#installation-and-reproduction)
- [Project status](#project-status)
- [Future improvements](#future-improvements)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [References and licensing](#references-and-licensing)

## Objectives

- Build a geospatial and environmental dataset for landslide analysis.
- Investigate relationships between historical landslides, terrain and antecedent environmental conditions.
- Develop and evaluate two machine learning models for landslide-related risk assessment.
- Preserve trained models and evaluation artifacts for reproducibility and controlled future upgrades.
- Develop an ESP32-based prototype for monitoring local soil moisture and ground movement and displaying warning states.
- Ultimately integrate model inference and field observations into an interpretable decision-support system.

## Study area

The project focuses on landslide-prone Indian Himalayan terrain. The completed DEM coverage audit includes **137 district records**. The exact administrative boundaries and final training geography should be taken from the project's district-boundary and model metadata files rather than inferred from this README.

### Verified terrain data audit

| Metric | Result |
|---|---:|
| DEM tiles available | 255 |
| Relevant DEM tiles | 96 |
| Irrelevant DEM tiles | 159 |
| District records covered | 137 / 137 |
| Relevant tiles passing pixel validation | 96 / 96 |
| Duplicate district records | 0 |
| Reported valid pixel percentage | 100% |
| Geographic pixel spacing | Approximately 0.00027778° (1 arc-second) |
| Elevation range across valid tiles | −12.00 to 8,570.56 m |

One arc-second corresponds to roughly 30 m north–south; east–west spacing varies with latitude. Full raster coverage and pixel validity do not, by themselves, establish the accuracy of derived terrain features.

## System architecture

The offline training and evaluation pipeline is complete for the two V1 research models. The new common inference adapter is prepared; the full local static/dynamic smoke test, live input extraction, sensor communication and decision logic remain pending.

```mermaid
flowchart TD
    A[Historical inventories] --> D[Quality checks and feature extraction]
    B[DEM, lithology, land cover and hydrology] --> D
    C[Historical rainfall and soil moisture] --> D
    D --> E[Spatial and temporal development partitions]
    E --> F[Static V1: Histogram Gradient Boosting]
    E --> G[Dynamic V1: Gaussian Naive Bayes]
    F --> H[Frozen model artifacts and backup]
    G --> H
    H --> I[Common offline V1 inference adapter]
    J[Precomputed static and dynamic features] --> I
    I --> K[Separate screening scores and flags]
    L[ESP32 local sensors] -. planned .-> M[Experimental decision logic]
    K -. planned .-> M
    M -. planned .-> N[LEDs, buzzer, logging and dashboard]
```

The adapter does not fuse scores, map them to warning levels, fetch live weather or accept raw ESP32 measurements as trained predictors. Local sensor calibration and geographically and temporally aligned data are prerequisites for any future fusion. The static model describes relative mapped-footprint susceptibility, while the dynamic model describes a reported-event weather proxy.

## Datasets

| Dataset or source | Intended contribution | Recorded status |
|---|---|---|
| Digital elevation model (DEM) | Elevation and derived terrain characteristics | Coverage and pixel audits passed |
| District boundaries | Study-area definition and spatial coverage | 137 district records audited |
| GSI landslide inventory | Historical landslide locations and event information | Acquired; provisional weather extraction undertaken |
| Unified Global Landslide Catalogue (UGLC), points and polygons | Additional historical landslide records | Downloaded |
| NASA COOLR inventories | Additional landslide observations | Downloaded |
| Lesser Himalayas 2023 inventory | Regional landslide observations | Downloaded |
| Historical rainfall grids | Rainfall and antecedent rainfall features | Feature extraction undertaken |
| Historical soil moisture grids | Antecedent soil moisture features | Feature extraction undertaken |
| MERIT Hydro / processed hydrology | HAND, upstream area, hydrological slope, wetness and stream-related predictors | Hydrological features used in static V1; consult input provenance for exact products |
| Geology and land cover | Categorical lithology and land-cover predictors | Included in static V1 |
| ESP32 sensor observations | Local moisture and motion measurements | Bench testing in progress |

Data acquisition does not necessarily mean that a dataset is included in the frozen v1 training set. Consult the model manifests and processed dataset provenance before making that claim.

### Data quality principles

- Preserve original data separately from cleaned and processed outputs.
- Track source, coordinate reference system, location uncertainty, event-date precision and licensing.
- Detect duplicate or overlapping events across inventories before splitting datasets.
- Reject ambiguous grid matches and invalid or missing feature values according to documented rules.
- Avoid using rainfall or soil moisture observations occurring after the intended prediction time.
- Fit preprocessing and select features using training data only.

## Machine learning pipeline

1. **Acquisition:** Collect terrain rasters, district boundaries, historical inventories and environmental grids.
2. **Validation:** Audit spatial coverage, raster validity, coordinate consistency and input completeness.
3. **Inventory processing:** Standardize event locations and dates; reconcile duplicate records and uncertain observations.
4. **Feature engineering:** Extract relevant terrain and environmental predictors, including antecedent rainfall and soil moisture windows where supported by the inputs.
5. **Dataset preparation:** Construct model-specific feature tables with documented labels, sampling rules and evaluation partitions.
6. **Model development:** Train and evaluate the two model pipelines; preserve their preprocessing and inference requirements.
7. **Versioning:** Freeze selected model artifacts, evaluation outputs and supporting metadata.
8. **Deployment (planned):** Validate incoming data, run inference and map model outputs to appropriately validated warning states.

### Model documentation

| Property | Static V1 | Dynamic V1 |
|---|---|---|
| Task | Mapped footprint vs sampled background susceptibility screening | Reported weather-grid-day event vs sampled background screening |
| Algorithm | Histogram Gradient Boosting, `T3_LARGE_REGULARIZED` (augmented experiment B) | Gaussian Naive Bayes, group-weighted compact combined features |
| Training rows | 59,303 (32,012 positive proxies; 27,291 backgrounds) | 689 (235 positive proxies; 454 backgrounds) |
| Validation rows | 11,744 | 332 (2024) |
| Test rows | 12,351 | 516 (2025) |
| Raw inputs | 16 | 9 |
| Frozen threshold | 0.35 | 0.36694783185719454 |
| Evaluation design | Spatial separation; 168 test blocks | Chronological development 2007–2023, dependence grouping; 18 test groups |
| Model artifact | `models/static/susceptibility_model.joblib` | `data/processed/dynamic/dynamic_research_export_v1/dynamic_research_model.json` |

The static estimator uses 300 maximum iterations, 63 maximum leaf nodes, minimum 40 samples per leaf, learning rate 0.04, L2 regularization 3.0 and seed 42. The frozen pipeline transforms aspect into sine/cosine and encodes geology/land-cover categories. The dynamic estimator uses `var_smoothing=1e-9` and applies `log1p` to the five cumulative rainfall inputs only. Neither score is a calibrated probability of landslide occurrence.

**Static required raw fields (16):**

```text
elevation, slope, aspect, plan_curvature, profile_curvature,
tangential_curvature, tri, tpi, log_upa, hand, hydro_slope, twi,
log_spi, distance_upa_5km2, lithology, landcover
```

Use the original extraction definitions and categorical codebook; do not substitute arbitrary similarly named GIS variables. Aspect is in degrees in [0, 360); slopes are in degrees. `model_schema.json` is authoritative for preprocessing and training categories.

**Dynamic required fields (9):**

```text
rain_sum_1d_mm, rain_sum_3d_mm, rain_sum_7d_mm,
rain_sum_14d_mm, rain_sum_30d_mm,
swvl1_latest, swvl1_change_7d, swvl2_latest, swvl2_change_7d
```

For a reference day D, the original 30-day window is D−31 through D−2 inclusive, with the latest soil observation at D−2 and signed 7-day change relative to D−9. Rainfall is in mm and soil moisture/change in m³/m³. The original IMD rainfall and soil moisture grids are approximately 0.25° and 0.1°, respectively. Weather day-label convention and operational data availability are not yet independently verified. Raw ESP32 ADC values are not substitutes for these gridded volumetric moisture variables.

## Model preservation and evaluation

The v1 backup procedure completed successfully on **5 December 2026 (UTC)**, based on the recorded terminal output.

| Backup check | Recorded result |
|---|---|
| Status | `PASS_V1_MODEL_BACKUP` |
| Frozen model and evaluation hashes | 21 / 21 passed |
| Files verified | 33 |
| Runtime match | `true` |
| Model fits performed during backup | 0 |
| New predictions during backup | 0 |
| Archive size | 1,106,952 bytes |

**Archive:** `backups/landslide_models_v1_20261205T164440568990Z.zip`

**SHA-256:** `c897fe0c98b415ef1e43949034b7f7235ec765a48fb22ab802bbd9cbae2f4b2b`

The backup self-test passed synthetic archive creation, checksum replay, overwrite prevention and tamper rejection. These checks establish artifact integrity, not predictive accuracy or real-world warning reliability.

### Frozen held-out research metrics

| Metric | Static V1 | Dynamic V1 (2025, row-weighted) |
|---|---:|---:|
| Accuracy | 75.05% | 74.81% |
| Recall | 90.08% | 95.93% |
| Precision | 67.76% | 57.29% |
| Specificity | 61.59% | 64.24% |
| F1 | 77.34% | 71.74% |
| ROC-AUC | 0.8619 | 0.8871 |
| Average precision | 0.8439 | 0.7902 |
| TP / FP / TN / FN | 5,258 / 2,502 / 4,012 / 579 | 165 / 123 / 221 / 7 |

Source: `models/static/heldout_evaluation_record.json` and `data/processed/dynamic/dynamic_final_evaluation_v1/final_test_metrics.csv` (primary candidate, `all` subset). Both evaluate provisional positives versus sampled backgrounds, not confirmed absences. They concern different tasks and are not a head-to-head comparison.

The dynamic 2025 equal-group-weight recall is 81.25%, AP 0.6212 and background false-positive rate 41.02%. In 2024, none of the eight shortlisted candidates met the predeclared 80% equal-group-weight recall requirement (primary recall 61.40%). The subsequent 2025 performance does not retroactively qualify that threshold. No operational approval was granted. The portable dynamic model reproduced 332 saved validation scores within 1.23e-15. Static export replay covered 12,351 test rows with zero reported difference. The existing test results are historical benchmarks, not fresh tests for V2.

Keep v1 immutable. Train future versions in separate output locations, record data and code versions, compare against a common evaluation protocol, and promote a new version only after review. Load serialized model artifacts only from trusted sources.

## V2 feature engineering and evidence audit

Completed research preparation, not a newly trained model:

| Work | Recorded result |
|---|---|
| Inventory standardization | 128,846 source geometries/records reviewed in spatial inventory audit |
| Additional metadata screening | 4,149 candidates withheld; zero new approvals |
| GSI evidence triage | 115 PDFs, 114 unique hashes, 6,185 indexed pages |
| Six-report additional event review | 117 entries: 38 shortlisted, 76 withheld, 3 existing V1 evidence links |
| Shortlisted spatial review | 38 locations, 7 nominal weather grid-days, 4 preliminary dependence clusters; all 38 match study-area districts |
| Weather availability | 7/7 candidate windows complete; 3/7 entirely from frozen V1 raw files |
| Existing dynamic report evidence | 64 linked records across six reports; 31 training weather units reviewed, 204 inventory-only training positives still require review |
| New training labels | 0 approved; no V1 label/split changes |
| Static expansion | Six multi-scale terrain features for 59,303 training rows across 90 districts; 355,818 new values; 120 pilot rows replayed exactly |
| Dynamic expansion | 13 additional daily-weather features for 689 development rows; 8,957 new values; original weather values replayed |

**Static V2 candidates (22 total):** existing 16 plus relief, elevation standard deviation and TPI at nominal square half-widths of 90 m and 300 m, derived from the existing buffered 30 m DEMs. The six extra features are stored in `data/processed/landslides/static_v2_multiscale_development_v1/`. Relief and standard deviation are highly correlated; compare subsets in future ablation studies.

**Dynamic V2 candidates (38 total):** original 25 candidate weather predictors plus API with decay 0.85 and 0.95, rolling 2/3-day maxima, wet/dry streaks, 30-day soil moisture mean/SD, 29-day change for each layer, and surface-minus-subsurface latest moisture. Stored in `data/processed/dynamic/dynamic_v2_development_features_v1/`. Only original development rows were processed. Neither V2 feature set has been evaluated or fitted; historical DEM dates, underlying labels and operational weather availability remain unresolved.

**Evidence decision:** do not admit the 38 shortlisted candidates, the 4,149 additional inventory candidates, or any other unreliable records automatically. The GSI review revealed mixed triggers, reactivation contradictions, duplicate attributes and coordinate discrepancies (e.g., New Lebrang crossing a rainfall-grid boundary). First-pass report consistency is not independent event verification. No more dataset acquisition or retraining is planned for the current prototype.

## Common V1 inference interface

`run_v1_inference.py` is supplied separately as the next integration step. Save it to `scripts/`. The adapter verifies SHA-256 pins for both model artifacts, schemas/code and the dynamic sample fixture; checks the frozen Python/package versions; reuses the original inference implementations; requires exactly 16 + 9 named finite numeric inputs; and rejects unseen static categories, invalid inputs and inconsistent outputs. It emits separate scores and threshold flags in JSON. No fusion, warning state or device command is generated.

```powershell
python .\scripts\run_v1_inference.py --self-test
python .\scripts\run_v1_inference.py --dynamic-check
python .\scripts\run_v1_inference.py --demo
```

- `--self-test`: synthetic adapter checks; no model fit or real-site prediction.
- `--dynamic-check`: checksum verification and replay of the frozen dynamic sample (expected score `0.8709144577986326`, class `1`).
- `--demo`: loads both actual V1 models and runs illustrative synthetic static features plus the frozen dynamic example. The synthetic values do not represent a real colocated site. Expected status `PASS_V1_RESEARCH_INFERENCE`; the static score is not predetermined.
- `--input path.json`: accepts precomputed JSON with exactly two objects, `static_features` and `dynamic_features`, containing the fields listed above. The caller must independently establish location, time, source and preprocessing consistency. The adapter does not check that the two feature sets refer to the same location or time.

On failure the CLI returns a nonzero exit status and `INFERENCE_UNAVAILABLE`, with no alert or substituted scores. `alert_state` is `null`, including on success. Do not interpret threshold flags as green/red safety decisions.

**Verification status:** synthetic adapter tests and actual dynamic sample replay (including tamper rejection) passed in the preparation environment. The static joblib and matching runtime are only available on the project PC; full dual-model inference remains pending local execution. This script is not a weather extractor, server, dashboard, firmware or operational warning system.

## IoT prototype

### Hardware

| Component | Purpose | Recorded status |
|---|---|---|
| ESP32 development board | Sensor acquisition and warning control | Used in bench testing |
| Capacitive soil moisture sensor(s) | Relative soil moisture measurements | Air and water response tested; soil calibration pending |
| MPU6050 module | Accelerometer and gyroscope readings | Power LED observed; communication and motion validation not confirmed |
| Traffic-light LED module | Visual warning indication | Prototype component; full integration not verified |
| Active buzzer module | Audible warning | On/off and timed behavior tested successfully |
| LEDs and 220 Ω resistors | Individual visual indicators | Prototype components |
| Breadboard, jumper wires and USB power | Prototyping and power | Used or required for assembly |

### Proposed warning states

| State | Indicator | Intended meaning |
|---|---|---|
| Normal | Green | No flag under proposed experimental rules; not proof of safety |
| Caution | Yellow | Elevated concern or conditions requiring attention |
| Warning | Red and buzzer | High concern under proposed experimental rules; not an operational warning |
| Fault / unavailable | Distinct fault indication (to be implemented) | Missing, stale or invalid inputs; risk cannot be determined reliably |

These are proposed interface states, not calibrated risk thresholds. A green indicator must not be interpreted as proof that a slope is safe.

### Hardware integration checklist

- Confirm module voltage levels and pin assignments against the actual ESP32 board and sketch.
- Use appropriate current limiting and a common ground; avoid exposing ESP32 GPIO to 5 V signals.
- Calibrate soil moisture in representative soils rather than relying only on air/water tests.
- Diagnose MPU6050 power, wiring and I²C detection before integrating acceleration or tilt readings.
- Test startup behavior, sensor failures, alarm timing, communication loss and recovery.
- Record timestamped sensor observations and establish the mapping between local measurements and model inputs before deployment.

No final GPIO map or production firmware command is supplied because the integrated wiring and firmware have not been verified.

## Project structure

Selected recorded paths (not a complete inventory of the repository); the new adapter is to be copied into `scripts/`.

```text
Landslide_ML/
├── README.md
├── requirements.txt
├── .venv/                         # Local frozen Python environment
├── models/
│   └── static/
│       ├── susceptibility_model.joblib
│       ├── predict_static.py
│       ├── model_schema.json
│       ├── model_metadata.json
│       ├── decision_threshold.json
│       ├── heldout_evaluation_record.json
│       └── requirements-inference.txt
├── data/
│   ├── raw/                       # Preserve original data
│   └── processed/
│       ├── DEM/
│       │   ├── dem_tile_coverage.csv
│       │   └── dem_pixel_validation.csv
│       ├── landslides/
│       │   ├── static_spatial_split_v1/
│       │   ├── static_augmentation_v1/
│       │   ├── inventory_expansion_screening_v1/
│       │   ├── gsi_report_evidence_triage_v1/
│       │   ├── gsi_event_evidence_review_v2/
│       │   ├── gsi_v1_training_evidence_review_v2/
│       │   └── static_v2_multiscale_development_v1/
│       └── dynamic/
│           ├── dynamic_research_dataset_v1/
│           ├── dynamic_training_splits_v1/
│           ├── dynamic_final_protocol_v1/
│           ├── dynamic_final_evaluation_v1/
│           ├── dynamic_research_export_v1/
│           │   ├── dynamic_research_model.json
│           │   ├── dynamic_research_inference.py
│           │   ├── sample_features.json
│           │   └── sample_result.json
│           └── dynamic_v2_development_features_v1/
├── scripts/
│   ├── extract_provisional_gsi_weather_features.py
│   ├── backup_trained_models_v1.py
│   ├── build_static_v2_multiscale_development.py
│   ├── build_dynamic_v2_development_features.py
│   └── run_v1_inference.py         # New; copy supplied file here
└── backups/
    └── landslide_models_v1_20261205T164440568990Z.zip
```

Do not move existing files without checking path dependencies. The buzzer test sketch was previously located outside the ML repository under `E:\Arduino\buzzertest\`. Maintain firmware and documentation separately. The full raw/processed datasets and training scripts are not included in the small model backup.

## Installation and reproduction

### Prerequisites

- Windows and PowerShell (the recorded development environment).
- A Python version compatible with the frozen model environment and the existing requirements file.
- Sufficient disk space for geospatial rasters, weather grids and landslide inventories.
- Arduino IDE with ESP32 board support for hardware testing.

The frozen inference runtime is Python 3.14.4, scikit-learn 1.9.1, NumPy 2.4.6, pandas 3.1.0 and joblib 1.6.0. The recorded terrain environment included Rasterio 1.4.4, GeoPandas 1.2.0, SciPy 1.17.1, NumPy 2.4.6 and PyProj. Use the actual frozen runtime metadata and `requirements.txt` as the dependency source of truth.

### 1. Open the existing repository

```powershell
Set-Location E:\Landslide_ML
```

For a fresh checkout on another machine, substitute its actual local path. No public repository URL has been supplied.

### 2. Activate the existing environment

```powershell
.\.venv\Scripts\Activate.ps1
python --version
python -m pip check
```

For a **fresh environment only**, use a compatible Python interpreter and install the repository's dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Do not upgrade or recreate the working frozen v1 environment merely to follow these instructions. Native geospatial packages can have Python-version and Windows wheel compatibility constraints.

### 3. Validate the provisional weather feature extractor

```powershell
python .\scripts\extract_provisional_gsi_weather_features.py --self-test
```

The recorded synthetic tests passed grid ambiguity, rounding intervals, antecedent windows, feature calculations and missing-value rejection.

To rerun actual extraction after confirming data paths and output overwrite behavior:

```powershell
python .\scripts\extract_provisional_gsi_weather_features.py
```

### 4. Validate and back up trained v1 models

```powershell
python .\scripts\backup_trained_models_v1.py --self-test
python .\scripts\backup_trained_models_v1.py
```

The backup command requires existing frozen artifacts; it does not train models. The recorded execution created a new timestamped archive. To independently verify the recorded archive:

```powershell
Get-FileHash .\backups\landslide_models_v1_20261205T164440568990Z.zip -Algorithm SHA256
```

Compare the result with the SHA-256 value in the model preservation section. Full reproduction of model training requires the original training scripts, configuration, data manifests and split definitions; these commands do not reproduce training.

### 5. Start offline inference (no retraining)

Follow the commands in [Common V1 inference interface](#common-v1-inference-interface). Do not rerun previous extraction pipelines merely to run inference. Use the existing trusted model directories and `.venv`. For future reproducibility, preserve a dependency snapshot separately using `python -m pip freeze` and copy the verified archive to independent storage.

## Project status

*Based on recorded progress through 7 December 2026; not a live inspection of the repository.*

| Workstream | Status |
|---|---|
| DEM coverage and pixel audit | Complete, 137 districts |
| Static and dynamic V1 training and frozen evaluation | Complete, research-only |
| V1 model backup | Verified locally, 33 files and 21 pinned hashes |
| V2 inventory and GSI evidence review | First-pass complete; unresolved records withheld |
| V2 additional feature extraction | Complete on original development partitions only |
| Additional acquisition and V2 retraining | Deferred by project decision |
| Common V1 inference adapter | Prepared; synthetic and actual dynamic replay passed; full local smoke test pending |
| Experimental integrated decision rules | Pending; no combined probability or alert logic |
| Active buzzer bench test | Passed |
| Soil moisture air/water response | Passed; soil calibration pending |
| MPU6050 communication and motion tests | Pending verification |
| ESP32/backend communication and dashboard | Planned |
| Field validation and operational qualification | Not established |

## Future improvements

For the current prototype, keep both V1 models frozen and finish inference, hardware tests, sensor calibration, communication, experimental decision logic and dashboard. The following V2 work is deferred until the project chooses to resume model development; new downloads are optional, not prerequisites for initial experiments.

### Phase 1 — Improve evidence and use existing features

- Resolve original occurrence dates, failure locations, movement history and trigger discrepancies using existing reports; do not automatically accept catalogue matches.
- Review the 204 inventory-only dynamic training positives and unresolved report-backed evidence; improve background sampling without calling it confirmed absence.
- For static development, compare original 16 predictors against relief-only, SD-only, TPI and all 22 candidates. For dynamic development, compare the nine selected inputs, original 15 rainfall/25 combined candidates and expanded 21 rainfall/38 combined candidates.
- Use identical eligible rows and predeclared spatial or temporal/grouped folds for paired comparisons. Fit preprocessing and feature selection within folds.

### Phase 2 — Develop V2 separately from V1

- Compare HGB, Random Forest, Extra Trees and other suitable boosting algorithms for static ML; compare Gaussian Naive Bayes, Logistic Regression, Random Forest, Extra Trees and gradient boosting for dynamic ML. Avoid deep temporal models until independent event coverage supports them.
- Optimize hyperparameters and thresholds using development data only. If stacking, use out-of-fold predictions. Evaluate group-weighted performance and recall/background false-positive trade-offs, not accuracy alone.
- If necessary later, acquire historical road/soil/fault/vegetation data and hourly precipitation. Verify availability before event time; do not infer hourly rainfall from daily totals.
- Use genuinely unseen geographic or temporal evaluation data for any new performance claim; the previously examined 2024/2025 dynamic partitions and V1 static test are historical references, not new independent evidence. Freeze new artifacts in separate locations and back them up.

### Phase 3 — Complete hardware integration

- Complete MPU6050 diagnostics and soil-specific moisture calibration. Keep local ADC/acceleration observations separate from the model feature schema.
- Establish timestamped communication to an inference backend; validate units, location, freshness and completeness.
- Design explicitly experimental decision logic and a distinct unavailable/fault state. Do not combine uncalibrated scores as probabilities or default missing data to normal.

### Phase 4 — Validate the integrated research prototype

- Conduct controlled tests and retrospective event replays; assess missed events, false alerts, lead time and data/device failures.
- Build monitoring and device-health interfaces. Learn a joint model only when adequate synchronized, independently verified training and evaluation observations exist.
- Obtain domain-expert review and appropriate authorization before any real-world safety deployment.

## Limitations and responsible use

Historical inventories are incomplete and may be geographically biased. Event coordinates and dates can be uncertain. Gridded environmental data may not represent the conditions on a specific slope, and a point sensor measures only its local surroundings. Correlations learned by an ML model do not guarantee causal understanding or reliable forecasts. Static susceptibility and time-dependent warning risk are distinct concepts and must be interpreted accordingly. Operational use requires independent validation, calibrated warning thresholds, resilient communications, maintenance and official oversight.

## References and licensing

### Dataset providers

- [Geological Survey of India (GSI)](https://www.gsi.gov.in/)
- [National Geoscience Data Repository (NGDR)](https://ngdr.gsi.gov.in/)
- [NASA Landslide / COOLR portal](https://landslides.nasa.gov/)
- [Unified Global Landslide Catalogue — Zenodo record](https://doi.org/10.5281/zenodo.18643456)
- [MERIT Hydro](https://hydro.iis.u-tokyo.ac.jp/~yamadai/MERIT_Hydro/)

These are source-provider links from the project context or general provider entry points, not a verified bibliography of every training input. Maintain exact dataset versions, access dates, source URLs and attribution in the data manifests. The research-paper bibliography should follow the project's approved literature review; no unverified paper titles or citations have been invented here.

### License and repository hygiene

No software license has been confirmed. Do not assume permission to redistribute source code, trained artifacts or third-party datasets. Check individual dataset terms, including the selected MERIT Hydro license if used. Exclude local virtual environments, credentials, large restricted datasets and generated caches from public version control. Preserve model backups in secure storage with checksum verification, and publish them only when their redistribution rights are established.

---

**Project:** Landslide Early Warning System  
**Development stage:** Research prototype — trained V1 models backed up; V2 feature work preserved and deferred; offline inference integration and IoT testing in progress.
