# Landslide Early Warning System

**Machine learning · Geospatial analysis · Environmental monitoring · ESP32 IoT**

![Status](https://img.shields.io/badge/status-research_prototype-blue) ![ML](https://img.shields.io/badge/models-v1_backed_up-success) ![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20ESP32-lightgrey)

A research-oriented landslide early warning system integrating historical landslide inventories, terrain characteristics, rainfall, soil moisture and local IoT sensing. The project aims to identify potentially hazardous conditions and communicate risk through an accessible warning interface.

> **Safety notice:** This is an academic research prototype, not a certified operational warning system. Its predictions must not be used as the sole basis for evacuation, travel or public-safety decisions. Follow official disaster-management advisories.

## Table of contents

- [Objectives](#objectives)
- [Study area](#study-area)
- [System architecture](#system-architecture)
- [Datasets](#datasets)
- [Machine learning pipeline](#machine-learning-pipeline)
- [Model preservation and evaluation](#model-preservation-and-evaluation)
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

The following diagram describes the intended end-to-end architecture. Individual ML and hardware components have been developed or tested, but their complete live integration has not been established in the available project record.

```mermaid
flowchart TD
    A[Historical landslide inventories] --> D[Data cleaning and quality checks]
    B[DEM and geospatial data] --> D
    C[Historical rainfall and soil moisture] --> D
    D --> E[Spatial and temporal feature extraction]
    E --> F[Training datasets and validation splits]
    F --> G[ML model 1]
    F --> H[ML model 2]
    G --> I[Versioned models and evaluation]
    H --> I
    I --> J[Planned inference and warning logic]
    K[ESP32 soil moisture and MPU6050] --> J
    L[Environmental updates] --> J
    J --> M[Warning LEDs and buzzer]
    J --> N[Planned logging and dashboard]
```

The design separates offline data preparation and training from future operational inference. Local sensors complement regional geospatial and weather inputs; they do not independently establish that a landslide is imminent.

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
| MERIT Hydro | Potential hydrological and drainage predictors | Candidate source; integration not confirmed |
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

Two trained v1 models have been preserved. The exact estimator classes, hyperparameters, feature lists, training sample counts, split definitions and performance scores are not asserted here because the corresponding manifests and evaluation files were not available when this README was prepared. Those files are the authoritative source for model-specific documentation.

For future evaluations, report precision, recall, F1, PR-AUC, ROC-AUC, confusion matrices and calibration where applicable. For an early warning task, also assess false alarms, missed events, warning lead time and generalization to previously unseen locations and time periods. Background or non-event samples should not automatically be treated as confirmed stable slopes.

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

Keep v1 immutable. Train future versions in separate output locations, record data and code versions, compare against a common evaluation protocol, and promote a new version only after review. Load serialized model artifacts only from trusted sources.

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
| Normal | Green | No warning under the validated decision rules |
| Caution | Yellow | Elevated concern or conditions requiring attention |
| Warning | Red and buzzer | High concern under validated warning rules |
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

The tree below contains paths evidenced by the available project history, not an exhaustive listing of the local repository.

```text
Landslide_ML/
├── README.md
├── requirements.txt
├── .venv/                         # Local Python environment
├── data/
│   └── processed/
│       └── DEM/
│           ├── dem_tile_coverage.csv
│           └── dem_pixel_validation.csv
├── scripts/
│   ├── extract_provisional_gsi_weather_features.py
│   └── backup_trained_models_v1.py
└── backups/
    └── landslide_models_v1_20261205T164440568990Z.zip
```

Maintain separate directories for raw data, intermediate products, trained models, evaluation reports, firmware and documentation if they are not already present. Do not move existing files without first checking path dependencies in scripts and configuration. The buzzer test sketch was previously located outside the ML repository under `E:\Arduino\buzzertest\`.

## Installation and reproduction

### Prerequisites

- Windows and PowerShell (the recorded development environment).
- A Python version compatible with the frozen model environment and the existing requirements file.
- Sufficient disk space for geospatial rasters, weather grids and landslide inventories.
- Arduino IDE with ESP32 board support for hardware testing.

The recorded terrain environment included Rasterio 1.4.4, GeoPandas 1.2.0, SciPy 1.17.1, NumPy 2.4.6 and PyProj. Use the actual frozen runtime metadata and `requirements.txt` as the dependency source of truth.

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

## Project status

*Status based on recorded project progress through 7 December 2026, not a live inspection of the repository.*

| Workstream | Status |
|---|---|
| DEM district coverage audit | Complete |
| Relevant DEM pixel validation | Complete |
| Additional landslide inventory acquisition | Downloaded sources recorded |
| Provisional GSI weather feature extractor | Self-test passed; extraction undertaken |
| Two trained v1 models | Preserved in verified backup |
| Model artifact integrity verification | Complete for recorded backup |
| Active buzzer bench test | Passed |
| Soil moisture air/water response | Passed; soil calibration pending |
| MPU6050 communication and motion tests | Pending verification |
| Integrated ESP32 warning logic | Not verified |
| Live ML inference and IoT integration | Planned / not verified |
| Field validation and operational warning qualification | Pending |

## Future improvements

### Phase 1 — Improve data quality and coverage

- Harmonize UGLC, GSI, NASA COOLR and regional inventories, preserving provenance and uncertainty.
- Deduplicate events and add genuinely independent observations where possible.
- Improve non-event sampling and review temporal alignment, missing data and spatial resolution.
- Assess additional terrain, drainage, geology, land cover and environmental features where licensing and coverage permit.

### Phase 2 — Develop model v2 without altering v1

- Establish reproducible baseline metrics from the frozen models.
- Use spatially grouped and temporally held-out evaluation to reduce leakage.
- Compare alternative algorithms and feature sets under the same validation protocol; potential candidates include regularized logistic regression, random forests and gradient-boosted trees, subject to the actual task and existing baselines.
- Tune only on training/validation partitions and retain untouched test data.
- Assess class imbalance, probability calibration, threshold trade-offs and uncertainty.
- Record environment, code, datasets, seeds, model artifacts and evaluation hashes for each version.

### Phase 3 — Complete hardware integration

- Complete MPU6050 diagnostics and soil-specific moisture calibration.
- Integrate sensor acquisition, timestamping and local status indicators.
- Establish reliable transport to an inference service and validate units, schema and input ranges.
- Implement missing-data, stale-data, power-loss and communication-failure handling.

### Phase 4 — Validate the integrated research prototype

- Conduct controlled tests and retrospective event replays.
- Assess real-world generalization, false alarm frequency, missed events and warning lead time.
- Build a documented interface for monitoring predictions and device health.
- Seek domain-expert review and appropriate authorization before any real-world safety deployment.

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
**Development stage:** Research prototype — trained ML v1 artifacts preserved; IoT testing and integrated validation ongoing.
