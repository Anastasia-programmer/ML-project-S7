## Journal

### Step 1 — Dataset inspection

Loaded `data/precision_agriculture_dataset.csv` read-only and confirmed `environmental_condition` exists as a 5-class target: Adverse (22.41%), Dry_Stress (23.71%), Heat_Stress (4.03%), High_Humidity (7.29%), Optimal (42.55%). No missing values, no duplicated rows, no duplicated timestamps, no out-of-range physical values. 30 sensors, 5 zones, 15000 rows, 32 columns. Timestamp is stored as string and must be parsed before temporal analysis. Irrigation columns (`irrigation_status`, `irrigation_amount_l`, `water_flow_rate_l_min`) are leakage suspects and need evidence before any removal.

### Step 2 — Cleaning decisions

Removed `irrigation_status`, `irrigation_amount_l` and `water_flow_rate_l_min` as target leakage: each gives dominant-class accuracy 0.6627 vs `environmental_condition`, and irrigation is On iff Dry_Stress. Kept `soil_moisture_pct` as a legitimate sensor predictor — Dry_Stress equals `soil_moisture_pct <= 35` for all 15000 rows. Kept `timestamp`, `latitude`, `longitude`, `sensor_node_id` and `field_zone` as metadata only, never predictors. Wrote `data_clean.csv` (15000 x 26), `data_metadata.csv`, `cleaning_decisions.csv` (6 decisions), `dataset_manifest.json` and `Exploratory_Data.csv`.

### Step 2b — Rewrite cleaner under restructured layout

Rewrote `src/02_clean.py` as `Source_Code/03_clean.py` with the same cleaning decisions (remove `irrigation_status`, `irrigation_amount_l`, `water_flow_rate_l_min` as target leakage; keep `soil_moisture_pct`; metadata columns as metadata; permanent `row_id`), no hardcoded counts. Reads `Data/precision_agriculture_dataset.csv` (never modified); writes `Data/data_clean.csv`, `Data/data_metadata.csv`, `Data/dataset_manifest.json`, `Data/Exploratory_Data.csv`, `Results/Tables/cleaning_decisions.csv`, `Results/Figures/class_distribution.png`. Ran it: `data_clean.csv` (15000 x 26) and `data_metadata.csv` (15000 x 5) are identical to the old root-level files (same shape, columns, values) per pandas comparison. Timestamp frequency verified at 30 min; raw data file untouched.

### Step 3 — Exploratory data analysis

Produced histograms, boxplots by target class, Pearson and Spearman correlation heatmaps, and a 2-component PCA plot (class separability), all in `figs/`. Computed VIF per predictor (high for air_temperature_c, solar_radiation_w_m2, evapotranspiration_mm — these are correlated composites), outlier counts per column via IQR and z-score, and global Isolation Forest (750) and LOF (750) outlier counts. No columns removed yet; VIF and outlier evidence will inform preprocessing choices in Phase 4.

### Step 4 — Repository restructure

Created directories `Source_Code/`, `Data/`, `Results/Figures/`, `Results/Tables/`, `Report/` and `Presentation/`. Moved the raw CSV `data/precision_agriculture_dataset.csv` into `Data/` (read-only, never modified). Rewrote `src/01_inspect.py` as `Source_Code/01_inspect.py`, which asserts the target column `environmental_condition` exists, reports dtypes, target distribution, missing values, duplicated rows/timestamps, invalid physical-range values, and timestamp checks (30-minute frequency verified), and saves all sections to `Results/Tables/data_quality_report.csv`. Rewrote `src/00_leakage_diagnostics.py` as `Source_Code/02_leakage_check.py` (~40 lines: crosstabs of irrigation columns vs target, depth-1 trees on `soil_moisture_pct`/`irrigation_status`/`irrigation_amount_l`/`water_flow_rate_l_min`, one depth-4 tree on the 20 sensor columns). Ran both scripts from the project root; both completed without errors.

### Step 5 — Sensor and spatial diagnostics (Phase 2, Step 2)

Wrote `Source_Code/04_spatial_diagnostics.py`, which joins `Data/data_clean.csv` with `Data/data_metadata.csv` on `row_id` and writes `Results/Tables/spatial_diagnostics.csv` (35 rows: 30 sensor candidates + 5 zone candidates, with observation counts, zone counts, distinct coordinate counts, stability and bounding boxes), `Results/Tables/sensor_zone_cross_tab.csv` (30 x 5) and `Results/Tables/spatial_group_decision.md`. Evidence: every zone contains all 30 sensors and every sensor appears in all 5 zones; all 30 sensors have 478-553 rows but 478-553 distinct latitudes, so no sensor holds a stable location; no sensor has a single zone; consecutive rows share the same sensor 497 times out of 14999 (chance ~500) and the same zone 2993 times (chance ~3000), i.e. both identifiers are effectively reassigned row by row; median per-sensor majority-class share 0.4247 vs global 0.4255, so sensors/zones carry no class structure. Decision: **do not run GroupKFold by sensor_node_id or field_zone**; per workflow Step 8, no groups are fabricated, so `splits_spatial.*` and `spatial_cv_config.json` are not produced. This also settles the Step 11 spatial-validation arms: they are not run, leaving the stratified random and temporal TimeSeriesSplit strategies as the only two evaluated.
