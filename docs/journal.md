## Journal

### Step 1 — Dataset inspection

Loaded `data/precision_agriculture_dataset.csv` read-only and confirmed `environmental_condition` exists as a 5-class target: Adverse (22.41%), Dry_Stress (23.71%), Heat_Stress (4.03%), High_Humidity (7.29%), Optimal (42.55%). No missing values, no duplicated rows, no duplicated timestamps, no out-of-range physical values. 30 sensors, 5 zones, 15000 rows, 32 columns. Timestamp is stored as string and must be parsed before temporal analysis. Irrigation columns (`irrigation_status`, `irrigation_amount_l`, `water_flow_rate_l_min`) are leakage suspects and need evidence before any removal.

### Step 2 — Cleaning decisions

Removed `irrigation_status`, `irrigation_amount_l` and `water_flow_rate_l_min` as target leakage: each gives dominant-class accuracy 0.6627 vs `environmental_condition`, and irrigation is On iff Dry_Stress. Kept `soil_moisture_pct` as a legitimate sensor predictor — Dry_Stress equals `soil_moisture_pct <= 35` for all 15000 rows. Kept `timestamp`, `latitude`, `longitude`, `sensor_node_id` and `field_zone` as metadata only, never predictors. Wrote `data_clean.csv` (15000 x 26), `data_metadata.csv`, `cleaning_decisions.csv` (6 decisions), `dataset_manifest.json` and `Exploratory_Data.csv`.

### Step 3 — Exploratory data analysis

Produced histograms, boxplots by target class, Pearson and Spearman correlation heatmaps, and a 2-component PCA plot (class separability), all in `figs/`. Computed VIF per predictor (high for air_temperature_c, solar_radiation_w_m2, evapotranspiration_mm — these are correlated composites), outlier counts per column via IQR and z-score, and global Isolation Forest (750) and LOF (750) outlier counts. No columns removed yet; VIF and outlier evidence will inform preprocessing choices in Phase 4.
