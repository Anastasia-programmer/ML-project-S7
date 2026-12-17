# S7 ML mini-project — Precision agriculture monitoring

Master 1 Computer Science mini-project (academic year 2026–2027). Comparative study of classification models for environmental condition monitoring using IoT sensor data.

## Goal

Build a reproducible multi-class classification pipeline that predicts `environmental_condition` from agricultural sensor measurements. Part 1 (current scope, workflow phases 1–4 up to Step 11) covers:

1. Inspecting and auditing the raw dataset without modifying it.
2. Cleaning the data and removing target-leaking columns with evidence.
3. Exploratory data analysis (distributions, correlations, PCA, outliers).
4. Spatial diagnostics showing that GroupKFold by sensor or zone is not valid for this dataset, so it is not run.

The final chronological test set is set aside and never used in Part 1. No hyperparameter tuning, final test evaluation, ablation or SHAP in this part.

Target column: `environmental_condition` (5 classes): Adverse 22.41%, Dry_Stress 23.71%, Heat_Stress 4.03%, High_Humidity 7.29%, Optimal 42.55%. Confirmed present in the dataset.

Random seed: `random_state=42` everywhere.

## Folders

| Folder | Contents |
|--------|----------|
| `Data/` | Raw dataset `precision_agriculture_dataset.csv` (read-only, never modified), plus `data_clean.csv`, `data_metadata.csv`, `dataset_manifest.json`, `Exploratory_Data.csv` |
| `Source_Code/` | Numbered scripts: `01_inspect.py`, `02_leakage_check.py`, `03_clean.py`, `04_spatial_diagnostics.py` |
| `Results/Tables/` | `data_quality_report.csv`, `cleaning_decisions.csv`, `spatial_diagnostics.csv`, `sensor_zone_cross_tab.csv`, `spatial_group_decision.md` |
| `Results/Figures/` | `class_distribution.png` |
| `docs/` | `project.txt`, `workflow.txt`, `journal.md`, `questions.md` |
| `figs/` | Exploratory figures from Step 3 (histograms, boxplots, Pearson/Spearman heatmaps, PCA plot) |

Top-level files (`data_clean.csv`, `data_metadata.csv`, `Exploratory_Data.csv`, `class_distribution.csv`, `class_distribution.png`, `data_quality_report.csv`, `cleaning_decisions.csv`, `dataset_manifest.json`) are older copies left in place pending deletion approval (see below).

## Run order (Part 1, phases 1–4)

Run from the project root:

1. `python Source_Code/01_inspect.py` — inspects the raw dataset read-only, asserts `environmental_condition` exists, reports dtypes, target distribution, missing values, duplicates, invalid physical-range values and timestamp checks; writes `Results/Tables/data_quality_report.csv`.
2. `python Source_Code/02_leakage_check.py` — leakage diagnostics: crosstabs of irrigation columns vs target, depth-1 trees on `soil_moisture_pct`, `irrigation_status`, `irrigation_amount_l`, `water_flow_rate_l_min`, one depth-4 tree on the 20 sensor columns.
3. `python Source_Code/03_clean.py` — inserts permanent `row_id`, drops `irrigation_status`, `irrigation_amount_l`, `water_flow_rate_l_min` as target leakage, keeps `soil_moisture_pct`, moves metadata columns (`timestamp`, `latitude`, `longitude`, `sensor_node_id`, `field_zone`) to metadata only; writes `Data/data_clean.csv`, `Data/data_metadata.csv`, `Data/dataset_manifest.json`, `Data/Exploratory_Data.csv`, `Results/Tables/cleaning_decisions.csv`, `Results/Figures/class_distribution.png`.
4. `python Source_Code/04_spatial_diagnostics.py` — joins cleaned data with metadata on `row_id`; writes `Results/Tables/spatial_diagnostics.csv`, `Results/Tables/sensor_zone_cross_tab.csv`, `Results/Tables/spatial_group_decision.md`; decides not to run GroupKFold by sensor or zone.

## Removed columns and why

Three irrigation columns were removed as target leakage (evidence shown before removal, per `docs/journal.md` and `Results/Tables/cleaning_decisions.csv`):

| Column | Reason | Evidence |
|--------|--------|----------|
| `irrigation_status` | Reveals the target directly | Dominant-class accuracy 0.6627 vs `environmental_condition`; irrigation On iff Dry_Stress |
| `irrigation_amount_l` | Reveals the target directly | Dominant-class accuracy 0.6627 vs `environmental_condition` |
| `water_flow_rate_l_min` | Reveals the target directly | Dominant-class accuracy 0.6627 vs `environmental_condition` |

`soil_moisture_pct` is kept as a legitimate predictor: Dry_Stress equals `soil_moisture_pct <= 35` for all 15000 rows, but moisture is a real sensor measurement available at prediction time, not a definition of the target.

Metadata columns `timestamp`, `latitude`, `longitude`, `sensor_node_id`, `field_zone` are kept in `data_metadata.csv` only, never used as predictors.

## Open questions

Recorded in `docs/questions.md`:

1. **PM2.5 wording** — `docs/workflow.txt` mentions "PM2.5" in Steps 11.1 and 11.4. PM2.5 does not exist in the dataset and is unrelated to precision agriculture; this looks like a copy-paste error. Target confirmed as `environmental_condition`.
2. **Binome and models** — `CLAUDE.md` has placeholders `My group (binome): ____   My models: ____` to fill in before model assignment.
3. **Stratified CV fold count** — `docs/project.txt` §6.3.2 mandates 10 folds × 3 repeats; `docs/workflow.txt` Step 11.1 says 5 folds. Default: save the 10×3 splits, use 5 folds for Step 11 comparisons.
4. **Irrigation columns** — removal shown with evidence; awaiting instructor approval.
5. **Step 11 spatial validation arms** — GroupKFold by `sensor_node_id` and `field_zone` dropped with evidence (see `Results/Tables/spatial_group_decision.md`); confirm both arms stay dropped rather than run with a warning.

## Dependencies

See `requirements.txt` for exact library versions (scikit-learn, pandas, numpy, matplotlib, scipy, joblib, threadpoolctl). Only standard pandas and scikit-learn are used; no XGBoost, LightGBM, seaborn or imblearn are installed.

## Notes

- `data/precision_agriculture_dataset.csv` must never be modified.
- Permanent `row_id` preserved on every row.
- All learned transformations fitted on training folds only, inside a Pipeline.
- Chronological test set set aside before model selection; never used in Part 1.
- 24h gap is a TIME gap; splits are on timestamps, not raw rows.
