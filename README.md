# Precision Agriculture Monitoring — Part 1 (Data Preparation & Diagnostics)

Master 1 Computer Science Mini-Project (2026–2027)  
**Task:** Multi-class classification of `environmental_condition` from IoT agricultural sensor data.  
**Random seed:** `42` (fixed across all stochastic checks).

## Project Scope (Current Phase)

This repository currently implements initial data auditing, target-leakage verification, deterministic cleaning, exploratory diagnostics, and spatial group validation:

1. **Read-only inspection** of the raw dataset (schema, types, class distribution, missing values, duplicates, physical range checks, and timestamp regularity).
2. **Target-leakage audit** verifying that irrigation variables act as post-label proxies for `environmental_condition`.
3. **Deterministic cleaning** with permanent `row_id` tracking and metadata separation (no imputation, scaling, resampling, or feature selection applied yet).
4. **Spatial diagnostics** assessing whether `sensor_node_id` or `field_zone` support valid `GroupKFold` cross-validation.
5. **EDA plots** producing histograms, boxplots, Pearson/Spearman heatmaps, and PCA visualization.

## Setup

```bash
pip install -r requirements.txt
```

## Execution Order

Run scripts from the project root in this exact order:

| Step | Script | Inputs | Outputs |
|------|--------|--------|---------|
| 1 | `python src/01_inspect.py` | `data/precision_agriculture_dataset.csv` | `Results/Tables/data_quality_report.csv` |
| 2 | `python src/02_leakage_check.py` | `data/precision_agriculture_dataset.csv` | Console output (crosstabs, trees) |
| 3 | `python src/03_clean.py` | `data/precision_agriculture_dataset.csv` | `data/data_clean.csv`, `data/data_metadata.csv`, `data/dataset_manifest.json`, `data/Exploratory_Data.csv`, `Results/Tables/cleaning_decisions.csv`, `Results/Tables/class_distribution.csv`, `Results/Figures/class_distribution.png` |
| 4 | `python src/04_spatial_diagnostics.py` | `data/data_clean.csv`, `data/data_metadata.csv` | `Results/Tables/spatial_diagnostics.csv`, `Results/Tables/sensor_zone_cross_tab.csv`, `Results/Tables/spatial_group_decision.md` |
| 5 | `python src/05_eda_plots.py` | `data/data_clean.csv` | `Results/Figures/histograms.png`, `boxplots.png`, `pearson_heatmap.png`, `spearman_heatmap.png`, `pca_plot.png` |

> **Note:** All paths use lowercase `data/` (not `Data/`). Scripts must be run from the project root.

## Repository Structure

```text
project/
├── data/
│   ├── precision_agriculture_dataset.csv   # Raw dataset (read-only, unmodified)
│   ├── data_clean.csv                      # Cleaned dataset (row_id, timestamp, target, 20 sensor features)
│   ├── data_metadata.csv                   # Audit metadata (row_id, sensor_node_id, field_zone, lat, lon)
│   ├── dataset_manifest.json               # Dataset schema, counts, and cleaning manifest
│   └── Exploratory_Data.csv                # Numeric summary statistics (skew, kurtosis, quartiles)
├── src/
│   ├── 01_inspect.py                       # Raw data quality audit
│   ├── 02_leakage_check.py                 # Crosstabs and shallow trees for leakage verification
│   ├── 03_clean.py                         # Deterministic cleaning and manifest generation
│   ├── 04_spatial_diagnostics.py           # Sensor/zone stability and overlap analysis
│   └── 05_eda_plots.py                     # EDA figures: histograms, boxplots, heatmaps, PCA
├── Results/
│   ├── Figures/                            # Class distribution, histograms, boxplots, heatmaps, PCA
│   └── Tables/                             # Quality report, cleaning decisions, spatial diagnostics
├── docs/                                   # Project notes, journal, and open questions
├── Report/                                 # Technical report (to be added)
├── Presentation/                           # Slides (to be added)
├── requirements.txt                        # Python dependencies
└── README.md
```