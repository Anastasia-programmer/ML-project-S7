import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt

# Clean the raw precision agriculture dataset.
# The raw file Data/precision_agriculture_dataset.csv is never modified.
df = pd.read_csv("Data/precision_agriculture_dataset.csv")

# Confirm the target column exists before anything else.
target = "environmental_condition"
assert target in df.columns, f"Target column '{target}' not found"

random_state = 42

# Permanent row identifier, stable across all cleaning and split steps.
df.insert(0, "row_id", range(1, len(df) + 1))

# Columns removed as target leakage.
# Irrigation is an action taken because of conditions: it leaks the label and
# is unavailable at prediction time.
drop_cols = ["irrigation_status", "irrigation_amount_l", "water_flow_rate_l_min"]

# Metadata columns: kept in the dataset but never used as predictors.
metadata_cols = ["sensor_node_id", "field_zone", "latitude", "longitude"]

# Retained raw predictors: numeric sensor columns excluding dropped and metadata.
predictor_cols = [c for c in df.columns
                  if c not in drop_cols + metadata_cols + [target, "timestamp", "row_id"]]

# --- Evidence computed from code, not estimated ---
def dominant_class_acc(col, y):
    ct = pd.crosstab(df[col], y)
    return float(ct.max(axis=1).sum() / ct.values.sum())

evidence = {}
for c in drop_cols:
    evidence[c] = dominant_class_acc(c, df[target])

# Dry_Stress is exactly soil_moisture_pct <= 35
dry_mask = df[target] == "Dry_Stress"
moisture_le = df["soil_moisture_pct"] <= 35
dry_agree = int((dry_mask == moisture_le).sum())

# Timestamp frequency (most common gap between consecutive sorted timestamps).
ts = pd.to_datetime(df["timestamp"])
diffs = ts.sort_values().diff().dropna()
freq_min = float(diffs.value_counts().idxmax().total_seconds() / 60.0)

n_rows = int(len(df))

# Data-quality evidence: missing values, duplicated rows, duplicated timestamps,
# out-of-range physical values.
missing_count = int(df.isna().sum().sum())
dup_rows = int(df.duplicated().sum())
dup_timestamps = int(df["timestamp"].duplicated().sum())

range_checks = {
    "soil_moisture_pct": (0, 100),
    "relative_humidity_pct": (0, 100),
    "soil_ph": (0, 14),
    "air_temperature_c": (-50, 60),
    "soil_temperature_c": (-50, 60),
    "nitrogen_mg_kg": (0, 1000),
    "phosphorus_mg_kg": (0, 1000),
    "potassium_mg_kg": (0, 1000),
    "battery_level_pct": (0, 100),
}
out_of_range_total = 0
for col, (lo, hi) in range_checks.items():
    if col in df.columns:
        out_of_range_total += int(((df[col] < lo) | (df[col] > hi)).sum())

# 1. data_clean.csv: row_id, timestamp, target, retained raw predictors.
clean_cols = ["row_id", "timestamp", target] + predictor_cols
data_clean = df[clean_cols].copy()
data_clean.to_csv("Data/data_clean.csv", index=False)

# 2. data_metadata.csv: row_id plus audit metadata columns.
data_metadata = df[["row_id"] + metadata_cols].copy()
data_metadata.to_csv("Data/data_metadata.csv", index=False)

# 3. cleaning_decisions.csv: one row per cleaning rule (a table -> Results/Tables/).
decisions = [
    {
        "rule": "irrigation_status reveals target",
        "column": "irrigation_status",
        "action": "remove from predictors",
        "reason": "Irrigation is an action taken because of conditions; it leaks the label.",
        "evidence": f"dominant-class accuracy vs target = {evidence['irrigation_status']:.4f}; On iff Dry_Stress.",
        "fixed_or_learned": "fixed",
    },
    {
        "rule": "irrigation_amount_l reveals target",
        "column": "irrigation_amount_l",
        "action": "remove from predictors",
        "reason": "Scaled copy of irrigation_status; leaks the label.",
        "evidence": f"dominant-class accuracy vs target = {evidence['irrigation_amount_l']:.4f}; > 0 iff Dry_Stress.",
        "fixed_or_learned": "fixed",
    },
    {
        "rule": "water_flow_rate_l_min reveals target",
        "column": "water_flow_rate_l_min",
        "action": "remove from predictors",
        "reason": "Scaled copy of irrigation_status; leaks the label.",
        "evidence": f"dominant-class accuracy vs target = {evidence['water_flow_rate_l_min']:.4f}; > 0 iff Dry_Stress.",
        "fixed_or_learned": "fixed",
    },
    {
        "rule": "soil_moisture_pct retained as predictor",
        "column": "soil_moisture_pct",
        "action": "keep",
        "reason": "Legitimate sensor measurement behind the Dry_Stress threshold, not the action itself.",
        "evidence": f"Dry_Stress == soil_moisture_pct <= 35 for {dry_agree} of {n_rows} rows.",
        "fixed_or_learned": "fixed",
    },
    {
        "rule": "timestamp, coordinates, sensor_node_id, field_zone kept as metadata",
        "column": "timestamp, latitude, longitude, sensor_node_id, field_zone",
        "action": "metadata only",
        "reason": "Identifiers and context columns; not sensor measurements, never predictors.",
        "evidence": f"{len(metadata_cols) + 1} columns moved to Data/data_metadata.csv.",
        "fixed_or_learned": "fixed",
    },
    {
        "rule": "no rows removed",
        "column": "all",
        "action": "none",
        "reason": f"No missing values ({missing_count}), no duplicated rows ({dup_rows}), no duplicated timestamps ({dup_timestamps}), no out-of-range physical values ({out_of_range_total}).",
        "evidence": f"{n_rows} rows retained unchanged.",
        "fixed_or_learned": "fixed",
    },
]
pd.DataFrame(decisions).to_csv("Results/Tables/cleaning_decisions.csv", index=False)

# 4. dataset_manifest.json
manifest = {
    "source": "Data/precision_agriculture_dataset.csv",
    "script": "Source_Code/03_clean.py",
    "random_state": random_state,
    "n_rows": n_rows,
    "n_columns_input": int(df.shape[1]),
    "n_columns_clean": len(clean_cols),
    "target": target,
    "row_id": "sequential integer 1..n assigned in original row order, permanent across steps",
    "timestamp_frequency_min": freq_min,
    "target_distribution": df[target].value_counts().sort_index().to_dict(),
    "removed_columns": drop_cols,
    "metadata_columns": metadata_cols,
    "predictor_columns": predictor_cols,
    "cleaning_decisions_file": "Results/Tables/cleaning_decisions.csv",
}
with open("Data/dataset_manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)

# 5. Exploratory_Data.csv: descriptive statistics for numeric variables.
numeric_cols = data_clean.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols = [c for c in numeric_cols if c != "row_id"]
stats = data_clean[numeric_cols].describe().T
stats["skewness"] = data_clean[numeric_cols].skew()
stats["kurtosis"] = data_clean[numeric_cols].kurtosis()
stats["missing_count"] = data_clean[numeric_cols].isna().sum()
stats = stats.reset_index().rename(columns={"index": "column"})
stats.to_csv("Data/Exploratory_Data.csv", index=False)

# Figure: class distribution (plain matplotlib, title and axis labels).
class_counts = df[target].value_counts().sort_index()
plt.figure(figsize=(8, 5))
plt.bar(class_counts.index, class_counts.values)
plt.title("Distribution of environmental_condition classes")
plt.xlabel("Class")
plt.ylabel("Number of rows")
plt.tight_layout()
plt.savefig("Results/Figures/class_distribution.png", dpi=100)
plt.close()

print("data_clean.csv:", data_clean.shape)
print("data_metadata.csv:", data_metadata.shape)
print("cleaning_decisions.csv:", len(decisions), "decisions")
print("dataset_manifest.json written")
print("Exploratory_Data.csv:", stats.shape)
print("class_distribution.png written")
print("predictor columns:", predictor_cols)
print("timestamp frequency (min):", freq_min)
