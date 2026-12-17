import pandas as pd
import numpy as np

# Inspect the raw dataset without modifying it.
df = pd.read_csv("../data/precision_agriculture_dataset.csv")

# Confirm the target column exists before anything else.
target = "environmental_condition"
assert target in df.columns, f"Target column '{target}' not found"

random_state = 42

n_rows, n_cols = df.shape

# 1. Data types
dtypes = df.dtypes.reset_index().rename(columns={"index": "column", 0: "dtype"})

# 2. Target distribution
class_counts = df[target].value_counts().sort_index()
class_dist = pd.DataFrame({
    "class": class_counts.index,
    "count": class_counts.values,
    "percentage": (100 * class_counts.values / n_rows).round(2)
})

# 3. Missing values per column
missing = df.isna().sum()
missing = missing[missing > 0].sort_values(ascending=False)
missing_report = pd.DataFrame({
    "column": missing.index,
    "missing_count": missing.values,
    "missing_percentage": (100 * missing.values / n_rows).round(2)
})

# 4. Duplicated rows and duplicated timestamps
dup_rows = int(df.duplicated().sum())
dup_timestamps = int(df["timestamp"].duplicated().sum())
duplicates_report = pd.DataFrame([{
    "duplicated_rows": dup_rows,
    "duplicated_timestamps": dup_timestamps,
}])

# 5. Invalid values: physical range checks on key numeric columns
checks = {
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
invalid_rows = []
for col, (lo, hi) in checks.items():
    if col in df.columns:
        bad = int(((df[col] < lo) | (df[col] > hi)).sum())
        invalid_rows.append({
            "column": col,
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "allowed_min": lo,
            "allowed_max": hi,
            "out_of_range_count": bad,
        })
invalid_df = pd.DataFrame(invalid_rows)

# 6. Timestamp checks: parse, order, gaps, frequency, duplicates
ts = pd.to_datetime(df["timestamp"])
ts_sorted = ts.sort_values().reset_index(drop=True)
diffs = ts_sorted.diff().dropna()
gaps = diffs[diffs != pd.Timedelta(minutes=30)]
timestamp_checks = pd.DataFrame([{
    "timestamp_parsed_ok": bool(ts.notna().all()),
    "chronological_in_original_order": bool((ts == ts_sorted).all()),
    "min_gap_minutes": float(diffs.min().total_seconds() / 60.0),
    "max_gap_minutes": float(diffs.max().total_seconds() / 60.0),
    "gaps_not_30min": int(len(gaps)),
    "duplicate_timestamps": dup_timestamps,
    "time_range_start": str(ts.min()),
    "time_range_end": str(ts.max()),
}])

n_sensors = int(df["sensor_node_id"].nunique()) if "sensor_node_id" in df.columns else None
n_zones = int(df["field_zone"].nunique()) if "field_zone" in df.columns else None

# Save everything into one report, section by section.
report_path = "Results/Tables/data_quality_report.csv"
with open(report_path, "w", newline="") as f:
    f.write(f"# shape: {n_rows} rows x {n_cols} columns\n")
    f.write(f"# target: {target}\n")
    f.write(f"# n_sensors: {n_sensors}, n_zones: {n_zones}\n")
    f.write("\n# section: dtypes\n")
    dtypes.to_csv(f, index=False)
    f.write("\n# section: target_distribution\n")
    class_dist.to_csv(f, index=False)
    f.write("\n# section: missing_values\n")
    missing_report.to_csv(f, index=False)
    f.write("\n# section: duplicates\n")
    duplicates_report.to_csv(f, index=False)
    f.write("\n# section: invalid_values\n")
    invalid_df.to_csv(f, index=False)
    f.write("\n# section: timestamp_checks\n")
    timestamp_checks.to_csv(f, index=False)

print("shape:", (n_rows, n_cols))
print("target:", target)
print("classes:", class_counts.index.tolist())
print("duplicated rows:", dup_rows)
print("duplicated timestamps:", dup_timestamps)
print("n_sensors:", n_sensors)
print("n_zones:", n_zones)
print("report written:", report_path)
