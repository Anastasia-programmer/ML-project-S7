import pandas as pd

# Inspect the raw dataset without modifying it.
df = pd.read_csv("data/precision_agriculture_dataset.csv")

# Confirm the target column exists before anything else.
target = "environmental_condition"
assert target in df.columns, f"Target column '{target}' not found"

# Basic shape and types
n_rows, n_cols = df.shape
dtypes = df.dtypes.reset_index().rename(columns={"index": "column", 0: "dtype"})

# Target distribution (counts and percentages)
class_counts = df[target].value_counts().sort_index()
class_dist = pd.DataFrame({
    "class": class_counts.index,
    "count": class_counts.values,
    "percentage": (100 * class_counts.values / n_rows).round(2)
})

# Missing values per column
missing = df.isna().sum()
missing = missing[missing > 0].sort_values(ascending=False)
missing_report = pd.DataFrame({
    "column": missing.index,
    "missing_count": missing.values,
    "missing_percentage": (100 * missing.values / n_rows).round(2)
})

# Duplicated rows across all columns
dup_rows = int(df.duplicated().sum())

# Duplicated timestamps
dup_timestamps = int(df["timestamp"].duplicated().sum())

# Impossible values: physical range checks on key numeric columns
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
impossible_rows = []
for col, (lo, hi) in checks.items():
    if col in df.columns:
        bad = int(((df[col] < lo) | (df[col] > hi)).sum())
        if bad > 0:
            impossible_rows.append({"column": col, "out_of_range_count": bad})
impossible_df = pd.DataFrame(impossible_rows)

# Sensor and zone counts
n_sensors = int(df["sensor_node_id"].nunique()) if "sensor_node_id" in df.columns else None
n_zones = int(df["field_zone"].nunique()) if "field_zone" in df.columns else None

# Save reports
dtypes.to_csv("data_quality_report.csv", index=False)
class_dist.to_csv("class_distribution.csv", index=False)

print("shape:", (n_rows, n_cols))
print("target:", target)
print("classes:", class_counts.index.tolist())
print("duplicated rows:", dup_rows)
print("duplicated timestamps:", dup_timestamps)
print("n_sensors:", n_sensors)
print("n_zones:", n_zones)
if len(missing_report) > 0:
    print("missing columns:")
    print(missing_report.to_string(index=False))
else:
    print("missing: none")
if len(impossible_df) > 0:
    print("impossible values:")
    print(impossible_df.to_string(index=False))
else:
    print("impossible values: none")
