import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import cross_val_score, cross_val_predict
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("data/precision_agriculture_dataset.csv")
target = "environmental_condition"
random_state = 42
cv = 5

labels = sorted(df[target].unique())
print("Classes:", labels)
print("n_rows:", len(df))
print()

def dominant_class_acc(col, y):
    ct = pd.crosstab(df[col], y)
    return ct.max(axis=1).sum() / ct.values.sum()

def depth1_report(col_name, X_col, y):
    """Single-column depth-1 tree: threshold + aggregated CV confusion matrix."""
    raw = X_col.to_numpy().ravel()
    is_cat = False
    mapping = None
    try:
        X_enc = raw.astype(float).reshape(-1, 1)
    except (ValueError, TypeError):
        is_cat = True
        le = LabelEncoder()
        X_enc = le.fit_transform(raw.astype(str)).reshape(-1, 1)
        mapping = dict(zip(le.classes_, le.transform(le.classes_)))

    clf = DecisionTreeClassifier(max_depth=1, random_state=random_state)
    clf.fit(X_enc, y)

    threshold = float(clf.tree_.threshold[0])
    y_pred = cross_val_predict(clf, X_enc, y, cv=cv)
    cm = confusion_matrix(y, y_pred, labels=labels)
    acc = accuracy_score(y, y_pred)

    print(f"--- Depth-1 tree: {col_name} ---")
    if is_cat:
        print("category -> code mapping:", mapping)
        left_cats = [k for k, v in mapping.items() if v <= threshold]
        right_cats = [k for k, v in mapping.items() if v > threshold]
        print(f"split threshold = {threshold:.4f}")
        print(f"  LEFT (<= {threshold:.4f}): {left_cats}")
        print(f"  RIGHT (> {threshold:.4f}): {right_cats}")
    else:
        print(f"split threshold = {threshold:.4f}")
    print(f"CV accuracy (cv={cv}): {acc:.4f}")
    print("Confusion matrix (rows=true, cols=pred):")
    print("     " + " ".join(f"{l:>8}" for l in labels))
    for i, row in enumerate(cm):
        print(f"{labels[i]:>8} " + " ".join(f"{v:>8}" for v in row))
    print()

# 1. Crosstab irrigation_status vs target
print("=== 1. Crosstab: irrigation_status vs environmental_condition ===")
ct1 = pd.crosstab(df["irrigation_status"], df[target])
print(ct1.to_string())
print("dominant-class accuracy:", round(dominant_class_acc("irrigation_status", df[target]), 4))
print()

# 2. irrigation_amount_l > 0 and water_flow_rate_l_min > 0 vs target
df["irr_amount_pos"] = (df["irrigation_amount_l"] > 0).astype(int)
df["water_flow_pos"] = (df["water_flow_rate_l_min"] > 0).astype(int)

print("=== 2a. irrigation_amount_l > 0 vs environmental_condition ===")
ct2a = pd.crosstab(df["irr_amount_pos"], df[target])
print(ct2a.to_string())
print("dominant-class accuracy:", round(dominant_class_acc("irr_amount_pos", df[target]), 4))
print()

print("=== 2b. water_flow_rate_l_min > 0 vs environmental_condition ===")
ct2b = pd.crosstab(df["water_flow_pos"], df[target])
print(ct2b.to_string())
print("dominant-class accuracy:", round(dominant_class_acc("water_flow_pos", df[target]), 4))
print()

# 3. Depth-1 trees
print("=== 3. Depth-1 trees (threshold + CV confusion matrix) ===")
depth1_report("soil_moisture_pct", df["soil_moisture_pct"], df[target])
depth1_report("irrigation_status", df["irrigation_status"], df[target])
depth1_report("irrigation_amount_l", df["irrigation_amount_l"], df[target])
depth1_report("water_flow_rate_l_min", df["water_flow_rate_l_min"], df[target])

# 4. soil_moisture_pct min/max/median per class and per irrigation_status
print("=== 4a. soil_moisture_pct: min/max/median per environmental_condition ===")
print(df.groupby(target)["soil_moisture_pct"].agg(["min", "max", "median"]).round(3).to_string())
print()
print("=== 4b. soil_moisture_pct: min/max/median per irrigation_status ===")
print(df.groupby("irrigation_status")["soil_moisture_pct"].agg(["min", "max", "median"]).round(3).to_string())
print()

# 5. Depth-4 tree on all sensor columns (no irrigation, timestamp, coordinates)
sensor_cols = [
    "air_temperature_c", "relative_humidity_pct", "soil_temperature_c", "soil_moisture_pct",
    "soil_ph", "soil_ec_ds_m", "nitrogen_mg_kg", "phosphorus_mg_kg", "potassium_mg_kg",
    "atmospheric_pressure_hpa", "solar_radiation_w_m2", "light_intensity_lux",
    "wind_speed_m_s", "wind_direction_deg", "rainfall_mm", "leaf_wetness_pct",
    "co2_ppm", "evapotranspiration_mm", "battery_level_pct", "signal_strength_dbm",
]
X = df[sensor_cols]
y = df[target]

print("=== 5. Depth-4 tree on sensor columns (no irrigation/timestamp/coordinates) ===")
print("Features used:", sensor_cols)
print()

clf4 = DecisionTreeClassifier(max_depth=4, random_state=random_state)
clf4.fit(X, y)
print("Tree rules (export_text):")
print(export_text(clf4, feature_names=sensor_cols, max_depth=4))
print()

scores = cross_val_score(clf4, X, y, cv=cv)
print(f"CV accuracy (cv={cv}): mean={scores.mean():.4f} std={scores.std():.4f}")
print("per-fold:", [round(float(s), 4) for s in scores])
y_pred4 = cross_val_predict(clf4, X, y, cv=cv)
cm4 = confusion_matrix(y, y_pred4, labels=labels)
print("Aggregated CV confusion matrix (rows=true, cols=pred):")
print("     " + " ".join(f"{l:>8}" for l in labels))
for i, row in enumerate(cm4):
    print(f"{labels[i]:>8} " + " ".join(f"{v:>8}" for v in row))
