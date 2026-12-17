import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import cross_val_score, cross_val_predict
from sklearn.metrics import confusion_matrix, accuracy_score

df = pd.read_csv("Data/precision_agriculture_dataset.csv")
target = "environmental_condition"
labels = sorted(df[target].unique())
random_state = 42
cv = 5


def dominant_class_acc(col, y):
    ct = pd.crosstab(df[col], y)
    return ct.max(axis=1).sum() / ct.values.sum()


print("=== 1. Crosstabs vs target ===")
for col in ["irrigation_status", "irrigation_amount_l", "water_flow_rate_l_min"]:
    ct = pd.crosstab(df[col], df[target])
    print(ct.to_string())
    print("dominant-class accuracy:", round(dominant_class_acc(col, df[target]), 4))
    print()


def depth1(col_name, X_col):
    raw = X_col.to_numpy().ravel()
    try:
        X_enc = raw.astype(float).reshape(-1, 1)
        mapping = None
    except (ValueError, TypeError):
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        X_enc = le.fit_transform(raw.astype(str)).reshape(-1, 1)
        mapping = dict(zip(le.classes_, le.transform(le.classes_)))

    clf = DecisionTreeClassifier(max_depth=1, random_state=random_state)
    clf.fit(X_enc, df[target])
    threshold = float(clf.tree_.threshold[0])
    y_pred = cross_val_predict(clf, X_enc, df[target], cv=cv)
    cm = confusion_matrix(df[target], y_pred, labels=labels)
    acc = accuracy_score(df[target], y_pred)

    print(f"--- Depth-1 tree: {col_name} ---")
    if mapping:
        print("category -> code mapping:", mapping)
        print(f"split threshold = {threshold:.4f}")
        print(f"  LEFT (<= {threshold:.4f}):", [k for k, v in mapping.items() if v <= threshold])
        print(f"  RIGHT (> {threshold:.4f}):", [k for k, v in mapping.items() if v > threshold])
    else:
        print(f"split threshold = {threshold:.4f}")
    print(f"CV accuracy (cv={cv}): {acc:.4f}")
    print("Confusion matrix (rows=true, cols=pred):")
    print("     " + " ".join(f"{l:>8}" for l in labels))
    for i, row in enumerate(cm):
        print(f"{labels[i]:>8} " + " ".join(f"{v:>8}" for v in row))
    print()


print("=== 2. Depth-1 trees ===")
depth1("soil_moisture_pct", df["soil_moisture_pct"])
depth1("irrigation_status", df["irrigation_status"])
depth1("irrigation_amount_l", df["irrigation_amount_l"])
depth1("water_flow_rate_l_min", df["water_flow_rate_l_min"])

print("=== 3. Depth-4 tree on sensor columns ===")
sensor_cols = [
    "air_temperature_c", "relative_humidity_pct", "soil_temperature_c", "soil_moisture_pct",
    "soil_ph", "soil_ec_ds_m", "nitrogen_mg_kg", "phosphorus_mg_kg", "potassium_mg_kg",
    "atmospheric_pressure_hpa", "solar_radiation_w_m2", "light_intensity_lux",
    "wind_speed_m_s", "wind_direction_deg", "rainfall_mm", "leaf_wetness_pct",
    "co2_ppm", "evapotranspiration_mm", "battery_level_pct", "signal_strength_dbm",
]
X = df[sensor_cols]
y = df[target]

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
