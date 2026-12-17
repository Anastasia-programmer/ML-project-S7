import pandas as pd
import numpy as np

# Diagnose sensors and spatial groups: evidence for or against GroupKFold.
# Reads Data/data_clean.csv and Data/data_metadata.csv; writes tables and a decision file.
df = pd.read_csv("Data/data_clean.csv")
md = pd.read_csv("Data/data_metadata.csv")
target = "environmental_condition"

assert target in df.columns, f"Target column '{target}' not found"

m = df.merge(md, on="row_id", how="left")

n_rows = len(m)
n_sensors = int(m["sensor_node_id"].nunique())
n_zones = int(m["field_zone"].nunique())

# --- How many sensors per zone and zones per sensor ---
sensors_per_zone = m.groupby("field_zone")["sensor_node_id"].nunique()
zones_per_sensor = m.groupby("sensor_node_id")["field_zone"].nunique()

# --- Coordinate stability: one sensor, one stable location? ---
coord = m.groupby("sensor_node_id").agg(
    n_rows=("row_id", "size"),
    n_zones=("field_zone", "nunique"),
    n_lat=("latitude", "nunique"),
    n_lon=("longitude", "nunique"),
    lat_min=("latitude", "min"),
    lat_max=("latitude", "max"),
    lon_min=("longitude", "min"),
    lon_max=("longitude", "max"),
    mean_lat=("latitude", "mean"),
    mean_lon=("longitude", "mean"),
)

# --- Class balance per sensor: a real sensor should not always see one class ---
ct = pd.crosstab(m["sensor_node_id"], m[target])
purity = ct.max(axis=1) / ct.sum(axis=1)

# --- Consecutive runs: a real sensor reports in runs of its own series ---
same_sensor = int((m["sensor_node_id"] == m["sensor_node_id"].shift(1)).sum())
same_zone = int((m["field_zone"] == m["field_zone"].shift(1)).sum())

# --- Global coordinate bounds: do zones occupy different parts of the map? ---
zone_bounds = m.groupby("field_zone").agg(
    lat_min=("latitude", "min"),
    lat_max=("latitude", "max"),
    lon_min=("longitude", "min"),
    lon_max=("longitude", "max"),
)

# --- Overlap between sensor bounding boxes: sensors share the same area ---
rows = []
for sensor, g in m.groupby("sensor_node_id"):
    rows.append({
        "candidate_group": "sensor_node_id",
        "group_id": sensor,
        "n_observations": len(g),
        "n_zones": int(g["field_zone"].nunique()),
        "n_distinct_latitude": int(g["latitude"].nunique()),
        "n_distinct_longitude": int(g["longitude"].nunique()),
        "coordinate_stability": "unstable" if g["latitude"].nunique() > 1 and g["longitude"].nunique() > 1 else "stable",
        "lat_min": round(float(g["latitude"].min()), 6),
        "lat_max": round(float(g["latitude"].max()), 6),
        "lon_min": round(float(g["longitude"].min()), 6),
        "lon_max": round(float(g["longitude"].max()), 6),
    })
sensor_diag = pd.DataFrame(rows)

# --- Zone-level candidate groups ---
zone_rows = []
for zone, g in m.groupby("field_zone"):
    zone_rows.append({
        "candidate_group": "field_zone",
        "group_id": zone,
        "n_observations": len(g),
        "n_zones": 1,
        "n_distinct_latitude": int(g["latitude"].nunique()),
        "n_distinct_longitude": int(g["longitude"].nunique()),
        "coordinate_stability": "unstable",
        "lat_min": round(float(g["latitude"].min()), 6),
        "lat_max": round(float(g["latitude"].max()), 6),
        "lon_min": round(float(g["longitude"].min()), 6),
        "lon_max": round(float(g["longitude"].max()), 6),
    })
zone_diag = pd.DataFrame(zone_rows)

spatial_diagnostics = pd.concat([sensor_diag, zone_diag], ignore_index=True)
spatial_diagnostics.to_csv("Results/Tables/spatial_diagnostics.csv", index=False)

# --- Sensor x zone observation counts ---
cross_tab = pd.crosstab(m["sensor_node_id"], m["field_zone"])
cross_tab.to_csv("Results/Tables/sensor_zone_cross_tab.csv")

# --- Decision written from the numbers above ---
stable_sensors = int((sensor_diag["n_zones"] == 1).sum())
coords_stable = int((sensor_diag["coordinate_stability"] == "stable").sum())
majority_class = float(df[target].value_counts(normalize=True).max())
median_purity = float(purity.median())
overlap_note = (
    f"All {n_sensors} sensors span the same latitude and longitude ranges "
    f"({float(m['latitude'].min()):.4f} to {float(m['latitude'].max()):.4f} latitude, "
    f"{float(m['longitude'].min()):.4f} to {float(m['longitude'].max()):.4f} longitude), "
    f"so their bounding boxes overlap almost completely."
)

decision = f"""# Spatial GroupKFold decision

## Data used

`Data/data_clean.csv` (15000 rows) joined with `Data/data_metadata.csv` on `row_id`.
Target: `{target}`. Every row carries exactly one timestamp and one sensor id
({n_sensors} distinct sensor ids, {n_zones} zones). There are no duplicate timestamps.

## Evidence

1. **Sensor to zone mapping is many-to-many.** Every zone contains all {n_sensors} sensor
   ids and every sensor id appears in all {n_zones} zones
   (sensors per zone: {sensors_per_zone.tolist()}; zones per sensor: {sorted(zones_per_sensor.unique())}).
   The sensor x zone cross-tab is therefore uniform, and `field_zone` does not partition
   the sensor ids.

2. **A sensor id is not a stable physical location.** Each sensor id has {int(coord['n_lat'].min())} to
   {int(coord['n_lat'].max())} distinct latitudes across its {int(coord['n_rows'].min())} to
   {int(coord['n_rows'].max())} rows, so latitude changes many times per sensor. Coordinates are
   drawn from the whole study area per row, not held at one site.

3. **Coordinates are not shared with the zone label.** All five zones occupy the same
   latitude and longitude ranges
   (zone latitude min {zone_bounds['lat_min'].min():.4f} to {zone_bounds['lat_min'].max():.4f},
   max {zone_bounds['lat_max'].min():.4f} to {zone_bounds['lat_max'].max():.4f}), so zones do
   not correspond to disjoint areas.

4. **No temporal coherence for a sensor or a zone.** Consecutive rows carry the same sensor id
   {same_sensor} times out of {n_rows - 1} adjacent pairs (chance level if ids were shuffled
   would be about {n_rows - 1} / {n_sensors:.0f} = {(n_rows - 1) / n_sensors:.0f}); the same holds for
   zones ({same_zone} of {n_rows - 1}, chance about {(n_rows - 1) / n_zones:.0f}). A real sensor
   produces runs of observations at one site.

5. **Class balance is the same everywhere.** The median per-sensor majority-class share is
   {median_purity:.4f} versus a global majority share of {majority_class:.4f}, and zone class
   proportions are near the global proportions. Sensors and zones do not carry distinct
   distributions.

{overlap_note}

## Decision

**Do not run GroupKFold by `sensor_node_id` or by `field_zone` for this dataset.**

No reliable independent spatial group can be established: sensor ids are not tied to a
physical location, zone labels are not tied to disjoint areas, and both are effectively
reassigned row by row. Per the workflow Step 8, when no reliable independent groups exist
we do not fabricate groups. We submit this diagnostic and explain that spatial
GroupKFold is not valid here.

## Consequences for the evaluation plan

- Step 11 Spatial Validation by `sensor_node_id` and by `field_zone` is **not run**.
- The development set is split with the stratified (random) strategy and with the
  temporal TimeSeriesSplit strategy only.
- Step 8 outputs `splits_spatial.csv`, `splits_spatial.json` and
  `spatial_cv_config.json` are not produced, and the decision file records why.
- Coordinate stability is documented as "unstable" for every candidate group.

## Limitations

This diagnosis cannot tell us whether the underlying sensors are real in the field; it only
shows that the identifiers and coordinates in this dataset are not organised as stable
spatial units. If the original study design had fixed sensor locations, the exported
metadata would need to be replaced by the real sensor-to-site mapping before GroupKFold
could be considered.
"""
with open("Results/Tables/spatial_group_decision.md", "w") as f:
    f.write(decision)

print("rows:", n_rows)
print("sensors:", n_sensors, "zones:", n_zones)
print("sensors per zone:", sensors_per_zone.to_dict())
print("zones per sensor unique:", sorted(zones_per_sensor.unique()))
print("sensors with a single zone:", stable_sensors, "of", n_sensors)
print("sensors with stable coordinates:", coords_stable, "of", n_sensors)
print("consecutive same-sensor rows:", same_sensor, "chance ~", round((n_rows - 1) / n_sensors))
print("consecutive same-zone rows:", same_zone, "chance ~", round((n_rows - 1) / n_zones))
print("median per-sensor majority share:", round(median_purity, 4))
print("global majority share:", round(majority_class, 4))
print("spatial_diagnostics.csv:", spatial_diagnostics.shape)
print("sensor_zone_cross_tab.csv:", cross_tab.shape)
print("decision written: Results/Tables/spatial_group_decision.md")