# Spatial GroupKFold decision

## Data used

`Data/data_clean.csv` (15000 rows) joined with `Data/data_metadata.csv` on `row_id`.
Target: `environmental_condition`. Every row carries exactly one timestamp and one sensor id
(30 distinct sensor ids, 5 zones). There are no duplicate timestamps.

## Evidence

1. **Sensor to zone mapping is many-to-many.** Every zone contains all 30 sensor
   ids and every sensor id appears in all 5 zones
   (sensors per zone: [30, 30, 30, 30, 30]; zones per sensor: [np.int64(5)]).
   The sensor x zone cross-tab is therefore uniform, and `field_zone` does not partition
   the sensor ids.

2. **A sensor id is not a stable physical location.** Each sensor id has 453 to
   553 distinct latitudes across its 453 to
   553 rows, so latitude changes many times per sensor. Coordinates are
   drawn from the whole study area per row, not held at one site.

3. **Coordinates are not shared with the zone label.** All five zones occupy the same
   latitude and longitude ranges
   (zone latitude min 10.8003 to 10.8026,
   max 13.1987 to 13.1997), so zones do
   not correspond to disjoint areas.

4. **No temporal coherence for a sensor or a zone.** Consecutive rows carry the same sensor id
   497 times out of 14999 adjacent pairs (chance level if ids were shuffled
   would be about 14999 / 30 = 500); the same holds for
   zones (2993 of 14999, chance about 3000). A real sensor
   produces runs of observations at one site.

5. **Class balance is the same everywhere.** The median per-sensor majority-class share is
   0.4247 versus a global majority share of 0.4255, and zone class
   proportions are near the global proportions. Sensors and zones do not carry distinct
   distributions.

All 30 sensors span the same latitude and longitude ranges (10.8003 to 13.1997 latitude, 78.5001 to 80.2998 longitude), so their bounding boxes overlap almost completely.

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
