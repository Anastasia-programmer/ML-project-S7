## Open questions for the instructor

1. **PM2.5 wording** — `docs/workflow.txt` mentions "PM2.5" in Step 11.1 and Step 11.4 (objective: classify future PM2.5 observations; outlier rule about extreme PM2.5 values). PM2.5 does not exist in the dataset and is unrelated to precision agriculture (soil nutrients, moisture, temperature, humidity). This is a copy-paste error. Target confirmed as `environmental_condition` (multi-class). Confirm we should ignore PM2.5 references throughout.

2. **Binome and models** — `CLAUDE.md` has placeholders `My group (binome): ____   My models: ____`. Need these filled in before model assignment.

3. **Stratified CV fold count** — `docs/project.txt` §6.3.2 mandates 10 folds × 3 repeats; `docs/workflow.txt` Step 11.1 says 5 folds. CLAUDE.md open point: save 10×3 splits, use 5 folds for Step 11 comparisons. Confirm this is the intended approach.

4. **Irrigation columns** — `irrigation_status`, `irrigation_amount_l`, `water_flow_rate_l_min` are target-leakage suspects. Do not remove until evidence is shown and approved.

5. **Step 11 spatial validation arms** — `docs/workflow.txt` Step 11.3/11.4 prescribe GroupKFold by `sensor_node_id` and by `field_zone`. The Phase 2 Step 2 diagnostics show the metadata cannot support them: all 30 sensors appear in all 5 zones, each sensor has ~478-553 distinct latitudes (no stable location), and consecutive rows share a sensor only at chance level (497 of 14999). Question: do you want (a) both spatial arms dropped with this evidence as justification, or (b) the arms run anyway with a warning that the groups are not real locations?
