# S7 ML mini-project: precision agriculture monitoring

Read docs/project.txt and docs/workflow.txt before doing anything.
Current scope is PART 1 only (workflow phases 1-4, up to Step 11).
No hyperparameter tuning, final test evaluation, ablation or SHAP yet.

## Task
- Data: data/precision_agriculture_dataset.csv (never modify it)
- Target: environmental_condition (multi-class). Confirm the column exists.
- The workflow mentions "PM2.5" in a few places. This looks like a copy-paste
  error: use the target above and list this in docs/questions.md.
- My group (binome): ____   My models: ____

## How to work
- One step at a time. Show me a short plan, wait for my OK, then code.
- Run every script. Every number in notes or reports must come from a file
  produced by our code. Never estimate or invent results.
- If the data contradicts the instructions, stop and tell me.
- After each step, explain in 5 lines what was done and why, and add the
  decision to docs/journal.md.

## Code style
- Simple pandas and scikit-learn that a Master 1 student can explain.
- Short scripts in src/, numbered (01_inspect.py, 02_clean.py, ...).
- Functions only where code repeats. No classes, logging frameworks, CLI
  parsers, config systems or defensive try/except.
- Short comments that say why, not what. No emojis, no banner comments.
- Plain matplotlib figures with titles and axis labels.
- random_state=42 everywhere.

## Leakage rules
- Keep a permanent row_id.
- Imputation, clipping, scaling, encoding, selection and resampling are fitted
  on training folds only, inside a Pipeline.
- Check every column for target leakage (irrigation columns especially) and
  show me the evidence before removing any.
- Set aside the chronological test set before model selection. Never use it
  in Part 1.
- The 24h gap is a TIME gap. If several sensors share timestamps, 48 rows is
  not 24 hours, so split on timestamps.
- Temporal folds: split unique timestamps, not raw rows.
- Lags are computed per sensor, from past values only.
- Use group CV only if the sensor/zone diagnostics justify it.

## Open points (ask the instructor)
- Step 6 says 10 folds x 3 repeats, Step 11.1 says 5 folds. Default: save
  the 10x3 splits, use 5 folds for the Step 11 comparisons.
- PM2.5 wording (see above).