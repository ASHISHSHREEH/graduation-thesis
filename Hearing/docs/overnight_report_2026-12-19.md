# Overnight report — 2026-12-19 (Model M1 feature extraction + model)

Autonomous run while you were asleep. No questions were asked; where something was
ambiguous I chose the safest option and noted it here. **Nothing was fixed silently** —
every environment/file problem is written down below.

Summary in one line: all five steps completed. The extraction finished cleanly
(13,140/13,140 signals, 0 errors). The M1 model ran on the full data and is a
**negative result**: the 10 interpretable better-ear speech-pattern features, fed to a
linear Ridge, are clearly *worse* than the HASPI B1 baseline at predicting CPC2
intelligibility (pooled RMSE 36.3 vs 28.7; difference CI entirely positive).

---

## What was done, step by step

### STEP 1 — feature script (DONE)
Created `Hearing/python/cpc2_m1_features.py`.
- One job per unique key `cec + ":" + signal` from `outputs/cpc2_index_haspi.csv`
  (13,140 keys). Audio path taken from the `path` column.
- Loads each signal with `load_audio_per_ear` (imported from `cpc2_features.py`), then
  for **each ear** calls `simulate_hearing(..., method="passthrough")` (identity today)
  and `extract_speech_patterns` (imported from `speech_pattern_assessment.py`). No
  feature maths is copied — the extractors are imported. No better-ear logic here.
- Output columns: `key`, `sim` (always `"none"`), then `<feature>_l` and `<feature>_r`
  for the 10 names in `speech_pattern_assessment.FEATURE_NAMES` (20 feature columns),
  then `seconds`, `error`.
- Same engineering as `cpc2_haspi_all.py`: `ProcessPoolExecutor`, `--workers`,
  `--limit`, resume (skips keys whose existing row has no error **and** no NaN
  features), one failing file is recorded in `error` and the run continues, and every
  finished row is appended to `outputs/m1_features.csv` and flushed to disk immediately.
- `--workers` is hard-capped at 5 inside the script.

`.gitignore` updated (see line-level diff below).

### STEP 2 — test (DONE, passed first attempt)
`python cpc2_m1_features.py --limit 20 --workers 2`
- **Seconds per signal:** ~0.26 s (one worker), min/mean/max 0.20/0.26/0.30.
- **Feature columns:** 20 (`<feature>_l` ×10, `<feature>_r` ×10), plus `key`, `sim`,
  `seconds`, `error`.
- **NaN columns:** none. **Constant columns across the 20 rows:** none. Left ≠ right
  on every signal (true stereo, not a mono duplicate).
- **Errors:** 0.
- **Estimated time for 13,140 at 5 workers:** ~0.26 s × 13,140 ÷ 5 ≈ 11 min predicted.
  (Actual was faster — see STEP 3.)

### STEP 3 — full detached run (DONE)
Launched with PowerShell `Start-Process`, cpc2 python, `--workers 5`, minimized
window, stdout → `outputs/m1_run.log`, stderr → `outputs/m1_run.err.log`, detached so
it survives this session.
- **Process ID: 19808.**
- 10-minute-style health check (taken at ~5,600 rows): rows increasing
  (2,519 → 5,627), **error rate 0.000 %** (well under the 1 % abort threshold),
  ~0.26 s/signal. No intervention was needed; the process was never stopped.
- **Final:** process exited on its own; **13,140 / 13,140** keys written, **0 errors**,
  0 rows with any NaN feature. Wall-clock ≈ 6–7 min at 5 workers (monitor detected exit
  at ~390 s; 30 s polling granularity). Total single-worker compute = 3,162 s.
- `outputs/m1_run.err.log` contains **10 lines, all** `WavFileWarning: Chunk (non-data)
  not understood, skipping it.` — harmless scipy warnings from the existing
  `scipy.io.wavfile.read` path in `cpc2_features.py`; no signal failed because of them.

### STEP 4 — model script (DONE) + full result
Created `Hearing/python/cpc2_m1_model.py`.
- Per official fold k: join `m1_features.csv` to the index on `key`; build a 10-dim
  **better-ear** feature vector per row by selecting `_l`/`_r` by the listener's
  `better_ear`; `StandardScaler` fit on **train only**; `Ridge` with `alpha` chosen by
  `GroupKFold` over **listener** inside the training set; predict test; clip to [0, 100].
- B1 (HASPI logistic) is refit per fold using `fit_b1`/`logistic` **imported** from
  `cpc2_baselines.py`, so M1 and B1 are scored on identical test rows.
- 95 % CIs via `cpc2_baselines.listener_bootstrap` (**imported, not copied**). The
  RMSE(M1)−RMSE(B1) CI is obtained from that same function by mapping M1→`pred_b1`,
  B1→`pred_b0` (documented in the script docstring and at the call site), so the paired
  difference uses identical resampling.
- `--allow-partial` prints a `PARTIAL - NOT A RESULT` banner and runs on finished keys.
  It was smoke-tested once with `--boot 100` on the partial file (see below). `--boot N`
  sets the resample count (default 1000).

**Full result** (`python cpc2_m1_model.py`, all 13,140 keys, 25,527 joined rows,
897 pooled test rows, 1000-resample bootstrap):

| fold | model | n_test | RMSE | LCC | SRCC |
|------|-------|-------:|-----:|----:|-----:|
| 1 | M1 ridge | 305 | 36.207 | 0.450 | 0.426 |
| 1 | B1 HASPI | 305 | 26.926 | 0.745 | 0.694 |
| 2 | M1 ridge | 294 | 35.922 | 0.486 | 0.460 |
| 2 | B1 HASPI | 294 | 30.130 | 0.693 | 0.712 |
| 3 | M1 ridge | 298 | 36.812 | 0.444 | 0.439 |
| 3 | B1 HASPI | 298 | 28.947 | 0.744 | 0.792 |
| **pooled** | **M1 ridge** | **897** | **36.316** | **0.430** | **0.431** |
| **pooled** | **B1 HASPI** | **897** | **28.678** | **0.721** | **0.733** |

Pooled 95 % CIs (listener bootstrap, 1000 resamples):
- M1 ridge: RMSE [34.53, 38.12], LCC [0.372, 0.496], SRCC [0.377, 0.492]
- B1 HASPI: RMSE [26.93, 30.48], LCC [0.694, 0.746], SRCC [0.700, 0.763]
- **RMSE(M1) − RMSE(B1): [6.21, 8.90] → B1 is better than M1** (whole CI > 0).

B1's pooled RMSE 28.678 matches the value in the last commit message, a good
consistency check that the baseline recipe was reproduced.

### STEP 5 — this report (DONE)

---

## What was NOT done, and why
- **No better-ear / `_better` columns in the feature CSV.** The brief said "No better-ear
  logic here"; the better-ear selection is done later in the model from the index's
  `better_ear` column. `cpc2_features.features_per_ear` (which would add `_better`) was
  therefore deliberately not used — only `load_audio_per_ear`, `simulate_hearing`, and
  `extract_speech_patterns` were reused.
- **No hearing-loss simulation.** `simulate_hearing` was left as passthrough and every
  row records `sim="none"`, as instructed. pyclarity MSBG was not touched.
- **No existing files modified** except `.gitignore`. Nothing deleted. Nothing installed.
  `clarity_CPC2_data/` untouched. No git add/commit/push. No power/system changes.
- **The `--allow-partial` smoke test did not exercise the Ridge/B1/bootstrap path at the
  moment it ran** — see the "decisions / things to flag" section; the full run later
  exercised that path completely.

---

## Files created or changed

**Created**
- `Hearing/python/cpc2_m1_features.py` — feature-extraction worker (STEP 1).
- `Hearing/python/cpc2_m1_model.py` — M1 model + B1 comparison (STEP 4).
- `Hearing/outputs/m1_features.csv` — 13,140 rows, 24 columns (gitignored).
- `Hearing/outputs/m1_run.log`, `Hearing/outputs/m1_run.err.log` — run logs (gitignored).
- `Hearing/docs/overnight_report_2026-12-19.md` — this report.

**Changed — `Hearing/.gitignore`** (inserted 3 lines after the existing
`outputs/*.exe` line, inside the "Generated large binary" block):

```
 outputs/*.wav
 outputs/*.exe
+
+# Model M1 feature-extraction outputs and run logs (large, regenerable)
+outputs/m1_*.csv
+outputs/m1_*.log
 outputs/hearing_aid_wav_test
```

(`m1_run.err.log` matches `outputs/m1_*.log`; `m1_features.csv` matches `outputs/m1_*.csv`.)

---

## Every error / environment problem (nothing fixed silently)

1. **cpc2 venv has no `matplotlib`.** `speech_pattern_assessment.py` does
   `import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt` at module
   load, so importing the extractor failed with `ModuleNotFoundError: matplotlib`. I was
   not allowed to install it.
   **Fix (not silent — documented in the script):** `cpc2_m1_features.py` injects a tiny
   stub for `matplotlib` and `matplotlib.pyplot` into `sys.modules` *before* importing the
   extractor. It is import-only: no plotting function is ever called, so the stub is never
   exercised. The stub runs in every spawned worker too (each re-imports the module).
   `cpc2_m1_model.py` sidesteps the problem entirely by deriving the feature names from the
   CSV column headers, so it never imports `speech_pattern_assessment`/matplotlib at all.

2. **cpc2 venv has no `imageio_ffmpeg`, and `ffmpeg` is not on PATH.** This only matters
   for non-WAV inputs (the ffmpeg decode fallback in `cpc2_features._decode_preserving_channels`).
   All 13,140 CPC2 signals are `.wav`, so that branch is never taken. No fix needed; recorded
   here for completeness.

3. **`WavFileWarning: Chunk (non-data) not understood, skipping it.`** Appears 10× in
   `m1_run.err.log`. These are scipy warnings emitted by the existing `wavfile.read` call in
   `cpc2_features.py` for WAVs with extra header chunks. They are warnings, not errors; every
   affected signal decoded and produced valid features (0 errors, 0 NaN overall).

4. **No errors in the feature extraction or the model run.** Error rate stayed at 0.000 %
   throughout; no file failed; the full result ran on the first attempt (0 of the 5 allowed
   retry attempts used).

`soundfile` is already installed in the venv, so nothing was installed.

---

## Run status (final)
- Process ID: **19808** (exited normally).
- Rows done: **13,140 / 13,140** unique keys. Errors: **0**. NaN-feature rows: **0**.
- Seconds per signal: ~0.24 s (one worker); ~6–7 min wall-clock at 5 workers.
- `outputs/m1_features.csv`: 13,140 data rows, columns
  `key, sim, <10 feats>_l, <10 feats>_r, seconds, error`.

---

## Exact commands

Run everything from `D:\My projects\thesis\Hearing\python` with the cpc2 venv python
`D:\My projects\venvs\cpc2\Scripts\python.exe`.

**Check progress (if a run is going):**
```
"D:\My projects\venvs\cpc2\Scripts\python.exe" -c "import pandas as pd; d=pd.read_csv(r'..\outputs\m1_features.csv', keep_default_na=False, na_values=['']); print('rows', len(d), 'errors', (d['error']!='').sum())"
```
or watch the log:
```
Get-Content ..\outputs\m1_run.log -Tail 5 -Wait
```

**Resume the extraction if it ever stops** (it skips finished keys automatically):
```
"D:\My projects\venvs\cpc2\Scripts\python.exe" cpc2_m1_features.py --workers 5
```
To relaunch it detached again (new PID):
```
Start-Process -FilePath "D:\My projects\venvs\cpc2\Scripts\python.exe" -ArgumentList "cpc2_m1_features.py","--workers","5" -WorkingDirectory "D:\My projects\thesis\Hearing\python" -RedirectStandardOutput "D:\My projects\thesis\Hearing\outputs\m1_run.log" -RedirectStandardError "D:\My projects\thesis\Hearing\outputs\m1_run.err.log" -WindowStyle Minimized -PassThru
```

**Run the model (already run successfully; this reproduces the table above):**
```
"D:\My projects\venvs\cpc2\Scripts\python.exe" cpc2_m1_model.py
```
Smoke test on a partial file (not a result):
```
"D:\My projects\venvs\cpc2\Scripts\python.exe" cpc2_m1_model.py --allow-partial --boot 100
```

---

## Decisions I made, and things that need your call

1. **M1 is clearly worse than B1 — this is a real finding, not a bug.** The 10
   interpretable speech-pattern features (better-ear, linear Ridge) do not capture CPC2
   intelligibility as well as HASPI. Decision for you: keep M1 as a documented baseline /
   interpretability contrast, or iterate (non-linear model, combine M1 features **with**
   HASPI, add the listener's audiogram as features, etc.). I did not iterate — the brief
   was to build and run M1, not to make it win.

2. **Ridge `alpha` hit the low end of the grid (0.01) in all three folds.** The CV wanted
   the least regularization available, which suggests the linear model is underfitting
   rather than overfitting — consistent with the weak result. The grid is
   `logspace(-2, 4, 13)`. I left it as-is (changing it would be tuning, not asked for).
   If you want, widening the grid below 0.01 or trying a richer model is the natural next
   step. Flagging so the boundary hit isn't mistaken for a converged optimum.

3. **matplotlib stub (problem #1 above).** It is a workaround for a missing package in the
   cpc2 venv, chosen because I could not install anything. If you'd rather, `pip install
   matplotlib` into `D:\My projects\venvs\cpc2` and the stub becomes dead code (harmless).

4. **The `--allow-partial` smoke test, at the moment it ran mid-extraction, saw only
   train-split keys** (the extraction fills train keys first; CEC2 test signals are
   distinct keys reached later), so all three folds were skipped for "no test rows" and the
   Ridge/B1/bootstrap path was not exercised by that specific smoke test. It *did* verify
   loading, joining, better-ear selection, and the partial banner. The full run afterward
   exercised the entire modeling + bootstrap path with no issue, so the code is confirmed
   working end-to-end. No action needed; noted for transparency.

5. **The model script writes no output CSV** (it only prints). The brief listed printed
   metrics + CIs, not an output file. Say the word if you want predictions/metrics saved to
   `outputs/` like `cpc2_baselines.py` does.
