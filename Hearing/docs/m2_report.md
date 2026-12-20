# M2 report — do interpretable features *add* to HASPI on CPC2?

**Question.** B1 is the official CPC2 baseline: HASPI (better ear) → a fitted
S-shaped curve → predicted listener correctness. M2 asks whether adding
*interpretable* descriptors on top of HASPI lowers prediction error.

**Method (one shared fitter for every model).** All M2 models use the same link
as B1, but multivariate and penalised:

```
pred = 100 · sigmoid(X·w + b)
```

fitted by least squares on correctness with an L2 penalty on `w` only
(`scipy.optimize.minimize`, L-BFGS-B, analytic gradient). `X` is standardised on
the **train rows of each fold only**; the L2 strength is chosen by GroupKFold
over **listener** inside the training fold (never tuned on test). Official folds
`train.k → test.k` (unseen listeners *and* systems in every test fold). Bootstrap
CIs use the listener-clustered resampler imported from `cpc2_baselines`
(1000 resamples, seed 0), which resamples listeners within each fold.

Data used: **25,527** usable response rows over **13,140** signals, all three
folds; **897** pooled test rows. All 13,140 signals have complete M1 features, so
B0/B1/M1/M2* are scored on identical rows.

Feature sets (HASPI always included):

| Model | Features |
|-------|----------|
| B1chk | haspi (no penalty) — sanity twin of the official B1 |
| M2a   | haspi + audiogram descriptors `pta4, hf_slope, lf_pta, asym` |
| M2b   | M2a + 10 better-ear M1 speech-pattern features |
| M2c   | M2b + interactions `haspi·pta4`, `haspi·hf_slope` |

For reference: **B0** = train-mean, **B1** = official HASPI logistic
(`curve_fit`), **M1** = better-ear speech-pattern Ridge.

---

## Sanity check (gate)

Pooled RMSE: **B1 (official) = 28.6785**, **B1chk (sigmoid-LS) = 28.6785**,
`|diff| = 0.0000` ≤ 0.05. **PASS** — the shared fitter reproduces the official
HASPI baseline exactly on haspi-only, so the M2 comparisons are trustworthy and
are reported below.

---

## Results (pooled over 897 test rows)

| Model | RMSE | RMSE 95% CI | LCC | SRCC |
|-------|-----:|:-----------:|----:|-----:|
| B0 (mean)      | 40.733 | [38.80, 42.78] | 0.047 | 0.032 |
| M1 (Ridge)     | 36.316 | [34.53, 38.12] | 0.430 | 0.431 |
| **B1 (HASPI)** | **28.678** | **[26.93, 30.48]** | **0.721** | **0.733** |
| B1chk          | 28.678 | [26.93, 30.48] | 0.721 | 0.733 |
| M2a            | 28.463 | [26.90, 30.04] | 0.730 | 0.737 |
| **M2b** (best) | **28.303** | **[26.94, 29.64]** | 0.722 | 0.729 |
| M2c            | 28.381 | [26.97, 29.77] | 0.721 | 0.728 |

Per-fold RMSE (full numbers in `outputs/m2_metrics.csv`): the ranking is not
stable across folds — M2a/M2b/M2c beat B1 in fold 3 (e.g. M2c 26.04 vs B1 28.95)
but match or slightly trail it in folds 1–2. Pooled, every M2 model lands within
~0.4 RMSE of B1.

---

## Did the additions help? (judged by whether the bootstrap CI excludes 0)

Negative = lower RMSE = better. A difference is "real" only if its 95% CI
excludes 0. The haspi-only base rung is **B1chk** (the same fitter as the M2
models, validated against the official B1 above), so these isolate the effect of
*adding features* with the fitter held fixed.

| Step | ΔRMSE (point) | 95% CI | Verdict |
|------|:-------------:|:------:|---------|
| M2a − B1 (add audiogram)             | −0.216 | [−0.848, +0.366] | no clear effect |
| M2b − B1 (add audiogram + M1 feats)  | −0.376 | [−1.274, +0.532] | no clear effect |
| M2c − B1 (add everything)            | −0.298 | [−1.247, +0.645] | no clear effect |
| M2b − M2a (M1 feats over audiogram)  | −0.160 | [−0.750, +0.508] | no clear effect |
| M2c − M2b (add interactions)         | +0.078 | [−0.007, +0.164] | no clear effect |

**In plain words.**
- **Adding the audiogram descriptors (M2a):** the point estimate improves RMSE by
  0.22, but the CI straddles 0 — **no clear gain** over HASPI.
- **Adding the 10 speech-pattern features (M2b):** best point estimate of the lot
  (−0.38 vs HASPI, −0.16 vs M2a), and it also tightens the upper CI edge
  (29.64 vs HASPI's 30.48) — but both CIs still include 0, so **not a clear win**.
- **Adding the HASPI×audiogram interactions (M2c):** point estimate goes the wrong
  way (+0.08, i.e. very slightly worse than M2b) and its CI is essentially pinned
  to 0 — **no benefit**, so the interactions can be dropped.

**Bottom line:** on CPC2, none of the interpretable additions produce a
statistically clear reduction in correctness-prediction error over HASPI alone.
M2b is the best *point* model (RMSE 28.30 vs 28.68) and never significantly worse,
but the improvement is within listener-bootstrap noise. The speech-pattern
features **do not add** demonstrable predictive signal on top of HASPI at this
sample size; audiogram descriptors and interactions add nothing.

Where the small M2b edge comes from (RMSE by band, `m2_metrics.csv`): mostly the
hardest rows — **correctness = 0%** (M2b 39.0 vs B1 41.0) and
**moderately-severe** listeners (31.3 vs 33.2) — while it costs a little on the
easy **100%** rows (20.3 vs 19.3).

---

## Best model (M2b) — 5 largest standardized coefficients (mean over folds)

Standardized, so magnitude = relative influence; sign = direction on predicted
correctness.

| Feature | Coef | Reading |
|---------|-----:|---------|
| `haspi`                   | **+1.154** | dominant driver; higher HASPI → higher predicted correctness |
| `pause_ratio_be`          | +0.556 | more pausing → higher predicted correctness |
| `spectral_centroid_hz_be` | +0.279 | brighter spectrum → slightly higher |
| `f0_mean_hz_be`           | −0.220 | higher mean pitch → slightly lower |
| `modulation_depth_be`     | −0.215 | more modulation → slightly lower |

HASPI dominates by roughly 2×; the speech-pattern terms are secondary. (Note the
CV picked **heavy** L2 shrinkage for M2a/M2b — λ ≈ 3×10⁴–10⁵ in folds 1–3 — which
is itself evidence the extra features carry little independent signal; `λ` per
model per fold is in `m2_coefficients.csv`.)

---

## Warnings and errors, and how they were handled

- **Sanity gate:** implemented as a hard stop — if `|RMSE(B1chk) − RMSE(B1)| > 0.05`
  the script writes a note to `m2_metrics.csv`, prints why, and raises
  `SystemExit` without reporting M2 results. It **passed** (|diff| = 0.0000), so
  full results were produced.
- **Optimizer:** `fit_sigmoid_ls` warns if L-BFGS-B reports non-convergence. **No
  convergence warnings were raised** during the run ("No warnings captured").
- **No numpy/scipy runtime warnings** (overflow/divide) were raised; the sigmoid
  is implemented in the numerically stable branch-on-sign form.
- **Completeness:** `load_joined(allow_partial=False)` would abort if any signal
  lacked features; all 13,140 were present, so it ran on the full data.
- **No errors.** No `.wav` read warnings here (this stage reads only CSVs).

---

## Exact command to rerun

From `Hearing/python`, in the cpc2 venv:

```powershell
& "D:\My projects\venvs\cpc2\Scripts\python.exe" cpc2_m2_model.py
```

(Optional faster smoke test: append `--boot 100`; the default is 1000, seed 0.)

**Outputs written:** `Hearing/outputs/m2_predictions.csv` (897 rows:
fold, listener, system, severity, correctness, and B0/B1/M1/B1chk/M2a/M2b/M2c
predictions), `Hearing/outputs/m2_metrics.csv` (per-fold + pooled metrics with
CIs, the five difference CIs, and RMSE by severity/correctness band), and
`Hearing/outputs/m2_coefficients.csv` (standardized coefficients + intercept +
chosen λ, per model per fold). All three are git-ignored via `outputs/m2_*.csv`.
