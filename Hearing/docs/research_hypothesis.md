# CPC2 Intelligibility Study — Research Hypothesis & Evaluation Plan

**Contest:** TUIS Data Science Research Concept Contest (registration 25 Jan 2027)
**Dataset:** Clarity Prediction Challenge 2 (CPC2) — hearing-aid output signals + real
hearing-impaired listeners' word-correctness scores.

## Goal
Predict real hearing-impaired listeners' word correctness (`correctness`, 0–100 % words
correct) with an **interpretable (glass-box) model** built on acoustic speech-pattern
features, then use that model to **diagnose which blocks of our own hearing-aid DSP chain
help or hurt intelligibility**.

## Hypothesis
**H1.** Speech-pattern features extracted **after** simulating the listener's own hearing
loss (pyclarity **MSBG**, driven by that listener's audiogram) predict real intelligibility
**better** than the same features extracted from the raw hearing-aid output.

Rationale: intelligibility is determined by what the *listener* actually receives, not by the
clean device output. Features measured through a per-listener MSBG model should align more
closely with measured word correctness than features on the raw signal.

## Models to compare
| ID | Description |
|----|-------------|
| **B0** | Predict the train-set mean correctness (naive floor). |
| **B1** | Official CPC2 baseline: HASPI v2 → fitted logistic sigmoid. |
| **M1-raw** | Ridge regression on our features from the **raw** HA output. |
| **M1-heard** | Ridge regression on our features **after MSBG** simulation (per-listener). |
| **M2** | M1-heard **+** audiogram descriptors **+** audiogram×feature interactions (**+** HASPI). |

H1 is tested by comparing **M1-heard vs M1-raw**. The audiogram contribution is tested by
comparing **M2 vs M1-heard**.

## Evaluation plan
- **Splits:** official CPC2 splits, `train.N → eval.N` for `N = 1..3`; report the **average of
  the 3** folds. No tuning on eval.
- **Metrics:** RMSE, Pearson *r*, Spearman *ρ* (correctness vs prediction).
- **Uncertainty:** **listener-clustered bootstrap** 95 % confidence intervals (resample
  listeners, not individual utterances, to respect per-listener correlation).
- **Error analysis:** stratified by (a) **hearing-loss severity** (WHO 2021 grades) and
  (b) **hearing-aid system** (the `<SYSTEM>` field of each signal name).
- **Seeds:** all random operations use fixed seeds for reproducibility.

## Interpretation & honesty
The model is deliberately a glass-box (Ridge + standardised features + explicit interaction
terms) so each coefficient is a readable statement about which acoustic property drives
predicted intelligibility, which is what lets us then rank our own DSP blocks (C0–C4 ablation).

**A null result is still a valid, reportable result.** If H1 fails — i.e. M1-heard does **not**
beat M1-raw — that is itself a publishable finding: it would indicate that, for this dataset and
feature set, raw-output acoustics already capture the listener-relevant information, or that the
MSBG simulation does not add predictive signal beyond the audiogram descriptors in M2. We commit
to reporting the comparison regardless of direction.

## M2 result (2026-12-20)

**Plainly: adding raw-output interpretable features and audiogram descriptors to HASPI gave
no statistically clear improvement.** Every incremental step CI includes 0; the best variant
(M2b) improves pooled RMSE by only −0.38 vs B1, well within listener-bootstrap noise.

Fit as `pred = 100·sigmoid(X·w + b)` (least squares, L2 on `w`, L-BFGS-B), standardised on
train only, L2 chosen by GroupKFold over listener; official folds, 897 pooled test rows.
Base rung is B1chk (haspi-only, same fitter), validated against official B1 (pooled RMSE
28.6785 vs 28.6785, |diff| = 0.0000).

| Model | Features | RMSE | RMSE 95% CI | LCC | SRCC |
|-------|----------|-----:|:-----------:|----:|-----:|
| B1 (HASPI) | haspi | 28.678 | [26.93, 30.48] | 0.721 | 0.733 |
| M2a | haspi + audiogram (`pta4, hf_slope, lf_pta, asym`) | 28.463 | [26.90, 30.04] | 0.730 | 0.737 |
| **M2b** (best) | M2a + 10 raw-output speech-pattern feats | **28.303** | [26.94, 29.64] | 0.722 | 0.729 |
| M2c | M2b + `haspi·pta4`, `haspi·hf_slope` | 28.381 | [26.97, 29.77] | 0.721 | 0.728 |

Step CIs (negative = lower RMSE = better; "real" only if CI excludes 0):

| Step | ΔRMSE | 95% CI | Verdict |
|------|:-----:|:------:|---------|
| M2a − B1 (add audiogram)            | −0.216 | [−0.848, +0.366] | no clear effect |
| M2b − B1 (add audiogram + feats)    | −0.376 | [−1.274, +0.532] | no clear effect |
| M2c − B1 (add everything)           | −0.298 | [−1.247, +0.645] | no clear effect |
| M2b − M2a (feats over audiogram)    | −0.160 | [−0.750, +0.508] | no clear effect |
| M2c − M2b (add interactions)        | +0.078 | [−0.007, +0.164] | no clear effect |

Best model (M2b) — 5 largest standardized coefficients (mean over folds):

| Feature | Coef |
|---------|-----:|
| `haspi` | +1.154 |
| `pause_ratio_be` | +0.556 |
| `spectral_centroid_hz_be` | +0.279 |
| `f0_mean_hz_be` | −0.220 |
| `modulation_depth_be` | −0.215 |

**H1 is NOT tested yet.** M2's features came from the **raw** hearing-aid output, not from
MSBG-processed (per-listener "as heard") signals, so this says nothing about M1-heard vs
M1-raw. What M2 establishes is the **baseline for the H1 test**: M2b (haspi + audiogram +
raw-output features) is the reference that the MSBG-processed "as-heard" model must beat for
H1 to hold.
