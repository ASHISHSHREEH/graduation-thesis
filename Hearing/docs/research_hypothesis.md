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
