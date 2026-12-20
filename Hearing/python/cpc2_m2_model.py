"""Model M2: do interpretable features ADD to HASPI for predicting CPC2 correctness?

Every M2 model shares ONE fitter -- an S-shaped link identical in form to the B1
baseline, but multivariate and penalised:

    pred = 100 * sigmoid(X @ w + b)

fitted by least squares on listener correctness with an L2 penalty on w only
(b is unpenalised), using scipy.optimize.minimize(L-BFGS-B) with an ANALYTIC
gradient. X is standardised on the TRAIN rows of each fold only. The L2 strength
is chosen by GroupKFold over LISTENER inside each training fold (no listener
leakage, never tuned on test). The official folds are used: train.k -> test.k.

Nothing is re-implemented that already exists: data loading + better-ear
construction come from cpc2_m1_model (load_joined, better_ear_matrix), the metrics
and the listener-clustered bootstrap come from cpc2_baselines (metrics,
listener_bootstrap), and B1 / M1 are produced with the very same imported
helpers (fit_b1, logistic, choose_alpha, Ridge) so every model is scored on
identical test rows.

Models, all through the shared sigmoid-LS fitter unless noted:
  B1chk : haspi only, no penalty. SANITY CHECK -- its pooled RMSE must match the
          official B1 (cpc2_baselines) within 0.05, else the run stops.
  M2a   : haspi + audiogram descriptors (pta4, hf_slope, lf_pta, asym).
  M2b   : M2a + the 10 better-ear M1 speech-pattern features.
  M2c   : M2b + interactions haspi*pta4 and haspi*hf_slope.

B0 (train mean), B1 (official HASPI logistic) and M1 (better-ear Ridge) are also
computed for reference, on the same rows.

Incremental ("step") CIs use B1chk as the haspi-only base rung, because every M2
model uses the same fitter as B1chk; holding the fitter fixed isolates the effect
of ADDING features. B1chk is validated against the official B1 first.

The listener bootstrap (1000 resamples, seed 0) is reused verbatim from
cpc2_baselines. That routine computes a paired RMSE difference keyed off the
literal column names "pred_b0"/"pred_b1" and returns it as
ci["rmse_b1_minus_b0"] = RMSE(pred_b1) - RMSE(pred_b0). To obtain an arbitrary
paired difference RMSE(hi) - RMSE(lo) from it without copying its resampling, we
feed it a two-column frame with pred_b0 := lo and pred_b1 := hi (see _diff_ci).
Because the routine reseeds to SEED=0 on every call, all differences are computed
on identical listener resamples and are therefore properly paired.

Run from Hearing/python inside the cpc2 venv:
    python cpc2_m2_model.py

Writes outputs/m2_predictions.csv, outputs/m2_metrics.csv, outputs/m2_coefficients.csv.
"""
from __future__ import annotations

import argparse
import warnings
from math import sqrt

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import cpc2_baselines as B
from cpc2_baselines import fit_b1, listener_bootstrap, logistic, metrics
from cpc2_m1_model import better_ear_matrix, choose_alpha, load_joined
from cpc2_data import OUT_DIR

SEED = 0
N_BOOT = 1000
AUD = ["pta4", "hf_slope", "lf_pta", "asym"]          # audiogram descriptors (better ear)
LAMBDAS = np.logspace(-2.0, 6.0, 17)                   # L2 grid for CV (wide; data loss is large)

# model name -> prediction column
PRED_COL = {"B0": "pred_b0", "B1": "pred_b1", "M1": "pred_m1", "B1chk": "pred_b1chk",
            "M2a": "pred_m2a", "M2b": "pred_m2b", "M2c": "pred_m2c"}
SIGMOID_MODELS = ["B1chk", "M2a", "M2b", "M2c"]         # models that use the shared fitter


# ----------------------------------------------------------------- shared sigmoid-LS fitter
def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def fit_sigmoid_ls(X: np.ndarray, y: np.ndarray, lam: float):
    """Least-squares fit of 100*sigmoid(Xw+b) to y with L2 penalty lam on w (not b).

    L-BFGS-B with analytic gradient. Returns (w, b).
      loss(w,b) = sum_i (100*sigmoid(z_i) - y_i)^2 + lam * ||w||^2 ,  z = Xw + b
      dloss/dz_i = 2*(p_i - y_i) * 100 * s_i(1 - s_i)
    """
    n, d = X.shape

    def obj(theta):
        w = theta[:d]
        b = theta[d]
        z = X @ w + b
        s = _sigmoid(z)
        p = 100.0 * s
        r = p - y
        loss = float(r @ r + lam * (w @ w))
        g = 2.0 * r * (100.0 * s * (1.0 - s))          # dloss/dz, per row
        grad = np.empty(d + 1, dtype=np.float64)
        grad[:d] = X.T @ g + 2.0 * lam * w
        grad[d] = float(g.sum())
        return loss, grad

    m = float(np.clip(np.mean(y) / 100.0, 1e-3, 1.0 - 1e-3))
    theta0 = np.zeros(d + 1, dtype=np.float64)
    theta0[d] = np.log(m / (1.0 - m))                   # init intercept at base rate
    res = minimize(obj, theta0, jac=True, method="L-BFGS-B",
                   options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8})
    if not res.success:
        warnings.warn(f"fit_sigmoid_ls did not fully converge (lam={lam:g}): {res.message}")
    return res.x[:d], float(res.x[d])


def _predict_sigmoid(scaler, w, b, X):
    return np.clip(100.0 * _sigmoid(scaler.transform(X) @ w + b), 0.0, 100.0)


def choose_lambda(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    """Pick the L2 strength by GroupKFold-over-listener CV RMSE inside the train set."""
    n_groups = len(np.unique(groups))
    if n_groups < 2:
        return float(LAMBDAS[len(LAMBDAS) // 2])
    gkf = GroupKFold(n_splits=min(5, n_groups))
    best_lam, best_rmse = float(LAMBDAS[0]), np.inf
    for lam in LAMBDAS:
        rmses = []
        for tr_i, va_i in gkf.split(X, y, groups=groups):
            w, b = fit_sigmoid_ls(X[tr_i], y[tr_i], float(lam))
            p = np.clip(100.0 * _sigmoid(X[va_i] @ w + b), 0.0, 100.0)
            rmses.append(sqrt(float(np.mean((y[va_i] - p) ** 2))))
        mr = float(np.mean(rmses))
        if mr < best_rmse:
            best_rmse, best_lam = mr, float(lam)
    return best_lam


# ----------------------------------------------------------------- feature construction
def build_X(frame: pd.DataFrame, model: str, names: list[str]) -> tuple[np.ndarray, list[str]]:
    """Design matrix + column names for a given model. HASPI is always the first column."""
    parts = [frame[["haspi"]].to_numpy(dtype=np.float64)]
    cols = ["haspi"]
    if model in ("M2a", "M2b", "M2c"):
        parts.append(frame[AUD].to_numpy(dtype=np.float64))
        cols += AUD
    if model in ("M2b", "M2c"):
        parts.append(better_ear_matrix(frame, names))   # 10 better-ear M1 features
        cols += [f"{n}_be" for n in names]
    if model == "M2c":
        h = frame["haspi"].to_numpy(dtype=np.float64)
        inter = np.column_stack([h * frame["pta4"].to_numpy(dtype=np.float64),
                                 h * frame["hf_slope"].to_numpy(dtype=np.float64)])
        parts.append(inter)
        cols += ["haspi*pta4", "haspi*hf_slope"]
    return np.column_stack(parts), cols


# ----------------------------------------------------------------- bootstrap difference helper
def _diff_ci(pooled: pd.DataFrame, hi_col: str, lo_col: str) -> np.ndarray:
    """95% CI for RMSE(hi) - RMSE(lo) via the imported listener bootstrap (reseeds to 0)."""
    bd = pooled[["fold", "listener", "correctness"]].copy()
    bd["pred_b0"] = pooled[lo_col].to_numpy()
    bd["pred_b1"] = pooled[hi_col].to_numpy()
    ci = listener_bootstrap(bd, ["pred_b0", "pred_b1"])
    return ci["rmse_b1_minus_b0"]                        # = RMSE(hi) - RMSE(lo)


def _band_rmse(pooled: pd.DataFrame, group: pd.Series, model_cols: dict) -> pd.DataFrame:
    """RMSE of each model within each band (mirrors cpc2_baselines)."""
    def per_group(g):
        out = {"n": len(g)}
        for name, col in model_cols.items():
            out[name] = float(np.sqrt(np.mean((g["correctness"] - g[col]) ** 2)))
        return pd.Series(out)
    return pooled.groupby(group, observed=True).apply(per_group, include_groups=False)


# ----------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description="Model M2: do interpretable features add to HASPI? (CPC2)")
    ap.add_argument("--boot", type=int, default=N_BOOT, help="bootstrap resamples (default 1000)")
    args = ap.parse_args()

    warnings.simplefilter("always")
    caught: list[str] = []

    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")

        df, names = load_joined(allow_partial=False)      # full data; raises if incomplete
        print(f"usable rows: {len(df)}   keys: {df['key'].nunique()}   "
              f"M1 features: {len(names)}   folds: {sorted(df['fold'].unique())}")

        preds, metric_rows, coef_rows, lam_rows = [], [], [], []

        for k in sorted(df["fold"].unique()):
            tr = df[(df["fold"] == k) & (df["split"] == "train")]
            te = df[(df["fold"] == k) & (df["split"] == "test")].copy()
            if tr.empty or te.empty:
                print(f"fold {k}: skipped (train {len(tr)}, test {len(te)})")
                continue
            ytr = tr["correctness"].to_numpy(dtype=np.float64)

            # --- B0: train mean --------------------------------------------------
            te["pred_b0"] = float(ytr.mean())

            # --- B1: official HASPI logistic (imported recipe) -------------------
            a, b = fit_b1(tr["haspi"].to_numpy(dtype=np.float64), ytr)
            te["pred_b1"] = np.clip(logistic(te["haspi"].to_numpy(dtype=np.float64), a, b), 0.0, 100.0)

            # --- M1: better-ear speech-pattern Ridge (imported helpers) ----------
            Xtr_m1, Xte_m1 = better_ear_matrix(tr, names), better_ear_matrix(te, names)
            sc_m1 = StandardScaler().fit(Xtr_m1)
            alpha = choose_alpha(sc_m1.transform(Xtr_m1), ytr, tr["listener"].to_numpy())
            ridge = Ridge(alpha=alpha).fit(sc_m1.transform(Xtr_m1), ytr)
            te["pred_m1"] = np.clip(ridge.predict(sc_m1.transform(Xte_m1)), 0.0, 100.0)

            # --- B1chk / M2a / M2b / M2c: the shared sigmoid-LS fitter ------------
            for model in SIGMOID_MODELS:
                Xtr, cols = build_X(tr, model, names)
                Xte, _ = build_X(te, model, names)
                scaler = StandardScaler().fit(Xtr)        # standardize on TRAIN only
                Xtr_s = scaler.transform(Xtr)
                lam = 0.0 if model == "B1chk" else choose_lambda(Xtr_s, ytr, tr["listener"].to_numpy())
                w, b_ = fit_sigmoid_ls(Xtr_s, ytr, lam)
                te[PRED_COL[model]] = _predict_sigmoid(scaler, w, b_, Xte)
                lam_rows.append({"model": model, "fold": int(k), "lambda": lam})
                coef_rows.append({"model": model, "fold": int(k), "feature": "(intercept)", "coef": b_})
                for cname, cval in zip(cols, w):
                    coef_rows.append({"model": model, "fold": int(k), "feature": cname, "coef": float(cval)})

            preds.append(te)
            y = te["correctness"].to_numpy(dtype=np.float64)
            for mname, col in PRED_COL.items():
                metric_rows.append({"model": mname, "fold": int(k), "n_test": len(te),
                                    **metrics(y, te[col].to_numpy())})
            lam_str = "  ".join(f"{m}:{next(r['lambda'] for r in lam_rows if r['model'] == m and r['fold'] == k):g}"
                                for m in SIGMOID_MODELS if m != "B1chk")
            print(f"fold {k}: train {len(tr)}  test {len(te)}  M1 alpha={alpha:g}  "
                  f"B1 a={a:.2f} b={b:.2f}  lambdas[{lam_str}]")

        if not preds:
            print("No fold has both train and test rows.")
            return

        pooled = pd.concat(preds, ignore_index=True)
        y = pooled["correctness"].to_numpy(dtype=np.float64)
        pooled_rmse = {}
        for mname, col in PRED_COL.items():
            mt = metrics(y, pooled[col].to_numpy())
            pooled_rmse[mname] = mt["rmse"]
            metric_rows.append({"model": mname, "fold": "pooled", "n_test": len(pooled), **mt})

        # ---------------- SANITY CHECK: B1chk must match the official B1 ----------
        gap = abs(pooled_rmse["B1chk"] - pooled_rmse["B1"])
        print(f"\n[SANITY] pooled RMSE  B1(official)={pooled_rmse['B1']:.4f}  "
              f"B1chk(sigmoid-LS)={pooled_rmse['B1chk']:.4f}  |diff|={gap:.4f}")
        if gap > 0.05:
            # Stop: write the three CSVs that exist so far is NOT done; emit only a note.
            msg = (f"SANITY CHECK FAILED: |RMSE(B1chk) - RMSE(B1)| = {gap:.4f} > 0.05. "
                   f"The shared sigmoid-LS fitter does not reproduce the official HASPI "
                   f"baseline on haspi-only, so the M2 comparisons would not be trustworthy. "
                   f"No M2 results are reported.")
            print("\n" + "=" * 70 + f"\n{msg}\n" + "=" * 70)
            pd.DataFrame(metric_rows).to_csv(OUT_DIR / "m2_metrics.csv", index=False)
            caught[:] = [str(w.message) for w in wlist]
            raise SystemExit(msg)

        table = pd.DataFrame(metric_rows)
        print("\n[Per fold and pooled]  (RMSE lower better; LCC/SRCC higher better)")
        print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

        # ---------------- bootstrap CIs (1000 resamples, seed 0) ------------------
        B.N_BOOT, B.SEED = int(args.boot), SEED
        all_cols = list(PRED_COL.values())
        ci_all = listener_bootstrap(pooled, all_cols)      # per-model RMSE/LCC/SRCC CIs

        # vs-B1 and step differences (B1chk is the haspi-only base rung)
        diffs = {
            "M2a - B1": _diff_ci(pooled, "pred_m2a", "pred_b1chk"),
            "M2b - B1": _diff_ci(pooled, "pred_m2b", "pred_b1chk"),
            "M2c - B1": _diff_ci(pooled, "pred_m2c", "pred_b1chk"),
            "M2b - M2a": _diff_ci(pooled, "pred_m2b", "pred_m2a"),
            "M2c - M2b": _diff_ci(pooled, "pred_m2c", "pred_m2b"),
        }
        diff_point = {
            "M2a - B1": pooled_rmse["M2a"] - pooled_rmse["B1chk"],
            "M2b - B1": pooled_rmse["M2b"] - pooled_rmse["B1chk"],
            "M2c - B1": pooled_rmse["M2c"] - pooled_rmse["B1chk"],
            "M2b - M2a": pooled_rmse["M2b"] - pooled_rmse["M2a"],
            "M2c - M2b": pooled_rmse["M2c"] - pooled_rmse["M2b"],
        }

        print(f"\n[Pooled 95% CIs, listener bootstrap, {args.boot} resamples, seed {SEED}]")
        for mname, col in PRED_COL.items():
            c = ci_all[col]
            print(f"  {mname:6s} RMSE [{c['rmse'][0]:.2f}, {c['rmse'][1]:.2f}]  "
                  f"LCC [{c['lcc'][0]:.3f}, {c['lcc'][1]:.3f}]  SRCC [{c['srcc'][0]:.3f}, {c['srcc'][1]:.3f}]")

        print("\n[RMSE differences (negative = the first model has lower RMSE = better)]")
        for label, ci in diffs.items():
            excl0 = ci[1] < 0 or ci[0] > 0
            verdict = ("improves (CI excludes 0, better)" if ci[1] < 0
                       else "worsens (CI excludes 0)" if ci[0] > 0
                       else "no clear effect (CI includes 0)")
            print(f"  {label:11s} point {diff_point[label]:+.3f}  CI [{ci[0]:+.3f}, {ci[1]:+.3f}]  -> {verdict}")

        # ---------------- RMSE by band -------------------------------------------
        band_cols = {m: PRED_COL[m] for m in ["B0", "B1", "M1", "B1chk", "M2a", "M2b", "M2c"]}
        sev = _band_rmse(pooled, pooled["severity"], band_cols)
        cband = pd.cut(pooled["correctness"], [-0.1, 0.1, 99.9, 100.1], labels=["0%", "1-99%", "100%"])
        cor = _band_rmse(pooled, cband, band_cols)
        print("\n[Pooled RMSE by hearing-loss severity]")
        print(sev.to_string(float_format=lambda v: f"{v:.1f}"))
        print("\n[Pooled RMSE by true correctness]")
        print(cor.to_string(float_format=lambda v: f"{v:.1f}"))

        # ---------------- best model + top standardized coefficients -------------
        fitted = ["B1", "M1", "B1chk", "M2a", "M2b", "M2c"]
        best = min(fitted, key=lambda m: pooled_rmse[m])
        coef_df = pd.DataFrame(coef_rows)
        if best in SIGMOID_MODELS:
            bc = (coef_df[(coef_df["model"] == best) & (coef_df["feature"] != "(intercept)")]
                  .groupby("feature")["coef"].mean().reset_index())
            bc["abs"] = bc["coef"].abs()
            top5 = bc.sort_values("abs", ascending=False).head(5)
            print(f"\n[Best model = {best} (pooled RMSE {pooled_rmse[best]:.3f})] "
                  f"top-5 standardized coefficients (mean over folds):")
            for _, r in top5.iterrows():
                print(f"  {r['feature']:18s} {r['coef']:+.3f}")
        else:
            print(f"\n[Best model = {best} (pooled RMSE {pooled_rmse[best]:.3f})] "
                  f"(not a sigmoid-LS model; see m2_coefficients.csv)")

    caught[:] = sorted({f"{w.category.__name__}: {w.message}" for w in wlist})

    # ---------------- write outputs ----------------------------------------------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_cols = ["fold", "listener", "system", "severity", "correctness",
                "pred_b0", "pred_b1", "pred_m1", "pred_b1chk",
                "pred_m2a", "pred_m2b", "pred_m2c"]
    pooled[out_cols].to_csv(OUT_DIR / "m2_predictions.csv", index=False)

    # tidy long-format metrics CSV with a 'section' column
    rows = []
    for r in metric_rows:
        sec = "pooled" if r["fold"] == "pooled" else "per_fold"
        row = {"section": sec, "model": r["model"], "key": r["fold"], "n": r["n_test"],
               "rmse": r["rmse"], "lcc": r["lcc"], "srcc": r["srcc"],
               "rmse_lo": "", "rmse_hi": "", "lcc_lo": "", "lcc_hi": "", "srcc_lo": "", "srcc_hi": ""}
        if sec == "pooled":
            c = ci_all[PRED_COL[r["model"]]]
            row.update(rmse_lo=c["rmse"][0], rmse_hi=c["rmse"][1],
                       lcc_lo=c["lcc"][0], lcc_hi=c["lcc"][1],
                       srcc_lo=c["srcc"][0], srcc_hi=c["srcc"][1])
        rows.append(row)
    for label, ci in diffs.items():
        rows.append({"section": "diff", "model": label, "key": "pooled", "n": len(pooled),
                     "rmse": diff_point[label], "lcc": "", "srcc": "",
                     "rmse_lo": ci[0], "rmse_hi": ci[1],
                     "lcc_lo": "", "lcc_hi": "", "srcc_lo": "", "srcc_hi": ""})
    for section, band in (("rmse_by_severity", sev), ("rmse_by_correctness", cor)):
        for key, grow in band.iterrows():
            for m in band_cols:
                rows.append({"section": section, "model": m, "key": key, "n": int(grow["n"]),
                             "rmse": float(grow[m]), "lcc": "", "srcc": "",
                             "rmse_lo": "", "rmse_hi": "", "lcc_lo": "", "lcc_hi": "",
                             "srcc_lo": "", "srcc_hi": ""})
    pd.DataFrame(rows).to_csv(OUT_DIR / "m2_metrics.csv", index=False)

    coef_out = pd.DataFrame(coef_rows).merge(pd.DataFrame(lam_rows), on=["model", "fold"], how="left")
    coef_out.to_csv(OUT_DIR / "m2_coefficients.csv", index=False)

    if caught:
        print(f"\n[Warnings captured: {len(caught)}]")
        for w in caught:
            print("  " + w)
    else:
        print("\n[No warnings captured.]")

    print(f"\nWrote {OUT_DIR / 'm2_predictions.csv'}, {OUT_DIR / 'm2_metrics.csv'}, "
          f"{OUT_DIR / 'm2_coefficients.csv'}")


if __name__ == "__main__":
    main()
