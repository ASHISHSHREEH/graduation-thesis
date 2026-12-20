"""Model M1: better-ear speech-pattern features -> Ridge -> CPC2 correctness.

For each official fold k (train.k -> test.k):
  * join outputs/m1_features.csv (per-ear features, one row per key) to the CPC2
    index on ``key`` (= cec:signal);
  * build a 10-dim BETTER-EAR feature vector per row by selecting the ``_l`` or
    ``_r`` column set according to the listener's ``better_ear`` (from the audiogram
    columns in the index);
  * standardize on the TRAIN rows only (StandardScaler);
  * fit Ridge, choosing alpha by GroupKFold over LISTENER inside the training set
    (so alpha is picked without listener leakage);
  * predict the test rows and clip to [0, 100].

Reports RMSE, LCC (Pearson) and SRCC (Spearman) per fold and pooled, plus 95% CIs
from the SAME listener-clustered bootstrap used by the baselines
(cpc2_baselines.listener_bootstrap, imported -- not re-implemented), and the CI of
RMSE(M1) - RMSE(B1) where B1 is the official HASPI logistic baseline.

B1 is refitted here exactly as in cpc2_baselines (fit_b1 / logistic, imported) so
M1 and B1 are compared on identical test rows.

Run from Hearing/python (cpc2 venv or any env with numpy/scipy/pandas/sklearn):
    python cpc2_m1_model.py                 # full result (needs all features done)
    python cpc2_m1_model.py --allow-partial --boot 100   # smoke test on partial file

--allow-partial runs on whatever keys are finished so far and prints a
"PARTIAL - NOT A RESULT" banner; its numbers must NOT be treated as findings.

NOTE on the bootstrap reuse: cpc2_baselines.listener_bootstrap keys its paired
RMSE-difference off the literal column names "pred_b0" and "pred_b1" and returns it
as ci["rmse_b1_minus_b0"] = RMSE(pred_b1) - RMSE(pred_b0). To get RMSE(M1)-RMSE(B1)
from the imported function without copying its resampling, we feed it a frame where
pred_b1 := M1 and pred_b0 := B1. Then ci["pred_b1"] holds M1's CIs, ci["pred_b0"]
holds B1's CIs, and ci["rmse_b1_minus_b0"] IS RMSE(M1) - RMSE(B1). This mapping is
applied in one place (see run()).
"""
from __future__ import annotations

import argparse
from math import sqrt

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import cpc2_baselines as B
from cpc2_baselines import fit_b1, listener_bootstrap, logistic, metrics
from cpc2_data import OUT_DIR

M1_CSV = OUT_DIR / "m1_features.csv"
INDEX_CSV = OUT_DIR / "cpc2_index_haspi.csv"
ALPHAS = np.logspace(-2.0, 4.0, 13)


def _feature_names(cols: list[str]) -> list[str]:
    """Base feature names in CSV order, inferred from the '<name>_l' columns."""
    return [c[:-2] for c in cols if c.endswith("_l") and (c[:-2] + "_r") in cols]


def load_joined(allow_partial: bool) -> tuple[pd.DataFrame, list[str]]:
    """Join finished M1 feature rows to the CPC2 index; return (df, feature_names)."""
    if not M1_CSV.exists():
        raise FileNotFoundError(f"{M1_CSV} not found -- run cpc2_m1_features.py first.")
    feats = pd.read_csv(M1_CSV, keep_default_na=False, na_values=[""])
    names = _feature_names(list(feats.columns))
    feat_cols = [f"{n}_l" for n in names] + [f"{n}_r" for n in names]

    good = (feats["error"].isna() | (feats["error"] == "")) & feats[feat_cols].notna().all(axis=1)
    feats = feats.loc[good, ["key"] + feat_cols].drop_duplicates("key", keep="last")

    idx = pd.read_csv(INDEX_CSV)
    idx["key"] = idx["cec"] + ":" + idx["signal"]
    df = idx.merge(feats, on="key", how="inner")

    need = feat_cols + ["correctness", "better_ear", "haspi"]
    df = df.dropna(subset=need).copy()

    if not allow_partial:
        n_keys_total = idx["key"].nunique()
        n_keys_have = df["key"].nunique()
        if n_keys_have < n_keys_total:
            raise SystemExit(
                f"Only {n_keys_have}/{n_keys_total} keys have features. The extraction "
                f"is not finished. Re-run with --allow-partial for a smoke test, or wait "
                f"for cpc2_m1_features.py to complete for the real result."
            )
    return df, names


def better_ear_matrix(df: pd.DataFrame, names: list[str]) -> np.ndarray:
    """Select _l or _r feature columns per row according to df['better_ear']."""
    L = df[[f"{n}_l" for n in names]].to_numpy(dtype=np.float64)
    R = df[[f"{n}_r" for n in names]].to_numpy(dtype=np.float64)
    use_left = (df["better_ear"].to_numpy() == "left")[:, None]
    return np.where(use_left, L, R)


def choose_alpha(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    """Pick Ridge alpha by GroupKFold-over-listener CV RMSE inside the training set."""
    n_groups = len(np.unique(groups))
    if n_groups < 2:
        return 1.0
    gkf = GroupKFold(n_splits=min(5, n_groups))
    best_alpha, best_rmse = 1.0, np.inf
    for alpha in ALPHAS:
        rmses = []
        for tr_i, va_i in gkf.split(X, y, groups=groups):
            m = Ridge(alpha=alpha).fit(X[tr_i], y[tr_i])
            p = np.clip(m.predict(X[va_i]), 0.0, 100.0)
            rmses.append(sqrt(float(np.mean((y[va_i] - p) ** 2))))
        mr = float(np.mean(rmses))
        if mr < best_rmse:
            best_rmse, best_alpha = mr, float(alpha)
    return best_alpha


def run(df: pd.DataFrame, names: list[str], n_boot: int) -> None:
    preds, rows = [], []
    for k in sorted(df["fold"].unique()):
        tr = df[(df["fold"] == k) & (df["split"] == "train")]
        te = df[(df["fold"] == k) & (df["split"] == "test")].copy()
        if tr.empty or te.empty:
            print(f"fold {k}: skipped (train {len(tr)}, test {len(te)} usable rows)")
            continue

        Xtr = better_ear_matrix(tr, names)
        Xte = better_ear_matrix(te, names)
        ytr = tr["correctness"].to_numpy(dtype=np.float64)

        scaler = StandardScaler().fit(Xtr)          # standardize on TRAIN only
        Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)

        alpha = choose_alpha(Xtr_s, ytr, tr["listener"].to_numpy())
        ridge = Ridge(alpha=alpha).fit(Xtr_s, ytr)
        te["pred_m1"] = np.clip(ridge.predict(Xte_s), 0.0, 100.0)

        a, b = fit_b1(tr["haspi"].to_numpy(), ytr)   # B1 baseline, identical recipe
        te["pred_b1"] = np.clip(logistic(te["haspi"].to_numpy(), a, b), 0.0, 100.0)

        preds.append(te)
        y = te["correctness"].to_numpy(dtype=np.float64)
        for name, col in (("M1 ridge", "pred_m1"), ("B1 HASPI", "pred_b1")):
            rows.append({"fold": int(k), "model": name, "n_test": len(te), **metrics(y, te[col].to_numpy())})
        print(f"fold {k}: train {len(tr)}  test {len(te)}  M1 alpha={alpha:g}  B1 a={a:.2f} b={b:.2f}")

    if not preds:
        print("No fold has both train and test usable rows.")
        return

    allp = pd.concat(preds, ignore_index=True)
    y = allp["correctness"].to_numpy(dtype=np.float64)
    for name, col in (("M1 ridge", "pred_m1"), ("B1 HASPI", "pred_b1")):
        rows.append({"fold": "pooled", "model": name, "n_test": len(allp), **metrics(y, allp[col].to_numpy())})
    table = pd.DataFrame(rows)

    print("\n[Per fold and pooled]  (RMSE: lower is better; LCC/SRCC: higher is better)")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # Bootstrap CIs via the imported baseline routine. Map B1->pred_b0, M1->pred_b1
    # so ci['rmse_b1_minus_b0'] == RMSE(M1) - RMSE(B1) (see module docstring).
    boot_df = allp[["fold", "listener", "correctness"]].copy()
    boot_df["pred_b0"] = allp["pred_b1"]   # B1
    boot_df["pred_b1"] = allp["pred_m1"]   # M1
    B.N_BOOT = int(n_boot)                  # configurable resamples (default 1000)
    ci = listener_bootstrap(boot_df, ["pred_b0", "pred_b1"])

    cm1, cb1 = ci["pred_b1"], ci["pred_b0"]
    print(f"\n[Pooled 95% CIs, listener bootstrap, {n_boot} resamples]")
    print(f"  M1 ridge  RMSE [{cm1['rmse'][0]:.2f}, {cm1['rmse'][1]:.2f}]  "
          f"LCC [{cm1['lcc'][0]:.3f}, {cm1['lcc'][1]:.3f}]  SRCC [{cm1['srcc'][0]:.3f}, {cm1['srcc'][1]:.3f}]")
    print(f"  B1 HASPI  RMSE [{cb1['rmse'][0]:.2f}, {cb1['rmse'][1]:.2f}]  "
          f"LCC [{cb1['lcc'][0]:.3f}, {cb1['lcc'][1]:.3f}]  SRCC [{cb1['srcc'][0]:.3f}, {cb1['srcc'][1]:.3f}]")
    d = ci["rmse_b1_minus_b0"]   # = RMSE(M1) - RMSE(B1)
    verdict = "M1 is better than B1" if d[1] < 0 else ("B1 is better than M1" if d[0] > 0 else "no clear difference")
    print(f"  RMSE(M1) - RMSE(B1): [{d[0]:.2f}, {d[1]:.2f}]  -> {verdict}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Model M1: better-ear speech-pattern Ridge vs HASPI B1 on CPC2 folds.")
    ap.add_argument("--allow-partial", action="store_true",
                    help="run on whatever keys are finished so far (smoke test, NOT a result)")
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap resamples (default 1000)")
    args = ap.parse_args()

    if args.allow_partial:
        print("=" * 60)
        print("PARTIAL - NOT A RESULT")
        print("=" * 60)

    df, names = load_joined(args.allow_partial)
    print(f"usable rows: {len(df)}   keys: {df['key'].nunique()}   features: {len(names)}   folds: {sorted(df['fold'].unique())}")
    run(df, names, args.boot)


if __name__ == "__main__":
    main()
