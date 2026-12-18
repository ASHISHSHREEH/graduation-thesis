"""Baselines B0 and B1 on the official CPC2 folds.

  B0: predict the training-set mean correctness (the floor any model must beat)
  B1: HASPI v2 (better ear) -> fitted logistic curve, like the official CPC2 baseline

For each fold k: fit on train.k, predict test.k (unseen listeners and systems).
Reports RMSE, LCC (Pearson) and SRCC (Spearman) per fold and pooled over all 897 test rows,
with 95% confidence intervals from a listener-clustered bootstrap on the pooled test set
(15 test listeners; resampling listeners, not rows, because rows from one listener are correlated).

Run from Hearing/python (cpc2 venv or any env with numpy/scipy/pandas):
    python cpc2_baselines.py
Reads outputs/cpc2_index_haspi.csv if it exists, otherwise merges cpc2_index.csv + haspi_all.csv.
Writes outputs/baseline_predictions.csv and outputs/baseline_metrics.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import pearsonr, spearmanr

from cpc2_data import OUT_DIR

N_BOOT = 1000
SEED = 0


# ----------------------------------------------------------------------------- data
def load_table() -> pd.DataFrame:
    full = OUT_DIR / "cpc2_index_haspi.csv"
    if full.exists():
        df = pd.read_csv(full)
    else:
        idx = pd.read_csv(OUT_DIR / "cpc2_index.csv")
        idx["key"] = idx["cec"] + ":" + idx["signal"]
        h = pd.read_csv(OUT_DIR / "haspi_all.csv", keep_default_na=False, na_values=[""])
        h = h[(h["error"].isna() | (h["error"] == "")) & h["haspi"].notna()]
        h = h.drop_duplicates("key", keep="last")[["key", "haspi", "ref_kind"]]
        df = idx.merge(h, on="key", how="left")
        print("NOTE: cpc2_index_haspi.csv not found; using partial haspi_all.csv")
    missing = df["haspi"].isna()
    if missing.any():
        print(f"NOTE: {missing.sum()} of {len(df)} rows have no HASPI yet "
              f"(train {int((missing & (df.split == 'train')).sum())}, "
              f"test {int((missing & (df.split == 'test')).sum())}); they are skipped.")
    return df[~missing].copy()


# ----------------------------------------------------------------------------- models
def logistic(x, a, b):
    return 100.0 / (1.0 + np.exp(a * x + b))


def fit_b1(h_train: np.ndarray, y_train: np.ndarray):
    (a, b), _ = curve_fit(logistic, h_train, y_train, p0=[-10.0, 5.0], maxfev=20000)
    return a, b


# ----------------------------------------------------------------------------- metrics
def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "lcc": float(pearsonr(y, p)[0]) if np.ptp(p) > 1e-9 else np.nan,
        "srcc": float(spearmanr(y, p)[0]) if np.ptp(p) > 1e-9 else np.nan,
    }


def listener_bootstrap(df: pd.DataFrame, cols: list[str]) -> dict:
    """95% CIs for RMSE/LCC/SRCC of each prediction column, and for RMSE(B1) - RMSE(B0).
    Listeners are resampled within each fold so every bootstrap sample keeps all 3 folds."""
    rng = np.random.default_rng(SEED)
    groups = {k: g for k, g in df.groupby("fold")}
    lists = {k: g["listener"].unique() for k, g in groups.items()}
    by_listener = {(k, l): g for k, gk in groups.items() for l, g in gk.groupby("listener")}
    stats = {c: {"rmse": [], "lcc": [], "srcc": []} for c in cols}
    diff = []
    for _ in range(N_BOOT):
        parts = [by_listener[(k, l)] for k in lists for l in rng.choice(lists[k], len(lists[k]))]
        s = pd.concat(parts)
        y = s["correctness"].to_numpy()
        res = {c: metrics(y, s[c].to_numpy()) for c in cols}
        for c in cols:
            for m in ("rmse", "lcc", "srcc"):
                stats[c][m].append(res[c][m])
        if "pred_b0" in cols and "pred_b1" in cols:
            diff.append(res["pred_b1"]["rmse"] - res["pred_b0"]["rmse"])
    ci = {c: {m: np.nanpercentile(v, [2.5, 97.5]) for m, v in d.items()} for c, d in stats.items()}
    if diff:
        ci["rmse_b1_minus_b0"] = np.percentile(diff, [2.5, 97.5])
    return ci


# ----------------------------------------------------------------------------- main
def main() -> None:
    df = load_table()
    preds, rows = [], []

    for k in (1, 2, 3):
        tr = df[(df["fold"] == k) & (df["split"] == "train")]
        te = df[(df["fold"] == k) & (df["split"] == "test")].copy()
        if tr.empty or te.empty:
            print(f"fold {k}: skipped (train {len(tr)}, test {len(te)} rows with HASPI)")
            continue
        te["pred_b0"] = tr["correctness"].mean()
        a, b = fit_b1(tr["haspi"].to_numpy(), tr["correctness"].to_numpy())
        te["pred_b1"] = np.clip(logistic(te["haspi"].to_numpy(), a, b), 0, 100)
        preds.append(te)
        y = te["correctness"].to_numpy()
        for name, col in (("B0 mean", "pred_b0"), ("B1 HASPI", "pred_b1")):
            rows.append({"fold": k, "model": name, "n_test": len(te), **metrics(y, te[col].to_numpy())})
        print(f"fold {k}: train {len(tr)}  test {len(te)}  B1 logistic a={a:.2f} b={b:.2f}")

    if not preds:
        print("No fold has both train and test rows with HASPI yet.")
        return

    allp = pd.concat(preds, ignore_index=True)
    y = allp["correctness"].to_numpy()
    for name, col in (("B0 mean", "pred_b0"), ("B1 HASPI", "pred_b1")):
        rows.append({"fold": "pooled", "model": name, "n_test": len(allp), **metrics(y, allp[col].to_numpy())})
    table = pd.DataFrame(rows)

    print("\n[Per fold and pooled]  (RMSE: lower is better; LCC/SRCC: higher is better)")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    if allp["fold"].nunique() == 3:
        ci = listener_bootstrap(allp, ["pred_b0", "pred_b1"])
        print(f"\n[Pooled 95% CIs, listener bootstrap, {N_BOOT} resamples]")
        for name, col in (("B0 mean", "pred_b0"), ("B1 HASPI", "pred_b1")):
            c = ci[col]
            print(f"  {name:9s} RMSE [{c['rmse'][0]:.2f}, {c['rmse'][1]:.2f}]  "
                  f"LCC [{c['lcc'][0]:.3f}, {c['lcc'][1]:.3f}]  SRCC [{c['srcc'][0]:.3f}, {c['srcc'][1]:.3f}]")
        d = ci["rmse_b1_minus_b0"]
        verdict = "B1 is better than B0" if d[1] < 0 else "no clear difference"
        print(f"  RMSE(B1) - RMSE(B0): [{d[0]:.2f}, {d[1]:.2f}]  -> {verdict}")
    else:
        print("\n(CIs need all 3 folds; rerun when the HASPI run has finished.)")

    print("\n[Pooled RMSE by hearing-loss severity]")
    print(allp.groupby("severity").apply(
        lambda g: pd.Series({"n": len(g),
                             "B0": np.sqrt(np.mean((g.correctness - g.pred_b0) ** 2)),
                             "B1": np.sqrt(np.mean((g.correctness - g.pred_b1) ** 2))}),
        include_groups=False).to_string(float_format=lambda v: f"{v:.1f}"))

    print("\n[Pooled RMSE by true correctness]")
    band = pd.cut(allp["correctness"], [-0.1, 0.1, 99.9, 100.1], labels=["0%", "1-99%", "100%"])
    print(allp.groupby(band, observed=True).apply(
        lambda g: pd.Series({"n": len(g),
                             "B0": np.sqrt(np.mean((g.correctness - g.pred_b0) ** 2)),
                             "B1": np.sqrt(np.mean((g.correctness - g.pred_b1) ** 2))}),
        include_groups=False).to_string(float_format=lambda v: f"{v:.1f}"))

    allp[["fold", "signal", "listener", "system", "severity", "correctness",
          "haspi", "pred_b0", "pred_b1"]].to_csv(OUT_DIR / "baseline_predictions.csv", index=False)
    table.to_csv(OUT_DIR / "baseline_metrics.csv", index=False)
    print(f"\nWrote {OUT_DIR / 'baseline_predictions.csv'} and {OUT_DIR / 'baseline_metrics.csv'}")


if __name__ == "__main__":
    main()