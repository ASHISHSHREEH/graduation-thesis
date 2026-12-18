"""Load the CPC2 dataset as clean tables, one train/test pair per fold.

Usage:
    python cpc2_data.py            # prints a summary, runs leakage checks, writes outputs/cpc2_index.csv

In code:
    from cpc2_data import load_fold
    train, test = load_fold(1)     # pandas DataFrames, one row per (signal, listener) response

Each row has: fold, split, cec, signal, scene, listener, system, system_base, correctness,
path (hearing-aid output WAV), ref_path (clean target reference WAV),
pta4, hf_slope, lf_pta, asym, better_ear, severity.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CPC2_ROOT", r"D:\My projects\thesis\clarity_CPC2_data")) / "clarity_data"
META = ROOT / "metadata"
OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"

PTA_FREQS = (500, 1000, 2000, 4000)
# WHO (2021) grades of hearing loss, better-ear PTA over 500/1000/2000/4000 Hz, dB HL
SEVERITY_EDGES = [(20, "normal"), (35, "mild"), (50, "moderate"), (65, "moderately_severe"),
                  (80, "severe"), (95, "profound"), (np.inf, "complete")]


def _read(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def severity_band(pta4: float) -> str:
    for upper, name in SEVERITY_EDGES:
        if pta4 < upper:
            return name
    return "complete"


def audiogram_table() -> pd.DataFrame:
    """One row per listener: better-ear summary numbers from listeners.json."""
    rows = []
    for lid, d in _read(META / "listeners.json").items():
        cfs = np.asarray(d["audiogram_cfs"], float)
        left = np.asarray(d["audiogram_levels_l"], float)
        right = np.asarray(d["audiogram_levels_r"], float)

        def at(levels, f):
            return float(np.interp(f, cfs, levels))

        def pta(levels):
            return float(np.mean([at(levels, f) for f in PTA_FREQS]))

        left_better = pta(left) <= pta(right)
        b = left if left_better else right
        rows.append({
            "listener": lid,
            "pta4": pta(b),
            "hf_slope": at(b, 4000) - at(b, 1000),
            "lf_pta": float(np.mean([at(b, 250), at(b, 500)])),
            "asym": abs(pta(left) - pta(right)),
            "better_ear": "left" if left_better else "right",
        })
    df = pd.DataFrame(rows)
    df["severity"] = df["pta4"].map(severity_band)
    return df


def _test_labels(k: int) -> pd.DataFrame:
    """Labels file may be a list of records or a {signal: value} mapping; handle both."""
    d = _read(ROOT / f"CPC2.test_labels.{k}.json")
    if isinstance(d, dict):
        rows = [{"signal": s, **(v if isinstance(v, dict) else {"correctness": v})} for s, v in d.items()]
    else:
        rows = d
    lab = pd.DataFrame(rows)
    if "correctness" not in lab.columns:
        raise KeyError(f"No 'correctness' in CPC2.test_labels.{k}.json; columns: {list(lab.columns)}")
    return lab[["signal", "correctness"]].drop_duplicates("signal")


def _add_paths(df: pd.DataFrame, split: str, k: int) -> pd.DataFrame:
    df["path"] = [str(ROOT / "HA_outputs" / f"{split}.{k}" / c / f"{s}.wav")
                  for c, s in zip(df["cec"], df["signal"])]
    df["ref_path"] = [str(ROOT / "scenes" / c / f"{sc}_target_anechoic.wav")
                      for c, sc in zip(df["cec"], df["scene"])]
    return df


def load_fold(k: int, audiograms: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, test) for fold k in {1, 2, 3}."""
    if audiograms is None:
        audiograms = audiogram_table()

    parts = []
    for cec in ("CEC1", "CEC2"):
        f = META / f"{cec}.train.{k}.json"
        if f.exists():
            t = pd.DataFrame(_read(f))
            t["cec"] = cec
            parts.append(t)
    train = _add_paths(pd.concat(parts, ignore_index=True), "train", k)
    train["split"] = "train"

    test = pd.DataFrame(_read(META / f"CEC2.test.{k}.json"))
    test["cec"] = "CEC2"
    test = test.drop(columns=[c for c in ("correctness",) if c in test.columns])
    test = test.merge(_test_labels(k), on="signal", how="left")
    test = _add_paths(test, "test", k)
    test["split"] = "test"

    out = []
    for df in (train, test):
        df["fold"] = k
        df["system_base"] = df["system"].astype(str).str.split("_").str[0]
        df["system_key"] = df["cec"] + ":" + df["system"].astype(str)  # CEC1/CEC2 reuse IDs like E001
        out.append(df.merge(audiograms, on="listener", how="left"))
    return out[0], out[1]


def check_fold(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Leakage and completeness checks for one fold."""
    return {
        "fold": int(train["fold"].iloc[0]),
        "n_train": len(train),
        "n_test": len(test),
        "train_listeners": train["listener"].nunique(),
        "test_listeners": test["listener"].nunique(),
        "listener_overlap": len(set(train["listener"]) & set(test["listener"])),
        "system_overlap": len(set(train["system_key"]) & set(test["system_key"])),
        "system_base_overlap": len(set(train["system_base"]) & set(test["system_base"])),
        "missing_audio": int((~pd.concat([train, test])["path"].map(os.path.exists)).sum()),
        "missing_ref": int((~pd.concat([train, test])["ref_path"].map(os.path.exists)).sum()),
        "test_no_label": int(test["correctness"].isna().sum()),
        "no_audiogram": int(pd.concat([train, test])["pta4"].isna().sum()),
        "train_mean_correct": round(float(train["correctness"].mean()), 1),
        "test_mean_correct": round(float(test["correctness"].mean()), 1),
    }


def main() -> None:
    aud = audiogram_table()
    checks, frames = [], []
    for k in (1, 2, 3):
        tr, te = load_fold(k, aud)
        checks.append(check_fold(tr, te))
        frames += [tr, te]

    report = pd.DataFrame(checks).set_index("fold").astype(object).T
    print("ROOT:", ROOT)
    print("\n[Fold checks]  (all *_overlap, missing_*, test_no_label, no_audiogram should be 0)")
    print(report.to_string())

    print("\n[Listeners by severity]")
    print(aud["severity"].value_counts().to_string())

    print("\n[Systems with a suffix, e.g. _hr]")
    allrows = pd.concat(frames, ignore_index=True)
    suffixed = sorted(s for s in allrows["system"].astype(str).unique() if "_" in s)
    print(suffixed if suffixed else "none")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "cpc2_index.csv"
    allrows.to_csv(out, index=False)
    print(f"\nWrote {len(allrows)} rows to {out}")


if __name__ == "__main__":
    main()