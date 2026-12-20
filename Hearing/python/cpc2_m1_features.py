"""Model M1 feature extraction: per-ear speech-pattern features for every CPC2 signal.

One job per unique audio key (``cec + ":" + signal``) in
``outputs/cpc2_index_haspi.csv`` -- 13,140 keys. For each key the hearing-aid
output WAV (the ``path`` column) is loaded per ear with
``cpc2_features.load_audio_per_ear`` (32 kHz stereo -> 16 kHz each ear), each ear
is passed through ``cpc2_features.simulate_hearing`` (passthrough today, so this
records ``sim="none"``), and the interpretable speech-pattern feature vector is
extracted independently for the left and right ear by REUSING
``speech_pattern_assessment.extract_speech_patterns`` (no feature maths is copied).

Output columns per row: ``key``, ``sim``, then ``<feature>_l`` and ``<feature>_r``
for every name in ``speech_pattern_assessment.FEATURE_NAMES`` (10 features -> 20
columns), plus ``seconds`` and ``error``. There is deliberately NO better-ear
logic here; the better-ear selection happens later in cpc2_m1_model.py.

Design mirrors cpc2_haspi_all.py: ProcessPoolExecutor, --workers, --limit, resume
(keys that already have a row with no error and no NaN features are skipped), one
failing file is recorded and skipped without aborting the run, and every finished
row is appended (and flushed) to outputs/m1_features.csv immediately.

Run from Hearing/python inside the cpc2 venv:
    python cpc2_m1_features.py --workers 5
Stop with Ctrl+C at any time and rerun the same command to resume.

NOTE on the environment: the cpc2 venv has no matplotlib, but
speech_pattern_assessment imports matplotlib at module load (only for plotting
functions this script never calls). To import the extractor without installing
anything, a minimal stub for matplotlib / matplotlib.pyplot is injected into
sys.modules BEFORE importing speech_pattern_assessment. This is import-only; no
plotting code runs here.
"""
from __future__ import annotations

import sys
import types

# --- matplotlib stub (env lacks matplotlib; we only need the feature extractor) ---
# Must run before importing cpc2_features / speech_pattern_assessment, and it runs
# in every spawned worker too (each worker re-imports this module top-to-bottom).
if "matplotlib" not in sys.modules:
    _mpl = types.ModuleType("matplotlib")
    _mpl.use = lambda *a, **k: None
    _plt = types.ModuleType("matplotlib.pyplot")
    _mpl.pyplot = _plt
    sys.modules["matplotlib"] = _mpl
    sys.modules["matplotlib.pyplot"] = _plt

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from cpc2_data import OUT_DIR
from cpc2_features import load_audio_per_ear, simulate_hearing
from speech_pattern_assessment import FEATURE_NAMES, extract_speech_patterns

OUT = OUT_DIR / "m1_features.csv"

# Column layout: key, sim, <feat>_l..., <feat>_r..., seconds, error
FEAT_COLS = [f"{n}_l" for n in FEATURE_NAMES] + [f"{n}_r" for n in FEATURE_NAMES]
COLUMNS = ["key", "sim"] + FEAT_COLS + ["seconds", "error"]


def _features_for_ear(sig: np.ndarray, fs: int) -> np.ndarray:
    """simulate_hearing passthrough -> extract_speech_patterns -> 10-dim feature vector."""
    sim = simulate_hearing(sig, fs, method="passthrough")
    rep, _ = extract_speech_patterns(np.asarray(sim, dtype=np.float64), fs)
    return rep.to_feature_vector()


def _extract(job: dict) -> dict:
    """Compute per-ear features for one signal. Never raises; errors are recorded."""
    t0 = time.time()
    row: dict = {"key": job["key"], "sim": "none"}
    try:
        left, right, fs = load_audio_per_ear(Path(job["path"]))
        vec_l = _features_for_ear(left, fs)
        vec_r = _features_for_ear(right, fs)
        for i, name in enumerate(FEATURE_NAMES):
            row[f"{name}_l"] = float(vec_l[i])
            row[f"{name}_r"] = float(vec_r[i])
        row["seconds"] = round(time.time() - t0, 1)
        row["error"] = ""
    except Exception as e:  # keep going; a bad file must not stop the run
        for name in FEATURE_NAMES:
            row[f"{name}_l"] = np.nan
            row[f"{name}_r"] = np.nan
        row["seconds"] = round(time.time() - t0, 1)
        row["error"] = repr(e)[:300]
    return row


def _append_row(row: dict) -> None:
    """Append one row to OUT with a fixed column order and flush to disk."""
    pd.DataFrame([row], columns=COLUMNS).to_csv(
        OUT, mode="a", header=not OUT.exists(), index=False
    )


def _load_done() -> pd.DataFrame:
    if not OUT.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(OUT, keep_default_na=False, na_values=[""])


def _good_keys(done: pd.DataFrame) -> set:
    """Keys with a row that has no error and no NaN in any feature column."""
    if done.empty:
        return set()
    no_error = done["error"].isna() | (done["error"] == "")
    feat_cols = [c for c in FEAT_COLS if c in done.columns]
    no_nan = done[feat_cols].notna().all(axis=1) if feat_cols else False
    return set(done.loc[no_error & no_nan, "key"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Per-ear M1 speech-pattern features for every CPC2 signal.")
    ap.add_argument("--workers", type=int, default=5, help="parallel processes (<=5)")
    ap.add_argument("--limit", type=int, default=0, help="process only this many (quick test)")
    args = ap.parse_args()
    if args.workers > 5:
        print(f"capping --workers {args.workers} -> 5 (hard limit for this machine)")
        args.workers = 5

    idx = pd.read_csv(OUT_DIR / "cpc2_index_haspi.csv")
    idx["key"] = idx["cec"] + ":" + idx["signal"]
    jobs = idx.drop_duplicates("key")[["key", "cec", "path"]]

    done = _load_done()
    ok_keys = _good_keys(done)
    todo = jobs[~jobs["key"].isin(ok_keys)]
    if args.limit:
        todo = todo.head(args.limit)
    print(f"unique signals: {len(jobs)}   already done: {len(ok_keys)}   to do now: {len(todo)}", flush=True)

    if len(todo):
        t_start = time.time()
        n_done = 0
        ex = ProcessPoolExecutor(max_workers=args.workers)
        try:
            futures = [ex.submit(_extract, j) for j in todo.to_dict("records")]
            for fut in as_completed(futures):
                row = fut.result()
                _append_row(row)
                n_done += 1
                elapsed = time.time() - t_start
                eta_min = elapsed / n_done * (len(todo) - n_done) / 60
                flag = "  ERROR " + str(row["error"])[:80] if row["error"] else ""
                print(f"{n_done:6d}/{len(todo)}  {str(row['key']):30s} "
                      f"{row['seconds']:5.1f}s  ETA {eta_min:7.1f} min{flag}", flush=True)
        except KeyboardInterrupt:
            print("\nStopped. Rerun the same command to resume.", flush=True)
            ex.shutdown(wait=False, cancel_futures=True)
            return
        ex.shutdown()

    done = _load_done()
    good = _good_keys(done)
    bad = set(done["key"]) - good if not done.empty else set()
    print(f"\n[Summary] features OK: {len(good)} / {len(jobs)}   still failing: {len(bad)}", flush=True)
    if not done.empty:
        ok_rows = done[done["key"].isin(good)]
        if len(ok_rows):
            print(f"mean seconds per signal (one worker): {ok_rows['seconds'].mean():.1f}")
    if bad:
        print("Rerun to retry the failures. First few errors:")
        print(done[done["key"].isin(bad)].drop_duplicates("key")[["key", "error"]].head(5).to_string())


if __name__ == "__main__":
    main()
