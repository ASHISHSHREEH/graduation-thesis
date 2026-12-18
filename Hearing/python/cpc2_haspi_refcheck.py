"""Does HASPI change when we swap the clean reference (target_ref -> target_anechoic)?

The CPC2 test set only ships target_anechoic, while the official baseline used target_ref.
In CEC2 the two are the same speech but 13-24 dB apart in level, and pyclarity's ear model
does NOT normalise the reference level. This script measures the effect on real CEC2
training rows, which have both files.

Run from Hearing/python inside the cpc2 venv:
    python cpc2_haspi_refcheck.py --n 200
Results are appended to outputs/haspi_refcheck.csv, so you can stop (Ctrl+C) and resume.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.stats import pearsonr

from clarity.evaluator.haspi import haspi_v2_be
from clarity.utils.audiogram import Listener

from cpc2_data import META, OUT_DIR


def read_wav(path: str) -> tuple[int, np.ndarray]:
    fs, x = wavfile.read(path)
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float32) / 32768.0  # same scaling as the official CPC2 recipe
    return fs, x.astype(np.float32)


def haspi(ref_path: str, proc_path: str, listener: Listener) -> float:
    fs_r, ref = read_wav(ref_path)
    fs_p, proc = read_wav(proc_path)
    if fs_r != fs_p:
        raise ValueError(f"sample-rate mismatch {fs_r} vs {fs_p}")
    return float(haspi_v2_be(
        reference_left=ref[:, 0], reference_right=ref[:, 1],
        processed_left=proc[:, 0], processed_right=proc[:, 1],
        sample_rate=fs_p, listener=listener,
    ))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="number of CEC2 training rows to score")
    args = ap.parse_args()

    idx = pd.read_csv(OUT_DIR / "cpc2_index.csv")
    rows = (idx[(idx["split"] == "train") & (idx["cec"] == "CEC2")]
            .drop_duplicates("signal")
            .sample(n=args.n, random_state=0))
    listeners = Listener.load_listener_dict(META / "listeners.json")

    out = OUT_DIR / "haspi_refcheck.csv"
    done = set(pd.read_csv(out)["signal"]) if out.exists() else set()

    for i, r in enumerate(rows.itertuples(index=False), start=1):
        if r.signal in done:
            continue
        t0 = time.time()
        anech = r.ref_path  # loader now points at *_target_anechoic.wav
        ref = str(Path(anech).with_name(f"{r.scene}_target_ref.wav"))
        h_ref = haspi(ref, r.path, listeners[r.listener])
        h_an = haspi(anech, r.path, listeners[r.listener])
        pd.DataFrame([{
            "signal": r.signal, "listener": r.listener, "severity": r.severity,
            "correctness": r.correctness, "haspi_ref": h_ref, "haspi_anechoic": h_an,
        }]).to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"{i:4d}/{len(rows)}  {r.signal:24s} ref={h_ref:.3f}  anechoic={h_an:.3f}  "
              f"({time.time() - t0:.1f}s)", flush=True)

    res = pd.read_csv(out)
    diff = res["haspi_anechoic"] - res["haspi_ref"]
    print(f"\n[Summary over {len(res)} rows]")
    print(f"  corr(haspi_ref, haspi_anechoic)   = {pearsonr(res['haspi_ref'], res['haspi_anechoic'])[0]:.3f}")
    print(f"  mean difference (anechoic - ref)  = {diff.mean():+.3f}")
    print(f"  mean |difference|                 = {diff.abs().mean():.3f}")
    print(f"  max  |difference|                 = {diff.abs().max():.3f}")
    print(f"  corr(haspi_ref, correctness)      = {pearsonr(res['haspi_ref'], res['correctness'])[0]:.3f}")
    print(f"  corr(haspi_anechoic, correctness) = {pearsonr(res['haspi_anechoic'], res['correctness'])[0]:.3f}")


if __name__ == "__main__":
    main()