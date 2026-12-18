"""Reference check, part 2: rescale target_anechoic to the CEC2 target_ref loudness.

The CPC2 test set only ships target_anechoic, which in CEC2 is about 18.5 dB louder than the
official target_ref. Setting every anechoic file to the mean target_ref level (-39.86 dB RMS,
measured by cpc2_ref_levels.py) should bring HASPI back close to the official value.

Reuses outputs/haspi_refcheck.csv (haspi_ref, haspi_anechoic) and only computes the new score.
Run from Hearing/python inside the cpc2 venv:
    python cpc2_haspi_rescalecheck.py
Results go to outputs/haspi_rescalecheck.csv; stop with Ctrl+C and rerun to resume.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from clarity.evaluator.haspi import haspi_v2_be
from clarity.utils.audiogram import Listener

from cpc2_data import META, OUT_DIR
from cpc2_haspi_refcheck import read_wav

CEC2_REF_RMS_DB = -39.86  # mean RMS (dB re full scale) of CEC2 target_ref, from cpc2_ref_levels.py


def rescale_to_rms_db(x: np.ndarray, rms_db: float) -> np.ndarray:
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    return (x * (10 ** (rms_db / 20) / rms)).astype(np.float32)


def main() -> None:
    prev = pd.read_csv(OUT_DIR / "haspi_refcheck.csv")
    idx = pd.read_csv(OUT_DIR / "cpc2_index.csv").drop_duplicates("signal").set_index("signal")
    listeners = Listener.load_listener_dict(META / "listeners.json")

    out = OUT_DIR / "haspi_rescalecheck.csv"
    done = set(pd.read_csv(out)["signal"]) if out.exists() else set()

    for i, p in enumerate(prev.itertuples(index=False), start=1):
        if p.signal in done:
            continue
        r = idx.loc[p.signal]
        t0 = time.time()
        fs_r, ref = read_wav(r["ref_path"])  # target_anechoic
        fs_p, proc = read_wav(r["path"])
        if fs_r != fs_p:
            raise ValueError(f"sample-rate mismatch {fs_r} vs {fs_p} for {p.signal}")
        ref = rescale_to_rms_db(ref, CEC2_REF_RMS_DB)
        h = float(haspi_v2_be(
            reference_left=ref[:, 0], reference_right=ref[:, 1],
            processed_left=proc[:, 0], processed_right=proc[:, 1],
            sample_rate=fs_p, listener=listeners[r["listener"]],
        ))
        pd.DataFrame([{
            "signal": p.signal, "correctness": p.correctness,
            "haspi_ref": p.haspi_ref, "haspi_anechoic": p.haspi_anechoic, "haspi_rescaled": h,
        }]).to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"{i:4d}/{len(prev)}  {p.signal:24s} ref={p.haspi_ref:.3f}  "
              f"rescaled={h:.3f}  ({time.time() - t0:.1f}s)", flush=True)

    res = pd.read_csv(out)
    print(f"\n[Summary over {len(res)} rows]")
    for col in ("haspi_anechoic", "haspi_rescaled"):
        d = res[col] - res["haspi_ref"]
        print(f"  {col:15s} vs ref: corr={pearsonr(res['haspi_ref'], res[col])[0]:.3f}  "
              f"mean diff={d.mean():+.3f}  mean |diff|={d.abs().mean():.3f}  max |diff|={d.abs().max():.3f}")
    for col in ("haspi_ref", "haspi_anechoic", "haspi_rescaled"):
        print(f"  corr({col}, correctness) = {pearsonr(res[col], res['correctness'])[0]:.3f}")


if __name__ == "__main__":
    main()