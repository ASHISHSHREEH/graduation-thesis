"""Compute HASPI v2 (better ear) for every unique CPC2 signal: the input of baseline B1.

Reference choice (decided by cpc2_haspi_refcheck.py + cpc2_haspi_rescalecheck.py):
  - training rows: the real *_target_ref.wav, exactly like the official CPC2 recipe;
  - test rows (no target_ref shipped): *_target_anechoic.wav rescaled to -39.86 dB RMS,
    which matched target_ref HASPI at r = 0.993 on 200 CEC2 training rows.

Run from Hearing/python inside the cpc2 venv:
    python cpc2_haspi_all.py --workers 5
Results are appended to outputs/haspi_all.csv as they finish. Stop with Ctrl+C at any
time and rerun the same command to resume (rows that errored are retried).
When everything is scored it writes outputs/cpc2_index_haspi.csv (the index + a haspi column).
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from clarity.evaluator.haspi import haspi_v2_be
from clarity.utils.audiogram import Listener

from cpc2_data import META, OUT_DIR
from cpc2_haspi_refcheck import read_wav
from cpc2_haspi_rescalecheck import CEC2_REF_RMS_DB, rescale_to_rms_db

OUT = OUT_DIR / "haspi_all.csv"
_LISTENERS: dict | None = None


def _init_worker() -> None:
    global _LISTENERS
    _LISTENERS = Listener.load_listener_dict(META / "listeners.json")


def _score(job: dict) -> dict:
    t0 = time.time()
    try:
        anech = Path(job["ref_path"])  # loader points at *_target_anechoic.wav
        ref_file = anech.with_name(anech.name.replace("_target_anechoic", "_target_ref"))
        if ref_file.exists():
            fs_r, ref = read_wav(str(ref_file))
            kind = "target_ref"
        elif job["cec"] == "CEC2":
            fs_r, ref = read_wav(str(anech))
            ref = rescale_to_rms_db(ref, CEC2_REF_RMS_DB)
            kind = "anechoic_rescaled"
        else:
            raise FileNotFoundError(f"no target_ref for {job['cec']} scene: {ref_file.name}")
        fs_p, proc = read_wav(job["path"])
        if fs_r != fs_p:
            raise ValueError(f"sample-rate mismatch {fs_r} vs {fs_p}")
        h = float(haspi_v2_be(
            reference_left=ref[:, 0], reference_right=ref[:, 1],
            processed_left=proc[:, 0], processed_right=proc[:, 1],
            sample_rate=fs_p, listener=_LISTENERS[job["listener"]],
        ))
        return {"key": job["key"], "haspi": h, "ref_kind": kind,
                "seconds": round(time.time() - t0, 1), "error": ""}
    except Exception as e:  # keep going; failed rows are retried on the next run
        return {"key": job["key"], "haspi": np.nan, "ref_kind": "",
                "seconds": round(time.time() - t0, 1), "error": repr(e)[:300]}


def _load_done() -> pd.DataFrame:
    if not OUT.exists():
        return pd.DataFrame(columns=["key", "haspi", "ref_kind", "seconds", "error"])
    df = pd.read_csv(OUT, keep_default_na=False, na_values=[""])
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5, help="parallel processes (cores to use)")
    ap.add_argument("--limit", type=int, default=0, help="score only this many (for a quick test)")
    args = ap.parse_args()

    idx = pd.read_csv(OUT_DIR / "cpc2_index.csv")
    # CEC1 and CEC2 reuse signal names, so the unique audio is (cec, signal)
    idx["key"] = idx["cec"] + ":" + idx["signal"]
    jobs = idx.drop_duplicates("key")[["key", "cec", "path", "ref_path", "listener"]]

    done = _load_done()
    ok_keys = set(done.loc[(done["error"].isna() | (done["error"] == "")) & done["haspi"].notna(), "key"])
    todo = jobs[~jobs["key"].isin(ok_keys)]
    if args.limit:
        todo = todo.head(args.limit)
    print(f"unique signals: {len(jobs)}   already scored: {len(ok_keys)}   to do now: {len(todo)}")

    if len(todo):
        t_start = time.time()
        n_done = 0
        ex = ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker)
        try:
            futures = [ex.submit(_score, j) for j in todo.to_dict("records")]
            for fut in as_completed(futures):
                row = fut.result()
                pd.DataFrame([row]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
                n_done += 1
                elapsed = time.time() - t_start
                eta_min = elapsed / n_done * (len(todo) - n_done) / 60
                flag = "  ERROR " + row["error"][:80] if row["error"] else ""
                print(f"{n_done:6d}/{len(todo)}  {row['key']:30s} haspi={row['haspi']:.3f}  "
                      f"[{row['ref_kind']}]  ETA {eta_min:6.1f} min{flag}", flush=True)
        except KeyboardInterrupt:
            print("\nStopped. Rerun the same command to resume.")
            ex.shutdown(wait=False, cancel_futures=True)
            return
        ex.shutdown()

    done = _load_done()
    good = done[(done["error"].isna() | (done["error"] == "")) & done["haspi"].notna()].drop_duplicates("key", keep="last")
    bad = set(done["key"]) - set(good["key"])
    print(f"\n[Summary] scored OK: {len(good)} / {len(jobs)}   still failing: {len(bad)}")
    print(good["ref_kind"].value_counts().to_string())
    if len(good):
        print(f"mean seconds per signal (one worker): {good['seconds'].mean():.1f}")

    if len(good) == len(jobs):
        merged = idx.merge(good[["key", "haspi", "ref_kind"]], on="key", how="left")
        out2 = OUT_DIR / "cpc2_index_haspi.csv"
        merged.to_csv(out2, index=False)
        print(f"All signals scored. Wrote {len(merged)} rows to {out2}")
    elif bad:
        print("Rerun to retry the failures. First few errors:")
        print(done[done["key"].isin(bad)].drop_duplicates("key")[["key", "error"]].head(5).to_string())


if __name__ == "__main__":
    main()