"""Listener audiogram descriptors and feature-interaction helpers (CPC2 Layer 2).

Turns a listener's pure-tone audiogram (dB HL at a set of audiometric frequencies,
left + right ear) into a small set of interpretable descriptors, and builds
audiogram x acoustic-feature interaction columns for the glass-box intelligibility
model (see docs/research_hypothesis.md, model M2).

Pure numpy / pandas. No file I/O, no DSP, no model training here.

Conventions
-----------
* Audiogram levels are in **dB HL**: higher = worse hearing.
* The "better ear" is the ear with the **lower** PTA4 (better hearing).
* Missing audiometric frequencies are interpolated **linearly on a log2-frequency
  axis** (the audiologically standard octave spacing), ignoring NaN entries.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# WHO 2021 grades of hearing loss (World Report on Hearing, WHO 2021).
# Grade is assigned from the better-ear PTA4 (dB HL). Each tuple is
# (upper_exclusive_edge_dB, label); the final band has an infinite edge.
# ---------------------------------------------------------------------------
WHO_2021_SEVERITY_EDGES: Tuple[Tuple[float, str], ...] = (
    (20.0, "normal"),             # PTA4 < 20
    (35.0, "mild"),               # 20 <= PTA4 < 35
    (50.0, "moderate"),           # 35 <= PTA4 < 50
    (65.0, "moderately_severe"),  # 50 <= PTA4 < 65
    (80.0, "severe"),             # 65 <= PTA4 < 80
    (float("inf"), "profound"),   # PTA4 >= 80
)

# Audiometric frequencies used by the descriptors.
_PTA4_FREQS = (500.0, 1000.0, 2000.0, 4000.0)
_LF_PTA_FREQS = (250.0, 500.0)


def _level_at(cfs: np.ndarray, levels: np.ndarray, freq: float) -> float:
    """Interpolate the dB-HL level at `freq` on a log2-frequency axis.

    NaN levels are dropped first. If `freq` falls outside the measured range the
    nearest edge value is used (np.interp clamps). Requires >= 1 valid point.
    """
    valid = np.isfinite(cfs) & np.isfinite(levels)
    cf = np.asarray(cfs, dtype=np.float64)[valid]
    lv = np.asarray(levels, dtype=np.float64)[valid]
    if cf.size == 0:
        return float("nan")
    order = np.argsort(cf)
    cf = cf[order]
    lv = lv[order]
    # Exact match short-circuit (avoids any interpolation rounding).
    hit = np.isclose(cf, freq)
    if np.any(hit):
        return float(lv[hit][0])
    return float(np.interp(np.log2(freq), np.log2(cf), lv))


def _ear_pta4(cfs: np.ndarray, levels: np.ndarray) -> float:
    """Better-ear-independent PTA4 for a single ear (mean of 500/1k/2k/4k Hz)."""
    return float(np.mean([_level_at(cfs, levels, f) for f in _PTA4_FREQS]))


def audiogram_descriptors(
    cfs: Sequence[float],
    levels_l: Sequence[float],
    levels_r: Sequence[float],
) -> Dict[str, object]:
    """Compute interpretable descriptors from a left/right pure-tone audiogram.

    Parameters
    ----------
    cfs : sequence of audiometric centre frequencies (Hz), shared by both ears.
    levels_l, levels_r : dB-HL thresholds (same length as `cfs`); NaN = missing.

    Returns a dict with:
        pta4       : better-ear mean of 500/1000/2000/4000 Hz
        hf_slope   : better-ear level(4000) - level(1000)   (positive = sloping loss)
        lf_pta     : better-ear mean of 250/500 Hz
        asym       : |PTA4(left) - PTA4(right)|
        better_ear : "left" or "right" (the ear with the lower = better PTA4)
        pta4_left, pta4_right : per-ear PTA4 (kept for error analysis / debugging)
    """
    cfs_a = np.asarray(cfs, dtype=np.float64)
    lvl_l = np.asarray(levels_l, dtype=np.float64)
    lvl_r = np.asarray(levels_r, dtype=np.float64)
    if cfs_a.shape != lvl_l.shape or cfs_a.shape != lvl_r.shape:
        raise ValueError("cfs, levels_l and levels_r must have identical shape")

    pta4_l = _ear_pta4(cfs_a, lvl_l)
    pta4_r = _ear_pta4(cfs_a, lvl_r)

    # Better ear = lower (better) PTA4. Ties resolve to the left ear.
    if pta4_l <= pta4_r:
        better_ear = "left"
        best_cfs, best_lvl, pta4 = cfs_a, lvl_l, pta4_l
    else:
        better_ear = "right"
        best_cfs, best_lvl, pta4 = cfs_a, lvl_r, pta4_r

    hf_slope = _level_at(best_cfs, best_lvl, 4000.0) - _level_at(best_cfs, best_lvl, 1000.0)
    lf_pta = float(np.mean([_level_at(best_cfs, best_lvl, f) for f in _LF_PTA_FREQS]))
    asym = float(abs(pta4_l - pta4_r))

    return {
        "pta4": float(pta4),
        "hf_slope": float(hf_slope),
        "lf_pta": float(lf_pta),
        "asym": asym,
        "better_ear": better_ear,
        "pta4_left": float(pta4_l),
        "pta4_right": float(pta4_r),
    }


def severity_band(pta4: float) -> str:
    """Map a better-ear PTA4 (dB HL) to a WHO 2021 hearing-loss grade label."""
    if not np.isfinite(pta4):
        return "unknown"
    for edge, label in WHO_2021_SEVERITY_EDGES:
        if pta4 < edge:
            return label
    return WHO_2021_SEVERITY_EDGES[-1][1]  # pragma: no cover (inf edge guarantees a hit)


def add_interactions(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    desc_cols: Sequence[str] = ("pta4", "hf_slope"),
) -> pd.DataFrame:
    """Append `<feature>__x_<desc>` interaction columns to a copy of `df`.

    IMPORTANT: this is a plain element-wise product and is only meaningful when
    BOTH `feature_cols` and `desc_cols` are ALREADY STANDARDISED (z-scored on the
    training split). Interactions of unstandardised columns are dominated by raw
    scale and are not interpretable; standardise upstream before calling this.

    Does not mutate `df`; returns a new DataFrame with the extra columns.
    """
    missing = [c for c in (*feature_cols, *desc_cols) if c not in df.columns]
    if missing:
        raise KeyError(f"columns not found in DataFrame: {missing}")

    out = df.copy()
    for feat in feature_cols:
        for desc in desc_cols:
            out[f"{feat}__x_{desc}"] = df[feat].to_numpy() * df[desc].to_numpy()
    return out
