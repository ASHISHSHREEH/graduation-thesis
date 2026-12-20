"""Block-level ablation of the hearing-aid DSP chain for the CPC2 study.

Runs our closed-loop hearing aid in cumulative configurations and records, for each
condition x listener-audiogram x input SNR, the output WAV and the per-ear
speech-pattern feature vector. A pluggable `model` (features DataFrame ->
predicted_correctness) later lets us read off how much each DSP block changes
*predicted* intelligibility; the default model returns NaN so the harness runs today.

Conditions (cumulative):
    C0  noisy input (no aid)              -- bypass, output = noisy signal
    C1  + noise reduction                 -- NR only
    C2  + WDRC compression                -- NR + WDRC
    C3  + audiogram EQ                    -- NR + WDRC + EQ
    C4  full chain (+ AFC, limiter)       -- NR + WDRC + EQ + AFC + shifter + limiter

IMPORTANT: conditions are built ONLY by toggling the `enabled` flags that already
exist on each block's config dataclass. No DSP block was modified, so the existing
scripts and watchdog.py produce byte-identical default outputs (guarded by
tests/test_block_ablation.py).
"""

from __future__ import annotations

import argparse
import json
from math import gcd
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import signal

from audiogram_features import audiogram_descriptors, severity_band
from baseline_crosstalk import CrosstalkConfig, load_wav_mono, resolve_default_input_audio, save_wav_mono
from cpc2_features import features_per_ear, simulate_hearing
from hearing_aid_dsp import (
    AFCConfig,
    EQConfig,
    FrequencyShifterConfig,
    LimiterConfig,
    MultibandWDRCConfig,
    NRConfig,
)
from hearing_aid_pipeline import HearingAidConfig, simulate_hearing_aid_loop
from speech_pattern_assessment import FEATURE_NAMES
from step4_evaluation_harness import make_environmental_noise, mix_at_snr

DEFAULT_SNRS = (0.0, 5.0, 10.0)
NOISE_SEED_BASE = 1000  # per-SNR seed = base + int(snr); fixed for reproducibility


def condition_configs(fs: int, crosstalk: CrosstalkConfig) -> List[Tuple[str, str, Optional[HearingAidConfig]]]:
    """Return the ordered (id, description, config) list for C0..C4.

    C0's config is None (bypass: the output is the unprocessed noisy input). Every
    other condition only flips `enabled` flags; all other parameters stay at the
    library defaults so the processed signal matches the stock pipeline.
    """
    def cfg(nr: bool, wdrc: bool, eq: bool, afc: bool, limiter: bool, shifter: bool) -> HearingAidConfig:
        return HearingAidConfig(
            crosstalk=crosstalk,
            afc=AFCConfig(sample_rate=fs, enabled=afc),
            nr=NRConfig(sample_rate=fs, enabled=nr),
            wdrc=MultibandWDRCConfig(enabled=wdrc),
            eq=EQConfig(enabled=eq),
            limiter=LimiterConfig(enabled=limiter),
            shifter=FrequencyShifterConfig(enabled=shifter),
        )

    return [
        ("C0", "noisy input (no aid)", None),
        ("C1", "+ noise reduction", cfg(nr=True, wdrc=False, eq=False, afc=False, limiter=False, shifter=False)),
        ("C2", "+ WDRC compression", cfg(nr=True, wdrc=True, eq=False, afc=False, limiter=False, shifter=False)),
        ("C3", "+ audiogram EQ", cfg(nr=True, wdrc=True, eq=True, afc=False, limiter=False, shifter=False)),
        ("C4", "full chain (+ AFC, limiter)", cfg(nr=True, wdrc=True, eq=True, afc=True, limiter=True, shifter=True)),
    ]


def run_condition(noisy: np.ndarray, cfg: Optional[HearingAidConfig]) -> np.ndarray:
    """Produce the output signal for one condition (C0 bypass -> the noisy input)."""
    if cfg is None:
        return np.asarray(noisy, dtype=np.float64)
    y, _, _ = simulate_hearing_aid_loop(noisy, cfg)
    return y


def _dummy_model(features: pd.DataFrame) -> np.ndarray:
    """Default model: returns NaN for every row so the harness runs with no trained model."""
    return np.full(len(features), np.nan, dtype=np.float64)


def _load_default_speech(hearing_root: Path, wav_path: Optional[Path], max_seconds: float) -> Tuple[np.ndarray, int, str]:
    """Load the repo's default input audio as mono 16 kHz, trimmed to `max_seconds`."""
    fs_target = 16000
    input_wav = resolve_default_input_audio(hearing_root, wav_path)
    if input_wav.exists():
        fs_orig, x = load_wav_mono(input_wav)
        if fs_orig != fs_target:
            g = gcd(fs_target, fs_orig)
            x = signal.resample_poly(x, fs_target // g, fs_orig // g)
        source = str(input_wav)
    else:
        # Fallback synthetic vowel-like tone so the harness never hard-fails.
        t = np.arange(0, max_seconds, 1.0 / fs_target)
        x = 0.2 * np.sin(2 * np.pi * 220.0 * t) + 0.12 * np.sin(2 * np.pi * 660.0 * t)
        source = "synthetic_tone"
    max_len = int(max_seconds * fs_target)
    if len(x) > max_len:
        x = x[:max_len]
    return np.asarray(x, dtype=np.float64), fs_target, source


def run_ablation(
    hearing_root: Path,
    audiograms: Dict[str, dict],
    model: Callable[[pd.DataFrame], np.ndarray] = _dummy_model,
    snrs: Tuple[float, ...] = DEFAULT_SNRS,
    wav_path: Optional[Path] = None,
    max_seconds: float = 2.0,
    out_dir: Optional[Path] = None,
    save_wavs: bool = True,
) -> pd.DataFrame:
    """Run the full C0..C4 x audiogram x SNR ablation and return a results DataFrame.

    Writes output WAVs and `ablation_results.csv` into `out_dir`
    (default Hearing/outputs/ablation/). `model` maps a DataFrame whose columns are
    `FEATURE_NAMES` to a predicted-correctness array.
    """
    out_dir = Path(out_dir) if out_dir is not None else hearing_root / "outputs" / "ablation"
    out_dir.mkdir(parents=True, exist_ok=True)

    clean, fs, source = _load_default_speech(hearing_root, wav_path, max_seconds)
    crosstalk = CrosstalkConfig(sample_rate=fs)  # library defaults (feedback_gain=0.35, stable)

    rows: List[Dict[str, object]] = []
    for snr_db in snrs:
        noise = make_environmental_noise(len(clean), fs, noise_type="hvac_wind", seed=NOISE_SEED_BASE + int(snr_db))
        noisy = mix_at_snr(clean, noise, snr_db)

        for ag_id, ag in audiograms.items():
            if ag_id.startswith("_"):
                continue  # skip the "_note" metadata entry
            desc = audiogram_descriptors(ag["audiogram_cfs"], ag["audiogram_levels_l"], ag["audiogram_levels_r"])
            band = severity_band(desc["pta4"])

            # Extract the C0 feature vector first so later conditions can be differenced against it.
            cond_feats: Dict[str, Dict[str, float]] = {}
            for cond_id, cond_desc, cfg in condition_configs(fs, crosstalk):
                y = run_condition(noisy, cfg)
                heard = simulate_hearing(y, fs, audiogram=ag, method="passthrough")
                feats = features_per_ear(heard, heard, fs, better_ear="left")
                base = {name: feats[f"{name}_better"] for name in FEATURE_NAMES}
                cond_feats[cond_id] = base

                if save_wavs:
                    wav_name = f"{ag_id}_{int(snr_db):+03d}dB_{cond_id}.wav"
                    save_wav_mono(out_dir / wav_name, fs, y)
                    wav_rel = str((out_dir / wav_name).relative_to(hearing_root))
                else:
                    wav_rel = ""

                rows.append({
                    "audiogram": ag_id,
                    "listener_name": ag.get("name", ag_id),
                    "severity": band,
                    "pta4": round(float(desc["pta4"]), 2),
                    "better_ear": desc["better_ear"],
                    "snr_db": snr_db,
                    "condition": cond_id,
                    "condition_desc": cond_desc,
                    "source": source,
                    "wav": wav_rel,
                    **base,
                })

            # Fill per-condition feature deltas (Cn - C0) now that C0 is known.
            c0 = cond_feats["C0"]
            for r in rows[-len(cond_feats):]:
                for name in FEATURE_NAMES:
                    r[f"{name}_delta"] = r[name] - c0[name]

    df = pd.DataFrame(rows)

    # Attach model predictions over the FEATURE_NAMES columns.
    preds = np.asarray(model(df[list(FEATURE_NAMES)].copy()), dtype=np.float64)
    if len(preds) != len(df):
        raise ValueError(f"model returned {len(preds)} predictions for {len(df)} rows")
    df["predicted_correctness"] = preds

    out_csv = out_dir / "ablation_results.csv"
    df.to_csv(out_csv, index=False)
    print(f"[ablation] {len(df)} rows ({len(snrs)} SNRs x {sum(1 for k in audiograms if not k.startswith('_'))} audiograms x 5 conditions) -> {out_csv}")
    return df


def _load_audiograms(path: Path) -> Dict[str, dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    hearing_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Block-level DSP ablation for CPC2 Layer 2.")
    ap.add_argument("--wav", type=Path, default=None, help="Optional custom input speech (default: repo resolver).")
    ap.add_argument("--audiograms", type=Path, default=hearing_root / "data" / "test_audiograms.json",
                    help="JSON of listener audiograms (CPC2 listeners.json schema).")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output dir (default outputs/ablation/).")
    ap.add_argument("--max-seconds", type=float, default=2.0, help="Trim input speech to this many seconds.")
    ap.add_argument("--snrs", type=float, nargs="+", default=list(DEFAULT_SNRS), help="Input SNR levels (dB).")
    args = ap.parse_args()

    audiograms = _load_audiograms(args.audiograms)
    run_ablation(
        hearing_root,
        audiograms,
        model=_dummy_model,
        snrs=tuple(args.snrs),
        wav_path=args.wav,
        max_seconds=args.max_seconds,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
