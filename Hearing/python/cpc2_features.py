"""Per-ear acoustic speech-pattern features for the CPC2 intelligibility study.

Reads a hearing-aid output signal (CPC2 signals are 32 kHz 16-bit **stereo** WAV),
polyphase-resamples each ear to 16 kHz, and extracts the interpretable
speech-pattern feature set from `speech_pattern_assessment.extract_speech_patterns`
independently for the left and right ear plus a "better-ear" selection.

This module deliberately does NOT re-implement any feature maths: it only wraps the
existing extractor so there is a single source of truth for the features.

`simulate_hearing()` is a placeholder hook (identity passthrough today). It is where
a per-listener pyclarity **MSBG** hearing-loss simulation will later plug in to test
hypothesis H1 (see docs/research_hypothesis.md). pyclarity is intentionally NOT
imported anywhere yet.

CLI
---
    python cpc2_features.py --wav-dir <dir> --out features.csv

Runs on any folder of .wav / .m4a files, caches rows to CSV keyed by file name, and
skips files already present (resume support). Works today on Hearing/audio/*.m4a and
Hearing/m4a_test/*.wav.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from math import gcd
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import wavfile

from speech_pattern_assessment import FEATURE_NAMES, extract_speech_patterns

# Deterministic by construction; fix the global seed anyway for safety.
np.random.seed(0)

TARGET_FS = 16000
AUDIO_EXTS = (".wav", ".m4a", ".mp3", ".ogg", ".flac")


def _decode_preserving_channels(path: Path) -> Tuple[int, np.ndarray]:
    """Return (fs, data) with data shape (n,) mono or (n, C) multi-channel, float64 in [-1, 1].

    WAV is read directly; other formats are decoded with ffmpeg at their NATIVE
    sample rate while preserving channel count (same ffmpeg/imageio_ffmpeg path used
    by baseline_crosstalk.load_wav_mono, but without the forced down-mix to mono).
    """
    if path.suffix.lower() != ".wav":
        ffmpeg_exe = shutil.which("ffmpeg")
        if ffmpeg_exe is None:
            import imageio_ffmpeg

            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_wav = Path(tmp_dir) / "decoded.wav"
            # No -ac (keep channels) and no -ar (keep native rate); resample happens below.
            subprocess.run(
                [ffmpeg_exe, "-y", "-i", str(path), str(tmp_wav)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            fs, data = wavfile.read(str(tmp_wav))
    else:
        fs, data = wavfile.read(str(path))

    if np.issubdtype(data.dtype, np.integer):
        max_val = float(np.iinfo(data.dtype).max)
        audio = data.astype(np.float64) / max_val
    else:
        audio = data.astype(np.float64)
    return int(fs), audio


def _resample_poly(x: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    """Polyphase resample a 1-D signal fs_in -> fs_out (gcd-reduced up/down factors)."""
    if fs_in == fs_out:
        return np.asarray(x, dtype=np.float64)
    g = gcd(int(fs_out), int(fs_in))
    return signal.resample_poly(np.asarray(x, dtype=np.float64), fs_out // g, fs_in // g)


def load_audio_per_ear(path: Path, target_fs: int = TARGET_FS) -> Tuple[np.ndarray, np.ndarray, int]:
    """Load a WAV/M4A file as (left, right, fs) polyphase-resampled to `target_fs`.

    Mono inputs are duplicated to both ears. Inputs with >2 channels keep the first
    two. Returns float64 arrays and `fs == target_fs`.
    """
    path = Path(path)
    fs_in, data = _decode_preserving_channels(path)

    if data.ndim == 1:
        left = right = data
    else:
        left = data[:, 0]
        right = data[:, 1] if data.shape[1] >= 2 else data[:, 0]

    left_rs = _resample_poly(left, fs_in, target_fs)
    right_rs = _resample_poly(right, fs_in, target_fs)
    # Guard against off-by-one length mismatch from independent resampling.
    n = min(len(left_rs), len(right_rs))
    return left_rs[:n], right_rs[:n], target_fs


def simulate_hearing(sig: np.ndarray, fs: int, audiogram: object = None, method: str = "passthrough") -> np.ndarray:
    """Optional per-listener hearing-loss simulation hook.

    Default (`method="passthrough"`) returns the signal unchanged, so the whole
    pipeline runs today without pyclarity. Setting `method="msbg"` is reserved for a
    future pyclarity MSBG implementation driven by `audiogram` (see H1). pyclarity is
    NOT imported until that path is implemented.
    """
    if method == "passthrough":
        return np.asarray(sig, dtype=np.float64)
    if method == "msbg":
        raise NotImplementedError(
            "MSBG hearing-loss simulation is not implemented yet. It will wrap pyclarity's "
            "MSBG model (not installed). Install pyclarity and implement this branch before "
            "using method='msbg'."
        )
    raise ValueError(f"unknown simulate_hearing method {method!r} (use 'passthrough' or 'msbg')")


def features_per_ear(
    left: np.ndarray,
    right: np.ndarray,
    fs: int,
    better_ear: str = "left",
) -> Dict[str, float]:
    """Extract speech-pattern features for both ears + a better-ear copy.

    Returns a flat dict with keys ``<FEATURE>_l``, ``<FEATURE>_r`` and
    ``<FEATURE>_better`` for every name in `speech_pattern_assessment.FEATURE_NAMES`.
    `better_ear` selects which ear supplies the ``_better`` values ("left"/"right").
    """
    if better_ear not in ("left", "right"):
        raise ValueError(f"better_ear must be 'left' or 'right', got {better_ear!r}")

    rep_l, _ = extract_speech_patterns(np.asarray(left, dtype=np.float64), fs)
    rep_r, _ = extract_speech_patterns(np.asarray(right, dtype=np.float64), fs)
    vec_l = rep_l.to_feature_vector()
    vec_r = rep_r.to_feature_vector()
    vec_better = vec_l if better_ear == "left" else vec_r

    out: Dict[str, float] = {}
    for i, name in enumerate(FEATURE_NAMES):
        out[f"{name}_l"] = float(vec_l[i])
        out[f"{name}_r"] = float(vec_r[i])
        out[f"{name}_better"] = float(vec_better[i])
    return out


def _gather_audio_files(wav_dir: Path) -> List[Path]:
    """Return sorted audio files (by supported extension) directly inside `wav_dir`."""
    files: List[Path] = []
    for ext in AUDIO_EXTS:
        files.extend(wav_dir.glob(f"*{ext}"))
        files.extend(wav_dir.glob(f"*{ext.upper()}"))
    # De-dup (case-insensitive globs can overlap on some filesystems) and sort by name.
    uniq = {f.resolve(): f for f in files}
    return sorted(uniq.values(), key=lambda p: p.name)


def build_feature_csv(
    wav_dir: Path,
    out_csv: Path,
    target_fs: int = TARGET_FS,
    better_ear: str = "left",
) -> pd.DataFrame:
    """Extract per-ear features for every audio file in `wav_dir`, caching to `out_csv`.

    Resume support: files whose name is already a row in `out_csv` are skipped. Returns
    the full (existing + new) DataFrame.
    """
    wav_dir = Path(wav_dir)
    out_csv = Path(out_csv)
    files = _gather_audio_files(wav_dir)

    existing = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
    done = set(existing["file"].astype(str)) if "file" in existing.columns else set()

    new_rows: List[Dict[str, object]] = []
    for path in files:
        if path.name in done:
            print(f"[skip] {path.name} (already in {out_csv.name})")
            continue
        try:
            left, right, fs = load_audio_per_ear(path, target_fs)
            feats = features_per_ear(left, right, fs, better_ear=better_ear)
        except Exception as exc:  # keep going; a bad file shouldn't abort the batch
            print(f"[warn] failed on {path.name}: {exc}")
            continue
        row: Dict[str, object] = {"file": path.name, "n_samples": int(len(left)), "fs": int(fs)}
        row.update(feats)
        new_rows.append(row)
        print(f"[ok] {path.name} ({len(left)} samples @ {fs} Hz)")

    combined = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True) if new_rows else existing
    if new_rows or not out_csv.exists():
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(out_csv, index=False)
    print(f"[done] {len(new_rows)} new, {len(combined)} total rows -> {out_csv}")
    return combined


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract per-ear CPC2 speech-pattern features to CSV.")
    ap.add_argument("--wav-dir", type=Path, required=True, help="Folder of .wav/.m4a files.")
    ap.add_argument("--out", type=Path, required=True, help="Output CSV (created/appended, resume-aware).")
    ap.add_argument("--target-fs", type=int, default=TARGET_FS, help="Resample target (Hz, default 16000).")
    ap.add_argument("--better-ear", choices=("left", "right"), default="left", help="Ear for the _better columns.")
    args = ap.parse_args()
    build_feature_csv(args.wav_dir, args.out, target_fs=args.target_fs, better_ear=args.better_ear)


if __name__ == "__main__":
    main()
