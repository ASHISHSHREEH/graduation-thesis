"""AFC benchmark: usable gain, determinism, and frequency-shifter image rejection.

Reproduces the evidence behind the AFC defaults in `hearing_aid_dsp.py`
(NLMS, mu = 0.002, no pre-whitening, 10 Hz single-sideband shift before the
limiter). Run it on real speech; synthetic input is only a smoke test.

    python afc_benchmark.py --wav a.wav b.wav     # gain ablation on your speech
    python afc_benchmark.py --verify-shifter      # image rejection, all rates
    python afc_benchmark.py --quick               # fewer gains, shorter run

Closed loop per sample (simulated, not a measured hearing-aid path):

    mic = x + feedback_gain * H_bp(z) z^-D y
    e   = mic - w^T y_hist                 (AFC)
    y   = tanh(g * shift(e delayed by 4 ms))

Metric: distortion = level of (e - x) relative to x over the last 5 s, in dB.
It is what the listener hears that is not the input. Values near 0 dB or
above mean the loop is howling or the canceller has diverged.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal
from scipy.signal.windows import blackmanharris

from baseline_crosstalk import CrosstalkConfig, load_wav_mono
from hearing_aid_dsp import (
    _SHIFTER_COEFFS,
    AdaptiveFeedbackCanceller,
    AFCConfig,
    FrequencyShifter,
    FrequencyShifterConfig,
)

FS = 16000
FORWARD_DELAY_MS = 4.0

# (label, AFCConfig overrides, shift_hz or None)
CONFIGS: List[Tuple[str, Dict[str, object], Optional[float]]] = [
    ("AFC off", dict(enabled=False), None),
    ("legacy: fixed prewhite mu .15", dict(use_prewhitening=True, prewhitening_mode="fixed", step_size=0.15), None),
    ("PEM (adaptive LPC+LTP)", dict(use_prewhitening=True, prewhitening_mode="adaptive"), None),
    ("NLMS .002, no shift", dict(), None),
    ("NLMS .002 + 10 Hz shift [default]", dict(), 10.0),
    ("NLMS .002 + 20 Hz shift", dict(), 20.0),
    ("NLMS .005 + 10 Hz shift", dict(step_size=0.005), 10.0),
]


def _db(v: np.ndarray) -> float:
    return float(20.0 * np.log10(np.sqrt(np.mean(v ** 2)) + 1e-15))


def synthetic_speech(fs: int, seconds: float = 8.0, seed: int = 0) -> np.ndarray:
    """Voiced/unvoiced bursts with gliding pitch through three formants. Smoke test only."""
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    out = np.zeros(n)
    pos = 0
    while pos < n:
        seg = int(fs * rng.uniform(0.15, 0.45))
        f0 = rng.uniform(95, 220) * np.linspace(1.0, rng.uniform(0.8, 1.2), seg)
        phase = np.cumsum(f0 / fs)
        src = (np.diff(np.floor(phase), prepend=0.0) > 0).astype(float) if rng.random() < 0.8 else rng.standard_normal(seg) * 0.1
        y = src
        for fc, bw in zip(rng.uniform([500, 1200, 2400], [800, 2000, 3200]), (80, 120, 160)):
            r = np.exp(-np.pi * bw / fs)
            y = signal.lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * fc / fs), r * r], y)
        y *= np.hanning(seg)
        end = min(n, pos + seg)
        out[pos:end] = y[: end - pos]
        pos = end + int(fs * rng.uniform(0.05, 0.25))
    return 0.1 * out / (np.max(np.abs(out)) + 1e-12)


def load_input(paths: Sequence[Path], repeats: int) -> Tuple[np.ndarray, str]:
    gap = np.zeros(int(0.15 * FS))
    parts: List[np.ndarray] = []
    for p in paths:
        fs, x = load_wav_mono(p)
        if fs != FS:
            g = np.gcd(int(fs), FS)
            x = signal.resample_poly(x, FS // g, int(fs) // g)
        parts += [x, gap]
    if parts:
        return np.concatenate(parts * repeats), ", ".join(p.name for p in paths)
    return synthetic_speech(FS), "SYNTHETIC (smoke test only, not evidence)"


def simulate(x: np.ndarray, afc_kw: Dict[str, object], shift_hz: Optional[float], gain_db: float) -> Tuple[float, int, np.ndarray]:
    cfg = CrosstalkConfig(sample_rate=FS)
    nyq = 0.5 * FS
    b, a = signal.butter(cfg.filter_order, [cfg.lowcut_hz / nyq, min(cfg.highcut_hz, 0.9 * nyq) / nyq], btype="bandpass")
    order = len(a) - 1
    z = np.zeros(order)
    d = int(round(cfg.delay_ms * 1e-3 * FS))
    dbuf = np.zeros(d)
    di = 0
    pre = int(round(FORWARD_DELAY_MS * 1e-3 * FS))
    fwd = np.zeros(pre)
    fi = 0
    shifter = FrequencyShifter(FS, FrequencyShifterConfig(shift_hz=shift_hz or 0.0, enabled=shift_hz is not None))
    afc = AdaptiveFeedbackCanceller(AFCConfig(sample_rate=FS, filter_length=int(round(0.009 * FS)), **afc_kw))  # type: ignore[arg-type]
    g = 10.0 ** (gain_db / 20.0)
    e_tr = np.zeros(len(x))
    for i in range(len(x)):
        yd = dbuf[di]
        yf = b[0] * yd + z[0]
        for k in range(1, order):
            z[k - 1] = b[k] * yd - a[k] * yf + z[k]
        z[order - 1] = b[order] * yd - a[order] * yf
        err, _ = afc.step_and_update(x[i] + cfg.feedback_gain * yf)
        e_tr[i] = err
        u = fwd[fi]
        fwd[fi] = err
        fi = (fi + 1) % pre
        yv = float(np.tanh(g * shifter.process_sample(u)))
        afc.push_output(yv)
        dbuf[di] = yv
        di = (di + 1) % d
    tail = slice(max(0, len(x) - 5 * FS), None)
    return _db(e_tr[tail] - x[tail]) - _db(x[tail]), afc.clamp_events, e_tr


def _job(args):
    x, label, kw, shift, g = args
    dist, clamps, _ = simulate(x, kw, shift, g)
    return label, g, dist, clamps


def run_ablation(x: np.ndarray, source: str, gains: Sequence[float], workers: Optional[int]) -> None:
    jobs = [(x, label, kw, shift, g) for label, kw, shift in CONFIGS for g in gains]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = {(lab, g): (d, c) for lab, g, d, c in ex.map(_job, jobs)}
    print(f"input: {source}  ({len(x) / FS:.1f} s @ {FS} Hz, {FORWARD_DELAY_MS:.0f} ms forward delay)")
    print("distortion (e - x) re x over the last 5 s, dB; >= ~0 dB means howling/diverged")
    print(f"{'config':<36}| " + " ".join(f"{'+' + str(int(g)):>6}" for g in gains) + " | max clamps")
    print("-" * (40 + 7 * len(gains) + 12))
    for label, _, _ in CONFIGS:
        row = " ".join(f"{res[(label, g)][0]:+6.1f}" for g in gains)
        print(f"{label:<36}| {row} | {max(res[(label, g)][1] for g in gains)}")


def run_determinism(x: np.ndarray, gain_db: float = 12.0) -> None:
    print(f"\ndeterminism at +{gain_db:.0f} dB: output change caused by a 1e-9 input nudge, re output")
    for label, kw, shift in CONFIGS[1:]:
        _, _, e1 = simulate(x, kw, shift, gain_db)
        _, _, e2 = simulate(x + 1e-9, kw, shift, gain_db)
        print(f"  {label:<36} {_db(e1 - e2) - _db(e1):+7.1f} dB   (chaotic if > about -100 dB)")


def verify_shifter(shift_hz: float = 10.0) -> bool:
    """Image-sideband rejection of the SSB shifter, Blackman-Harris windowed (low leakage)."""
    print(f"SSB shifter image rejection at {shift_hz:g} Hz shift (image re wanted sideband, dB)")
    probes = (85, 150, 500, 1000, 3000, 5000, 7000)
    print(f"{'fs':>6} | " + " ".join(f"{f:>6}" for f in probes) + " |  worst")
    ok = True
    for fs in sorted(_SHIFTER_COEFFS):
        vals = []
        for f0 in probes:
            sh = FrequencyShifter(fs, FrequencyShifterConfig(shift_hz=shift_hz))
            x = np.sin(2 * np.pi * f0 * np.arange(3 * fs) / fs)
            y = np.array([sh.process_sample(v) for v in x])[fs:]
            mag = np.abs(np.fft.rfft(y * blackmanharris(len(y))))
            fr = np.fft.rfftfreq(len(y), 1.0 / fs)

            def peak(f: float) -> float:
                k = int(np.argmin(np.abs(fr - f)))
                return float(mag[k - 2:k + 3].max())

            vals.append(20 * np.log10(peak(f0 - shift_hz) / peak(f0 + shift_hz)))
        worst = max(vals)
        ok &= worst < -60.0
        print(f"{fs:>6} | " + " ".join(f"{v:+6.1f}" for v in vals) + f" | {worst:+6.1f}")
    dis = FrequencyShifter(16000, FrequencyShifterConfig(enabled=False))
    probe = np.random.default_rng(1).standard_normal(1000)
    bypass_exact = all(dis.process_sample(v) == v for v in probe)
    print(f"disabled shifter is an exact pass-through: {bypass_exact}")
    return ok and bypass_exact


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wav", type=Path, nargs="*", default=[], help="Speech WAV files (multichannel is averaged to mono); resampled to 16 kHz.")
    ap.add_argument("--repeats", type=int, default=3, help="Concatenate the inputs this many times (adaptation time).")
    ap.add_argument("--quick", action="store_true", help="Gains 0/12/18 only, no determinism check.")
    ap.add_argument("--verify-shifter", action="store_true", help="Only measure shifter image rejection.")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    if args.verify_shifter:
        raise SystemExit(0 if verify_shifter() else 1)
    x, source = load_input(args.wav, args.repeats)
    gains = [0, 12, 18] if args.quick else [0, 6, 9, 12, 15, 18, 21, 24]
    run_ablation(x, source, gains, args.workers)
    if not args.quick:
        run_determinism(x)


if __name__ == "__main__":
    main()
