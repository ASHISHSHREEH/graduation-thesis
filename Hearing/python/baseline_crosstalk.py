"""Step 1: Baseline Hearing Aid Input->Output Simulation with Acoustic Crosstalk.

Python DSP mirror of `matlab/step1_baseline_crosstalk.m` and
`matlab/build_baseline_simulink_model.m`. Models a passthrough hearing aid
closed-loop system with a delayed and bandpass-filtered acoustic feedback path:

    F(z) = feedback_gain * z^(-delay_samples) * H_fb(z)

and forward path:

    y(n) = tanh(forward_gain * (x(n) + f(n)))  [optional soft limiter]
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import signal
from scipy.io import wavfile


@dataclass
class CrosstalkConfig:
    """Parameters defining the closed-loop acoustic crosstalk simulation."""

    sample_rate: int = 16000
    forward_gain: float = 1.0
    feedback_gain: float = 0.35
    delay_ms: float = 3.0
    lowcut_hz: float = 800.0
    highcut_hz: float = 4500.0
    filter_order: int = 2
    use_soft_limiter: bool = True


def resolve_default_input_audio(hearing_root: Path, wav_path: Optional[Path] = None) -> Path:
    """Resolve explicit `--wav`, Japanese TUIS .m4a test clip (`audio/` or root), or fallback ARCTIC WAV."""
    if wav_path is not None:
        return wav_path
    for candidate in (
        hearing_root / "audio" / "Tokyo University of Information Sciences 3.m4a",
        hearing_root / "Tokyo University of Information Sciences 3.m4a",
    ):
        if candidate.exists():
            return candidate
    audio_dir = hearing_root / "audio"
    if audio_dir.exists():
        first_local = sorted([*audio_dir.glob("*.m4a"), *audio_dir.glob("*.wav")])
        if first_local:
            return first_local[0]
    return hearing_root.parent / "all" / "data" / "ABA" / "wav" / "arctic_a0001.wav"


def load_wav_mono(path: Path) -> Tuple[int, np.ndarray]:
    """Load WAV (or M4A/MP3/OGG via ffmpeg/imageio_ffmpeg) as float64 mono in [-1, 1]."""
    if path.suffix.lower() != ".wav":
        ffmpeg_exe = shutil.which("ffmpeg")
        if ffmpeg_exe is None:
            import imageio_ffmpeg

            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_wav = Path(tmp_dir) / "decoded.wav"
            subprocess.run(
                [ffmpeg_exe, "-y", "-i", str(path), "-ac", "1", "-ar", "16000", str(tmp_wav)],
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

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    return int(fs), audio


def save_wav_mono(path: Path, fs: int, audio: np.ndarray) -> None:
    """Save float64 audio clipped safely to [-1, 1] as 16-bit PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    wavfile.write(str(path), fs, pcm16)


def compute_loop_gain_margin(cfg: CrosstalkConfig) -> Dict[str, float]:
    """Evaluate open-loop frequency response G * F(e^jw) to predict stability."""
    nyq = 0.5 * cfg.sample_rate
    hi = min(cfg.highcut_hz, 0.90 * nyq)
    b_fb, a_fb = signal.butter(cfg.filter_order, [cfg.lowcut_hz / nyq, hi / nyq], btype="bandpass")

    delay_samples = max(1, round((cfg.delay_ms / 1000.0) * cfg.sample_rate))
    w, h_fb = signal.freqz(b_fb, a_fb, worN=4096, fs=cfg.sample_rate)
    omega = 2.0 * np.pi * w / cfg.sample_rate
    loop_resp = cfg.forward_gain * cfg.feedback_gain * h_fb * np.exp(-1j * omega * delay_samples)

    mag = np.abs(loop_resp)
    phase = np.unwrap(np.angle(loop_resp))
    # Phase crossings near multiples of 2*pi indicate potential Barkhausen oscillation
    phase_mod = np.angle(np.exp(1j * phase))
    crossings = np.where((phase_mod[:-1] * phase_mod[1:] <= 0) & (np.abs(phase_mod[:-1] - phase_mod[1:]) < np.pi))[0]

    max_loop_gain = float(np.max(mag))
    if len(crossings) > 0:
        critical_gain = float(np.max(mag[crossings]))
        critical_freq = float(w[crossings[int(np.argmax(mag[crossings]))]])
    else:
        critical_gain = max_loop_gain
        critical_freq = float(w[int(np.argmax(mag))])

    gain_margin_db = float(-20.0 * np.log10(max(critical_gain, 1e-12)))
    return {
        "max_open_loop_gain": max_loop_gain,
        "critical_phase_loop_gain": critical_gain,
        "critical_freq_hz": critical_freq,
        "gain_margin_db": gain_margin_db,
        "delay_samples": float(delay_samples),
    }


def simulate_crosstalk_loop(x: np.ndarray, cfg: CrosstalkConfig) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Run sample-accurate closed-loop crosstalk simulation on mono signal `x`."""
    nyq = 0.5 * cfg.sample_rate
    hi = min(cfg.highcut_hz, 0.90 * nyq)
    b_fb, a_fb = signal.butter(cfg.filter_order, [cfg.lowcut_hz / nyq, hi / nyq], btype="bandpass")

    delay_samples = max(1, round((cfg.delay_ms / 1000.0) * cfg.sample_rate))
    delay_buf = np.zeros(delay_samples, dtype=np.float64)
    delay_idx = 0

    # Direct Form II Transposed coefficients (normalized so a[0] == 1)
    b_fb = b_fb / a_fb[0]
    a_fb = a_fb / a_fb[0]
    order = len(a_fb) - 1
    z_state = np.zeros(order, dtype=np.float64)

    y = np.zeros_like(x, dtype=np.float64)
    fb_trace = np.zeros_like(x, dtype=np.float64)

    for n in range(len(x)):
        y_delayed = delay_buf[delay_idx]

        # Step IIR filter H_fb(z) one sample using DF-II transposed state
        y_filt = b_fb[0] * y_delayed + z_state[0]
        for k in range(1, order):
            z_state[k - 1] = b_fb[k] * y_delayed - a_fb[k] * y_filt + z_state[k]
        z_state[order - 1] = b_fb[order] * y_delayed - a_fb[order] * y_filt

        fb_sample = cfg.feedback_gain * y_filt
        fb_trace[n] = fb_sample

        y_raw = cfg.forward_gain * (x[n] + fb_sample)
        if cfg.use_soft_limiter:
            y_out = np.tanh(y_raw)
        else:
            y_out = float(np.clip(y_raw, -10.0, 10.0))
        y[n] = y_out

        delay_buf[delay_idx] = y_out
        delay_idx = (delay_idx + 1) % delay_samples

    rms_in = float(np.sqrt(np.mean(x ** 2)))
    rms_out = float(np.sqrt(np.mean(y ** 2)))
    rms_fb = float(np.sqrt(np.mean(fb_trace ** 2)))
    diff_rms = float(np.sqrt(np.mean((y - cfg.forward_gain * x) ** 2)))

    metrics = {
        "rms_in_dbfs": float(20.0 * np.log10(rms_in + 1e-12)),
        "rms_out_dbfs": float(20.0 * np.log10(rms_out + 1e-12)),
        "rms_feedback_dbfs": float(20.0 * np.log10(rms_fb + 1e-12)),
        "crosstalk_distortion_dbfs": float(20.0 * np.log10(diff_rms + 1e-12)),
        "peak_out": float(np.max(np.abs(y))),
    }
    metrics.update(compute_loop_gain_margin(cfg))
    return y, fb_trace, metrics


def main(wav_path: Optional[Path] = None) -> None:
    hearing_root = Path(__file__).resolve().parent.parent
    input_wav = resolve_default_input_audio(hearing_root, wav_path)
    out_dir = hearing_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    if input_wav.exists():
        fs, x = load_wav_mono(input_wav)
        source_label = str(input_wav)
    else:
        fs = 16000
        t = np.arange(0, 2.5, 1.0 / fs)
        x = 0.2 * np.sin(2 * np.pi * 440.0 * t) + 0.1 * np.sin(2 * np.pi * 1200.0 * t)
        source_label = "synthetic_tone"

    scenarios = [
        ("passthrough_no_feedback", CrosstalkConfig(sample_rate=fs, forward_gain=1.0, feedback_gain=0.0)),
        ("stable_crosstalk", CrosstalkConfig(sample_rate=fs, forward_gain=1.0, feedback_gain=0.35)),
        ("marginal_ringing", CrosstalkConfig(sample_rate=fs, forward_gain=1.0, feedback_gain=0.85)),
        ("unstable_howling", CrosstalkConfig(sample_rate=fs, forward_gain=1.5, feedback_gain=0.95)),
    ]

    summary = {"input_source": source_label, "sample_rate": fs, "num_samples": len(x), "scenarios": {}}

    for name, cfg in scenarios:
        y, _, metrics = simulate_crosstalk_loop(x, cfg)
        out_wav = out_dir / f"python_{name}.wav"
        save_wav_mono(out_wav, fs, y)
        summary["scenarios"][name] = metrics
        print(
            f"[{name}] RMS in={metrics['rms_in_dbfs']:.2f} dBFS | "
            f"RMS out={metrics['rms_out_dbfs']:.2f} dBFS | "
            f"Gain margin={metrics['gain_margin_db']:.2f} dB "
            f"(f_crit={metrics['critical_freq_hz']:.1f} Hz) | "
            f"Peak={metrics['peak_out']:.4f}"
        )

    metrics_path = out_dir / "baseline_crosstalk_metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved WAV outputs and metrics to: {out_dir}")


if __name__ == "__main__":
    main()
