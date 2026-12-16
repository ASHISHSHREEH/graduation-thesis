"""Step 2: Full Hearing Aid DSP Pipeline with Acoustic Crosstalk Simulation.

Python DSP mirror of `matlab/step2_hearing_aid_pipeline.m` and
`matlab/build_hearing_aid_simulink_model.m`.

Closed-loop processing chain:
    m(n) = x(n) + F(z) y(n)
    e(n) = m(n) - AFC(y(n))
    u(n) = NR(e(n)) -> 4-band LR4 Crossover -> WDRC -> Audiogram EQ -> Limiter -> y(n)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import signal

from baseline_crosstalk import CrosstalkConfig, load_wav_mono, save_wav_mono
from hearing_aid_dsp import (
    AFCConfig,
    AdaptiveFeedbackCanceller,
    AudiogramEqualizer,
    EQConfig,
    LimiterConfig,
    MultibandWDRC,
    MultibandWDRCConfig,
    NRConfig,
    OutputSafetyLimiter,
    SpectralNoiseReducer,
)


@dataclass
class HearingAidConfig:
    """Top-level configuration for the full Step 2 closed-loop simulation."""

    crosstalk: CrosstalkConfig = field(default_factory=CrosstalkConfig)
    afc: AFCConfig = field(default_factory=AFCConfig)
    nr: NRConfig = field(default_factory=NRConfig)
    wdrc: MultibandWDRCConfig = field(default_factory=MultibandWDRCConfig)
    eq: EQConfig = field(default_factory=EQConfig)
    limiter: LimiterConfig = field(default_factory=LimiterConfig)
    preamp_gain: float = 1.0


def simulate_hearing_aid_loop(
    x: np.ndarray,
    cfg: HearingAidConfig,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, float]]:
    """Run sample-accurate closed-loop simulation of the full hearing aid DSP pipeline."""
    fs = cfg.crosstalk.sample_rate
    nyq = 0.5 * fs
    hi = min(cfg.crosstalk.highcut_hz, 0.90 * nyq)
    b_fb, a_fb = signal.butter(
        cfg.crosstalk.filter_order,
        [cfg.crosstalk.lowcut_hz / nyq, hi / nyq],
        btype="bandpass",
    )
    b_fb = b_fb / a_fb[0]
    a_fb = a_fb / a_fb[0]
    fb_order = len(a_fb) - 1
    fb_z = np.zeros(fb_order, dtype=np.float64)

    delay_samples = max(1, round((cfg.crosstalk.delay_ms / 1000.0) * fs))
    delay_buf = np.zeros(delay_samples, dtype=np.float64)
    delay_idx = 0

    # Ensure AFC filter length covers physical delay + resonant filter tail
    afc_len = max(cfg.afc.filter_length, delay_samples + int(round(0.006 * fs)))
    afc_cfg = AFCConfig(
        sample_rate=fs,
        filter_length=afc_len,
        step_size=cfg.afc.step_size,
        regularization=cfg.afc.regularization,
        vss_speech_weight=cfg.afc.vss_speech_weight,
        leakage=cfg.afc.leakage,
        max_weight_norm=cfg.afc.max_weight_norm,
        use_prewhitening=cfg.afc.use_prewhitening,
        enabled=cfg.afc.enabled,
    )
    afc = AdaptiveFeedbackCanceller(afc_cfg)

    nr_cfg = NRConfig(
        sample_rate=fs,
        hop_ms=cfg.nr.hop_ms,
        window_factor=cfg.nr.window_factor,
        min_gain_db=cfg.nr.min_gain_db,
        over_subtraction=cfg.nr.over_subtraction,
        dd_alpha=cfg.nr.dd_alpha,
        noise_alpha=cfg.nr.noise_alpha,
        gain_smooth=cfg.nr.gain_smooth,
        enabled=cfg.nr.enabled,
    )
    nr = SpectralNoiseReducer(nr_cfg)
    wdrc = MultibandWDRC(fs, cfg.wdrc)
    eq = AudiogramEqualizer(fs, cfg.eq)
    limiter = OutputSafetyLimiter(fs, cfg.limiter)

    n_samples = len(x)
    y = np.zeros(n_samples, dtype=np.float64)
    fb_true_trace = np.zeros(n_samples, dtype=np.float64)
    fb_hat_trace = np.zeros(n_samples, dtype=np.float64)
    err_trace = np.zeros(n_samples, dtype=np.float64)

    for n in range(n_samples):
        # 1. Acoustic crosstalk feedback F(z) driven by delayed receiver output
        y_delayed = delay_buf[delay_idx]
        y_filt = b_fb[0] * y_delayed + fb_z[0]
        for k in range(1, fb_order):
            fb_z[k - 1] = b_fb[k] * y_delayed - a_fb[k] * y_filt + fb_z[k]
        fb_z[fb_order - 1] = b_fb[fb_order] * y_delayed - a_fb[fb_order] * y_filt

        f_true = cfg.crosstalk.feedback_gain * y_filt
        fb_true_trace[n] = f_true

        # 2. Microphone picks up desired acoustic input x(n) + crosstalk f_true(n)
        mic_sample = float(x[n]) + f_true

        # 3. Adaptive Feedback Cancellation (predict & subtract f_hat)
        err_sample, f_hat = afc.step_and_update(mic_sample)
        fb_hat_trace[n] = f_hat
        err_trace[n] = err_sample

        # 4. Forward Hearing Aid DSP Chain: Preamp -> NR -> Crossover+WDRC -> EQ -> AGCo Limiter
        u = cfg.preamp_gain * err_sample
        u = nr.process_sample(u)
        u = wdrc.process_sample(u)
        u = eq.process_sample(u)
        y_out = limiter.process_sample(u)
        y[n] = y_out

        # 5. Feed y(n) into AFC regressor & acoustic crosstalk delay buffer
        afc.push_output(y_out)
        delay_buf[delay_idx] = y_out
        delay_idx = (delay_idx + 1) % delay_samples

    # Compute summary telemetry (use second half for steady-state AFC cancellation ERLE)
    half = n_samples // 2
    fb_res = fb_true_trace - fb_hat_trace
    rms_in = float(np.sqrt(np.mean(x ** 2)))
    rms_out = float(np.sqrt(np.mean(y ** 2)))
    rms_fb_true_ss = float(np.sqrt(np.mean(fb_true_trace[half:] ** 2)))
    rms_fb_res_ss = float(np.sqrt(np.mean(fb_res[half:] ** 2)))
    afc_erle_db = float(20.0 * np.log10((rms_fb_true_ss + 1e-12) / (rms_fb_res_ss + 1e-12)))

    # Measure residual feedback-to-signal ratio at AFC error node (steady state)
    rms_err_ss = float(np.sqrt(np.mean(err_trace[half:] ** 2)))
    rms_x_ss = float(np.sqrt(np.mean(x[half:] ** 2)))

    metrics = {
        "rms_in_dbfs": float(20.0 * np.log10(rms_in + 1e-12)),
        "rms_out_dbfs": float(20.0 * np.log10(rms_out + 1e-12)),
        "rms_true_feedback_ss_dbfs": float(20.0 * np.log10(rms_fb_true_ss + 1e-12)),
        "rms_residual_feedback_ss_dbfs": float(20.0 * np.log10(rms_fb_res_ss + 1e-12)),
        "afc_cancellation_db": afc_erle_db,
        "afc_error_vs_clean_db": float(20.0 * np.log10((rms_err_ss + 1e-12) / (rms_x_ss + 1e-12))),
        "peak_out": float(np.max(np.abs(y))),
        "delay_samples": float(delay_samples),
        "afc_taps": float(afc_len),
    }
    traces = {
        "fb_true": fb_true_trace,
        "fb_hat": fb_hat_trace,
        "fb_residual": fb_res,
        "afc_error": err_trace,
    }
    return y, traces, metrics


def main(wav_path: Optional[Path] = None) -> None:
    hearing_root = Path(__file__).resolve().parent.parent
    thesis_root = hearing_root.parent
    default_wav = thesis_root / "all" / "data" / "ABA" / "wav" / "arctic_a0001.wav"
    input_wav = wav_path if wav_path is not None else default_wav
    out_dir = hearing_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    if input_wav.exists():
        fs, x = load_wav_mono(input_wav)
        source_label = str(input_wav)
    else:
        fs = 16000
        t = np.arange(0, 3.0, 1.0 / fs)
        x = 0.15 * np.sin(2 * np.pi * 440.0 * t) + 0.08 * np.sin(2 * np.pi * 1500.0 * t)
        source_label = "synthetic_tone"

    # Also construct a noisy speech test signal (SNR ~ 10 dB) to evaluate NR + WDRC + AFC together
    rng = np.random.default_rng(42)
    speech_rms = float(np.sqrt(np.mean(x ** 2)))
    noise = rng.normal(0.0, 1.0, size=len(x))
    # Colored stationary background noise (low-pass at 3 kHz)
    b_n, a_n = signal.butter(2, min(3000.0, 0.45 * fs) / (0.5 * fs), btype="low")
    noise = signal.lfilter(b_n, a_n, noise)
    noise *= (speech_rms / (10.0 ** (10.0 / 20.0))) / (float(np.sqrt(np.mean(noise ** 2))) + 1e-12)
    x_noisy = x + noise

    # Soft speech (-37 dBFS) to validate WDRC audibility restoration under strong feedback
    x_soft = x * 0.10

    # Strong feedback path (alpha = 0.65) combined with WDRC+EQ forward gain howls without AFC!
    strong_fb = CrosstalkConfig(sample_rate=fs, forward_gain=1.0, feedback_gain=0.65, delay_ms=3.0)

    scenarios = [
        (
            "step2_no_afc_strong_fb",
            x,
            HearingAidConfig(
                crosstalk=strong_fb,
                afc=AFCConfig(sample_rate=fs, enabled=False),
                nr=NRConfig(sample_rate=fs, enabled=True),
                wdrc=MultibandWDRCConfig(enabled=True),
                eq=EQConfig(enabled=True),
                limiter=LimiterConfig(enabled=True),
            ),
        ),
        (
            "step2_full_pipeline_clean",
            x,
            HearingAidConfig(
                crosstalk=strong_fb,
                afc=AFCConfig(sample_rate=fs, enabled=True, step_size=0.15, vss_speech_weight=0.10),
                nr=NRConfig(sample_rate=fs, enabled=True),
                wdrc=MultibandWDRCConfig(enabled=True),
                eq=EQConfig(enabled=True),
                limiter=LimiterConfig(enabled=True),
            ),
        ),
        (
            "step2_full_pipeline_soft_speech",
            x_soft,
            HearingAidConfig(
                crosstalk=strong_fb,
                afc=AFCConfig(sample_rate=fs, enabled=True, step_size=0.15, vss_speech_weight=0.10),
                nr=NRConfig(sample_rate=fs, enabled=True),
                wdrc=MultibandWDRCConfig(enabled=True),
                eq=EQConfig(enabled=True),
                limiter=LimiterConfig(enabled=True),
            ),
        ),
        (
            "step2_full_pipeline_noisy",
            x_noisy,
            HearingAidConfig(
                crosstalk=strong_fb,
                afc=AFCConfig(sample_rate=fs, enabled=True, step_size=0.15, vss_speech_weight=0.10),
                nr=NRConfig(sample_rate=fs, enabled=True),
                wdrc=MultibandWDRCConfig(enabled=True),
                eq=EQConfig(enabled=True),
                limiter=LimiterConfig(enabled=True),
            ),
        ),
        (
            "step2_nr_bypassed_noisy",
            x_noisy,
            HearingAidConfig(
                crosstalk=strong_fb,
                afc=AFCConfig(sample_rate=fs, enabled=True, step_size=0.15, vss_speech_weight=0.10),
                nr=NRConfig(sample_rate=fs, enabled=False),
                wdrc=MultibandWDRCConfig(enabled=True),
                eq=EQConfig(enabled=True),
                limiter=LimiterConfig(enabled=True),
            ),
        ),
    ]

    summary = {"input_source": source_label, "sample_rate": fs, "num_samples": len(x), "scenarios": {}}

    for name, sig_in, cfg in scenarios:
        y, _, metrics = simulate_hearing_aid_loop(sig_in, cfg)
        out_wav = out_dir / f"python_{name}.wav"
        save_wav_mono(out_wav, fs, y)
        summary["scenarios"][name] = metrics
        print(
            f"[{name}] RMS in={metrics['rms_in_dbfs']:.2f} dBFS | "
            f"RMS out={metrics['rms_out_dbfs']:.2f} dBFS | "
            f"AFC cancel={metrics['afc_cancellation_db']:.2f} dB | "
            f"Peak={metrics['peak_out']:.4f}"
        )

    metrics_path = out_dir / "step2_pipeline_metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved Step 2 WAV outputs and metrics to: {out_dir}")


if __name__ == "__main__":
    main()
