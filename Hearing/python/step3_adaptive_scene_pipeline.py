"""Step 3: Scene-Adaptive Closed-Loop Hearing Aid Simulation.

Extends Step 2 with real-time frame-level acoustic environment classification
(`speech_in_quiet`, `speech_in_noise`, `noise`, `music`) that dynamically adapts:
  - Spectral Noise Reduction (bypassed/attenuated for music, aggressive in noise)
  - Multi-band WDRC release times, ratios, and makeup gain (long release for music)
  - High-frequency Audiogram EQ emphasis (+2 dB speech-in-noise boost)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from scene_classifier import AcousticSceneClassifier, ClassifierConfig, SCENE_PROFILES


@dataclass
class AdaptiveHearingAidConfig:
    """Configuration for closed-loop scene-adaptive hearing aid simulation."""

    crosstalk: CrosstalkConfig = field(default_factory=CrosstalkConfig)
    afc: AFCConfig = field(default_factory=AFCConfig)
    nr: NRConfig = field(default_factory=NRConfig)
    wdrc: MultibandWDRCConfig = field(default_factory=MultibandWDRCConfig)
    eq: EQConfig = field(default_factory=EQConfig)
    limiter: LimiterConfig = field(default_factory=LimiterConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)


def simulate_adaptive_scene_loop(
    x: np.ndarray,
    cfg: AdaptiveHearingAidConfig,
) -> Tuple[np.ndarray, List[str], List[Tuple[float, str]]]:
    """Run sample-accurate closed-loop simulation with live scene adaptation."""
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

    afc_len = max(cfg.afc.filter_length, delay_samples + int(round(0.006 * fs)))
    afc = AdaptiveFeedbackCanceller(
        AFCConfig(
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
    )
    nr = SpectralNoiseReducer(
        NRConfig(
            sample_rate=fs,
            hop_ms=cfg.nr.hop_ms,
            window_factor=cfg.nr.window_factor,
            min_gain_db=cfg.nr.min_gain_db,
            over_subtraction=cfg.nr.over_subtraction,
            enabled=cfg.nr.enabled,
        )
    )
    wdrc = MultibandWDRC(fs, cfg.wdrc)
    eq = AudiogramEqualizer(fs, cfg.eq)
    limiter = OutputSafetyLimiter(fs, cfg.limiter)
    classifier = AcousticSceneClassifier(
        ClassifierConfig(
            sample_rate=fs,
            frame_ms=cfg.classifier.frame_ms,
            hop_ms=cfg.classifier.hop_ms,
            env_window_frames=cfg.classifier.env_window_frames,
            score_smooth_alpha=cfg.classifier.score_smooth_alpha,
            hangover_frames=cfg.classifier.hangover_frames,
        )
    )

    n_samples = len(x)
    y = np.zeros(n_samples, dtype=np.float64)
    scene_trace: List[str] = [""] * n_samples
    transitions: List[Tuple[float, str]] = [(0.0, classifier.current_scene)]

    for n in range(n_samples):
        y_delayed = delay_buf[delay_idx]
        y_filt = b_fb[0] * y_delayed + fb_z[0]
        for k in range(1, fb_order):
            fb_z[k - 1] = b_fb[k] * y_delayed - a_fb[k] * y_filt + fb_z[k]
        fb_z[fb_order - 1] = b_fb[fb_order] * y_delayed - a_fb[fb_order] * y_filt

        mic_sample = float(x[n]) + cfg.crosstalk.feedback_gain * y_filt
        err_sample, _ = afc.step_and_update(mic_sample)

        scene, changed = classifier.process_sample(err_sample)
        scene_trace[n] = scene
        if changed:
            prof = SCENE_PROFILES[scene]
            nr.set_parameters(
                enabled=prof.nr_enabled,
                min_gain_db=prof.nr_min_gain_db,
                over_subtraction=prof.nr_over_subtraction,
            )
            wdrc.set_dynamic_profile(
                release_scale=prof.wdrc_release_scale,
                ratio_scale=prof.wdrc_ratio_scale,
                makeup_offset_db=prof.wdrc_makeup_offset_db,
            )
            eq.set_hf_boost(prof.eq_hf_boost_db)
            transitions.append((round(n / fs, 3), scene))

        u = nr.process_sample(err_sample)
        u = wdrc.process_sample(u)
        u = eq.process_sample(u)
        y_out = limiter.process_sample(u)
        y[n] = y_out

        afc.push_output(y_out)
        delay_buf[delay_idx] = y_out
        delay_idx = (delay_idx + 1) % delay_samples

    return y, scene_trace, transitions


def _build_multiscene_test_signal(fs: int, speech_seg: np.ndarray) -> Tuple[np.ndarray, List[Tuple[str, int, int]]]:
    """Build a 4-segment test waveform: speech_in_quiet -> speech_in_noise -> noise -> music."""
    rng = np.random.default_rng(123)
    seg_len = len(speech_seg)
    speech_rms = float(np.sqrt(np.mean(speech_seg ** 2)) + 1e-12)

    # Colored stationary noise (HVAC/traffic spectrum)
    b_n, a_n = signal.butter(2, min(2800.0, 0.45 * fs) / (0.5 * fs), btype="low")
    raw_noise1 = signal.lfilter(b_n, a_n, rng.normal(size=seg_len))
    raw_noise2 = signal.lfilter(b_n, a_n, rng.normal(size=seg_len))
    noise_snr8 = raw_noise1 * ((speech_rms / (10.0 ** (7.0 / 20.0))) / (float(np.sqrt(np.mean(raw_noise1 ** 2))) + 1e-12))
    noise_only = raw_noise2 * ((speech_rms * 0.45) / (float(np.sqrt(np.mean(raw_noise2 ** 2))) + 1e-12))

    # Rich sustained harmonic chord (C major 7th pad with gentle vibrato -> classic tonal music)
    t = np.arange(seg_len, dtype=np.float64) / fs
    vib = 1.0 + 0.002 * np.sin(2.0 * np.pi * 4.5 * t)
    chord_freqs = (261.63, 329.63, 392.00, 493.88, 523.25)
    music = np.zeros(seg_len, dtype=np.float64)
    for f0 in chord_freqs:
        music += 0.6 * np.sin(2.0 * np.pi * f0 * vib * t) + 0.25 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
    music *= (speech_rms * 0.85) / (float(np.sqrt(np.mean(music ** 2))) + 1e-12)

    seg1 = speech_seg
    seg2 = speech_seg + noise_snr8
    seg3 = noise_only
    seg4 = music

    x_all = np.concatenate([seg1, seg2, seg3, seg4])
    spans = [
        ("speech_in_quiet", 0, seg_len),
        ("speech_in_noise", seg_len, 2 * seg_len),
        ("noise", 2 * seg_len, 3 * seg_len),
        ("music", 3 * seg_len, 4 * seg_len),
    ]
    return x_all, spans


def main(wav_path: Optional[Path] = None) -> None:
    hearing_root = Path(__file__).resolve().parent.parent
    thesis_root = hearing_root.parent
    default_wav = thesis_root / "all" / "data" / "ABA" / "wav" / "arctic_a0001.wav"
    input_wav = wav_path if wav_path is not None else default_wav
    out_dir = hearing_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    if input_wav.exists():
        fs_orig, x_orig = load_wav_mono(input_wav)
        fs = 16000
        x_speech = signal.resample_poly(x_orig, fs, fs_orig)
        source_label = str(input_wav)
    else:
        fs = 16000
        t = np.arange(0, 2.5, 1.0 / fs)
        # Amplitude-modulated speech-like formant signal (~4 Hz syllable rate)
        env = 0.5 * (1.0 + np.sin(2.0 * np.pi * 4.0 * t))
        x_speech = 0.18 * env * (np.sin(2.0 * np.pi * 180.0 * t) + 0.6 * np.sin(2.0 * np.pi * 1400.0 * t))
        source_label = "synthetic_speech"

    x_all, spans = _build_multiscene_test_signal(fs, x_speech)
    cfg = AdaptiveHearingAidConfig(
        crosstalk=CrosstalkConfig(sample_rate=fs, forward_gain=1.0, feedback_gain=0.55, delay_ms=3.0),
        afc=AFCConfig(sample_rate=fs, enabled=True, step_size=0.15, vss_speech_weight=0.10),
        nr=NRConfig(sample_rate=fs),
        classifier=ClassifierConfig(sample_rate=fs),
    )

    y, scene_trace, transitions = simulate_adaptive_scene_loop(x_all, cfg)
    out_wav = out_dir / "python_step3_scene_adaptive.wav"
    save_wav_mono(out_wav, fs, y)

    segment_metrics = {}
    for expected_label, start, end in spans:
        # Skip initial 0.4 s transition window per segment when measuring steady-state accuracy
        eval_start = min(end - 1, start + int(0.45 * fs))
        preds = scene_trace[eval_start:end]
        acc = float(sum(1 for p in preds if p == expected_label) / max(1, len(preds)))
        seg_rms_in = float(20.0 * np.log10(np.sqrt(np.mean(x_all[start:end] ** 2)) + 1e-12))
        seg_rms_out = float(20.0 * np.log10(np.sqrt(np.mean(y[start:end] ** 2)) + 1e-12))
        segment_metrics[expected_label] = {
            "steady_state_accuracy": acc,
            "rms_in_dbfs": seg_rms_in,
            "rms_out_dbfs": seg_rms_out,
            "dominant_predicted": max(set(preds), key=preds.count),
        }
        print(
            f"[{expected_label:15s}] Accuracy={acc*100:5.1f}% | "
            f"Predicted={segment_metrics[expected_label]['dominant_predicted']:15s} | "
            f"RMS in={seg_rms_in:.2f} -> out={seg_rms_out:.2f} dBFS"
        )

    summary = {
        "input_source": source_label,
        "sample_rate": fs,
        "num_samples": len(x_all),
        "peak_out": float(np.max(np.abs(y))),
        "transitions": [{"time_s": t_s, "scene": lbl} for t_s, lbl in transitions],
        "segments": segment_metrics,
    }
    (out_dir / "step3_scene_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nScene transitions: {transitions}")
    print(f"Saved Step 3 audio and metrics to: {out_dir}")


if __name__ == "__main__":
    main()
