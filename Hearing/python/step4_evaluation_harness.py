"""Step 4: Speech-in-Noise Benchmark, SNHL Simulator & STFT Evaluation Harness.

Integrates evaluation ideas from Samarasekara et al. (2026) [environmental &
speech-in-noise evaluation] and Zahorian et al. [DCTC / spectral-shape vowel
preservation] plus STFT spectrogram visualization into `D:\\My projects\\thesis\\Hearing`.

Measures across SNR conditions (0, +5, +10 dB) with closed-loop crosstalk:
  - Input SNR vs. Output Segmental SNR (Delta SegSNR, dB)
  - 4-Band Envelope Correlation (STOI-like modulation preservation in [0, 1])
  - Log-Spectral Distortion (LSD, dB) and Warped DCTC Cepstral Distortion (dB)
  - Simulated Sensorineural Hearing Loss (SNHL) audibility recovery
Generates STFT spectrogram comparison & SNR benchmark plots in `outputs/`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.fft import dct

from baseline_crosstalk import CrosstalkConfig, load_wav_mono, save_wav_mono
from hearing_aid_dsp import AFCConfig, EQConfig, LinkwitzRiley4Crossover, MultibandWDRCConfig, NRConfig, WDRCBandConfig
from hearing_aid_pipeline import HearingAidConfig, simulate_hearing_aid_loop
from step3_adaptive_scene_pipeline import AdaptiveHearingAidConfig, simulate_adaptive_scene_loop


def simulate_snhl_ear(audio: np.ndarray, fs: int) -> np.ndarray:
    """Simulate mild-to-moderate sloping sensorineural hearing loss (attenuation + recruitment)."""
    nyq = 0.5 * fs
    # Sloping high-frequency loss above ~1 kHz (2nd-order low-pass shelf approximation)
    b, a = signal.butter(2, min(1400.0 / nyq, 0.90), btype="lowpass")
    attenuated = 0.35 * signal.lfilter(b, a, audio)
    # Soft-sound recruitment: signals below threshold are strongly attenuated
    env = np.abs(attenuated)
    recruit_gain = np.clip((env - 0.025) / 0.12, 0.08, 1.0)
    return attenuated * recruit_gain


def make_environmental_noise(n_samples: int, fs: int, noise_type: str = "hvac_wind", seed: int = 7) -> np.ndarray:
    """Synthesize realistic stationary HVAC/fan + low-frequency wind noise."""
    rng = np.random.default_rng(seed)
    white = rng.normal(0.0, 1.0, size=n_samples)
    nyq = 0.5 * fs
    if noise_type == "hvac_wind":
        # Pink/HVAC roll-off + gentle low-frequency rumble
        b_lp, a_lp = signal.butter(2, min(1800.0 / nyq, 0.9), btype="lowpass")
        colored = signal.lfilter(b_lp, a_lp, white)
        t = np.arange(n_samples, dtype=np.float64) / fs
        hum = 0.15 * np.sin(2.0 * np.pi * 120.0 * t)
        noise = colored + hum
    else:
        b_bp, a_bp = signal.butter(2, [300.0 / nyq, min(3400.0 / nyq, 0.9)], btype="bandpass")
        noise = signal.lfilter(b_bp, a_bp, white)
    noise /= float(np.sqrt(np.mean(noise ** 2)) + 1e-12)
    return noise


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Mix `clean` speech with `noise` at exact active-speech RMS SNR (dB)."""
    active = np.abs(clean) > (0.05 * np.max(np.abs(clean)) + 1e-9)
    speech_rms = float(np.sqrt(np.mean(clean[active] ** 2)) + 1e-12)
    noise_rms = float(np.sqrt(np.mean(noise ** 2)) + 1e-12)
    scale = (speech_rms / (10.0 ** (snr_db / 20.0))) / noise_rms
    return clean + scale * noise


def _align_delay_and_gain(ref: np.ndarray, test: np.ndarray, max_lag: int = 600) -> Tuple[np.ndarray, np.ndarray]:
    """Time-align `test` to `ref` (compensating DSP STFT/LR4 group delay) and match active RMS."""
    n = min(len(ref), len(test))
    r = ref[:n]
    t = test[:n]

    # Estimate causal group delay via normalized cross-correlation on first 1.2 s
    win = min(n, 20000)
    corr = signal.correlate(t[:win], r[:win], mode="full", method="fft")
    lags = signal.correlation_lags(win, win, mode="full")
    mask = (lags >= 0) & (lags <= max_lag)
    best_lag = int(lags[mask][int(np.argmax(corr[mask]))]) if np.any(mask) else 0

    if best_lag > 0 and best_lag < n - 64:
        r_al = r[: n - best_lag]
        t_al = t[best_lag:]
    else:
        r_al = r
        t_al = t

    active = np.abs(r_al) > (0.05 * np.max(np.abs(r_al)) + 1e-9)
    if np.sum(active) < 64:
        active = np.ones(len(r_al), dtype=bool)
    num = float(np.dot(r_al[active], t_al[active]))
    den = float(np.dot(t_al[active], t_al[active]) + 1e-12)
    alpha = max(1e-4, num / den) if num > 0 else float(np.sqrt(np.mean(r_al[active] ** 2)) / (np.sqrt(np.mean(t_al[active] ** 2)) + 1e-12))
    return r_al, t_al * alpha


def compute_segmental_snr_db(clean: np.ndarray, test: np.ndarray, fs: int, frame_ms: float = 20.0) -> float:
    """Compute active-frame segmental SNR (dB) after delay & gain alignment, clamped to [-10, 35] dB."""
    clean_al, test_al = _align_delay_and_gain(clean, test, max_lag=int(0.035 * fs))
    n = len(clean_al)
    frame_len = max(64, int(round((frame_ms / 1000.0) * fs)))
    step = frame_len // 2
    peak_thr = 0.04 * float(np.max(np.abs(clean_al)) + 1e-12)

    seg_snrs: List[float] = []
    for start in range(0, n - frame_len + 1, step):
        c_seg = clean_al[start : start + frame_len]
        if float(np.sqrt(np.mean(c_seg ** 2))) < peak_thr:
            continue
        e_seg = test_al[start : start + frame_len] - c_seg
        s_pwr = float(np.mean(c_seg ** 2))
        e_pwr = float(np.mean(e_seg ** 2) + 1e-12)
        snr = float(np.clip(10.0 * np.log10(s_pwr / e_pwr), -10.0, 35.0))
        seg_snrs.append(snr)
    return float(np.mean(seg_snrs)) if seg_snrs else 0.0


def compute_subband_envelope_corr(clean: np.ndarray, test: np.ndarray, fs: int) -> float:
    """STOI-inspired 4-band temporal envelope correlation after delay alignment."""
    clean_al, test_al = _align_delay_and_gain(clean, test, max_lag=int(0.035 * fs))
    n = len(clean_al)

    xo_c = LinkwitzRiley4Crossover(fs, (500.0, 1500.0, 3500.0))
    xo_t = LinkwitzRiley4Crossover(fs, (500.0, 1500.0, 3500.0))

    c_bands = np.zeros((4, n), dtype=np.float64)
    t_bands = np.zeros((4, n), dtype=np.float64)
    for i in range(n):
        c_bands[:, i] = xo_c.process_sample(clean_al[i])
        t_bands[:, i] = xo_t.process_sample(test_al[i])

    # Downsample short-time RMS envelopes to 100 Hz (10 ms frames)
    hop = max(1, int(round(0.01 * fs)))
    n_frames = n // hop
    if n_frames < 8:
        return 0.0

    corrs: List[float] = []
    for b in range(4):
        ec = np.sqrt(np.mean(c_bands[b, : n_frames * hop].reshape(n_frames, hop) ** 2, axis=1) + 1e-12)
        et = np.sqrt(np.mean(t_bands[b, : n_frames * hop].reshape(n_frames, hop) ** 2, axis=1) + 1e-12)
        ec_z = ec - np.mean(ec)
        et_z = et - np.mean(et)
        denom = float(np.linalg.norm(ec_z) * np.linalg.norm(et_z))
        if denom > 1e-12:
            corrs.append(float(np.clip(np.dot(ec_z, et_z) / denom, -1.0, 1.0)))
    return float(np.mean(corrs)) if corrs else 0.0


def compute_spectral_and_dctc_distortion(clean: np.ndarray, test: np.ndarray, fs: int) -> Tuple[float, float]:
    """Compute delay-aligned Log-Spectral Distortion (LSD, dB) and VATA-style DCTC Distortion (dB)."""
    clean_al, test_al = _align_delay_and_gain(clean, test, max_lag=int(0.035 * fs))

    nperseg = 512 if fs >= 22050 else 256
    _, _, Zc = signal.stft(clean_al, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)
    _, _, Zt = signal.stft(test_al, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)

    pc = np.maximum(np.abs(Zc) ** 2, 1e-10)
    pt = np.maximum(np.abs(Zt) ** 2, 1e-10)

    # Active speech frames only
    frame_energy = np.mean(pc, axis=0)
    active = frame_energy > (0.05 * np.max(frame_energy))
    if np.sum(active) == 0:
        active = np.ones(pc.shape[1], dtype=bool)

    log_diff = 10.0 * (np.log10(pc[:, active]) - np.log10(pt[:, active]))
    lsd_db = float(np.mean(np.sqrt(np.mean(log_diff ** 2, axis=0))))

    # DCTC cepstral distortion over log spectra (first 12 DCT coefficients)
    dc = dct(10.0 * np.log10(pc[:, active]), type=2, axis=0, norm="ortho")[:12, :]
    dt = dct(10.0 * np.log10(pt[:, active]), type=2, axis=0, norm="ortho")[:12, :]
    dctc_dist = float(np.mean(np.sqrt(np.mean((dc - dt) ** 2, axis=0))))
    return lsd_db, dctc_dist


def save_stft_comparison_plot(
    out_png: Path,
    fs: int,
    clean: np.ndarray,
    noisy: np.ndarray,
    step2_out: np.ndarray,
    step3_out: np.ndarray,
    snr_db: float,
) -> None:
    """Save 4-panel STFT spectrogram comparison (Poster-style visual inspection)."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True)
    panels = [
        (axes[0, 0], clean, "Clean Reference Speech"),
        (axes[0, 1], noisy, f"Noisy Input (SNR = {snr_db:+.0f} dB)"),
        (axes[1, 0], step2_out, "Step 2: Fixed DSP (AFC + NR + WDRC + EQ)"),
        (axes[1, 1], step3_out, "Step 3: Scene-Adaptive + MLC Gate"),
    ]
    nperseg = 512 if fs >= 22050 else 256
    for ax, sig, title in panels:
        f, t, Zxx = signal.stft(sig, fs=fs, nperseg=nperseg, noverlap=nperseg * 3 // 4)
        spec_db = 20.0 * np.log10(np.abs(Zxx) + 1e-6)
        vmax = float(np.max(spec_db))
        ax.pcolormesh(t, f, spec_db, shading="gouraud", vmin=vmax - 65.0, vmax=vmax, cmap="magma")
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, min(8000, fs // 2))
        ax.set_ylabel("Frequency (Hz)")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 1].set_xlabel("Time (s)")
    fig.suptitle("Hearing Aid DSP: STFT Spectrogram Comparison", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def save_snr_benchmark_plot(out_png: Path, results: List[Dict[str, float]]) -> None:
    """Save SNR-sweep bar chart comparing Unaided, Noisy, Step 2, and Step 3."""
    snrs = [r["input_snr_db"] for r in results]
    x = np.arange(len(snrs))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    ax1.bar(x - w, [r["noisy_segsnr_db"] for r in results], width=w, label="Noisy Input")
    ax1.bar(x, [r["nr_only_segsnr_db"] for r in results], width=w, label="NR + AFC (Denoised)")
    ax1.bar(x + w, [r["noise_floor_attenuation_db"] for r in results], width=w, label="Noise Attenuation (dB)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{s:+.0f} dB" for s in snrs])
    ax1.set_ylabel("dB")
    ax1.set_title("Denoising & Noise-Floor Attenuation")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(x - w, [r["snhl_env_corr"] for r in results], width=w, label="Unaided SNHL Ear")
    ax2.bar(x, [r["nr_only_env_corr"] for r in results], width=w, label="NR + AFC Output")
    ax2.bar(x + w, [r["aided_snhl_env_corr"] for r in results], width=w, label="Aided SNHL Ear (Step 3)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{s:+.0f} dB" for s in snrs])
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("4-Band Envelope Correlation")
    ax2.set_title("Speech Envelope Preservation (STOI-like)")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def main(wav_path: Path | None = None) -> Dict[str, object]:
    hearing_root = Path(__file__).resolve().parent.parent
    thesis_root = hearing_root.parent
    default_wav = thesis_root / "all" / "data" / "ABA" / "wav" / "arctic_a0001.wav"
    input_wav = wav_path if wav_path is not None else default_wav
    out_dir = hearing_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    if input_wav.exists():
        fs_orig, clean = load_wav_mono(input_wav)
        if fs_orig != 16000:
            from math import gcd
            g = gcd(16000, fs_orig)
            clean = signal.resample_poly(clean, 16000 // g, fs_orig // g)
            fs = 16000
        else:
            fs = fs_orig
        source_label = str(input_wav)
    else:
        fs = 16000
        t = np.arange(0, 2.0, 1.0 / fs)
        clean = 0.22 * np.sin(2.0 * np.pi * 220.0 * t) + 0.14 * np.sin(2.0 * np.pi * 660.0 * t)
        source_label = "synthetic_speech"

    # Trim to 1.8 s @ 16 kHz and prepend 0.35 s silence so ambient noise precedes speech
    max_len = int(1.8 * fs)
    if len(clean) > max_len:
        clean = clean[:max_len]
    lead_samples = int(0.35 * fs)
    clean_padded = np.concatenate([np.zeros(lead_samples, dtype=np.float64), clean])

    noise = make_environmental_noise(len(clean_padded), fs, noise_type="hvac_wind")
    snr_levels = [0.0, 5.0, 10.0]
    sweep_results: List[Dict[str, float]] = []

    for snr_db in snr_levels:
        noisy_full = mix_at_snr(clean_padded, noise, snr_db)
        noisy = noisy_full[lead_samples:]
        unaided_snhl = simulate_snhl_ear(noisy_full, fs)[lead_samples:]

        crosstalk_cfg = CrosstalkConfig(sample_rate=fs, forward_gain=1.0, feedback_gain=0.45)

        # 1) Pure Denoising & Feedback Cancellation (NR + AFC only, flat linear gain)
        nr_only_cfg = HearingAidConfig(
            crosstalk=crosstalk_cfg,
            afc=AFCConfig(sample_rate=fs, enabled=True),
            nr=NRConfig(sample_rate=fs, min_gain_db=-14.0, over_subtraction=1.35, enabled=True),
            wdrc=MultibandWDRCConfig(enabled=False),
            eq=EQConfig(enabled=False),
        )
        y_nr_full, _, m_nr = simulate_hearing_aid_loop(noisy_full, nr_only_cfg)
        y_nr = y_nr_full[lead_samples:]

        # Noise-floor attenuation measured on the 0.35 s noise-only prefix (skip first 32 ms OLA transient)
        skip = int(0.04 * fs)
        noise_in_rms = float(np.sqrt(np.mean(noisy_full[skip:lead_samples] ** 2)) + 1e-12)
        noise_out_rms = float(np.sqrt(np.mean(y_nr_full[skip:lead_samples] ** 2)) + 1e-12)
        noise_atten_db = float(20.0 * np.log10(noise_in_rms / noise_out_rms))

        # 2) Full Hearing Aid (NR + AFC + 4-band WDRC + SNHL Audiogram EQ)
        wdrc_cfg = MultibandWDRCConfig()
        eq_cfg = EQConfig()

        step2_cfg = HearingAidConfig(
            crosstalk=crosstalk_cfg,
            afc=AFCConfig(sample_rate=fs, enabled=True),
            nr=NRConfig(sample_rate=fs, min_gain_db=-14.0, over_subtraction=1.35, enabled=True),
            wdrc=wdrc_cfg,
            eq=eq_cfg,
        )
        y_step2_full, _, m2 = simulate_hearing_aid_loop(noisy_full, step2_cfg)
        y_step2 = y_step2_full[lead_samples:]

        step3_cfg = AdaptiveHearingAidConfig(
            crosstalk=crosstalk_cfg,
            afc=AFCConfig(sample_rate=fs, enabled=True),
            nr=NRConfig(sample_rate=fs, min_gain_db=-14.0, over_subtraction=1.35, enabled=True),
            wdrc=wdrc_cfg,
            eq=eq_cfg,
        )
        y_step3_full, _, transitions = simulate_adaptive_scene_loop(noisy_full, step3_cfg)
        y_step3 = y_step3_full[lead_samples:]
        aided_snhl = simulate_snhl_ear(y_step3_full, fs)[lead_samples:]

        noisy_segsnr = compute_segmental_snr_db(clean, noisy, fs)
        nr_segsnr = compute_segmental_snr_db(clean, y_nr, fs)
        s2_segsnr = compute_segmental_snr_db(clean, y_step2, fs)
        s3_segsnr = compute_segmental_snr_db(clean, y_step3, fs)

        snhl_corr = compute_subband_envelope_corr(clean, unaided_snhl, fs)
        aided_snhl_corr = compute_subband_envelope_corr(clean, aided_snhl, fs)
        nr_corr = compute_subband_envelope_corr(clean, y_nr, fs)
        s3_corr = compute_subband_envelope_corr(clean, y_step3, fs)

        noisy_lsd, noisy_dctc = compute_spectral_and_dctc_distortion(clean, noisy, fs)
        nr_lsd, nr_dctc = compute_spectral_and_dctc_distortion(clean, y_nr, fs)
        s2_lsd, s2_dctc = compute_spectral_and_dctc_distortion(clean, y_step2, fs)
        s3_lsd, s3_dctc = compute_spectral_and_dctc_distortion(clean, y_step3, fs)

        row = {
            "input_snr_db": snr_db,
            "noisy_segsnr_db": round(noisy_segsnr, 2),
            "nr_only_segsnr_db": round(nr_segsnr, 2),
            "delta_segsnr_nr_db": round(nr_segsnr - noisy_segsnr, 2),
            "noise_floor_attenuation_db": round(noise_atten_db, 2),
            "step2_segsnr_db": round(s2_segsnr, 2),
            "step3_segsnr_db": round(s3_segsnr, 2),
            "snhl_env_corr": round(snhl_corr, 4),
            "aided_snhl_env_corr": round(aided_snhl_corr, 4),
            "nr_only_env_corr": round(nr_corr, 4),
            "step3_env_corr": round(s3_corr, 4),
            "noisy_lsd_db": round(noisy_lsd, 2),
            "nr_only_lsd_db": round(nr_lsd, 2),
            "step2_lsd_db": round(s2_lsd, 2),
            "step3_lsd_db": round(s3_lsd, 2),
            "noisy_dctc_dist": round(noisy_dctc, 2),
            "nr_only_dctc_dist": round(nr_dctc, 2),
            "step2_dctc_dist": round(s2_dctc, 2),
            "step3_dctc_dist": round(s3_dctc, 2),
            "erle_db": round(float(m2["afc_cancellation_db"]), 2),
            "erle_nr_only_db": round(float(m_nr["afc_cancellation_db"]), 2),
            "scene_transitions": len(transitions),
        }
        sweep_results.append(row)

        print(
            f"[SNR {snr_db:+.0f} dB] SegSNR: noisy={noisy_segsnr:.2f} -> NR+AFC={nr_segsnr:.2f} "
            f"({nr_segsnr - noisy_segsnr:+.2f} dB) | NoiseAtten={noise_atten_db:.2f} dB | "
            f"LSD: {noisy_lsd:.2f}->{nr_lsd:.2f} dB | DCTC: {noisy_dctc:.2f}->{nr_dctc:.2f} | "
            f"EnvCorr: SNHL={snhl_corr:.3f}, NR={nr_corr:.3f}"
        )

        if abs(snr_db - 5.0) < 1e-6:
            save_wav_mono(out_dir / "python_step4_unaided_snhl_5db.wav", fs, unaided_snhl)
            save_wav_mono(out_dir / "python_step4_aided_5db.wav", fs, y_step3)
            save_stft_comparison_plot(
                out_dir / "step4_stft_comparison.png",
                fs,
                clean,
                noisy,
                y_step2,
                y_step3,
                snr_db,
            )

    save_snr_benchmark_plot(out_dir / "step4_snr_benchmark.png", sweep_results)

    report = {
        "input_source": source_label,
        "sample_rate": fs,
        "snr_sweep": sweep_results,
        "plots": [
            "outputs/step4_stft_comparison.png",
            "outputs/step4_snr_benchmark.png",
        ],
    }
    (out_dir / "step4_evaluation_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved Step 4 evaluation metrics and plots to: {out_dir}")
    return report


if __name__ == "__main__":
    main()
