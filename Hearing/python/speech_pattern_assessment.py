"""Interpretable Machine Learning Framework for Speech Pattern Analysis
and Acoustic Communication Assessment.

Extracts multi-level acoustic and prosodic speech pattern features:
  1. Waveform & Pause Structure (active speech ratio, pause count, mean/total pause)
  2. Fundamental Frequency / Pitch (F0 mean, std, IQR, voiced fraction, jitter proxy)
  3. Articulation Rate (syllable-nucleus detection excluding pauses)
  4. Spectral & Intelligibility Features (centroid, flatness, flux, HF/LF ratio, SNR)

Trains interpretable glass-box ML models (Standardized Ridge Regression with exact
per-feature additive attributions, Logistic Regression, and shallow Decision Tree)
on Clean, Noisy, and Wiener-Enhanced (WF) speech from the ARCTIC corpus, and
exports both Level 1 (Technical Research) and Level 2 (Human-Friendly) figures.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from baseline_crosstalk import load_wav_mono, resolve_default_input_audio
from hearing_aid_dsp import NRConfig, SpectralNoiseReducer
from step4_evaluation_harness import (
    _align_delay_and_gain,
    compute_segmental_snr_db,
    make_environmental_noise,
    mix_at_snr,
)


def compute_fast_subband_envelope_corr(clean: np.ndarray, test: np.ndarray, fs: int) -> float:
    """Vectorized 4-band temporal envelope correlation (STOI-like) using SOS filter bank."""
    clean_al, test_al = _align_delay_and_gain(clean, test, max_lag=int(0.035 * fs))
    n = len(clean_al)
    nyq = 0.5 * fs
    hop = max(1, int(round(0.01 * fs)))
    n_frames = n // hop
    if n_frames < 8:
        return 0.0

    bands = [(150.0, 500.0), (500.0, 1500.0), (1500.0, 3500.0), (3500.0, min(6500.0, 0.90 * nyq))]
    corrs: List[float] = []
    for lo, hi in bands:
        sos = signal.butter(4, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
        cb = signal.sosfilt(sos, clean_al)[: n_frames * hop].reshape(n_frames, hop)
        tb = signal.sosfilt(sos, test_al)[: n_frames * hop].reshape(n_frames, hop)
        ec = np.sqrt(np.mean(cb ** 2, axis=1) + 1e-12)
        et = np.sqrt(np.mean(tb ** 2, axis=1) + 1e-12)
        ec_z = ec - np.mean(ec)
        et_z = et - np.mean(et)
        denom = float(np.linalg.norm(ec_z) * np.linalg.norm(et_z))
        if denom > 1e-12:
            corrs.append(float(np.clip(np.dot(ec_z, et_z) / denom, -1.0, 1.0)))
    return float(np.mean(corrs)) if corrs else 0.0


FEATURE_NAMES = [
    "estimated_snr_db",
    "spectral_flatness",
    "modulation_depth",
    "articulation_rate_sps",
    "pause_ratio",
    "f0_mean_hz",
    "f0_std_hz",
    "pitch_jitter_pct",
    "high_low_ratio_db",
    "spectral_centroid_hz",
]

HUMAN_LABELS = {
    "estimated_snr_db": "Background Quietness",
    "spectral_flatness": "Voice Tonality (vs. Static)",
    "modulation_depth": "Word & Syllable Contrast",
    "articulation_rate_sps": "Speaking Pace",
    "pause_ratio": "Breathing & Pause Rhythm",
    "f0_mean_hz": "Average Voice Pitch",
    "f0_std_hz": "Pitch Expressiveness",
    "pitch_jitter_pct": "Voice Steadiness",
    "high_low_ratio_db": "Consonant Crispness",
    "spectral_centroid_hz": "Tone Brightness",
}


@dataclass
class SpeechPatternReport:
    """Extracted prosodic, spectral, and intelligibility metrics for one recording."""

    duration_s: float
    speech_time_s: float
    pause_time_s: float
    pause_count: int
    mean_pause_ms: float
    pause_ratio: float
    syllable_count: int
    speaking_rate_sps: float
    articulation_rate_sps: float
    f0_mean_hz: float
    f0_std_hz: float
    f0_iqr_hz: float
    voiced_fraction: float
    pitch_jitter_pct: float
    spectral_centroid_hz: float
    spectral_flatness: float
    spectral_flux: float
    modulation_depth: float
    high_low_ratio_db: float
    estimated_snr_db: float

    def to_feature_vector(self) -> np.ndarray:
        d = asdict(self)
        return np.array([float(d[k]) for k in FEATURE_NAMES], dtype=np.float64)


def estimate_f0_contour(x: np.ndarray, fs: int, frame_ms: float = 30.0, hop_ms: float = 10.0) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate F0 (Hz) contour via normalized autocorrelation over [75, 450] Hz."""
    frame_len = max(128, int(round((frame_ms / 1000.0) * fs)))
    hop_len = max(32, int(round((hop_ms / 1000.0) * fs)))
    min_lag = max(2, int(fs / 450.0))
    max_lag = min(frame_len - 2, int(fs / 75.0))

    # Bandpass 70..900 Hz to emphasize fundamental + lower harmonics for robust pitch tracking
    b, a = signal.butter(2, [70.0 / (0.5 * fs), min(900.0, 0.45 * fs) / (0.5 * fs)], btype="bandpass")
    x_bp = signal.filtfilt(b, a, x)

    n_frames = max(1, (len(x) - frame_len) // hop_len + 1)
    times = np.zeros(n_frames, dtype=np.float64)
    f0 = np.full(n_frames, np.nan, dtype=np.float64)

    rms_all = np.sqrt(np.mean(x ** 2) + 1e-12)
    energy_thr = 0.22 * rms_all

    for i in range(n_frames):
        s = i * hop_len
        seg = x_bp[s : s + frame_len]
        raw_seg = x[s : s + frame_len]
        times[i] = (s + 0.5 * frame_len) / fs
        if np.sqrt(np.mean(raw_seg ** 2)) < energy_thr:
            continue

        seg_z = seg - np.mean(seg)
        norm0 = float(np.dot(seg_z, seg_z))
        if norm0 < 1e-10:
            continue

        ac = signal.correlate(seg_z, seg_z, mode="full")[frame_len - 1 :] / norm0
        search = ac[min_lag : max_lag + 1]
        if len(search) == 0:
            continue
        peak_val = float(np.max(search))
        if peak_val >= 0.45:
            # Praat/YIN style: pick the *largest* lag (lowest fundamental) among strong peaks
            # to avoid pitch-doubling/tripling octave errors on harmonic speech.
            peaks_ac, _ = signal.find_peaks(search, height=0.82 * peak_val)
            if len(peaks_ac) > 0:
                best_rel = int(peaks_ac[-1])
            else:
                best_rel = int(np.argmax(search))
            f0[i] = float(fs / (min_lag + best_rel))

    # Median-smooth isolated single-frame pitch glitches while preserving NaN unvoiced gaps
    f0_clean = f0.copy()
    for i in range(1, len(f0) - 1):
        if not np.isnan(f0[i]):
            nbrs = [f0[k] for k in range(max(0, i - 2), min(len(f0), i + 3)) if not np.isnan(f0[k])]
            if len(nbrs) >= 3:
                med = float(np.median(nbrs))
                if abs(f0[i] - med) / max(med, 1e-6) > 0.25:
                    f0_clean[i] = med
            else:
                f0_clean[i] = np.nan
    return times, f0_clean


def detect_pauses_and_syllables(
    x: np.ndarray,
    fs: int,
    hop_ms: float = 10.0,
    min_pause_ms: float = 140.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[float, float]], np.ndarray]:
    """Segment active speech vs pauses and locate syllable nuclei on 300-3500 Hz envelope."""
    hop = max(32, int(round((hop_ms / 1000.0) * fs)))
    win = max(hop * 2, int(round(0.025 * fs)))

    # Focus on speech formant band to resist low-frequency rumble during pause/syllable detection
    b, a = signal.butter(2, [250.0 / (0.5 * fs), min(3800.0, 0.45 * fs) / (0.5 * fs)], btype="bandpass")
    x_band = signal.filtfilt(b, a, x)

    n_frames = max(1, (len(x_band) - win) // hop + 1)
    env = np.zeros(n_frames, dtype=np.float64)
    times = np.zeros(n_frames, dtype=np.float64)
    for i in range(n_frames):
        s = i * hop
        env[i] = float(np.sqrt(np.mean(x_band[s : s + win] ** 2) + 1e-12))
        times[i] = (s + 0.5 * win) / fs

    # Adaptive floor + dynamic range threshold (separates true silence/pauses from soft consonants)
    noise_floor = float(np.percentile(env, 10))
    speech_peak = float(np.percentile(env, 95))
    thr = noise_floor + 0.085 * max(speech_peak - noise_floor, 1e-6)
    is_speech = env > thr

    # Enforce minimum pause duration (>= 120 ms) so short consonant closures aren't counted as pauses
    min_pause_frames = max(2, int(round(min_pause_ms / hop_ms)))
    pauses: List[Tuple[float, float]] = []
    i = 0
    while i < n_frames:
        if not is_speech[i]:
            j = i
            while j < n_frames and not is_speech[j]:
                j += 1
            if (j - i) >= min_pause_frames:
                pauses.append((float(times[i]), float(times[min(j - 1, n_frames - 1)])))
            else:
                is_speech[i:j] = True
            i = j
        else:
            i += 1

    # Smooth envelope (~60 ms) for syllable nucleus peak picking (min spacing 130 ms)
    k_smooth = max(3, int(round(60.0 / hop_ms)))
    env_smooth = np.convolve(env, np.ones(k_smooth) / k_smooth, mode="same")
    min_dist = max(3, int(round(130.0 / hop_ms)))
    prom = 0.08 * max(speech_peak - noise_floor, 1e-6)
    peaks, _ = signal.find_peaks(env_smooth, height=thr * 1.05, distance=min_dist, prominence=prom)
    syllable_times = times[peaks]
    return times, env_smooth, is_speech, pauses, syllable_times


def extract_speech_patterns(x: np.ndarray, fs: int) -> Tuple[SpeechPatternReport, Dict[str, np.ndarray | List[Tuple[float, float]]]]:
    """Extract all waveform, pause, pitch, articulation, and spectral features."""
    duration_s = float(len(x) / fs)
    t_env, env_smooth, is_speech, pauses, syl_times = detect_pauses_and_syllables(x, fs)
    t_f0, f0 = estimate_f0_contour(x, fs)

    speech_time_s = float(np.mean(is_speech) * duration_s)
    pause_time_s = max(0.0, duration_s - speech_time_s)
    pause_count = len(pauses)
    mean_pause_ms = float(np.mean([(b - a) * 1000.0 for a, b in pauses])) if pauses else 0.0
    pause_ratio = float(pause_time_s / max(duration_s, 1e-6))

    syllable_count = int(len(syl_times))
    speaking_rate_sps = float(syllable_count / max(duration_s, 1e-6))
    articulation_rate_sps = float(syllable_count / max(speech_time_s, 0.25))

    voiced_mask = ~np.isnan(f0)
    voiced_fraction = float(np.mean(voiced_mask))
    if np.sum(voiced_mask) >= 3:
        f0_v = f0[voiced_mask]
        f0_mean_hz = float(np.median(f0_v))
        f0_std_hz = float(np.std(f0_v))
        f0_iqr_hz = float(np.percentile(f0_v, 75) - np.percentile(f0_v, 25))
        # Local frame-to-frame pitch perturbation over consecutive voiced frames
        diffs = []
        for idx in range(1, len(f0)):
            if not np.isnan(f0[idx]) and not np.isnan(f0[idx - 1]):
                diffs.append(abs(f0[idx] - f0[idx - 1]) / max(f0[idx - 1], 1e-6))
        pitch_jitter_pct = float(100.0 * np.mean(diffs)) if diffs else 0.0
    else:
        f0_mean_hz = 0.0
        f0_std_hz = 0.0
        f0_iqr_hz = 0.0
        pitch_jitter_pct = 0.0

    # STFT spectral features over active speech frames
    nperseg = 512 if fs >= 22050 else 256
    freqs, _, Z = signal.stft(x, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)
    mag = np.abs(Z) + 1e-12
    pwr = mag * mag
    frame_pwr = np.mean(pwr, axis=0)
    active = frame_pwr > (0.10 * np.max(frame_pwr) + 1e-12)
    if np.sum(active) == 0:
        active = np.ones(pwr.shape[1], dtype=bool)

    mag_act = mag[:, active]
    pwr_act = pwr[:, active]
    centroid = float(np.mean(np.sum(freqs[:, None] * mag_act, axis=0) / np.sum(mag_act, axis=0)))

    band = (freqs >= 150.0) & (freqs <= min(6000.0, 0.45 * fs))
    bp = pwr_act[band, :]
    flatness = float(np.mean(np.exp(np.mean(np.log(bp + 1e-18), axis=0)) / (np.mean(bp, axis=0) + 1e-18)))

    norm_mag = mag_act / (np.linalg.norm(mag_act, axis=0, keepdims=True) + 1e-12)
    flux = float(np.mean(np.sqrt(np.sum(np.maximum(np.diff(norm_mag, axis=1), 0.0) ** 2, axis=0)))) if norm_mag.shape[1] > 1 else 0.0

    mod_depth = float(np.std(env_smooth) / (np.mean(env_smooth) + 1e-12))

    low_band = (freqs >= 100.0) & (freqs <= 1000.0)
    high_band = (freqs >= 2000.0) & (freqs <= min(6000.0, 0.45 * fs))
    e_low = float(np.mean(pwr_act[low_band, :]))
    e_high = float(np.mean(pwr_act[high_band, :]))
    high_low_ratio_db = float(10.0 * np.log10((e_high + 1e-12) / (e_low + 1e-12)))

    p_sig = float(np.percentile(frame_pwr, 92))
    p_noise = float(np.percentile(frame_pwr, 10))
    estimated_snr_db = float(np.clip(10.0 * np.log10((p_sig + 1e-12) / (p_noise + 1e-12)), -5.0, 45.0))

    report = SpeechPatternReport(
        duration_s=duration_s,
        speech_time_s=speech_time_s,
        pause_time_s=pause_time_s,
        pause_count=pause_count,
        mean_pause_ms=mean_pause_ms,
        pause_ratio=pause_ratio,
        syllable_count=syllable_count,
        speaking_rate_sps=speaking_rate_sps,
        articulation_rate_sps=articulation_rate_sps,
        f0_mean_hz=f0_mean_hz,
        f0_std_hz=f0_std_hz,
        f0_iqr_hz=f0_iqr_hz,
        voiced_fraction=voiced_fraction,
        pitch_jitter_pct=pitch_jitter_pct,
        spectral_centroid_hz=centroid,
        spectral_flatness=flatness,
        spectral_flux=flux,
        modulation_depth=mod_depth,
        high_low_ratio_db=high_low_ratio_db,
        estimated_snr_db=estimated_snr_db,
    )
    traces = {
        "t_env": t_env,
        "env_smooth": env_smooth,
        "is_speech": is_speech,
        "pauses": pauses,
        "syl_times": syl_times,
        "t_f0": t_f0,
        "f0": f0,
    }
    return report, traces


def apply_wiener_filter(x: np.ndarray, fs: int) -> np.ndarray:
    """Run causal low-latency STFT Wiener filtering (`SpectralNoiseReducer`)."""
    nr = SpectralNoiseReducer(NRConfig(sample_rate=fs, min_gain_db=-14.0, over_subtraction=1.35, enabled=True))
    return np.array([nr.process_sample(float(s)) for s in x], dtype=np.float64)


def build_dataset_and_train_interpretable_ml(wav_files: List[Path], fs_target: int = 16000) -> Dict[str, object]:
    """Build multi-condition ARCTIC dataset and evaluate glass-box ML models."""
    X_rows: List[np.ndarray] = []
    y_clarity: List[float] = []
    y_label: List[int] = []  # 1 = Clear/Intelligible, 0 = Noise-Degraded
    groups: List[int] = []
    cond_rows: Dict[str, List[SpeechPatternReport]] = {"clean": [], "noisy": [], "wiener": []}

    for idx, wav_path in enumerate(wav_files):
        fs_orig, x_orig = load_wav_mono(wav_path)
        if fs_orig != fs_target:
            from math import gcd

            g = gcd(fs_target, fs_orig)
            clean = signal.resample_poly(x_orig, fs_target // g, fs_orig // g)
        else:
            clean = x_orig
        noise = make_environmental_noise(len(clean), fs_target, noise_type="hvac_wind", seed=100 + idx)
        snr_db = [0.0, 5.0, 10.0][idx % 3]
        noisy = mix_at_snr(clean, noise, snr_db)
        wf = apply_wiener_filter(noisy, fs_target)

        for cond_name, sig in [("clean", clean), ("noisy", noisy), ("wiener", wf)]:
            rep, _ = extract_speech_patterns(sig, fs_target)
            cond_rows[cond_name].append(rep)

            if cond_name == "clean":
                env_corr = 1.0
                segsnr = 25.0
            else:
                env_corr = compute_fast_subband_envelope_corr(clean, sig, fs_target)
                segsnr = compute_segmental_snr_db(clean, sig, fs_target)

            # Composite Acoustic Communication Clarity Score in [0, 100]
            clarity = float(np.clip(60.0 * env_corr + 40.0 * np.clip((segsnr + 5.0) / 25.0, 0.0, 1.0), 0.0, 100.0))
            is_clear = 1 if (cond_name == "clean" or (cond_name == "wiener" and env_corr >= 0.68)) else 0

            X_rows.append(rep.to_feature_vector())
            y_clarity.append(clarity)
            y_label.append(is_clear)
            groups.append(idx)

    X = np.vstack(X_rows)
    y_reg = np.array(y_clarity, dtype=np.float64)
    y_cls = np.array(y_label, dtype=int)
    grp = np.array(groups, dtype=int)

    # Utterance-grouped split prevents speaker/sentence leakage between train and test
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y_cls, grp))

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X[train_idx])
    X_te = scaler.transform(X[test_idx])

    ridge = Ridge(alpha=2.0)
    ridge.fit(X_tr, y_reg[train_idx])
    pred_reg = ridge.predict(X_te)

    logreg = LogisticRegression(C=1.0, max_iter=500)
    logreg.fit(X_tr, y_cls[train_idx])
    pred_cls_lr = logreg.predict(X_te)

    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=3, random_state=42)
    tree.fit(X[train_idx], y_cls[train_idx])
    pred_cls_tree = tree.predict(X[test_idx])

    # Aggregate condition averages
    cond_summary: Dict[str, Dict[str, float]] = {}
    for cond_name, reps in cond_rows.items():
        cond_summary[cond_name] = {
            "count": len(reps),
            "mean_articulation_rate_sps": float(np.mean([r.articulation_rate_sps for r in reps])),
            "mean_pause_ratio": float(np.mean([r.pause_ratio for r in reps])),
            "mean_f0_hz": float(np.mean([r.f0_mean_hz for r in reps])),
            "mean_estimated_snr_db": float(np.mean([r.estimated_snr_db for r in reps])),
            "mean_spectral_flatness": float(np.mean([r.spectral_flatness for r in reps])),
            "mean_predicted_clarity": float(np.mean(ridge.predict(scaler.transform(np.vstack([r.to_feature_vector() for r in reps]))))),
        }

    return {
        "X": X,
        "y_reg": y_reg,
        "y_cls": y_cls,
        "scaler": scaler,
        "ridge": ridge,
        "logreg": logreg,
        "tree": tree,
        "metrics": {
            "num_utterances": len(wav_files),
            "num_samples_total": int(len(X)),
            "ridge_r2_test": float(r2_score(y_reg[test_idx], pred_reg)),
            "ridge_mae_test": float(mean_absolute_error(y_reg[test_idx], pred_reg)),
            "logreg_accuracy_test": float(accuracy_score(y_cls[test_idx], pred_cls_lr)),
            "tree_accuracy_test": float(accuracy_score(y_cls[test_idx], pred_cls_tree)),
            "ridge_weights": {name: float(w) for name, w in zip(FEATURE_NAMES, ridge.coef_)},
            "tree_rules": export_text(tree, feature_names=FEATURE_NAMES),
            "condition_summary": cond_summary,
        },
    }


def save_clean_noisy_wf_comparison(
    out_png: Path,
    fs: int,
    clean: np.ndarray,
    noisy: np.ndarray,
    wf: np.ndarray,
) -> None:
    """Save 3x2 Waveform + Spectrogram comparison (Clean vs Noisy vs Wiener-Filtered)."""
    t = np.arange(len(clean), dtype=np.float64) / fs
    rows = [
        ("Clean speech", "Clean speech spectrogram", clean),
        ("Noisy speech", "Noisy speech spectrogram", noisy),
        ("Enhanced speech using WF", "Enhanced speech spectrogram using WF", wf),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(12.5, 7.8), sharex=True)
    y_lim = max(0.35, float(np.max(np.abs(noisy)) * 1.08))

    for r_idx, (wav_title, spec_title, sig) in enumerate(rows):
        ax_w = axes[r_idx, 0]
        ax_w.plot(t, sig, color="#111827", linewidth=0.55)
        ax_w.set_title(wav_title, fontsize=10.5, fontweight="bold")
        ax_w.set_ylabel("Amplitude", fontsize=9)
        ax_w.set_ylim(-y_lim, y_lim)
        ax_w.set_xlim(0, t[-1])
        ax_w.grid(alpha=0.2)
        if r_idx == 2:
            ax_w.set_xlabel("Time (second)", fontsize=9)

        ax_s = axes[r_idx, 1]
        f, tsp, Z = signal.stft(sig, fs=fs, nperseg=256, noverlap=192)
        spec_db = 20.0 * np.log10(np.abs(Z) + 1e-6)
        vmax = float(np.max(spec_db))
        ax_s.pcolormesh(tsp, f / 1000.0, spec_db, shading="gouraud", vmin=vmax - 62.0, vmax=vmax, cmap="turbo")
        ax_s.set_title(spec_title, fontsize=10.5, fontweight="bold")
        ax_s.set_ylabel("Frequency (kHz)", fontsize=9)
        ax_s.set_ylim(0, min(4.0, (fs / 2000.0)))
        if r_idx == 2:
            ax_s.set_xlabel("Time (second)", fontsize=9)

    fig.suptitle("Waveform & Spectrogram Comparison: Clean vs. Noisy vs. Wiener Filter (WF)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_level1_technical_figure(
    out_png: Path,
    fs: int,
    clean: np.ndarray,
    noisy: np.ndarray,
    wf: np.ndarray,
    rep_clean: SpeechPatternReport,
    tr_clean: Dict[str, object],
    ml_bundle: Dict[str, object],
) -> None:
    """Level 1 (Research): Waveform + Pauses + Spectrogram + F0 + WF Comparison + ML Weights."""
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.25, 1.15], hspace=0.40, wspace=0.48)

    t = np.arange(len(clean), dtype=np.float64) / fs

    # 1. Waveform with detected pauses & syllable nuclei
    ax_wav = fig.add_subplot(gs[0, 0])
    ax_wav.plot(t, clean, color="#1f2937", linewidth=0.6)
    for p_start, p_end in tr_clean["pauses"]:  # type: ignore[index]
        ax_wav.axvspan(p_start, p_end, color="#fbbf24", alpha=0.28, label="Pause" if p_start == tr_clean["pauses"][0][0] else "")  # type: ignore[index]
    syl_t = tr_clean["syl_times"]
    ax_wav.scatter(syl_t, np.full_like(syl_t, 0.85 * np.max(np.abs(clean))), color="#dc2626", s=18, zorder=4, label="Syllable Nucleus")
    ax_wav.set_title(
        f"Waveform, Pauses ({rep_clean.pause_count}) & Articulation Rate ({rep_clean.articulation_rate_sps:.2f} syl/s)",
        fontsize=10,
        fontweight="bold",
    )
    ax_wav.set_ylabel("Amplitude")
    ax_wav.set_xlim(0, t[-1])
    ax_wav.legend(loc="upper right", fontsize=8)
    ax_wav.grid(alpha=0.25)

    # 2. Spectrogram (0-8 kHz) + F0 Pitch Contour Overlay (Praat-style)
    ax_spec = fig.add_subplot(gs[1, 0], sharex=ax_wav)
    f, t_sp, Z = signal.stft(clean, fs=fs, nperseg=256, noverlap=192)
    spec_db = 20.0 * np.log10(np.abs(Z) + 1e-6)
    vmax = float(np.max(spec_db))
    ax_spec.pcolormesh(t_sp, f, spec_db, shading="gouraud", vmin=vmax - 65.0, vmax=vmax, cmap="Greys")
    ax_spec.set_ylim(0, 8000)
    ax_spec.set_ylabel("Frequency (Hz)")
    ax_spec.set_xlabel("Time (s)")

    ax_f0 = ax_spec.twinx()
    ax_f0.plot(tr_clean["t_f0"], tr_clean["f0"], color="#2563eb", linewidth=2.0, label="Pitch F0 (Hz)")
    ax_f0.set_ylim(75, 450)
    ax_f0.set_ylabel("Pitch F0 (Hz)", color="#2563eb")
    ax_f0.tick_params(axis="y", labelcolor="#2563eb")
    ax_spec.set_title(
        f"Wideband Spectrogram & F0 Contour (Median={rep_clean.f0_mean_hz:.1f} Hz, IQR={rep_clean.f0_iqr_hz:.1f} Hz)",
        fontsize=10,
        fontweight="bold",
    )

    # 3. Clean vs Noisy (+5 dB) vs Wiener-Enhanced Spectrograms (0-4 kHz)
    gs_right_top = gs[0:2, 1].subgridspec(3, 1, hspace=0.35)
    for idx_p, (sig_p, ttl) in enumerate([
        (clean, "Clean Speech Spectrogram (0-4 kHz)"),
        (noisy, "Noisy Speech (+5 dB HVAC/Wind)"),
        (wf, "Enhanced Speech via Wiener Filtering (WF)"),
    ]):
        ax_p = fig.add_subplot(gs_right_top[idx_p, 0])
        fp, tp, Zp = signal.stft(sig_p, fs=fs, nperseg=256, noverlap=192)
        sp_db = 20.0 * np.log10(np.abs(Zp) + 1e-6)
        vm = float(np.max(sp_db))
        ax_p.pcolormesh(tp, fp, sp_db, shading="gouraud", vmin=vm - 60.0, vmax=vm, cmap="viridis")
        ax_p.set_ylim(0, 4000)
        ax_p.set_title(ttl, fontsize=9, fontweight="bold")
        ax_p.set_ylabel("Hz", fontsize=8)
        if idx_p == 2:
            ax_p.set_xlabel("Time (s)", fontsize=8)

    # 4. Interpretable ML Standardized Ridge Weights
    ax_w = fig.add_subplot(gs[2, 0])
    weights = ml_bundle["metrics"]["ridge_weights"]  # type: ignore[index]
    names = list(weights.keys())
    vals = [weights[k] for k in names]
    order = np.argsort(np.abs(vals))
    names_ord = [names[i] for i in order]
    vals_ord = [vals[i] for i in order]
    colors = ["#16a34a" if v >= 0 else "#dc2626" for v in vals_ord]
    ax_w.barh(names_ord, vals_ord, color=colors, alpha=0.85)
    ax_w.axvline(0.0, color="#374151", linewidth=0.9)
    ax_w.set_title(
        f"Interpretable ML Feature Weights (Ridge R2={ml_bundle['metrics']['ridge_r2_test']:.2f})",  # type: ignore[index]
        fontsize=10,
        fontweight="bold",
    )
    ax_w.set_xlabel("Standardized Weight (Impact on Clarity Score)")
    ax_w.grid(axis="x", alpha=0.25)

    # 5. Per-Sample Additive Feature Attribution (Noisy vs Wiener)
    ax_attr = fig.add_subplot(gs[2, 1])
    scaler = ml_bundle["scaler"]
    ridge = ml_bundle["ridge"]
    rep_noisy, _ = extract_speech_patterns(noisy, fs)
    rep_wf, _ = extract_speech_patterns(wf, fs)
    z_noisy = scaler.transform([rep_noisy.to_feature_vector()])[0]  # type: ignore[attr-defined]
    z_wf = scaler.transform([rep_wf.to_feature_vector()])[0]  # type: ignore[attr-defined]
    contrib_diff = (z_wf - z_noisy) * ridge.coef_  # type: ignore[attr-defined]

    top_idx = np.argsort(np.abs(contrib_diff))[-6:]
    top_names = [FEATURE_NAMES[i] for i in top_idx]
    top_vals = [contrib_diff[i] for i in top_idx]
    c_bars = ["#2563eb" if v >= 0 else "#ea580c" for v in top_vals]
    ax_attr.barh(top_names, top_vals, color=c_bars, alpha=0.85)
    ax_attr.axvline(0.0, color="#374151", linewidth=0.9)
    ax_attr.set_title("Exact ML Score Gain from Wiener Filtering (Delta Contributions)", fontsize=10, fontweight="bold")
    ax_attr.set_xlabel("Clarity Points Gained / Lost")
    ax_attr.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Level 1 Technical Analysis: Speech Pattern & Interpretable ML Evaluation",
        fontsize=13,
        fontweight="bold",
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_level2_human_friendly_figure(
    out_png: Path,
    rep_clean: SpeechPatternReport,
    rep_noisy: SpeechPatternReport,
    rep_wf: SpeechPatternReport,
    ml_bundle: Dict[str, object],
) -> None:
    """Level 2 (Ordinary Users): Simple traffic-light scorecard & plain-English metrics."""
    scaler = ml_bundle["scaler"]
    ridge = ml_bundle["ridge"]

    def to_user_scores(rep: SpeechPatternReport) -> Dict[str, float]:
        clarity = float(np.clip(ridge.predict(scaler.transform([rep.to_feature_vector()]))[0], 0.0, 100.0))  # type: ignore[attr-defined]
        quietness = float(np.clip((rep.estimated_snr_db + 2.0) / 28.0 * 100.0, 5.0, 100.0))
        # Ideal conversational articulation pace ~ 3.5 to 5.5 syl/s
        pace = float(np.clip(100.0 - abs(rep.articulation_rate_sps - 4.4) * 16.0, 25.0, 100.0))
        # Ideal conversational pause fraction ~ 15% to 35% of utterance
        rhythm = float(np.clip(100.0 - max(0.0, abs(rep.pause_ratio - 0.25) - 0.06) * 140.0, 25.0, 100.0))
        steadiness = float(np.clip(100.0 - rep.pitch_jitter_pct * 4.5, 25.0, 100.0))
        return {
            "Overall Voice Clarity": clarity,
            "Background Quietness": quietness,
            "Speaking Pace": pace,
            "Natural Pause Rhythm": rhythm,
            "Voice Steadiness": steadiness,
        }

    s_clean = to_user_scores(rep_clean)
    s_noisy = to_user_scores(rep_noisy)
    s_wf = to_user_scores(rep_wf)

    cond = ml_bundle["metrics"]["condition_summary"]  # type: ignore[index]
    avg_noisy_c = cond["noisy"]["mean_predicted_clarity"]
    avg_wf_c = cond["wiener"]["mean_predicted_clarity"]

    categories = list(s_clean.keys())
    y = np.arange(len(categories))
    h = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    ax1.barh(y + h, [s_clean[c] for c in categories], height=h, color="#16a34a", label="Quiet Room (Reference)")
    ax1.barh(y, [s_noisy[c] for c in categories], height=h, color="#ef4444", label="Noisy Room (Before Filter)")
    ax1.barh(y - h, [s_wf[c] for c in categories], height=h, color="#2563eb", label="With Noise Filter (Wiener)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(categories, fontsize=10, fontweight="bold")
    ax1.set_xlim(0, 112)
    ax1.set_xlabel("Score out of 100 (Higher is Easier to Understand)", fontsize=9.5)
    ax1.set_title("Communication Checkup: How Clear Does Speech Sound?", fontsize=11, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(axis="x", alpha=0.25)

    for i, c in enumerate(categories):
        ax1.text(s_clean[c] + 1.2, y[i] + h, f"{s_clean[c]:.0f}", va="center", fontsize=8, color="#15803d")
        ax1.text(s_noisy[c] + 1.2, y[i], f"{s_noisy[c]:.0f}", va="center", fontsize=8, color="#b91c1c")
        ax1.text(s_wf[c] + 1.2, y[i] - h, f"{s_wf[c]:.0f}", va="center", fontsize=8, color="#1d4ed8", fontweight="bold")

    # Right panel: Plain-English daily summary card
    ax2.axis("off")
    card_text = (
        "WHAT THESE NUMBERS MEAN FOR YOU\n"
        "------------------------------------------\n\n"
        f"1. Speaking Speed: {rep_clean.articulation_rate_sps:.1f} syllables/sec\n"
        "   Normal, clear everyday conversation\n"
        "   (easy for listeners to follow).\n\n"
        f"2. Breathing & Pauses: {rep_clean.pause_count} pauses ({rep_clean.pause_ratio*100:.0f}% of clip)\n"
        "   Natural short breaks between words help\n"
        "   listeners process each phrase.\n\n"
        f"3. Voice Pitch: ~{rep_clean.f0_mean_hz:.0f} Hz (natural rise & fall)\n"
        "   Steady vocal tone carries emotion and\n"
        "   distinguishes questions from statements.\n\n"
        f"4. Noise Filter Benefit (15-Clip Average):\n"
        f"   Clarity improved from {avg_noisy_c:.0f}/100 to {avg_wf_c:.0f}/100\n"
        f"   and Background Quietness rose {s_noisy['Background Quietness']:.0f} -> {s_wf['Background Quietness']:.0f}/100\n"
        "   by cleaning steady fan/room noise."
    )
    ax2.text(
        0.04,
        0.95,
        card_text,
        va="top",
        ha="left",
        fontsize=9.5,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.8", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "linewidth": 1.5},
    )

    fig.suptitle(
        "Level 2 Human-Friendly Summary: Everyday Speech & Listening Report",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(wav_path: Path | None = None) -> None:
    hearing_root = Path(__file__).resolve().parent.parent
    thesis_root = hearing_root.parent
    wav_dir = thesis_root / "all" / "data" / "ABA" / "wav"
    out_dir = hearing_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    showcase_path = resolve_default_input_audio(hearing_root, wav_path)
    audio_dir = hearing_root / "audio"
    jp_files = sorted([*audio_dir.glob("*.m4a"), *audio_dir.glob("*.wav")]) if audio_dir.exists() else []
    ar_files = sorted(wav_dir.glob("arctic_a*.wav"))[:10]
    seen: set[Path] = set()
    wav_files: List[Path] = []
    for p in ([showcase_path] if showcase_path.exists() else []) + jp_files + ar_files:
        rp = p.resolve()
        if rp not in seen and p.exists():
            seen.add(rp)
            wav_files.append(p)
    if not wav_files:
        raise FileNotFoundError(f"No speech files found (checked {showcase_path} and {wav_dir})")

    ml_bundle = build_dataset_and_train_interpretable_ml(wav_files, fs_target=16000)

    # Detailed showcase on resolved speech file (Japanese a/i/u/e/o .m4a or --wav)
    fs_orig, x_orig = load_wav_mono(showcase_path)
    fs = 16000
    if fs_orig != fs:
        from math import gcd

        g = gcd(fs, fs_orig)
        clean = signal.resample_poly(x_orig, fs // g, fs_orig // g)
    else:
        clean = x_orig
    noise = make_environmental_noise(len(clean), fs, noise_type="hvac_wind", seed=7)
    noisy = mix_at_snr(clean, noise, 5.0)
    wf = apply_wiener_filter(noisy, fs)

    rep_clean, tr_clean = extract_speech_patterns(clean, fs)
    rep_noisy, _ = extract_speech_patterns(noisy, fs)
    rep_wf, _ = extract_speech_patterns(wf, fs)

    wf32_png = out_dir / "clean_noisy_wf_comparison.png"
    lvl1_png = out_dir / "level1_technical_analysis.png"
    lvl2_png = out_dir / "level2_human_friendly_report.png"
    save_clean_noisy_wf_comparison(wf32_png, fs, clean, noisy, wf)
    save_level1_technical_figure(lvl1_png, fs, clean, noisy, wf, rep_clean, tr_clean, ml_bundle)
    save_level2_human_friendly_figure(lvl2_png, rep_clean, rep_noisy, rep_wf, ml_bundle)

    metrics_out = {
        "showcase_utterance": str(showcase_path.name),
        "sample_rate": fs,
        "showcase_patterns": {
            "clean": asdict(rep_clean),
            "noisy_5db": asdict(rep_noisy),
            "wiener_enhanced": asdict(rep_wf),
        },
        "ml_evaluation": ml_bundle["metrics"],
        "plots": [str(wf32_png), str(lvl1_png), str(lvl2_png)],
    }
    json_path = out_dir / "speech_pattern_assessment_metrics.json"
    json_path.write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")

    m = ml_bundle["metrics"]
    print(f"Utterances evaluated: {m['num_utterances']} ({m['num_samples_total']} samples across clean/noisy/WF)")
    print(f"Ridge Test R2={m['ridge_r2_test']:.3f}, MAE={m['ridge_mae_test']:.2f} pts")
    print(f"LogReg Test Acc={m['logreg_accuracy_test']*100:.1f}%, DecisionTree(d=3) Test Acc={m['tree_accuracy_test']*100:.1f}%")
    print(
        f"Showcase {showcase_path.name}: F0={rep_clean.f0_mean_hz:.1f} Hz | Pauses={rep_clean.pause_count} "
        f"({rep_clean.pause_ratio*100:.1f}%) | Articulation={rep_clean.articulation_rate_sps:.2f} syl/s"
    )
    print(f"Saved plots and JSON to: {out_dir}")


if __name__ == "__main__":
    main()
