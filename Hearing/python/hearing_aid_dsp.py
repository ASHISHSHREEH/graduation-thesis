"""Core Step 2 Hearing Aid DSP building blocks (Python / SciPy mirror).

Implements the modular stages defined in `docs/literature_review_and_architecture.md`:
1. AdaptiveFeedbackCanceller (AFC): VSS-NLMS adaptive FIR filter canceling F(z)y(n).
2. SpectralNoiseReducer (NR): Low-latency STFT overlap-add Wiener denoiser.
3. LinkwitzRiley4Crossover: 4-band phase-compensated LR4 crossover filter bank.
4. MultibandWDRC: Per-band Wide Dynamic Range Compression (attack/release, soft knee).
5. AudiogramEqualizer: Cascaded biquad peaking/shelving EQ for SNHL insertion gain.
6. OutputSafetyLimiter: Fast-attack AGCo limiter preventing loudness spikes/clipping.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import numpy as np
from scipy import signal


# ---------------------------------------------------------------------------
# 1. Adaptive Feedback Cancellation (AFC)
# ---------------------------------------------------------------------------


@dataclass
class AFCConfig:
    """Configuration for Adaptive Feedback Cancellation (PEM-VSS-NLMS)."""

    sample_rate: int = 16000
    filter_length: int = 128
    step_size: float = 0.15
    regularization: float = 1e-4
    vss_speech_weight: float = 0.10
    leakage: float = 1e-5
    max_weight_norm: float = 1.5
    use_prewhitening: bool = True
    enabled: bool = True


class AdaptiveFeedbackCanceller:
    """Sample-by-sample Pre-Whitened Variable Step-Size NLMS feedback canceller.

    Estimates feedback path f_hat(n) = w^T y_hist(n-1) and subtracts it from
    microphone input m(n) = x(n) + f(n). Uses a sample-rate-invariant 2nd-order
    vocal-tract pre-whitening filter in the weight update (PEM-AFC) together with
    filter-length-scaled VSS regularization to reduce speech correlation bias.
    """

    def __init__(self, cfg: AFCConfig) -> None:
        self.cfg = cfg
        self.w = np.zeros(cfg.filter_length, dtype=np.float64)
        self.y_hist = np.zeros(cfg.filter_length, dtype=np.float64)
        self.yw_hist = np.zeros(cfg.filter_length, dtype=np.float64)
        self.e_power_ema = 1e-4
        self._ema_alpha = 0.99

        # Sample-rate-invariant 2nd-order speech pre-whitening zeros at ~900 Hz / ~600 Hz (at 16 kHz)
        scale = 16000.0 / max(8000, cfg.sample_rate)
        p1 = 0.70 ** scale
        p2 = 0.80 ** scale
        self._pw_c1 = p1 + p2
        self._pw_c2 = p1 * p2
        self._e1 = 0.0
        self._e2 = 0.0
        self._y1 = 0.0
        self._y2 = 0.0

    def predict(self) -> float:
        """Predict current feedback sample from prior receiver output samples."""
        if not self.cfg.enabled:
            return 0.0
        return float(np.dot(self.w, self.y_hist))

    def step_and_update(self, mic_sample: float, out_sample_for_next: OptionalFloat = None) -> Tuple[float, float]:
        """Compute feedback-canceled error e(n) = m(n) - f_hat(n) and update weights."""
        f_hat = self.predict()
        err = float(mic_sample - f_hat)

        if self.cfg.enabled:
            if self.cfg.use_prewhitening:
                ew = err - self._pw_c1 * self._e1 + self._pw_c2 * self._e2
                self._e2 = self._e1
                self._e1 = err
                reg_hist = self.yw_hist
            else:
                ew = err
                reg_hist = self.y_hist

            self.e_power_ema = self._ema_alpha * self.e_power_ema + (1.0 - self._ema_alpha) * (ew * ew)
            y_norm_sq = float(np.dot(reg_hist, reg_hist))
            denom = y_norm_sq + self.cfg.filter_length * self.cfg.vss_speech_weight * self.e_power_ema + self.cfg.regularization
            mu_eff = self.cfg.step_size / denom

            self.w = (1.0 - self.cfg.leakage) * self.w + mu_eff * ew * reg_hist
            w_norm = float(np.linalg.norm(self.w))
            if w_norm > self.cfg.max_weight_norm:
                self.w *= self.cfg.max_weight_norm / w_norm

        if out_sample_for_next is not None:
            self.push_output(out_sample_for_next)
        return err, f_hat

    def push_output(self, y_sample: float) -> None:
        """Push receiver output y(n) into the causal regressor buffers."""
        y_val = float(y_sample)
        self.y_hist[1:] = self.y_hist[:-1]
        self.y_hist[0] = y_val

        if self.cfg.use_prewhitening:
            yw = y_val - self._pw_c1 * self._y1 + self._pw_c2 * self._y2
            self._y2 = self._y1
            self._y1 = y_val
            self.yw_hist[1:] = self.yw_hist[:-1]
            self.yw_hist[0] = yw


OptionalFloat = float | None


# ---------------------------------------------------------------------------
# 2. Low-Latency STFT Spectral Noise Reduction (NR)
# ---------------------------------------------------------------------------


@dataclass
class NRConfig:
    """Configuration for STFT overlap-add Wiener noise reduction."""

    sample_rate: int = 16000
    hop_ms: float = 4.0
    window_factor: int = 4
    min_gain_db: float = -12.0
    over_subtraction: float = 1.2
    dd_alpha: float = 0.92
    noise_alpha: float = 0.96
    gain_smooth: float = 0.6
    enabled: bool = True


class SpectralNoiseReducer:
    """Low-latency STFT Wiener noise reduction operating sample-by-sample via COLA ring buffer."""

    def __init__(self, cfg: NRConfig) -> None:
        self.cfg = cfg
        hop = max(16, int(round((cfg.hop_ms / 1000.0) * cfg.sample_rate)))
        # Round n_fft up to nearest even multiple of hop for clean COLA overlap-add
        n_fft = hop * cfg.window_factor
        if n_fft % 2 != 0:
            n_fft += 1

        self.hop = hop
        self.n_fft = n_fft
        self.n_bins = n_fft // 2 + 1

        # sqrt-Hann analysis and synthesis windows satisfy perfect reconstruction at 75% overlap
        hann = np.hanning(n_fft + 1)[:-1]
        self.win = np.sqrt(hann)
        # Compute exact COLA normalization factor over one hop period
        cola_sum = np.zeros(n_fft, dtype=np.float64)
        for shift in range(0, n_fft, hop):
            cola_sum += np.roll(self.win ** 2, shift)
        self.ola_norm = float(np.mean(cola_sum))

        self.in_buf = np.zeros(n_fft, dtype=np.float64)
        self.ola_buf = np.zeros(n_fft, dtype=np.float64)
        self.out_queue = np.zeros(hop, dtype=np.float64)
        self.hop_idx = 0

        self.noise_psd = np.full(self.n_bins, 1e-6, dtype=np.float64)
        self.prev_post_snr = np.ones(self.n_bins, dtype=np.float64)
        self.prev_gain = np.ones(self.n_bins, dtype=np.float64)
        self.min_gain = 10.0 ** (cfg.min_gain_db / 20.0)
        self.frame_count = 0

    def _process_frame(self) -> None:
        self.frame_count += 1
        frame = self.in_buf * self.win
        spec = np.fft.rfft(frame)
        mag_sq = np.real(spec) ** 2 + np.imag(spec) ** 2

        if self.frame_count <= 4:
            # Bootstrap initial noise PSD from early frames (min-capped)
            if self.frame_count == 1:
                self.noise_psd = np.maximum(mag_sq, 1e-8)
            else:
                self.noise_psd = 0.5 * self.noise_psd + 0.5 * np.maximum(mag_sq, 1e-8)
        else:
            # Soft speech-presence probability (SPP) gating for noise tracking
            post_snr_raw = mag_sq / (self.noise_psd + 1e-12)
            spp = np.clip((post_snr_raw - 1.5) / 3.0, 0.0, 1.0)
            eff_alpha = self.cfg.noise_alpha + (1.0 - self.cfg.noise_alpha) * spp
            # Slowly follow downward envelopes even during speech
            down_mask = mag_sq < self.noise_psd
            eff_alpha = np.where(down_mask, 0.85, eff_alpha)
            self.noise_psd = np.maximum(eff_alpha * self.noise_psd + (1.0 - eff_alpha) * mag_sq, 1e-10)

        post_snr = mag_sq / (self.cfg.over_subtraction * self.noise_psd + 1e-12)
        prior_snr = self.cfg.dd_alpha * (self.prev_gain ** 2) * self.prev_post_snr + (1.0 - self.cfg.dd_alpha) * np.maximum(
            post_snr - 1.0, 0.0
        )
        wiener_gain = prior_snr / (1.0 + prior_snr)
        target_gain = np.clip(wiener_gain, self.min_gain, 1.0)
        gain = self.cfg.gain_smooth * self.prev_gain + (1.0 - self.cfg.gain_smooth) * target_gain

        self.prev_gain = gain
        self.prev_post_snr = np.minimum(post_snr, 50.0)

        enhanced = np.fft.irfft(spec * gain, n=self.n_fft) * self.win / self.ola_norm
        self.ola_buf += enhanced

        self.out_queue[:] = self.ola_buf[: self.hop]
        self.ola_buf[:-self.hop] = self.ola_buf[self.hop :]
        self.ola_buf[-self.hop :] = 0.0

    def set_parameters(
        self,
        enabled: bool | None = None,
        min_gain_db: float | None = None,
        over_subtraction: float | None = None,
    ) -> None:
        """Update NR parameters dynamically without resetting spectral buffers."""
        if enabled is not None:
            self.cfg.enabled = enabled
        if min_gain_db is not None:
            self.cfg.min_gain_db = float(min_gain_db)
            self.min_gain = 10.0 ** (self.cfg.min_gain_db / 20.0)
        if over_subtraction is not None:
            self.cfg.over_subtraction = float(over_subtraction)

    def process_sample(self, x_sample: float) -> float:
        """Process one sample through the STFT overlap-add denoiser."""
        if not self.cfg.enabled:
            return float(x_sample)

        self.in_buf[:-1] = self.in_buf[1:]
        self.in_buf[-1] = float(x_sample)

        out_val = float(self.out_queue[self.hop_idx])
        self.hop_idx += 1
        if self.hop_idx >= self.hop:
            self._process_frame()
            self.hop_idx = 0
        return out_val


# ---------------------------------------------------------------------------
# 3. 4-Band Phase-Compensated Linkwitz-Riley (LR4) Crossover Filter Bank
# ---------------------------------------------------------------------------


def _design_lr4_pair(fc_hz: float, fs: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return SOS sections for LR4 lowpass, LR4 highpass, and matching 2nd-order all-pass."""
    nyq = 0.5 * fs
    wn = np.clip(fc_hz / nyq, 1e-4, 0.95)
    b_lp, a_lp = signal.butter(2, wn, btype="lowpass")
    b_hp, a_hp = signal.butter(2, wn, btype="highpass")

    sos_lp1 = signal.tf2sos(b_lp, a_lp)
    sos_hp1 = signal.tf2sos(b_hp, a_hp)
    sos_lr4_lp = np.vstack([sos_lp1, sos_lp1])
    sos_lr4_hp = np.vstack([sos_hp1, sos_hp1])

    # LR4(LP) + LR4(HP) = (b_lp^2 + b_hp^2) / a^2 which equals the all-pass D(-z)/D(z).
    # In discrete time, reversing a_lp yields the exact 2nd-order all-pass matching LR4 phase.
    b_ap = a_lp[::-1]
    sos_ap = signal.tf2sos(b_ap, a_lp)
    return sos_lr4_lp, sos_lr4_hp, sos_ap


def _step_sos(sos: np.ndarray, zi: np.ndarray, x: float) -> float:
    """Process one scalar sample in-place through a Direct Form II Transposed SOS cascade."""
    val = x
    for s in range(sos.shape[0]):
        b0, b1, b2, _, a1, a2 = sos[s]
        y = b0 * val + zi[s, 0]
        zi[s, 0] = b1 * val - a1 * y + zi[s, 1]
        zi[s, 1] = b2 * val - a2 * y
        val = y
    return val


class LinkwitzRiley4Crossover:
    """4-band Linkwitz-Riley 4th-order (24 dB/oct) crossover with flat magnitude sum."""

    def __init__(self, sample_rate: int = 16000, crossover_hz: Sequence[float] = (500.0, 1500.0, 3500.0)) -> None:
        if len(crossover_hz) != 3:
            raise ValueError("Expected exactly 3 crossover frequencies for a 4-band crossover.")
        f1, f2, f3 = sorted(float(f) for f in crossover_hz)
        self.crossover_hz = (f1, f2, f3)

        self.lp1, self.hp1, self.ap1 = _design_lr4_pair(f1, sample_rate)
        self.lp2, self.hp2, _ = _design_lr4_pair(f2, sample_rate)
        self.lp3, self.hp3, self.ap3 = _design_lr4_pair(f3, sample_rate)

        self._zi_lp2 = np.zeros((self.lp2.shape[0], 2), dtype=np.float64)
        self._zi_hp2 = np.zeros((self.hp2.shape[0], 2), dtype=np.float64)
        self._zi_ap3 = np.zeros((self.ap3.shape[0], 2), dtype=np.float64)
        self._zi_ap1 = np.zeros((self.ap1.shape[0], 2), dtype=np.float64)
        self._zi_lp1 = np.zeros((self.lp1.shape[0], 2), dtype=np.float64)
        self._zi_hp1 = np.zeros((self.hp1.shape[0], 2), dtype=np.float64)
        self._zi_lp3 = np.zeros((self.lp3.shape[0], 2), dtype=np.float64)
        self._zi_hp3 = np.zeros((self.hp3.shape[0], 2), dtype=np.float64)

    def process_sample(self, x_sample: float) -> Tuple[float, float, float, float]:
        """Split scalar sample `x_sample` into 4 phase-aligned sub-band samples."""
        low_12 = _step_sos(self.lp2, self._zi_lp2, x_sample)
        high_34 = _step_sos(self.hp2, self._zi_hp2, x_sample)

        # Phase-align both branches so (B1+B2) + (B3+B4) sums with 0 dB ripple
        low_12_aligned = _step_sos(self.ap3, self._zi_ap3, low_12)
        high_34_aligned = _step_sos(self.ap1, self._zi_ap1, high_34)

        b1 = _step_sos(self.lp1, self._zi_lp1, low_12_aligned)
        b2 = _step_sos(self.hp1, self._zi_hp1, low_12_aligned)
        b3 = _step_sos(self.lp3, self._zi_lp3, high_34_aligned)
        b4 = _step_sos(self.hp3, self._zi_hp3, high_34_aligned)
        return b1, b2, b3, b4


# ---------------------------------------------------------------------------
# 4. Per-Band Wide Dynamic Range Compression (WDRC)
# ---------------------------------------------------------------------------


@dataclass
class WDRCBandConfig:
    """Static and dynamic compression settings for one sub-band."""

    threshold_dbfs: float = -40.0
    ratio: float = 2.0
    knee_db: float = 6.0
    makeup_gain_db: float = 8.0
    attack_ms: float = 5.0
    release_ms: float = 70.0


class BandCompressor:
    """Single-band soft-knee WDRC compressor with decoupled attack/release envelope."""

    def __init__(self, sample_rate: int, cfg: WDRCBandConfig) -> None:
        self.cfg = cfg
        self._sample_rate = sample_rate
        self.alpha_a = float(np.exp(-1.0 / max(1.0, (cfg.attack_ms / 1000.0) * sample_rate)))
        self.alpha_r = float(np.exp(-1.0 / max(1.0, (cfg.release_ms / 1000.0) * sample_rate)))
        self.env = 1e-6

    def _compute_gain_db(self, level_db: float) -> float:
        t = self.cfg.threshold_dbfs
        r = max(1.0, self.cfg.ratio)
        w = max(0.0, self.cfg.knee_db)

        if w > 0.0 and 2.0 * abs(level_db - t) <= w:
            over = level_db - t + 0.5 * w
            out_db = level_db + ((1.0 / r - 1.0) * (over * over)) / (2.0 * w)
        elif level_db > t:
            out_db = t + (level_db - t) / r
        else:
            out_db = level_db

        return (out_db - level_db) + self.cfg.makeup_gain_db

    def set_dynamic_profile(
        self,
        release_scale: float = 1.0,
        ratio_scale: float = 1.0,
        makeup_offset_db: float = 0.0,
    ) -> None:
        """Smoothly adapt WDRC release time, ratio, and makeup gain for scene changes."""
        if not hasattr(self, "_base_cfg"):
            self._base_cfg = WDRCBandConfig(
                threshold_dbfs=self.cfg.threshold_dbfs,
                ratio=self.cfg.ratio,
                knee_db=self.cfg.knee_db,
                makeup_gain_db=self.cfg.makeup_gain_db,
                attack_ms=self.cfg.attack_ms,
                release_ms=self.cfg.release_ms,
            )
        new_release_ms = max(15.0, self._base_cfg.release_ms * release_scale)
        self.alpha_r = float(np.exp(-1.0 / max(1.0, (new_release_ms / 1000.0) * self._sample_rate)))
        self.cfg.ratio = max(1.0, 1.0 + (self._base_cfg.ratio - 1.0) * ratio_scale)
        self.cfg.makeup_gain_db = self._base_cfg.makeup_gain_db + makeup_offset_db

    def process_sample(self, x_sample: float) -> float:
        mag = abs(x_sample)
        alpha = self.alpha_a if mag > self.env else self.alpha_r
        self.env = alpha * self.env + (1.0 - alpha) * mag

        level_db = 20.0 * np.log10(max(self.env, 1e-7))
        gain_db = self._compute_gain_db(level_db)
        gain_lin = 10.0 ** (gain_db / 20.0)
        return float(x_sample * gain_lin)


@dataclass
class MultibandWDRCConfig:
    """4-band WDRC configuration tuned for typical mild-to-moderate sloping SNHL."""

    crossover_hz: Tuple[float, float, float] = (500.0, 1500.0, 3500.0)
    bands: List[WDRCBandConfig] = field(
        default_factory=lambda: [
            WDRCBandConfig(threshold_dbfs=-35.0, ratio=1.5, knee_db=6.0, makeup_gain_db=4.0, attack_ms=8.0, release_ms=100.0),
            WDRCBandConfig(threshold_dbfs=-38.0, ratio=1.8, knee_db=6.0, makeup_gain_db=7.0, attack_ms=6.0, release_ms=80.0),
            WDRCBandConfig(threshold_dbfs=-42.0, ratio=2.2, knee_db=6.0, makeup_gain_db=10.0, attack_ms=4.0, release_ms=60.0),
            WDRCBandConfig(threshold_dbfs=-45.0, ratio=2.5, knee_db=6.0, makeup_gain_db=12.0, attack_ms=3.0, release_ms=50.0),
        ]
    )
    enabled: bool = True


class MultibandWDRC:
    """4-band Linkwitz-Riley crossover + per-band WDRC + flat-summed reconstruction."""

    def __init__(self, sample_rate: int, cfg: MultibandWDRCConfig) -> None:
        self.cfg = cfg
        self.crossover = LinkwitzRiley4Crossover(sample_rate, cfg.crossover_hz)
        self.compressors = [BandCompressor(sample_rate, b_cfg) for b_cfg in cfg.bands]

    def set_dynamic_profile(
        self,
        release_scale: float = 1.0,
        ratio_scale: float = 1.0,
        makeup_offset_db: float = 0.0,
    ) -> None:
        """Apply scene-adaptive compression overrides across all bands."""
        for comp in self.compressors:
            comp.set_dynamic_profile(release_scale, ratio_scale, makeup_offset_db)

    def process_sample(self, x_sample: float) -> float:
        if not self.cfg.enabled:
            return float(x_sample)
        bands = self.crossover.process_sample(x_sample)
        return sum(comp.process_sample(b) for comp, b in zip(self.compressors, bands))


# ---------------------------------------------------------------------------
# 5. Multiband Audiogram Parametric Equalizer
# ---------------------------------------------------------------------------


def _peaking_eq_biquad(fs: int, f0_hz: float, gain_db: float, q: float = 1.0) -> np.ndarray:
    """Design a RBJ audio EQ cookbook peaking biquad section as a 1x6 SOS row."""
    if abs(gain_db) < 1e-3 or f0_hz >= 0.48 * fs:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)

    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0_hz / fs
    alpha = np.sin(w0) / (2.0 * q)
    cos_w0 = np.cos(w0)

    b0 = 1.0 + alpha * a_amp
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a_amp
    a0 = 1.0 + alpha / a_amp
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a_amp
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


@dataclass
class EQConfig:
    """Audiogram insertion-gain shaping parameters (center Hz, gain dB, Q)."""

    bands: List[Tuple[float, float, float]] = field(
        default_factory=lambda: [
            (500.0, 0.0, 0.9),
            (1000.0, 2.0, 1.0),
            (2000.0, 5.0, 1.0),
            (4000.0, 7.0, 1.0),
        ]
    )
    enabled: bool = True


class AudiogramEqualizer:
    """Cascaded peaking EQ sections modeling NAL-NL2 style high-frequency emphasis."""

    def __init__(self, sample_rate: int, cfg: EQConfig) -> None:
        self.cfg = cfg
        self._sample_rate = sample_rate
        self._base_bands = list(cfg.bands)
        self._current_hf_boost_db = 0.0
        sections = [_peaking_eq_biquad(sample_rate, f0, g, q) for f0, g, q in cfg.bands]
        self.sos = np.vstack(sections)
        self.zi = np.zeros((self.sos.shape[0], 2), dtype=np.float64)

    def set_hf_boost(self, hf_boost_db: float) -> None:
        """Adjust high-frequency (>= 1.8 kHz) speech clarity emphasis in-place."""
        if abs(hf_boost_db - self._current_hf_boost_db) < 1e-3:
            return
        self._current_hf_boost_db = float(hf_boost_db)
        updated = [
            (f0, g + (hf_boost_db if f0 >= 1800.0 else 0.0), q)
            for f0, g, q in self._base_bands
        ]
        self.sos = np.vstack([_peaking_eq_biquad(self._sample_rate, f0, g, q) for f0, g, q in updated])

    def process_sample(self, x_sample: float) -> float:
        if not self.cfg.enabled:
            return float(x_sample)
        return _step_sos(self.sos, self.zi, float(x_sample))


# ---------------------------------------------------------------------------
# 6. Output Safety Limiter (AGCo)
# ---------------------------------------------------------------------------


@dataclass
class LimiterConfig:
    """Output compression limiting (AGCo) to protect hearing and prevent DAC clipping."""

    ceiling_dbfs: float = -3.0
    ratio: float = 12.0
    attack_ms: float = 1.0
    release_ms: float = 40.0
    use_soft_clip: bool = True
    enabled: bool = True


class OutputSafetyLimiter:
    """Fast-attack AGCo limiter with optional smooth tanh ceiling."""

    def __init__(self, sample_rate: int, cfg: LimiterConfig) -> None:
        self.cfg = cfg
        self.alpha_a = float(np.exp(-1.0 / max(1.0, (cfg.attack_ms / 1000.0) * sample_rate)))
        self.alpha_r = float(np.exp(-1.0 / max(1.0, (cfg.release_ms / 1000.0) * sample_rate)))
        self.env = 1e-6

    def process_sample(self, x_sample: float) -> float:
        val = float(x_sample)
        if self.cfg.enabled:
            mag = abs(val)
            alpha = self.alpha_a if mag > self.env else self.alpha_r
            self.env = alpha * self.env + (1.0 - alpha) * mag

            level_db = 20.0 * np.log10(max(self.env, 1e-7))
            if level_db > self.cfg.ceiling_dbfs:
                out_db = self.cfg.ceiling_dbfs + (level_db - self.cfg.ceiling_dbfs) / self.cfg.ratio
                val *= 10.0 ** ((out_db - level_db) / 20.0)

        if self.cfg.use_soft_clip:
            val = float(np.tanh(val))
        return val
