"""Core Step 2 Hearing Aid DSP building blocks (Python / SciPy mirror).

Implements the modular stages defined in `docs/literature_review_and_architecture.md`:
1. AdaptiveFeedbackCanceller (AFC): VSS-NLMS adaptive FIR filter canceling F(z)y(n).
1b. FrequencyShifter: forward-path single-sideband shift that decorrelates the AFC loop.
2. SpectralNoiseReducer (NR): Low-latency STFT overlap-add Wiener denoiser.
3. LinkwitzRiley4Crossover: 4-band phase-compensated LR4 crossover filter bank.
4. MultibandWDRC: Per-band Wide Dynamic Range Compression (attack/release, soft knee).
5. AudiogramEqualizer: Cascaded biquad peaking/shelving EQ for SNHL insertion gain.
6. OutputSafetyLimiter: Fast-attack AGCo limiter preventing loudness spikes/clipping.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import signal


# ---------------------------------------------------------------------------
# 1. Adaptive Feedback Cancellation (AFC)
# ---------------------------------------------------------------------------


@dataclass
class AFCConfig:
    """Configuration for Adaptive Feedback Cancellation.

    Default: VSS-NLMS on the raw receiver regressor with a small step size, used
    together with the forward-path `FrequencyShifter` for decorrelation. On real
    speech (CMU ARCTIC, 4 ms forward delay) this keeps the loop usable ~9 dB above
    the no-AFC maximum stable gain, is deterministic, and never engages the
    weight-norm safety clamp (see `afc_benchmark.py`).

    Pre-whitening modes are kept for ablation (`use_prewhitening=True`):

    Prediction-error-method AFC (Spriet, Proudler, Moonen & Wouters, IEEE TSP 2005):
    an adaptive LPC model A(z) of the near-end signal is re-estimated from the AFC
    error every `lpc_hop_ms`, and BOTH the error and the receiver regressor are
    filtered by the same A(z) before the NLMS update. This removes the closed-loop
    correlation bias that otherwise drives the filter toward cancelling the
    desired signal instead of the feedback path.

    Short-term LPC cannot whiten periodic (voiced / tonal) input: harmonics spaced
    by the pitch frequency are finer than its spectral resolution. With `use_ltp`
    a 1-tap long-term (pitch) predictor is cascaded, W(z) = A(z) (1 - beta z^-T),
    with T searched over [fs/ltp_max_hz, fs/ltp_min_hz] on the LPC residual.

    `prewhitening_mode`:
      "adaptive" -- PEM with per-block LPC (+ optional pitch predictor). Lower
                    bias than legacy at low gain, but the near-end model is
                    estimated from the AFC error, so at howl onset it models the
                    howl as "predictable signal" and whitens it away: no added
                    stable gain on real speech.
      "fixed"    -- legacy fixed 2-pole model (the original implementation). It
                    biases the update for any input that does not match the model;
                    with step_size=0.15 it diverges onto the norm clamp and the
                    closed loop becomes chaotic.
    """

    sample_rate: int = 16000
    filter_length: int = 128
    step_size: float = 0.002
    regularization: float = 1e-4
    vss_speech_weight: float = 0.10
    leakage: float = 1e-5
    max_weight_norm: float = 1.5
    use_prewhitening: bool = False
    prewhitening_mode: str = "adaptive"
    lpc_order: int = 20
    lpc_window_ms: float = 40.0
    lpc_hop_ms: float = 8.0
    lpc_white_noise_db: float = -40.0
    use_ltp: bool = True
    ltp_min_hz: float = 60.0
    ltp_max_hz: float = 400.0
    ltp_voicing_threshold: float = 0.3
    ltp_max_gain: float = 0.95
    enabled: bool = True


def _levinson_durbin(r: np.ndarray, order: int) -> np.ndarray | None:
    """Solve the LPC normal equations; return A(z) = [1, a1..aP] or None if ill-conditioned."""
    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    err = float(r[0])
    for i in range(1, order + 1):
        acc = float(r[i] + np.dot(a[1:i], r[i - 1 : 0 : -1]))
        k = -acc / err
        if not np.isfinite(k) or abs(k) >= 1.0:
            return None
        prev = a[1:i].copy()
        a[1:i] = prev + k * prev[::-1]
        a[i] = k
        err *= 1.0 - k * k
        if err <= 0.0:
            return None
    return a


class AdaptiveFeedbackCanceller:
    """Sample-by-sample VSS-NLMS feedback canceller (optional PEM pre-whitening).

    Estimates feedback f_hat(n) = w^T y_hist(n) from past receiver output and
    subtracts it from the microphone m(n) = x(n) + f(n). With pre-whitening, the
    weight update uses W(z)-filtered error and regressor (W = adaptive LPC [+ pitch]
    model of the near-end signal, or the legacy fixed model); without it, the
    update is plain NLMS and decorrelation comes from the forward-path shifter.

    Telemetry: `clamp_events` counts how often the safety norm clamp engaged
    (should be 0 for a converging canceller); `lpc_updates` counts A(z) refreshes.
    """

    def __init__(self, cfg: AFCConfig) -> None:
        self.cfg = cfg
        mode = cfg.prewhitening_mode if cfg.use_prewhitening else "none"
        if mode not in ("adaptive", "fixed", "none"):
            raise ValueError(f"prewhitening_mode must be 'adaptive' or 'fixed', got {cfg.prewhitening_mode!r}")
        self._mode = mode

        if mode == "adaptive":
            order = max(1, int(cfg.lpc_order))
        elif mode == "fixed":
            order = 2
        else:
            order = 0
        self._order = order

        fs = float(cfg.sample_rate)
        if mode == "adaptive" and cfg.use_ltp:
            self._ltp_min_lag = max(order + 1, int(np.floor(fs / cfg.ltp_max_hz)))
            self._ltp_max_lag = max(self._ltp_min_lag, int(np.ceil(fs / cfg.ltp_min_hz)))
        else:
            self._ltp_min_lag = 0
            self._ltp_max_lag = 0
        self.ltp_lag = 0
        self.ltp_gain = 0.0

        n_taps = int(cfg.filter_length)
        self.w = np.zeros(n_taps, dtype=np.float64)
        # Raw receiver history y(n-1-k), long enough to re-filter the whole regressor
        # through the cascade A(z)(1 - beta z^-T).
        self._y_raw = np.zeros(n_taps + order + self._ltp_max_lag, dtype=np.float64)
        self.y_hist = self._y_raw[:n_taps]              # view: y(n-1-k), k = 0..L-1
        self.yw_hist = np.zeros(n_taps, dtype=np.float64)  # (W*y)(n-1-k) under the CURRENT W(z)
        self._e_raw = np.zeros(order + 1 + self._ltp_max_lag, dtype=np.float64)  # e(n-j)

        self.a = np.zeros(order + 1, dtype=np.float64)
        self.a[0] = 1.0
        if mode == "fixed":
            # Legacy sample-rate-invariant 2nd-order model with zeros at 0.70 / 0.80 (at 16 kHz).
            scale = 16000.0 / max(8000, cfg.sample_rate)
            p1 = 0.70 ** scale
            p2 = 0.80 ** scale
            self.a[1] = -(p1 + p2)
            self.a[2] = p1 * p2

        self.e_power_ema = 1e-4
        self._ema_alpha = 0.99
        self.clamp_events = 0
        self.lpc_updates = 0

        if mode == "adaptive":
            self._lpc_win_len = max(order + 2, int(round(cfg.lpc_window_ms * 1e-3 * fs)))
            if self._ltp_max_lag and self._lpc_win_len < 2 * self._ltp_max_lag:
                raise ValueError("lpc_window_ms must cover at least two of the longest pitch periods (1/ltp_min_hz)")
            self._lpc_hop = max(1, int(round(cfg.lpc_hop_ms * 1e-3 * fs)))
            self._lpc_buf = np.zeros(self._lpc_win_len, dtype=np.float64)
            self._lpc_win = np.hanning(self._lpc_win_len)
            self._lpc_pos = 0
            self._lpc_filled = 0
            self._lpc_count = 0
            self._wnc = 1.0 + 10.0 ** (cfg.lpc_white_noise_db / 10.0)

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
            if len(self._e_raw) > 1:
                self._e_raw[1:] = self._e_raw[:-1]
            self._e_raw[0] = err
            ew = self._whiten(self._e_raw)

            self.e_power_ema = self._ema_alpha * self.e_power_ema + (1.0 - self._ema_alpha) * (ew * ew)
            y_norm_sq = float(np.dot(self.yw_hist, self.yw_hist))
            denom = y_norm_sq + self.cfg.filter_length * self.cfg.vss_speech_weight * self.e_power_ema + self.cfg.regularization
            mu_eff = self.cfg.step_size / denom

            self.w *= 1.0 - self.cfg.leakage
            self.w += (mu_eff * ew) * self.yw_hist
            w_norm = float(np.sqrt(np.dot(self.w, self.w)))
            if w_norm > self.cfg.max_weight_norm:
                self.w *= self.cfg.max_weight_norm / w_norm
                self.clamp_events += 1

            if self._mode == "adaptive":
                self._push_lpc_sample(err)

        if out_sample_for_next is not None:
            self.push_output(out_sample_for_next)
        return err, f_hat

    def push_output(self, y_sample: float) -> None:
        """Push receiver output y(n) into the causal regressor buffers."""
        y_val = float(y_sample)
        self._y_raw[1:] = self._y_raw[:-1]
        self._y_raw[0] = y_val
        yw = self._whiten(self._y_raw)
        self.yw_hist[1:] = self.yw_hist[:-1]
        self.yw_hist[0] = yw

    def _whiten(self, hist: np.ndarray) -> float:
        """Apply W(z) = A(z)(1 - beta z^-T) at the newest sample of `hist` (hist[0] = newest)."""
        p1 = self._order + 1
        val = float(np.dot(self.a, hist[:p1]))
        if self.ltp_gain > 0.0:
            t = self.ltp_lag
            val -= self.ltp_gain * float(np.dot(self.a, hist[t : t + p1]))
        return val

    # -- adaptive LPC (PEM) -------------------------------------------------

    def _push_lpc_sample(self, err: float) -> None:
        self._lpc_buf[self._lpc_pos] = err
        self._lpc_pos = (self._lpc_pos + 1) % self._lpc_win_len
        if self._lpc_filled < self._lpc_win_len:
            self._lpc_filled += 1
        self._lpc_count += 1
        if self._lpc_count >= self._lpc_hop and self._lpc_filled == self._lpc_win_len:
            self._lpc_count = 0
            self._update_lpc()

    def _update_lpc(self) -> None:
        """Re-estimate A(z) from the windowed AFC error and re-filter the regressor history."""
        n = self._lpc_win_len
        seg = np.roll(self._lpc_buf, -self._lpc_pos) * self._lpc_win   # oldest sample first
        order = self._order
        r = np.empty(order + 1, dtype=np.float64)
        for k in range(order + 1):
            r[k] = float(np.dot(seg[: n - k], seg[k:]))
        if r[0] <= 1e-12 * n:
            return                                   # silence: keep the previous model
        r[0] *= self._wnc                            # white-noise correction (conditioning)
        a_new = _levinson_durbin(r, order)
        if a_new is None:
            return
        self.a = a_new
        if self._ltp_max_lag:
            self._update_ltp(np.roll(self._lpc_buf, -self._lpc_pos))
        # Keep error- and regressor-side filtering consistent:
        #   c[k] = sum_j a_j y(n-1-k-j),  yw_hist[k] = c[k] - beta c[k+T].
        c = np.correlate(self._y_raw, self.a, mode="valid")
        n_taps = len(self.yw_hist)
        if self.ltp_gain > 0.0:
            t = self.ltp_lag
            self.yw_hist[:] = c[:n_taps] - self.ltp_gain * c[t : t + n_taps]
        else:
            self.yw_hist[:] = c[:n_taps]
        self.lpc_updates += 1

    def _update_ltp(self, seg: np.ndarray) -> None:
        """1-tap pitch predictor on the LPC residual of the (unwindowed) analysis segment."""
        res = np.correlate(seg, self.a[::-1], mode="valid")     # A(z) applied, oldest first
        t_lo, t_hi = self._ltp_min_lag, min(self._ltp_max_lag, len(res) // 2)
        best_rho, best_t, best_beta = 0.0, 0, 0.0
        for t in range(t_lo, t_hi + 1):
            cur, past = res[t:], res[:-t]
            num = float(np.dot(cur, past))
            if num <= 0.0:
                continue
            den = float(np.dot(past, past))
            eng = float(np.dot(cur, cur))
            rho = num / np.sqrt(den * eng + 1e-30)
            if rho > best_rho:
                best_rho, best_t, best_beta = rho, t, num / (den + 1e-30)
        if best_rho >= self.cfg.ltp_voicing_threshold:
            self.ltp_lag = best_t
            self.ltp_gain = float(min(best_beta, self.cfg.ltp_max_gain))
        else:
            self.ltp_lag = 0
            self.ltp_gain = 0.0

OptionalFloat = float | None


# ---------------------------------------------------------------------------
# 1b. Forward-path frequency shifter (AFC decorrelation)
# ---------------------------------------------------------------------------

# IIR all-pass phase-splitter pairs: branch P = prod (a + z^-2)/(1 + a z^-2),
# branch Q = z^-1 prod (b + z^-2)/(1 + b z^-2); P and Q differ by 90 degrees from
# 50 Hz to fs/2 - 50 Hz (max phase error 0.01-0.03 deg). Designed by minimax
# optimisation; measured image-sideband rejection is <= -69 dB from 85 Hz to 7 kHz (worst: 85 Hz at 48 kHz)
# (`afc_benchmark.py --verify-shifter` re-measures it).
_SHIFTER_COEFFS: Dict[int, Tuple[Tuple[float, ...], Tuple[float, ...]]] = {
    16000: (
        (-0.058021447309959596, -0.3967900809958727, -0.7176760053543209, -0.889976832858878, -0.9668754874717645),
        (-0.20814312234672325, -0.5750865164441177, -0.8204003967079666, -0.9359260897493805, -0.9897607022793657),
    ),
    22050: (
        (-0.06561664135346718, -0.4323115400235672, -0.7519915519151845, -0.9094499608135816, -0.9740752449573538),
        (-0.23160122703505362, -0.6135640460853443, -0.8474444386744493, -0.9487283630262379, -0.9920918360325877),
    ),
    32000: (
        (-0.05278331235951704, -0.3680488441171423, -0.6835611558896696, -0.8649509088616526, -0.9478703808062151, -0.9841246784994803),
        (-0.19083949886827847, -0.5406137446074178, -0.7903342983203551, -0.9149999650021475, -0.9694595343530453, -0.9950867108397687),
    ),
    44100: (
        (-0.05924788418535375, -0.39618277500393156, -0.7055643693197408, -0.878026495115458, -0.9554956100278439, -0.9871778519797081),
        (-0.21043931448636036, -0.5681761059921491, -0.807077806040308, -0.9252114806418632, -0.9746972727055122, -0.9960930724610976),
    ),
    48000: (
        (-0.05271451221643693, -0.35830822883922514, -0.6734316293660207, -0.8684679109454781, -0.9542861558568841, -0.9873980227290834),
        (-0.1879880141816434, -0.5266899439518669, -0.78786480847073, -0.9212327424536491, -0.9746297963460793, -0.9962049014872877),
    ),
}


@dataclass
class FrequencyShifterConfig:
    """Single-sideband frequency shift applied in the forward path before the limiter.

    A small constant shift breaks the correlation between the near-end signal x(n)
    and the receiver output y(n) that biases the AFC toward cancelling speech.
    It is the decorrelation the AFC relies on; disabling it roughly doubles the
    AFC-induced error on speech (see `afc_benchmark.py`).
    """

    shift_hz: float = 10.0
    enabled: bool = True


class FrequencyShifter:
    """Low-latency SSB frequency shifter built from an IIR all-pass Hilbert pair."""

    def __init__(self, sample_rate: int, cfg: FrequencyShifterConfig) -> None:
        self.cfg = cfg
        self._active = bool(cfg.enabled)
        if not self._active:
            return
        if sample_rate not in _SHIFTER_COEFFS:
            raise ValueError(
                f"FrequencyShifter has no phase-splitter design for {sample_rate} Hz; "
                f"supported: {sorted(_SHIFTER_COEFFS)}"
            )
        a, b = _SHIFTER_COEFFS[sample_rate]
        self._ca = tuple(a)
        self._cb = tuple(b)
        self._sa = [[0.0, 0.0, 0.0, 0.0] for _ in a]   # x1, x2, y1, y2 per section
        self._sb = [[0.0, 0.0, 0.0, 0.0] for _ in b]
        self._q_delay = 0.0
        self._dphi = 2.0 * math.pi * cfg.shift_hz / sample_rate
        self._phi = 0.0

    @staticmethod
    def _cascade(x: float, coeffs: Tuple[float, ...], state: List[List[float]]) -> float:
        for c, st in zip(coeffs, state):
            y = c * (x - st[3]) + st[1]
            st[1], st[0] = st[0], x
            st[3], st[2] = st[2], y
            x = y
        return x

    def process_sample(self, x_sample: float) -> float:
        if not self._active:
            return float(x_sample)
        re = self._cascade(float(x_sample), self._ca, self._sa)
        im = self._cascade(float(x_sample), self._cb, self._sb)
        im, self._q_delay = self._q_delay, im
        out = re * math.cos(self._phi) - im * math.sin(self._phi)
        self._phi += self._dphi
        if self._phi >= 2.0 * math.pi:
            self._phi -= 2.0 * math.pi
        return out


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
