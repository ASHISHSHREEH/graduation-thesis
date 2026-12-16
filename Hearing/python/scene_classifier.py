"""Acoustic Environment Classification and Scene-Adaptive DSP Profiles.

Implements real-time frame-level acoustic scene classification into:
  - `speech_in_quiet`
  - `speech_in_noise`
  - `noise`
  - `music`

Extracts spectral centroid, spectral flatness, spectral flux, zero-crossing rate,
4 Hz syllabic modulation depth, estimated SNR, and frequency-warped Discrete Cosine
Transform Coefficients (DCTCs, Zahorian et al.), combined with a Gaussian Maximum
Likelihood Classifier (MLC) out-of-category rejection gate and Schmitt-trigger
hysteresis so transients/outliers never cause mode chatter (Launer et al. [1],
Puder [2]).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np
from scipy.fft import dct


SCENE_LABELS = ("speech_in_quiet", "speech_in_noise", "noise", "music")


@dataclass
class AcousticFeatures:
    """Frame-level acoustic feature vector for scene classification."""

    rms_dbfs: float
    zcr: float
    spectral_centroid_hz: float
    spectral_flatness: float
    spectral_flux: float
    modulation_depth: float
    estimated_snr_db: float


@dataclass
class SceneProfile:
    """Hearing-aid DSP adaptation profile associated with each acoustic scene."""

    label: str
    nr_enabled: bool
    nr_min_gain_db: float
    nr_over_subtraction: float
    wdrc_release_scale: float
    wdrc_ratio_scale: float
    wdrc_makeup_offset_db: float
    eq_hf_boost_db: float


SCENE_PROFILES: Dict[str, SceneProfile] = {
    "speech_in_quiet": SceneProfile(
        label="speech_in_quiet",
        nr_enabled=True,
        nr_min_gain_db=-6.0,
        nr_over_subtraction=0.9,
        wdrc_release_scale=1.0,
        wdrc_ratio_scale=1.0,
        wdrc_makeup_offset_db=0.0,
        eq_hf_boost_db=0.0,
    ),
    "speech_in_noise": SceneProfile(
        label="speech_in_noise",
        nr_enabled=True,
        nr_min_gain_db=-14.0,
        nr_over_subtraction=1.4,
        wdrc_release_scale=0.85,
        wdrc_ratio_scale=1.05,
        wdrc_makeup_offset_db=0.5,
        eq_hf_boost_db=2.0,
    ),
    "noise": SceneProfile(
        label="noise",
        nr_enabled=True,
        nr_min_gain_db=-18.0,
        nr_over_subtraction=1.6,
        wdrc_release_scale=1.5,
        wdrc_ratio_scale=0.9,
        wdrc_makeup_offset_db=-3.0,
        eq_hf_boost_db=-1.0,
    ),
    "music": SceneProfile(
        label="music",
        nr_enabled=False,
        nr_min_gain_db=-1.5,
        nr_over_subtraction=0.5,
        wdrc_release_scale=5.0,
        wdrc_ratio_scale=0.65,
        wdrc_makeup_offset_db=-1.0,
        eq_hf_boost_db=0.0,
    ),
}


@dataclass
class ClassifierConfig:
    """Configuration for the frame-based acoustic scene classifier."""

    sample_rate: int = 16000
    frame_ms: float = 20.0
    hop_ms: float = 10.0
    env_window_frames: int = 50
    score_smooth_alpha: float = 0.88
    hangover_frames: int = 20
    # Hysteresis: a challenger scene must beat the *current* scene's smoothed
    # probability by this margin before it is even eligible to switch.  Without
    # it, two confusable classes (speech_in_quiet vs speech_in_noise) swap back
    # and forth whenever their near-tied scores cross the argmax boundary.
    switch_margin: float = 0.12
    # Minimum frames to stay in a scene before it may be abandoned, so the
    # pipeline cannot re-switch moments after adapting (audible mode chatter).
    min_dwell_frames: int = 25
    # VATA-style Gaussian MLC out-of-category gate: reject frames whose minimum
    # weighted normalized distance across scene prototypes exceeds alpha * sqrt(m)
    # or whose RMS falls below silence_dbfs.
    enable_mlc_gate: bool = True
    mlc_alpha: float = 2.6
    mlc_silence_dbfs: float = -65.0
    num_dctc: int = 12


# Calibrated diagonal Gaussian scene prototypes over 4 normalized features:
# [spectral_flatness, modulation_depth, spectral_flux, snr_norm]
# where snr_norm = clip(estimated_snr_db / 25.0, -0.5, 1.5).
_MLC_WEIGHTS = np.array([0.30, 0.30, 0.20, 0.20], dtype=np.float64)
_MLC_PROTOTYPES: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
    "speech_in_quiet": (
        np.array([0.04, 0.55, 0.28, 0.72], dtype=np.float64),
        np.array([0.06, 0.28, 0.18, 0.38], dtype=np.float64),
    ),
    "speech_in_noise": (
        np.array([0.14, 0.40, 0.24, 0.30], dtype=np.float64),
        np.array([0.12, 0.25, 0.16, 0.30], dtype=np.float64),
    ),
    "noise": (
        np.array([0.32, 0.10, 0.10, 0.05], dtype=np.float64),
        np.array([0.20, 0.12, 0.10, 0.25], dtype=np.float64),
    ),
    "music": (
        np.array([0.02, 0.18, 0.12, 0.60], dtype=np.float64),
        np.array([0.04, 0.16, 0.12, 0.40], dtype=np.float64),
    ),
}


def _build_mel_warped_matrix(freqs: np.ndarray, num_bands: int = 20, fs: int = 16000) -> np.ndarray:
    """Build a lightweight triangular Mel-warped filterbank matrix (Zahorian DCTC style)."""
    f_min = 80.0
    f_max = min(0.45 * fs, 7600.0)
    mel_min = 2595.0 * np.log10(1.0 + f_min / 700.0)
    mel_max = 2595.0 * np.log10(1.0 + f_max / 700.0)
    mel_pts = np.linspace(mel_min, mel_max, num_bands + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)

    fb = np.zeros((num_bands, len(freqs)), dtype=np.float64)
    for b in range(num_bands):
        lo, mid, hi = hz_pts[b], hz_pts[b + 1], hz_pts[b + 2]
        up = (freqs - lo) / max(mid - lo, 1e-6)
        down = (hi - freqs) / max(hi - mid, 1e-6)
        fb[b] = np.maximum(0.0, np.minimum(up, down))
        s = float(np.sum(fb[b]))
        if s > 0.0:
            fb[b] /= s
    return fb


class AcousticSceneClassifier:
    """Real-time acoustic scene classifier with hysteresis and envelope modulation tracking."""

    def __init__(self, cfg: ClassifierConfig) -> None:
        self.cfg = cfg
        self.frame_len = max(64, int(round((cfg.frame_ms / 1000.0) * cfg.sample_rate)))
        self.hop_len = max(32, int(round((cfg.hop_ms / 1000.0) * cfg.sample_rate)))

        self._in_buf = np.zeros(self.frame_len, dtype=np.float64)
        self._hop_idx = 0
        self._win = np.hanning(self.frame_len)
        self._freqs = np.fft.rfftfreq(self.frame_len, d=1.0 / cfg.sample_rate)
        self._mel_fb = _build_mel_warped_matrix(self._freqs, num_bands=20, fs=cfg.sample_rate)

        self._prev_mag = np.zeros(len(self._freqs), dtype=np.float64)
        self._env_hist = np.zeros(cfg.env_window_frames, dtype=np.float64)
        self._env_ptr = 0
        self._env_filled = 0

        self._noise_floor_pwr = 1e-6
        self._frame_count = 0

        self.class_probs: Dict[str, float] = {lbl: 0.25 for lbl in SCENE_LABELS}
        self.current_scene: str = "speech_in_quiet"
        self._candidate_scene: str = "speech_in_quiet"
        self._candidate_streak: int = 0
        # Start large so the dwell constraint never delays the first lock-on;
        # the hangover streak alone governs the initial scene decision.
        self._frames_in_scene: int = cfg.min_dwell_frames
        self.last_features: AcousticFeatures | None = None
        self.last_dctc: np.ndarray = np.zeros(cfg.num_dctc, dtype=np.float64)
        self.last_mlc_distance: float = 0.0
        self.last_ood_rejected: bool = False
        self.ood_reject_count: int = 0

    def _compute_warped_dctc(self, pwr: np.ndarray) -> np.ndarray:
        """Compute frequency-warped Discrete Cosine Transform Coefficients (DCTCs)."""
        mel_pwr = np.maximum(self._mel_fb @ pwr, 1e-12)
        log_mel = np.log10(mel_pwr)
        coeffs = dct(log_mel, type=2, norm="ortho")
        return np.asarray(coeffs[: self.cfg.num_dctc], dtype=np.float64)

    def _check_mlc_ood(self, feat: AcousticFeatures) -> Tuple[bool, float]:
        """VATA-style Gaussian MLC verification: reject silence or extreme OOD frames."""
        if feat.rms_dbfs < self.cfg.mlc_silence_dbfs:
            return True, 99.0

        snr_norm = float(np.clip(feat.estimated_snr_db / 25.0, -0.5, 1.5))
        vec = np.array(
            [feat.spectral_flatness, feat.modulation_depth, feat.spectral_flux, snr_norm],
            dtype=np.float64,
        )
        m = len(vec)
        min_dist = float("inf")
        for lbl in SCENE_LABELS:
            mu, sigma = _MLC_PROTOTYPES[lbl]
            d = float(np.sqrt(np.sum(_MLC_WEIGHTS * ((vec - mu) / sigma) ** 2)))
            if d < min_dist:
                min_dist = d
        threshold = self.cfg.mlc_alpha * float(np.sqrt(m))
        return bool(min_dist > threshold), min_dist

    def _extract_features(self, frame: np.ndarray) -> AcousticFeatures:
        rms = float(np.sqrt(np.mean(frame ** 2)) + 1e-12)
        rms_dbfs = float(20.0 * np.log10(rms))

        signs = np.signbit(frame)
        zcr = float(np.mean(signs[1:] != signs[:-1]))

        spec = np.fft.rfft(frame * self._win)
        mag = np.abs(spec) + 1e-12
        pwr = mag * mag

        mag_sum = float(np.sum(mag))
        centroid_hz = float(np.sum(self._freqs * mag) / mag_sum)

        # Restrict flatness to speech/music band (150 Hz .. min(6000, 0.45*fs))
        band = (self._freqs >= 150.0) & (self._freqs <= min(6000.0, 0.45 * self.cfg.sample_rate))
        band_pwr = pwr[band]
        geom_mean = float(np.exp(np.mean(np.log(band_pwr + 1e-18))))
        arith_mean = float(np.mean(band_pwr) + 1e-18)
        flatness = float(np.clip(geom_mean / arith_mean, 0.0, 1.0))

        # Normalized spectral flux
        norm_mag = mag / (np.linalg.norm(mag) + 1e-12)
        flux = float(np.sqrt(np.sum(np.maximum(norm_mag - self._prev_mag, 0.0) ** 2)))
        self._prev_mag = norm_mag

        # Envelope modulation depth (coefficient of variation of short-term RMS)
        self._env_hist[self._env_ptr] = rms
        self._env_ptr = (self._env_ptr + 1) % self.cfg.env_window_frames
        self._env_filled = min(self._env_filled + 1, self.cfg.env_window_frames)
        env_slice = self._env_hist[: self._env_filled]
        mod_depth = float(np.std(env_slice) / (np.mean(env_slice) + 1e-12))

        # Minimum-statistics inspired slow noise-floor tracker
        frame_pwr = rms * rms
        if self._frame_count <= 5:
            self._noise_floor_pwr = 0.5 * self._noise_floor_pwr + 0.5 * max(frame_pwr, 1e-8)
        elif frame_pwr < self._noise_floor_pwr:
            self._noise_floor_pwr = 0.85 * self._noise_floor_pwr + 0.15 * frame_pwr
        else:
            # Rise very slowly during modulated speech; track steady background faster
            rise_alpha = 0.9992 if mod_depth > 0.25 else 0.992
            self._noise_floor_pwr = rise_alpha * self._noise_floor_pwr + (1.0 - rise_alpha) * frame_pwr

        snr_db = float(10.0 * np.log10((frame_pwr + 1e-12) / (self._noise_floor_pwr + 1e-12)))
        self.last_dctc = self._compute_warped_dctc(pwr)

        return AcousticFeatures(
            rms_dbfs=rms_dbfs,
            zcr=zcr,
            spectral_centroid_hz=centroid_hz,
            spectral_flatness=flatness,
            spectral_flux=flux,
            modulation_depth=mod_depth,
            estimated_snr_db=snr_db,
        )

    def _score_frame(self, feat: AcousticFeatures) -> Dict[str, float]:
        """Compute soft likelihood scores for the 4 acoustic scene classes."""
        # Stationary broadband noise: high flatness, low modulation, low flux, low SNR
        s_noise = (
            1.8 * np.clip((feat.spectral_flatness - 0.12) / 0.25, 0.0, 1.0)
            + 1.4 * np.clip((0.25 - feat.modulation_depth) / 0.20, 0.0, 1.0)
            + 1.0 * np.clip((0.18 - feat.spectral_flux) / 0.14, 0.0, 1.0)
            + 0.8 * np.clip((5.0 - feat.estimated_snr_db) / 8.0, 0.0, 1.0)
        )

        # Music: very tonal (low flatness), sustained energy (low/moderate modulation), moderate/low flux
        s_music = (
            1.8 * np.clip((0.06 - feat.spectral_flatness) / 0.055, 0.0, 1.0)
            + 1.3 * np.clip((0.35 - feat.modulation_depth) / 0.28, 0.0, 1.0)
            + 0.9 * np.clip((0.22 - feat.spectral_flux) / 0.16, 0.0, 1.0)
            + 0.5 * np.clip((feat.rms_dbfs + 42.0) / 20.0, 0.0, 1.0)
        )

        # Speech: strong syllabic modulation & spectral flux, moderate flatness
        speech_activity = (
            1.6 * np.clip((feat.modulation_depth - 0.22) / 0.35, 0.0, 1.0)
            + 1.2 * np.clip((feat.spectral_flux - 0.12) / 0.25, 0.0, 1.0)
        )
        # Split speech into quiet vs noise using SNR and spectral flatness
        noise_presence = np.clip((feat.spectral_flatness - 0.04) / 0.14, 0.0, 1.0) * 0.6 + np.clip(
            (12.0 - feat.estimated_snr_db) / 10.0, 0.0, 1.0
        ) * 0.4
        s_speech_quiet = speech_activity * (1.2 - 0.8 * noise_presence) + 0.5 * np.clip((feat.estimated_snr_db - 10.0) / 10.0, 0.0, 1.0)
        s_speech_noise = speech_activity * (0.4 + 0.9 * noise_presence) + 0.4 * np.clip((feat.spectral_flatness - 0.04) / 0.12, 0.0, 1.0)

        raw = {
            "speech_in_quiet": float(max(0.01, s_speech_quiet)),
            "speech_in_noise": float(max(0.01, s_speech_noise)),
            "noise": float(max(0.01, s_noise)),
            "music": float(max(0.01, s_music)),
        }
        total = sum(raw.values())
        return {k: v / total for k, v in raw.items()}

    def process_sample(self, x_sample: float) -> Tuple[str, bool]:
        """Feed one sample; returns `(current_scene, changed_on_this_sample)`."""
        self._in_buf[:-1] = self._in_buf[1:]
        self._in_buf[-1] = float(x_sample)
        self._hop_idx += 1

        if self._hop_idx < self.hop_len:
            return self.current_scene, False

        self._hop_idx = 0
        self._frame_count += 1
        self._frames_in_scene += 1
        feat = self._extract_features(self._in_buf)
        self.last_features = feat

        if self.cfg.enable_mlc_gate:
            ood, mlc_dist = self._check_mlc_ood(feat)
            self.last_mlc_distance = mlc_dist
            self.last_ood_rejected = ood
            if ood:
                # Freeze scene transitions during silence, clicks, or OOD transients
                self.ood_reject_count += 1
                self._candidate_streak = 0
                return self.current_scene, False
        else:
            self.last_ood_rejected = False

        instant_probs = self._score_frame(feat)

        a = self.cfg.score_smooth_alpha
        for lbl in SCENE_LABELS:
            self.class_probs[lbl] = a * self.class_probs[lbl] + (1.0 - a) * instant_probs[lbl]

        best_lbl = max(SCENE_LABELS, key=lambda k: self.class_probs[k])

        # Hysteresis gate: the leading class only counts as a challenger if it
        # out-scores the *current* scene by switch_margin.  A near-tie keeps us
        # in the current scene, so confusable classes no longer ping-pong.
        margin = self.class_probs[best_lbl] - self.class_probs[self.current_scene]
        challenger = best_lbl != self.current_scene and margin >= self.cfg.switch_margin

        changed = False
        if challenger:
            if best_lbl == self._candidate_scene:
                self._candidate_streak += 1
            else:
                self._candidate_scene = best_lbl
                self._candidate_streak = 1
            # Commit only after a sustained challenge AND a minimum dwell in the
            # current scene — the two together give Schmitt-trigger stability.
            if (self._candidate_streak >= self.cfg.hangover_frames
                    and self._frames_in_scene >= self.cfg.min_dwell_frames):
                self.current_scene = best_lbl
                self._candidate_streak = 0
                self._frames_in_scene = 0
                changed = True
        else:
            # No eligible challenger — relax the candidate back to the current
            # scene so a brief excursion cannot accumulate a stale streak.
            self._candidate_scene = self.current_scene
            self._candidate_streak = 0

        return self.current_scene, changed

    def get_profile(self) -> SceneProfile:
        """Return the DSP adaptation profile for the current detected scene."""
        return SCENE_PROFILES[self.current_scene]
