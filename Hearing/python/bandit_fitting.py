"""Contextual Bandit (LinUCB) Self-Fitting Hearing Aid Profile Adapter.

Inspired by adaptive policy selection (LinUCB / MAPLE) in Samarasekara et al.
(2026) and self-fitting hearing-aid personalization. Selects among 4 DSP
presets conditioned on frame-level acoustic context:
  x_t = [1.0, snr_norm, spectral_flatness, modulation_depth, rms_norm]

Each preset adjusts NR aggressiveness, WDRC compression ratio/makeup, and
high-frequency EQ emphasis based on wearer A/B preference rewards r_t in [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class FittingPreset:
    """Candidate hearing-aid fitting preset (bandit arm)."""

    name: str
    nr_min_gain_db: float
    nr_over_subtraction: float
    wdrc_ratio_scale: float
    wdrc_makeup_offset_db: float
    eq_hf_boost_db: float


FITTING_PRESETS: List[FittingPreset] = [
    FittingPreset("comfort", nr_min_gain_db=-16.0, nr_over_subtraction=1.5, wdrc_ratio_scale=0.85, wdrc_makeup_offset_db=-2.0, eq_hf_boost_db=-1.0),
    FittingPreset("balanced", nr_min_gain_db=-10.0, nr_over_subtraction=1.1, wdrc_ratio_scale=1.00, wdrc_makeup_offset_db=0.0, eq_hf_boost_db=0.5),
    FittingPreset("speech_clarity", nr_min_gain_db=-14.0, nr_over_subtraction=1.35, wdrc_ratio_scale=1.10, wdrc_makeup_offset_db=1.0, eq_hf_boost_db=2.5),
    FittingPreset("music_transparent", nr_min_gain_db=-2.0, nr_over_subtraction=0.6, wdrc_ratio_scale=0.65, wdrc_makeup_offset_db=-1.0, eq_hf_boost_db=0.0),
]


class LinUCBFittingBandit:
    """Disjoint LinUCB contextual bandit over hearing-aid fitting presets."""

    def __init__(self, context_dim: int = 5, alpha_ucb: float = 0.6, l2_reg: float = 1.0) -> None:
        self.d = context_dim
        self.alpha = alpha_ucb
        self.n_arms = len(FITTING_PRESETS)
        self.A = [l2_reg * np.eye(self.d, dtype=np.float64) for _ in range(self.n_arms)]
        self.b = [np.zeros(self.d, dtype=np.float64) for _ in range(self.n_arms)]
        self.counts = [0] * self.n_arms

    @staticmethod
    def build_context(snr_db: float, flatness: float, mod_depth: float, rms_dbfs: float) -> np.ndarray:
        """Normalize acoustic scene descriptors into a bounded context vector."""
        snr_norm = float(np.clip(snr_db / 25.0, -0.5, 1.5))
        rms_norm = float(np.clip((rms_dbfs + 60.0) / 60.0, 0.0, 1.0))
        return np.array([1.0, snr_norm, float(flatness), float(mod_depth), rms_norm], dtype=np.float64)

    def select_arm(self, context: np.ndarray) -> Tuple[int, FittingPreset, np.ndarray]:
        """Select preset maximizing UCB score p_a = theta_a^T x + alpha * sqrt(x^T A_a^-1 x)."""
        ucb_scores = np.zeros(self.n_arms, dtype=np.float64)
        for a in range(self.n_arms):
            A_inv = np.linalg.inv(self.A[a])
            theta = A_inv @ self.b[a]
            mean_est = float(theta @ context)
            uncert = float(np.sqrt(max(0.0, context @ A_inv @ context)))
            ucb_scores[a] = mean_est + self.alpha * uncert

        best_idx = int(np.argmax(ucb_scores))
        return best_idx, FITTING_PRESETS[best_idx], ucb_scores

    def update(self, arm_idx: int, context: np.ndarray, reward: float) -> None:
        """Update ridge-regression sufficient statistics for chosen preset."""
        x = context.reshape(-1, 1)
        self.A[arm_idx] += x @ x.T
        self.b[arm_idx] += float(reward) * context
        self.counts[arm_idx] += 1


def _simulate_wearer_reward(rng: np.random.Generator, context: np.ndarray, preset: FittingPreset) -> float:
    """Simulated listener preference oracle across speech-in-noise, quiet, and music."""
    _, snr_norm, flatness, mod_depth, _ = context
    if flatness < 0.04 and mod_depth < 0.22:
        # Music-like context prefers transparent dynamics & minimal NR
        base = 0.92 if preset.name == "music_transparent" else 0.48
    elif snr_norm < 0.35 and mod_depth > 0.25:
        # Noisy speech prefers speech_clarity
        base = 0.90 if preset.name == "speech_clarity" else (0.72 if preset.name == "balanced" else 0.45)
    elif mod_depth < 0.18 and flatness > 0.15:
        # Pure noise prefers comfort
        base = 0.88 if preset.name == "comfort" else 0.45
    else:
        # Clean speech prefers balanced or speech_clarity
        base = 0.88 if preset.name in ("balanced", "speech_clarity") else 0.52

    return float(np.clip(base + rng.normal(0.0, 0.06), 0.0, 1.0))


def run_bandit_adaptation_demo(n_trials: int = 240, seed: int = 42) -> Dict[str, object]:
    """Verify LinUCB learns context-dependent wearer preferences over random/fixed baselines."""
    rng = np.random.default_rng(seed)
    bandit = LinUCBFittingBandit(context_dim=5, alpha_ucb=0.55)

    contexts = [
        LinUCBFittingBandit.build_context(snr_db=22.0, flatness=0.03, mod_depth=0.55, rms_dbfs=-18.0),  # clean speech
        LinUCBFittingBandit.build_context(snr_db=4.0, flatness=0.14, mod_depth=0.40, rms_dbfs=-16.0),   # noisy speech
        LinUCBFittingBandit.build_context(snr_db=1.0, flatness=0.34, mod_depth=0.09, rms_dbfs=-22.0),   # pure noise
        LinUCBFittingBandit.build_context(snr_db=20.0, flatness=0.015, mod_depth=0.14, rms_dbfs=-15.0), # music
    ]

    bandit_rewards: List[float] = []
    random_rewards: List[float] = []
    fixed_rewards: List[float] = []

    for _ in range(n_trials):
        ctx = contexts[int(rng.integers(0, len(contexts)))]
        arm_idx, preset, _ = bandit.select_arm(ctx)
        r_b = _simulate_wearer_reward(rng, ctx, preset)
        bandit.update(arm_idx, ctx, r_b)
        bandit_rewards.append(r_b)

        rand_preset = FITTING_PRESETS[int(rng.integers(0, len(FITTING_PRESETS)))]
        random_rewards.append(_simulate_wearer_reward(rng, ctx, rand_preset))
        fixed_rewards.append(_simulate_wearer_reward(rng, ctx, FITTING_PRESETS[1]))  # always balanced

    # Measure final-quarter accuracy once LinUCB has explored
    q = max(1, n_trials // 4)
    return {
        "n_trials": n_trials,
        "linucb_mean_reward_all": round(float(np.mean(bandit_rewards)), 4),
        "linucb_mean_reward_last_quarter": round(float(np.mean(bandit_rewards[-q:])), 4),
        "random_mean_reward": round(float(np.mean(random_rewards)), 4),
        "fixed_balanced_mean_reward": round(float(np.mean(fixed_rewards)), 4),
        "arm_selection_counts": {FITTING_PRESETS[i].name: bandit.counts[i] for i in range(len(FITTING_PRESETS))},
    }


if __name__ == "__main__":
    print(run_bandit_adaptation_demo())
