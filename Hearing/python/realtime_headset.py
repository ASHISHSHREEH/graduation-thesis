"""Live Headset Real-Time Hearing Aid Streaming via `sounddevice`.

Python real-time counterpart to `matlab/step2_hearing_aid_pipeline.m` and
`matlab/step3_scene_adaptive_pipeline.m` (inspired by the Poster's real-time
`sounddevice` audio capture).

Usage:
    python realtime_headset.py --mode adaptive --duration 15
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from hearing_aid_dsp import (
    AFCConfig,
    AdaptiveFeedbackCanceller,
    AudiogramEqualizer,
    EQConfig,
    FrequencyShifter,
    FrequencyShifterConfig,
    LimiterConfig,
    MultibandWDRC,
    MultibandWDRCConfig,
    NRConfig,
    OutputSafetyLimiter,
    SpectralNoiseReducer,
)
from scene_classifier import AcousticSceneClassifier, ClassifierConfig, SCENE_PROFILES


def run_live_headset(
    mode: str = "adaptive",
    sample_rate: int = 16000,
    block_size: int = 256,
    duration_sec: float = 15.0,
    enable_afc: bool = True,
    enable_nr: bool = True,
) -> None:
    """Stream microphone -> Hearing Aid DSP -> headset output in real time."""
    try:
        import sounddevice as sd
    except ImportError as exc:
        print(
            "Optional dependency 'sounddevice' is not installed.\n"
            "Install it with: pip install sounddevice\n"
            f"(Original error: {exc})",
            file=sys.stderr,
        )
        raise SystemExit(1)

    afc = AdaptiveFeedbackCanceller(AFCConfig(sample_rate=sample_rate, enabled=enable_afc))
    nr = SpectralNoiseReducer(NRConfig(sample_rate=sample_rate, enabled=enable_nr))
    wdrc = MultibandWDRC(sample_rate, MultibandWDRCConfig())
    eq = AudiogramEqualizer(sample_rate, EQConfig())
    limiter = OutputSafetyLimiter(sample_rate, LimiterConfig())
    shifter = FrequencyShifter(sample_rate, FrequencyShifterConfig(enabled=enable_afc))  # AFC decorrelation
    classifier = AcousticSceneClassifier(ClassifierConfig(sample_rate=sample_rate))

    state = {"frames": 0, "last_print": time.monotonic()}

    def audio_callback(indata: np.ndarray, outdata: np.ndarray, frames: int, time_info, status) -> None:  # noqa: ANN001
        if status:
            print(f"[audio status] {status}", file=sys.stderr)
        x = indata[:, 0].astype(np.float64)
        y = np.zeros(frames, dtype=np.float64)

        for n in range(frames):
            e, _ = afc.step_and_update(float(x[n]))
            if mode == "adaptive":
                scene, changed = classifier.process_sample(e)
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

            u = nr.process_sample(e)
            u = wdrc.process_sample(u)
            u = eq.process_sample(u)
            u = shifter.process_sample(u)
            y_out = limiter.process_sample(u)
            y[n] = y_out
            afc.push_output(y_out)

        outdata[:, 0] = y.astype(np.float32)
        if outdata.shape[1] > 1:
            outdata[:, 1] = outdata[:, 0]

        state["frames"] += 1
        now = time.monotonic()
        if now - state["last_print"] >= 1.0:
            state["last_print"] = now
            if mode == "adaptive":
                print(
                    f"[live] scene={classifier.current_scene:<16s} "
                    f"mlc_dist={classifier.last_mlc_distance:.2f} "
                    f"ood_rejects={classifier.ood_reject_count}"
                )

    print(
        f"Starting real-time {mode} hearing aid stream "
        f"(fs={sample_rate} Hz, block={block_size}, duration={duration_sec:.1f} s)..."
    )
    with sd.Stream(
        samplerate=sample_rate,
        blocksize=block_size,
        channels=1,
        dtype="float32",
        callback=audio_callback,
    ):
        sd.sleep(int(duration_sec * 1000))
    print("Real-time stream finished.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Live headset streaming for the Hearing Aid DSP pipeline.")
    ap.add_argument("--mode", choices=("fixed", "adaptive"), default="adaptive")
    ap.add_argument("--fs", type=int, default=16000)
    ap.add_argument("--blocksize", type=int, default=256)
    ap.add_argument("--duration", type=float, default=15.0)
    ap.add_argument("--no-afc", action="store_true")
    ap.add_argument("--no-nr", action="store_true")
    args = ap.parse_args()

    run_live_headset(
        mode=args.mode,
        sample_rate=args.fs,
        block_size=args.blocksize,
        duration_sec=args.duration,
        enable_afc=not args.no_afc,
        enable_nr=not args.no_nr,
    )


if __name__ == "__main__":
    main()
