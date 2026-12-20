"""Tests for block_ablation: C0..C4 all run, and the DEFAULT pipeline output is
unchanged versus a reference array captured before the Layer-2 edits.

Because the Layer-2 work only toggles pre-existing `enabled` flags and never edits
hearing_aid_pipeline.py / hearing_aid_dsp.py, the stock default pipeline must still
produce a bit-for-bit identical signal. tests/data/pipeline_default_ref.npy holds
that reference (regenerate with `python tests/test_block_ablation.py` if the DSP is
ever intentionally changed).
"""

import sys
from pathlib import Path

import numpy as np

# Self-sufficient import path (so this file also runs standalone for ref generation).
_PY = Path(__file__).resolve().parent.parent / "python"
if str(_PY) not in sys.path:
    sys.path.insert(0, str(_PY))

from baseline_crosstalk import CrosstalkConfig  # noqa: E402
from block_ablation import condition_configs, run_condition  # noqa: E402
from hearing_aid_pipeline import HearingAidConfig, simulate_hearing_aid_loop  # noqa: E402

REF_PATH = Path(__file__).resolve().parent / "data" / "pipeline_default_ref.npy"
FS = 16000


def _synth_signal():
    """Deterministic 1 s @ 16 kHz tone + fixed-seed noise (identical in test & ref gen)."""
    rng = np.random.default_rng(12345)
    t = np.arange(0, 1.0, 1.0 / FS)
    x = 0.2 * np.sin(2 * np.pi * 220.0 * t) + 0.1 * np.sin(2 * np.pi * 1500.0 * t)
    x = x + 0.02 * rng.standard_normal(len(t))
    return x.astype(np.float64)


def _default_pipeline_output():
    """Run the stock default pipeline (all blocks at library defaults) on the signal."""
    x = _synth_signal()
    cfg = HearingAidConfig(crosstalk=CrosstalkConfig(sample_rate=FS))
    y, _, _ = simulate_hearing_aid_loop(x, cfg)
    return y


def test_all_conditions_run_on_one_second_signal():
    noisy = _synth_signal()
    crosstalk = CrosstalkConfig(sample_rate=FS)
    ids = []
    for cond_id, _desc, cfg in condition_configs(FS, crosstalk):
        y = run_condition(noisy, cfg)
        ids.append(cond_id)
        assert len(y) == len(noisy), f"{cond_id} changed signal length"
        assert np.all(np.isfinite(y)), f"{cond_id} produced non-finite samples"
    assert ids == ["C0", "C1", "C2", "C3", "C4"]


def test_c0_is_bypass_identity():
    noisy = _synth_signal()
    c0_cfg = condition_configs(FS, CrosstalkConfig(sample_rate=FS))[0][2]
    assert c0_cfg is None
    np.testing.assert_array_equal(run_condition(noisy, c0_cfg), noisy)


def test_default_pipeline_output_unchanged():
    y = _default_pipeline_output()
    assert REF_PATH.exists(), (
        f"missing reference {REF_PATH}; regenerate with `python {Path(__file__).name}`"
    )
    ref = np.load(REF_PATH)
    assert len(y) == len(ref)
    # Exact-to-floating-point match: the DSP source was not modified.
    np.testing.assert_allclose(y, ref, rtol=0.0, atol=1e-12)


def _save_reference():
    REF_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(REF_PATH, _default_pipeline_output())
    print(f"saved default-pipeline reference -> {REF_PATH}")


if __name__ == "__main__":
    _save_reference()
