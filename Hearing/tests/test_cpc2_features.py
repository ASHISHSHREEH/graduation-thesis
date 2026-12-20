"""Tests for cpc2_features: per-ear feature extraction, resample length, CSV resume."""

import numpy as np
import pytest
from scipy.io import wavfile

from cpc2_features import (
    build_feature_csv,
    features_per_ear,
    load_audio_per_ear,
    simulate_hearing,
)
from speech_pattern_assessment import FEATURE_NAMES


def _write_stereo_tone_noise(path, fs=32000, seconds=1.5, seed=0):
    """Write a 16-bit stereo WAV: distinct tone per ear + mild noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, seconds, 1.0 / fs)
    left = 0.3 * np.sin(2 * np.pi * 220.0 * t) + 0.03 * rng.standard_normal(len(t))
    right = 0.3 * np.sin(2 * np.pi * 300.0 * t) + 0.03 * rng.standard_normal(len(t))
    stereo = np.stack([left, right], axis=1)
    pcm = np.clip(stereo, -1.0, 1.0)
    wavfile.write(str(path), fs, (pcm * 32767.0).astype(np.int16))
    return len(t)


def test_load_per_ear_resample_length_and_channels(tmp_path):
    wav = tmp_path / "stereo.wav"
    n_in = _write_stereo_tone_noise(wav, fs=32000, seconds=1.5)

    left, right, fs = load_audio_per_ear(wav, target_fs=16000)
    assert fs == 16000
    # 32 kHz -> 16 kHz halves the length (allow a couple of polyphase edge samples).
    assert abs(len(left) - n_in // 2) <= 4
    assert len(left) == len(right)
    # Distinct tones => the two ears are not identical.
    assert not np.allclose(left, right)


def test_load_per_ear_mono_duplicates(tmp_path):
    wav = tmp_path / "mono.wav"
    fs = 16000
    t = np.arange(0, 1.0, 1.0 / fs)
    mono = (0.3 * np.sin(2 * np.pi * 220.0 * t))
    wavfile.write(str(wav), fs, (mono * 32767.0).astype(np.int16))

    left, right, out_fs = load_audio_per_ear(wav, target_fs=16000)
    assert out_fs == 16000
    np.testing.assert_array_equal(left, right)


def test_features_per_ear_keys_and_finite(tmp_path):
    wav = tmp_path / "stereo.wav"
    _write_stereo_tone_noise(wav)
    left, right, fs = load_audio_per_ear(wav, target_fs=16000)

    feats = features_per_ear(left, right, fs, better_ear="left")
    assert len(feats) == 3 * len(FEATURE_NAMES)
    for name in FEATURE_NAMES:
        for suffix in ("_l", "_r", "_better"):
            assert f"{name}{suffix}" in feats
            assert np.isfinite(feats[f"{name}{suffix}"])
    # better_ear="left" => the _better column mirrors the _l column.
    for name in FEATURE_NAMES:
        assert feats[f"{name}_better"] == feats[f"{name}_l"]


def test_features_per_ear_better_right(tmp_path):
    wav = tmp_path / "stereo.wav"
    _write_stereo_tone_noise(wav)
    left, right, fs = load_audio_per_ear(wav, target_fs=16000)
    feats = features_per_ear(left, right, fs, better_ear="right")
    for name in FEATURE_NAMES:
        assert feats[f"{name}_better"] == feats[f"{name}_r"]


def test_simulate_hearing_passthrough_and_guard():
    x = np.linspace(-1, 1, 100)
    np.testing.assert_array_equal(simulate_hearing(x, 16000), x)
    with pytest.raises(NotImplementedError):
        simulate_hearing(x, 16000, audiogram={}, method="msbg")


def test_csv_resume_processes_zero_new_on_second_run(tmp_path, capsys):
    wav_dir = tmp_path / "clips"
    wav_dir.mkdir()
    _write_stereo_tone_noise(wav_dir / "clipA.wav")
    _write_stereo_tone_noise(wav_dir / "clipB.wav", seed=1)
    out_csv = tmp_path / "features.csv"

    df1 = build_feature_csv(wav_dir, out_csv)
    assert len(df1) == 2
    assert set(df1["file"]) == {"clipA.wav", "clipB.wav"}

    capsys.readouterr()  # clear captured output from the first run
    df2 = build_feature_csv(wav_dir, out_csv)
    captured = capsys.readouterr()
    assert len(df2) == 2  # no duplicates added
    assert "0 new" in captured.out  # second run processed zero new files
