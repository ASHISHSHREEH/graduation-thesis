"""Tests for audiogram_features: better-ear choice, PTA math, interpolation,
severity-band edges, and interaction column names/shape."""

import numpy as np
import pandas as pd
import pytest

from audiogram_features import (
    WHO_2021_SEVERITY_EDGES,
    add_interactions,
    audiogram_descriptors,
    severity_band,
)


def test_better_ear_choice_left_then_right():
    cfs = [250, 500, 1000, 2000, 4000]
    good = [20, 20, 20, 20, 20]   # PTA4 = 20
    bad = [40, 40, 40, 40, 40]    # PTA4 = 40

    d_left_better = audiogram_descriptors(cfs, levels_l=good, levels_r=bad)
    assert d_left_better["better_ear"] == "left"
    assert d_left_better["pta4"] == pytest.approx(20.0)
    assert d_left_better["asym"] == pytest.approx(20.0)

    d_right_better = audiogram_descriptors(cfs, levels_l=bad, levels_r=good)
    assert d_right_better["better_ear"] == "right"
    assert d_right_better["pta4"] == pytest.approx(20.0)


def test_pta_math_exact_frequencies():
    cfs = [250, 500, 1000, 2000, 4000, 8000]
    lvl_l = [20, 30, 40, 50, 60, 70]
    lvl_r = [30, 40, 50, 60, 70, 80]  # 10 dB worse everywhere

    d = audiogram_descriptors(cfs, levels_l=lvl_l, levels_r=lvl_r)
    # Better ear = left. PTA4 = mean(500,1k,2k,4k) = mean(30,40,50,60) = 45
    assert d["better_ear"] == "left"
    assert d["pta4"] == pytest.approx(45.0)
    # hf_slope = level(4000) - level(1000) = 60 - 40 = 20
    assert d["hf_slope"] == pytest.approx(20.0)
    # lf_pta = mean(level(250), level(500)) = mean(20, 30) = 25
    assert d["lf_pta"] == pytest.approx(25.0)
    # asym = |45 - 55| = 10
    assert d["asym"] == pytest.approx(10.0)


def test_interpolation_of_missing_frequency():
    # 2000 Hz is the geometric midpoint of 1000 and 4000, so log-frequency
    # interpolation yields exactly the mean of the two neighbouring levels.
    cfs = [250, 500, 1000, 4000, 8000]   # 2000 Hz deliberately absent
    lvl = [10, 20, 30, 50, 60]
    d = audiogram_descriptors(cfs, levels_l=lvl, levels_r=lvl)
    # level(2000) = (30 + 50) / 2 = 40  ->  PTA4 = mean(20, 30, 40, 50) = 35
    assert d["pta4"] == pytest.approx(35.0)
    assert d["hf_slope"] == pytest.approx(20.0)  # 50 - 30
    assert d["lf_pta"] == pytest.approx(15.0)     # mean(10, 20)
    assert severity_band(d["pta4"]) == "moderate"


@pytest.mark.parametrize(
    "pta4, expected",
    [
        (0.0, "normal"),
        (19.999, "normal"),
        (20.0, "mild"),
        (34.999, "mild"),
        (35.0, "moderate"),
        (49.999, "moderate"),
        (50.0, "moderately_severe"),
        (64.999, "moderately_severe"),
        (65.0, "severe"),
        (79.999, "severe"),
        (80.0, "profound"),
        (120.0, "profound"),
    ],
)
def test_severity_band_edges(pta4, expected):
    assert severity_band(pta4) == expected


def test_severity_band_labels_match_constant():
    labels = [lbl for _, lbl in WHO_2021_SEVERITY_EDGES]
    assert labels == ["normal", "mild", "moderate", "moderately_severe", "severe", "profound"]


def test_severity_band_nan_is_unknown():
    assert severity_band(float("nan")) == "unknown"


def test_add_interactions_names_shape_and_no_mutation():
    df = pd.DataFrame({
        "f1": [1.0, 2.0, 3.0],
        "f2": [-1.0, 0.0, 1.0],
        "pta4": [0.5, -0.5, 2.0],
        "hf_slope": [2.0, 1.0, -1.0],
    })
    original = df.copy(deep=True)
    out = add_interactions(df, feature_cols=["f1", "f2"], desc_cols=("pta4", "hf_slope"))

    # Four new interaction columns with the documented naming.
    for name in ["f1__x_pta4", "f1__x_hf_slope", "f2__x_pta4", "f2__x_hf_slope"]:
        assert name in out.columns
    assert out.shape == (3, df.shape[1] + 4)

    # Values are element-wise products.
    np.testing.assert_allclose(out["f1__x_pta4"].to_numpy(), df["f1"].to_numpy() * df["pta4"].to_numpy())
    np.testing.assert_allclose(out["f2__x_hf_slope"].to_numpy(), df["f2"].to_numpy() * df["hf_slope"].to_numpy())

    # Input DataFrame is untouched.
    pd.testing.assert_frame_equal(df, original)


def test_add_interactions_missing_column_raises():
    df = pd.DataFrame({"f1": [1.0], "pta4": [1.0]})
    with pytest.raises(KeyError):
        add_interactions(df, feature_cols=["f1", "does_not_exist"])
