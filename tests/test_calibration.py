"""Tests for calibration plot data preparation."""

import numpy as np
import pandas as pd

from analysis.calibration import build_outcome_probability_frame, calibration_buckets


def test_build_outcome_probability_frame_expands_to_binary_rows():
    df = pd.DataFrame(
        {
            "result": ["H", "D"],
            "model_prob_home": [0.6, 0.3],
            "model_prob_draw": [0.2, 0.4],
            "model_prob_away": [0.2, 0.3],
        }
    )
    predicted, realized = build_outcome_probability_frame(
        df,
        ("model_prob_home", "model_prob_draw", "model_prob_away"),
    )

    assert len(predicted) == 6
    assert len(realized) == 6
    np.testing.assert_allclose(predicted, [0.6, 0.2, 0.2, 0.3, 0.4, 0.3])
    np.testing.assert_allclose(realized, [1, 0, 0, 0, 1, 0])


def test_calibration_buckets_not_always_one():
    predicted = np.array([0.2, 0.5, 0.8, 0.3, 0.7, 0.9])
    outcomes = np.array([0, 1, 1, 0, 0, 1])
    buckets = calibration_buckets(predicted, outcomes, n_bins=5)
    observed = buckets.loc[buckets["count"] > 0, "observed_frequency"]
    assert not np.allclose(observed, 1.0)
