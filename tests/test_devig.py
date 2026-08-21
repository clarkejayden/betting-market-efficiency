"""Tests for de-vigging."""

import numpy as np
import pytest

from models.devig import devig_probabilities, implied_probabilities


def test_implied_probabilities():
    odds = np.array([2.0, 3.5, 4.0])
    implied = implied_probabilities(odds)
    expected = np.array([0.5, 1 / 3.5, 0.25])
    np.testing.assert_allclose(implied, expected, rtol=1e-9)


def test_devig_probabilities_normalization():
    odds = [2.0, 3.5, 4.0]
    devigged = devig_probabilities(odds)
    assert devigged.sum() == pytest.approx(1.0)
    # Known reference: raw sum = 0.5 + 0.285714... + 0.25 = 1.035714...
    raw_sum = sum(1.0 / o for o in odds)
    expected = np.array([0.5, 1 / 3.5, 0.25]) / raw_sum
    np.testing.assert_allclose(devigged, expected, rtol=1e-9)


def test_devig_equal_odds():
    odds = [3.0, 3.0, 3.0]
    devigged = devig_probabilities(odds)
    np.testing.assert_allclose(devigged, [1 / 3, 1 / 3, 1 / 3], rtol=1e-9)


def test_invalid_odds_raises():
    with pytest.raises(ValueError):
        devig_probabilities([1.0, 2.0, 3.0])
