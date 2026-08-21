"""Tests for Kelly criterion sizing."""

import pytest

from models.kelly import fractional_kelly_stake, kelly_fraction


def test_kelly_fraction_known_reference():
    # odds=2.0 (b=1), p=0.55, q=0.45 -> f* = 0.10
    assert kelly_fraction(0.55, 2.0) == pytest.approx(0.10)


def test_kelly_fraction_no_edge():
    # fair coin at odds 2.0 -> f* = 0
    assert kelly_fraction(0.5, 2.0) == pytest.approx(0.0)


def test_kelly_fraction_negative_edge():
    assert kelly_fraction(0.40, 2.0) == pytest.approx(0.0)


def test_fractional_kelly_stake():
    stake = fractional_kelly_stake(
        win_prob=0.55,
        decimal_odds=2.0,
        bankroll=1000.0,
        kelly_multiplier=0.25,
        max_stake_fraction=0.05,
    )
    # full Kelly = 10%, quarter Kelly = 2.5% of 1000 = 25
    assert stake == pytest.approx(25.0)


def test_fractional_kelly_respects_cap():
    stake = fractional_kelly_stake(
        win_prob=0.70,
        decimal_odds=2.0,
        bankroll=1000.0,
        kelly_multiplier=1.0,
        max_stake_fraction=0.05,
    )
    assert stake == pytest.approx(50.0)
