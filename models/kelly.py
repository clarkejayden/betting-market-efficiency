"""Kelly criterion position sizing."""

from __future__ import annotations


def kelly_fraction(win_prob: float, decimal_odds: float) -> float:
    """
    Full Kelly fraction: f* = (b*p - q) / b

    where b = decimal_odds - 1, p = win probability, q = 1 - p.
    Returns 0 when edge is non-positive or inputs invalid.
    """
    if decimal_odds <= 1.0:
        return 0.0
    if not 0.0 < win_prob < 1.0:
        return 0.0

    b = decimal_odds - 1.0
    q = 1.0 - win_prob
    fraction = (b * win_prob - q) / b
    return max(0.0, fraction)


def fractional_kelly_stake(
    win_prob: float,
    decimal_odds: float,
    bankroll: float,
    kelly_multiplier: float = 0.25,
    max_stake_fraction: float = 0.05,
) -> float:
    """Return stake size using fractional Kelly with a cap."""
    if bankroll <= 0:
        return 0.0

    full_kelly = kelly_fraction(win_prob, decimal_odds)
    stake_fraction = min(full_kelly * kelly_multiplier, max_stake_fraction)
    return bankroll * stake_fraction
