"""Remove bookmaker margin from decimal odds."""

from __future__ import annotations

from typing import Optional, Union

import numpy as np


def implied_probabilities(decimal_odds: Union[np.ndarray, list[float]]) -> np.ndarray:
    """Convert decimal odds to raw implied probabilities (includes vig)."""
    odds = np.asarray(decimal_odds, dtype=float)
    if np.any(odds <= 1.0):
        raise ValueError("Decimal odds must be greater than 1.0")
    return 1.0 / odds


def devig_probabilities(decimal_odds: Union[np.ndarray, list[float]]) -> np.ndarray:
    """
    De-vig implied probabilities using proportional normalization.

    p_i = (1/odds_i) / sum(1/odds_j for all outcomes j)
    """
    raw = implied_probabilities(decimal_odds)
    total = raw.sum()
    if total <= 0:
        raise ValueError("Sum of implied probabilities must be positive")
    return raw / total
