"""Detect value bets where model edge exceeds market."""

from __future__ import annotations

from typing import Optional

import pandas as pd

from models.kelly import fractional_kelly_stake


OUTCOMES = ("home", "draw", "away")
RESULT_TO_OUTCOME = {"H": "home", "D": "draw", "A": "away"}


def _best_edge_row(row: pd.Series, edge_threshold: float) -> Optional[dict]:
    candidates = []
    for outcome in OUTCOMES:
        model_p = row[f"model_prob_{outcome}"]
        market_p = row[f"market_prob_{outcome}"]
        odds = row[f"odds_{outcome}"]
        if pd.isna(model_p) or pd.isna(market_p) or pd.isna(odds) or odds <= 1.0:
            continue
        edge = model_p - market_p
        if edge >= edge_threshold:
            candidates.append(
                {
                    "outcome": outcome,
                    "model_prob": model_p,
                    "market_prob": market_p,
                    "edge": edge,
                    "odds": odds,
                }
            )
    if not candidates:
        return None
    return max(candidates, key=lambda x: x["edge"])


def flag_value_bets(
    df: pd.DataFrame,
    edge_threshold: float = 0.05,
    bankroll: float = 1000.0,
    kelly_fraction: float = 0.25,
    max_stake_fraction: float = 0.05,
) -> pd.DataFrame:
    """Return rows flagged as value bets with suggested Kelly stakes."""
    rows = []
    for _, row in df.iterrows():
        best = _best_edge_row(row, edge_threshold)
        if best is None:
            continue
        stake = fractional_kelly_stake(
            win_prob=best["model_prob"],
            decimal_odds=best["odds"],
            bankroll=bankroll,
            kelly_multiplier=kelly_fraction,
            max_stake_fraction=max_stake_fraction,
        )
        rows.append(
            {
                "date": row.get("date"),
                "commence_time": row.get("commence_time"),
                "home_team": row["home_team"],
                "away_team": row["away_team"],
                "bet_outcome": best["outcome"],
                "model_prob": best["model_prob"],
                "market_prob": best["market_prob"],
                "edge": best["edge"],
                "decimal_odds": best["odds"],
                "suggested_stake": stake,
            }
        )
    return pd.DataFrame(rows)


def settle_bet(
    bet_outcome: str,
    result: str,
    stake: float,
    decimal_odds: float,
    execution_vig: float = 0.0,
) -> float:
    """Return P&L for a single 1X2 bet after optional execution vig."""
    if stake <= 0:
        return 0.0
    effective_odds = decimal_odds * (1.0 - execution_vig)
    if RESULT_TO_OUTCOME.get(result) == bet_outcome:
        return stake * (effective_odds - 1.0)
    return -stake
