"""Walk-forward backtest engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from backtest.value_bets import flag_value_bets, settle_bet
from models.dixon_coles import fit_dixon_coles, predict_match


@dataclass
class BacktestResult:
    bets: pd.DataFrame
    daily_pnl: pd.DataFrame
    summary: dict


def _prepare_training_matches(prior: pd.DataFrame, as_of: pd.Timestamp, xi: float) -> list[dict]:
    subset = prior[prior["date"] < as_of]
    if subset.empty:
        return []
    max_date = subset["date"].max()
    records = []
    for row in subset.itertuples(index=False):
        days_ago = (max_date - row.date).days
        records.append(
            {
                "home_team": row.home_team,
                "away_team": row.away_team,
                "home_goals": int(row.home_goals),
                "away_goals": int(row.away_goals),
                "days_ago": days_ago,
            }
        )
    return records


def _team_match_counts(prior: pd.DataFrame) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in prior.itertuples(index=False):
        counts[row.home_team] = counts.get(row.home_team, 0) + 1
        counts[row.away_team] = counts.get(row.away_team, 0) + 1
    return counts


def run_backtest_from_predictions(
    predictions: pd.DataFrame,
    edge_threshold: float = 0.05,
    kelly_fraction: float = 0.25,
    max_stake_fraction: float = 0.05,
    initial_bankroll: float = 1000.0,
    execution_vig: float = 0.05,
) -> BacktestResult:
    """Simulate betting P&L from pre-computed out-of-sample predictions."""
    df = predictions.sort_values("date").reset_index(drop=True)
    if df.empty:
        return BacktestResult(bets=pd.DataFrame(), daily_pnl=pd.DataFrame(), summary={})

    bankroll = initial_bankroll
    bet_rows = []
    pnl_rows = []

    for current_date in sorted(df["date"].unique()):
        day = df[df["date"] == current_date]
        flagged = flag_value_bets(
            day,
            edge_threshold=edge_threshold,
            bankroll=bankroll,
            kelly_fraction=kelly_fraction,
            max_stake_fraction=max_stake_fraction,
        )
        day_pnl = 0.0
        for bet in flagged.itertuples(index=False):
            result = day.loc[
                (day["home_team"] == bet.home_team) & (day["away_team"] == bet.away_team),
                "result",
            ].iloc[0]
            pnl = settle_bet(
                bet_outcome=bet.bet_outcome,
                result=result,
                stake=bet.suggested_stake,
                decimal_odds=bet.decimal_odds,
                execution_vig=execution_vig,
            )
            day_pnl += pnl
            bankroll += pnl
            bet_rows.append({**bet._asdict(), "pnl": pnl, "bankroll_after": bankroll})

        pnl_rows.append({"date": current_date, "daily_pnl": day_pnl, "bankroll": bankroll})

    bets_df = pd.DataFrame(bet_rows)
    pnl_df = pd.DataFrame(pnl_rows)
    summary = _summarize_backtest(bets_df, pnl_df, initial_bankroll, execution_vig)
    return BacktestResult(bets=bets_df, daily_pnl=pnl_df, summary=summary)


def run_walk_forward_backtest(
    matches: pd.DataFrame,
    edge_threshold: float = 0.05,
    kelly_fraction: float = 0.25,
    max_stake_fraction: float = 0.05,
    initial_bankroll: float = 1000.0,
    execution_vig: float = 0.05,
    time_decay_xi: float = 0.002,
    max_goals: int = 10,
    min_team_matches: int = 5,
    refit_every_n_days: int = 7,
) -> BacktestResult:
    """
    Walk-forward backtest: fit only on past data, bet on subsequent matches.

    Returns bet log, cumulative P&L curve, and summary statistics.
    """
    df = matches.sort_values("date").reset_index(drop=True)
    df = df.dropna(
        subset=[
            "odds_home",
            "odds_draw",
            "odds_away",
            "market_prob_home",
            "market_prob_draw",
            "market_prob_away",
        ]
    ).copy()

    if df.empty:
        return BacktestResult(bets=pd.DataFrame(), daily_pnl=pd.DataFrame(), summary={})

    bankroll = initial_bankroll
    bet_rows = []
    pnl_rows = []

    last_fit_date: Optional[pd.Timestamp] = None
    cached_params = None

    unique_dates = sorted(df["date"].unique())
    for current_date in unique_dates:
        prior = df[df["date"] < current_date]
        today = df[df["date"] == current_date]

        if len(prior) < min_team_matches * 2:
            continue

        team_counts = _team_match_counts(prior)
        should_refit = (
            cached_params is None
            or last_fit_date is None
            or (current_date - last_fit_date).days >= refit_every_n_days
        )
        if should_refit:
            training = _prepare_training_matches(prior, current_date, time_decay_xi)
            if len(training) < min_team_matches * 2:
                continue
            cached_params = fit_dixon_coles(training, xi=time_decay_xi)
            last_fit_date = current_date

        assert cached_params is not None
        predictions = []
        for row in today.itertuples(index=False):
            if (
                team_counts.get(row.home_team, 0) < min_team_matches
                or team_counts.get(row.away_team, 0) < min_team_matches
            ):
                continue
            p_home, p_draw, p_away = predict_match(
                row.home_team,
                row.away_team,
                cached_params,
                max_goals=max_goals,
            )
            predictions.append(
                {
                    "date": row.date,
                    "home_team": row.home_team,
                    "away_team": row.away_team,
                    "result": row.result,
                    "odds_home": row.odds_home,
                    "odds_draw": row.odds_draw,
                    "odds_away": row.odds_away,
                    "market_prob_home": row.market_prob_home,
                    "market_prob_draw": row.market_prob_draw,
                    "market_prob_away": row.market_prob_away,
                    "model_prob_home": p_home,
                    "model_prob_draw": p_draw,
                    "model_prob_away": p_away,
                }
            )

        if not predictions:
            continue

        pred_df = pd.DataFrame(predictions)
        flagged = flag_value_bets(
            pred_df,
            edge_threshold=edge_threshold,
            bankroll=bankroll,
            kelly_fraction=kelly_fraction,
            max_stake_fraction=max_stake_fraction,
        )

        day_pnl = 0.0
        for bet in flagged.itertuples(index=False):
            pnl = settle_bet(
                bet_outcome=bet.bet_outcome,
                result=pred_df.loc[
                    (pred_df["home_team"] == bet.home_team)
                    & (pred_df["away_team"] == bet.away_team),
                    "result",
                ].iloc[0],
                stake=bet.suggested_stake,
                decimal_odds=bet.decimal_odds,
                execution_vig=execution_vig,
            )
            day_pnl += pnl
            bankroll += pnl
            bet_rows.append({**bet._asdict(), "pnl": pnl, "bankroll_after": bankroll})

        pnl_rows.append({"date": current_date, "daily_pnl": day_pnl, "bankroll": bankroll})

    bets_df = pd.DataFrame(bet_rows)
    pnl_df = pd.DataFrame(pnl_rows)

    summary = _summarize_backtest(bets_df, pnl_df, initial_bankroll, execution_vig)
    return BacktestResult(bets=bets_df, daily_pnl=pnl_df, summary=summary)


def _summarize_backtest(
    bets: pd.DataFrame,
    pnl: pd.DataFrame,
    initial_bankroll: float,
    execution_vig: float,
) -> dict:
    if bets.empty or pnl.empty:
        return {
            "n_bets": 0,
            "total_pnl": 0.0,
            "hit_rate": float("nan"),
            "max_drawdown": 0.0,
            "sharpe_like": float("nan"),
            "final_bankroll": initial_bankroll,
            "execution_vig": execution_vig,
        }

    wins = (bets["pnl"] > 0).sum()
    hit_rate = float(wins / len(bets))
    total_pnl = float(bets["pnl"].sum())

    bankroll_series = pnl["bankroll"].to_numpy(dtype=float)
    peak = np.maximum.accumulate(bankroll_series)
    drawdown = (peak - bankroll_series) / peak
    max_drawdown = float(drawdown.max()) if len(drawdown) else 0.0

    daily_returns = pnl["daily_pnl"].to_numpy(dtype=float)
    std = daily_returns.std(ddof=1) if len(daily_returns) > 1 else float("nan")
    mean = daily_returns.mean()
    sharpe_like = float(mean / std * np.sqrt(252)) if std and std > 0 else float("nan")

    return {
        "n_bets": int(len(bets)),
        "total_pnl": total_pnl,
        "hit_rate": hit_rate,
        "max_drawdown": max_drawdown,
        "sharpe_like": sharpe_like,
        "final_bankroll": float(bankroll_series[-1]),
        "execution_vig": execution_vig,
    }


def generate_model_predictions_walk_forward(
    matches: pd.DataFrame,
    time_decay_xi: float = 0.002,
    max_goals: int = 10,
    min_team_matches: int = 5,
    refit_every_n_days: int = 7,
    progress: bool = False,
) -> pd.DataFrame:
    """Produce out-of-sample model probabilities for every match with market odds."""
    df = matches.sort_values("date").reset_index(drop=True)
    rows = []
    last_fit_date = None
    cached_params = None

    unique_dates = sorted(df["date"].unique())
    for idx, current_date in enumerate(unique_dates):
        if progress and idx % 10 == 0:
            print(f"  walk-forward progress: {idx + 1}/{len(unique_dates)} dates", flush=True)
        prior = df[df["date"] < current_date]
        today = df[df["date"] == current_date]
        if len(prior) < min_team_matches * 2:
            continue

        team_counts = _team_match_counts(prior)
        should_refit = (
            cached_params is None
            or last_fit_date is None
            or (current_date - last_fit_date).days >= refit_every_n_days
        )
        if should_refit:
            training = _prepare_training_matches(prior, current_date, time_decay_xi)
            if len(training) < min_team_matches * 2:
                continue
            cached_params = fit_dixon_coles(training, xi=time_decay_xi)
            last_fit_date = current_date

        assert cached_params is not None
        for row in today.itertuples(index=False):
            if (
                team_counts.get(row.home_team, 0) < min_team_matches
                or team_counts.get(row.away_team, 0) < min_team_matches
            ):
                continue
            p_home, p_draw, p_away = predict_match(
                row.home_team,
                row.away_team,
                cached_params,
                max_goals=max_goals,
            )
            record = row._asdict() if hasattr(row, "_asdict") else dict(row._mapping)
            record.update(
                {
                    "model_prob_home": p_home,
                    "model_prob_draw": p_draw,
                    "model_prob_away": p_away,
                }
            )
            rows.append(record)

    return pd.DataFrame(rows)
