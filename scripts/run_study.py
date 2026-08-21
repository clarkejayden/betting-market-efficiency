#!/usr/bin/env python3
"""Run the betting market efficiency study end-to-end."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.calibration import build_outcome_probability_frame, plot_calibration_comparison
from analysis.metrics_report import compare_model_market_metrics
from backtest.value_bets import flag_value_bets
from backtest.walk_forward import generate_model_predictions_walk_forward, run_walk_forward_backtest
from config_loader import load_config, merge_cli_overrides
from data.football_data import load_historical_matches
from data.odds_api import fetch_current_odds, save_current_odds
from data.storage import add_devigged_probabilities, load_matches, save_matches


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Betting market efficiency study")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config.yaml",
        help="Path to YAML config file",
    )
    parser.add_argument("--start-season", help="Backtest start season (e.g. 2020-21)")
    parser.add_argument("--end-season", help="Backtest end season (e.g. 2024-25)")
    parser.add_argument(
        "--edge-threshold",
        type=float,
        help="Minimum model-minus-market edge to flag bets",
    )
    parser.add_argument(
        "--kelly-fraction",
        type=float,
        help="Fractional Kelly multiplier",
    )
    parser.add_argument(
        "--execution-vig",
        type=float,
        help="Additional vig applied in backtest P&L",
    )
    parser.add_argument(
        "--skip-live-odds",
        action="store_true",
        help="Skip The Odds API fetch (useful without API key)",
    )
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Re-download historical data even if cached",
    )
    return parser.parse_args()


def _apply_cli(args: argparse.Namespace) -> dict:
    return {
        "dates.start_season": args.start_season,
        "dates.end_season": args.end_season,
        "value_bets.edge_threshold": args.edge_threshold,
        "value_bets.kelly_fraction": args.kelly_fraction,
        "odds.execution_vig": args.execution_vig,
    }


def _ensure_historical_data(cfg: dict, refresh: bool) -> pd.DataFrame:
    processed_dir = ROOT / cfg["data"]["processed_dir"]
    raw_dir = ROOT / cfg["data"]["raw_dir"]
    storage = cfg["data"]["storage"]

    cache_path = processed_dir / "historical_matches.parquet"
    if cache_path.exists() and not refresh:
        matches = load_matches(processed_dir, storage=storage)
    else:
        if refresh and cache_path.exists():
            cache_path.unlink()
        matches = load_historical_matches(
            start_season=cfg["dates"]["start_season"],
            end_season=cfg["dates"]["end_season"],
            division_code=cfg["league"]["football_data_code"],
            raw_dir=raw_dir,
            bookmaker_prefix=cfg["odds"]["bookmaker_prefix"],
            force_download=refresh,
        )
        save_matches(matches, processed_dir, storage=storage)

    matches = add_devigged_probabilities(matches)
    save_matches(matches, processed_dir, storage=storage)
    return matches


def _plot_pnl_curve(pnl_df: pd.DataFrame, output_path: Path) -> None:
    if pnl_df.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(pnl_df["date"], pnl_df["bankroll"], label="Bankroll")
    ax.set_xlabel("Date")
    ax.set_ylabel("Bankroll")
    ax.set_title("Walk-forward backtest cumulative P&L")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    cfg = merge_cli_overrides(cfg, _apply_cli(args))

    output_dir = ROOT / cfg["output"]["dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading historical match data...", flush=True)
    matches = _ensure_historical_data(cfg, refresh=args.refresh_data)
    print(f"  {len(matches)} matches loaded")

    print("Running walk-forward model predictions...", flush=True)
    oos = generate_model_predictions_walk_forward(
        matches,
        time_decay_xi=cfg["model"]["time_decay_xi"],
        max_goals=cfg["model"]["max_goals"],
        min_team_matches=cfg["model"]["min_team_matches"],
        refit_every_n_days=cfg["backtest"]["refit_every_n_days"],
        progress=True,
    )
    oos.to_parquet(output_dir / "oos_predictions.parquet", index=False)
    print(f"  {len(oos)} out-of-sample predictions")

    print("Computing calibration metrics...")
    metrics_df = compare_model_market_metrics(oos)
    metrics_df.to_csv(output_dir / "brier_logloss_comparison.csv", index=False)
    print(metrics_df.to_string(index=False))

    model_probs, realized = build_outcome_probability_frame(
        oos,
        ("model_prob_home", "model_prob_draw", "model_prob_away"),
    )
    market_probs, _ = build_outcome_probability_frame(
        oos,
        ("market_prob_home", "market_prob_draw", "market_prob_away"),
    )
    plot_calibration_comparison(
        model_probs=model_probs,
        market_probs=market_probs,
        realized_binary=realized,
        output_path=output_dir / "calibration_plot.png",
        title=f"Calibration — {cfg['league']['name']}",
    )
    print(f"  Saved calibration plot to {output_dir / 'calibration_plot.png'}")

    print("Running backtest from out-of-sample predictions...", flush=True)
    from backtest.walk_forward import run_backtest_from_predictions

    backtest = run_backtest_from_predictions(
        oos,
        edge_threshold=cfg["value_bets"]["edge_threshold"],
        kelly_fraction=cfg["value_bets"]["kelly_fraction"],
        max_stake_fraction=cfg["value_bets"]["max_stake_fraction"],
        initial_bankroll=cfg["backtest"]["initial_bankroll"],
        execution_vig=cfg["odds"]["execution_vig"],
    )
    backtest.bets.to_csv(output_dir / "backtest_bets.csv", index=False)
    backtest.daily_pnl.to_csv(output_dir / "backtest_daily_pnl.csv", index=False)
    _plot_pnl_curve(backtest.daily_pnl, output_dir / "backtest_pnl_curve.png")

    with (output_dir / "backtest_summary.json").open("w", encoding="utf-8") as f:
        json.dump(backtest.summary, f, indent=2)

    print("\nBacktest summary:")
    for key, value in backtest.summary.items():
        print(f"  {key}: {value}")
    print(f"  Reports saved to {output_dir}")

    if not args.skip_live_odds:
        print("\nFetching current odds from The Odds API...")
        try:
            current_odds = fetch_current_odds(cfg["league"]["odds_api_sport"])
            processed_dir = ROOT / cfg["data"]["processed_dir"]
            save_current_odds(current_odds, processed_dir)

            if not current_odds.empty:
                # Use average de-vigged odds per fixture
                agg = (
                    current_odds.groupby(["commence_time", "home_team", "away_team"], as_index=False)
                    .agg(
                        odds_home=("odds_home", "mean"),
                        odds_draw=("odds_draw", "mean"),
                        odds_away=("odds_away", "mean"),
                    )
                )
                agg = add_devigged_probabilities(agg)

                # Fit model on full historical sample for upcoming fixtures
                from models.dixon_coles import fit_dixon_coles, predict_match

                training = []
                max_date = matches["date"].max()
                for row in matches.itertuples(index=False):
                    training.append(
                        {
                            "home_team": row.home_team,
                            "away_team": row.away_team,
                            "home_goals": int(row.home_goals),
                            "away_goals": int(row.away_goals),
                            "days_ago": (max_date - row.date).days,
                        }
                    )
                params = fit_dixon_coles(training, xi=cfg["model"]["time_decay_xi"])
                model_rows = []
                for row in agg.itertuples(index=False):
                    p_home, p_draw, p_away = predict_match(
                        row.home_team,
                        row.away_team,
                        params,
                        max_goals=cfg["model"]["max_goals"],
                    )
                    model_rows.append(
                        {
                            "commence_time": row.commence_time,
                            "home_team": row.home_team,
                            "away_team": row.away_team,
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
                upcoming = pd.DataFrame(model_rows)
                value_bets = flag_value_bets(
                    upcoming,
                    edge_threshold=cfg["value_bets"]["edge_threshold"],
                    bankroll=cfg["backtest"]["initial_bankroll"],
                    kelly_fraction=cfg["value_bets"]["kelly_fraction"],
                    max_stake_fraction=cfg["value_bets"]["max_stake_fraction"],
                )
                value_bets.to_csv(output_dir / "current_value_bets.csv", index=False)
                print(value_bets.to_string(index=False) if not value_bets.empty else "  No value bets flagged")
            else:
                print("  No upcoming fixtures returned by API")
        except EnvironmentError as exc:
            print(f"  Skipping live odds: {exc}")
    else:
        print("\nSkipped live odds fetch (--skip-live-odds)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
