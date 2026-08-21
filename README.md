# Betting Market Efficiency Study

A research project that compares bookmaker-implied probabilities against a Dixon-Coles Poisson goal-scoring model to test whether sports betting markets are efficiently priced.

**Disclaimer:** This project is for research and educational purposes only. It is **not financial advice**. Sports betting involves real monetary risk and may be illegal in your jurisdiction.

See [docs/preliminary_results.md](docs/preliminary_results.md) for initial EPL backtest findings.

## What it does

1. Downloads historical match results and closing odds from [football-data.co.uk](https://www.football-data.co.uk)
2. Optionally fetches live odds from [The Odds API](https://the-odds-api.com)
3. De-vigs market odds to fair implied probabilities
4. Fits a Dixon-Coles model via maximum likelihood on a walk-forward basis
5. Compares model vs. market calibration (Brier score, log-loss, calibration plot)
6. Flags "value bets" where model probability exceeds market probability by a configurable threshold
7. Backtests a fractional Kelly strategy net of realistic execution costs

## Project structure

```
betting-market-efficiency/
├── config.yaml           # League, dates, thresholds, Kelly settings
├── docs/                 # Research notes and findings
├── data/                 # Data ingestion and storage
├── models/               # De-vig, Dixon-Coles, Kelly, metrics
├── analysis/             # Calibration plots and scoring reports
├── backtest/             # Walk-forward backtest and value bet detection
├── scripts/run_study.py  # End-to-end runner
├── tests/                # Unit tests for core math
└── outputs/              # Generated reports (created on first run)
```

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Copy the example env file and add your Odds API key (optional, for live odds):

```bash
cp .env.example .env
export ODDS_API_KEY=your_key_here   # or: set -a && source .env && set +a
```

## Configuration

All defaults live in `config.yaml`:

| Setting | Description |
|---------|-------------|
| `league.football_data_code` | Division code on football-data.co.uk (`E0` = Premier League) |
| `dates.start_season` / `end_season` | Backtest window, e.g. `2020-21` to `2024-25` |
| `value_bets.edge_threshold` | Min edge to flag a bet (default 0.05 = 5 pp) |
| `value_bets.kelly_fraction` | Fractional Kelly multiplier (default 0.25) |
| `odds.execution_vig` | Extra vig applied in backtest P&L (default 0.05) |

Override via CLI:

```bash
python scripts/run_study.py --edge-threshold 0.07 --kelly-fraction 0.2
```

## Running the study

Full pipeline (historical backtest + live value bets if API key is set):

```bash
python scripts/run_study.py
```

Historical analysis only (no API key needed):

```bash
python scripts/run_study.py --skip-live-odds
```

Re-download raw CSVs:

```bash
python scripts/run_study.py --skip-live-odds --refresh-data
```

## Outputs

After a run, check the `outputs/` directory:

| File | Description |
|------|-------------|
| `calibration_plot.png` | Model vs. market calibration against realized outcomes |
| `brier_logloss_comparison.csv` | Brier score and log-loss for model vs. market |
| `backtest_summary.json` | Hit rate, P&L, Sharpe-like ratio, max drawdown |
| `backtest_pnl_curve.png` | Cumulative bankroll over the backtest |
| `backtest_bets.csv` | Individual flagged bets and P&L |
| `current_value_bets.csv` | Live flagged bets (when API key is available) |

## Core formulae

**De-vigging:** `p_i = (1/odds_i) / Σ(1/odds_j)`

**Kelly criterion:** `f* = (b·p − q) / b` where `b = decimal_odds − 1`

**Dixon-Coles:** Independent Poisson goals with a low-score correction factor τ(x, y, λ, μ, ρ) for 0–0, 1–0, 0–1, and 1–1.

**Brier score:** `(1/N) Σ(p_i − o_i)²` — lower is better.

## Tests

```bash
pytest
```

Tests cover de-vigging, Kelly sizing, Dixon-Coles score matrices, and scoring metrics against known reference values.

## Data sources

- **Historical:** [football-data.co.uk](https://www.football-data.co.uk) — free CSV downloads
- **Live odds:** [The Odds API](https://the-odds-api.com) — free tier (500 requests/month); key via `ODDS_API_KEY` env var

## Limitations

- The Dixon-Coles model is a simplified baseline; professional syndicates use far richer models.
- Closing odds from a single bookmaker (default Bet365 prefix `B365`) may not represent the full market.
- Walk-forward backtests still face look-ahead bias risks in team name consistency and promotion/relegation.
- Any apparent edge should be treated skeptically until validated out-of-sample and net of realistic costs.
