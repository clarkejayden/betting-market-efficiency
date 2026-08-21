"""Fetch current odds from The Odds API."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import requests

ODDS_API_BASE = "https://api.the-odds-api.com/v4"


def get_api_key() -> str:
    key = os.environ.get("ODDS_API_KEY", "").strip()
    if not key:
        raise EnvironmentError(
            "ODDS_API_KEY environment variable is not set. "
            "Sign up at https://the-odds-api.com and export your key."
        )
    return key


def fetch_current_odds(
    sport_key: str,
    regions: str = "uk,eu",
    markets: str = "h2h",
    odds_format: str = "decimal",
    timeout: int = 30,
) -> pd.DataFrame:
    """
    Fetch head-to-head odds for upcoming fixtures.

    Returns one row per (event, bookmaker) with decimal odds for home/draw/away.
    """
    api_key = get_api_key()
    url = f"{ODDS_API_BASE}/sports/{sport_key}/odds"
    params = {
        "apiKey": api_key,
        "regions": regions,
        "markets": markets,
        "oddsFormat": odds_format,
    }
    response = requests.get(url, params=params, timeout=timeout)
    response.raise_for_status()
    events = response.json()

    rows = []
    for event in events:
        commence = event.get("commence_time")
        home_team = event.get("home_team")
        away_team = event.get("away_team")
        for bookmaker in event.get("bookmakers", []):
            bookmaker_name = bookmaker.get("key", bookmaker.get("title", "unknown"))
            for market in bookmaker.get("markets", []):
                if market.get("key") != "h2h":
                    continue
                prices = {o["name"]: o["price"] for o in market.get("outcomes", [])}
                rows.append(
                    {
                        "commence_time": commence,
                        "home_team": home_team,
                        "away_team": away_team,
                        "bookmaker": bookmaker_name,
                        "odds_home": prices.get(home_team),
                        "odds_draw": prices.get("Draw"),
                        "odds_away": prices.get(away_team),
                    }
                )

    return pd.DataFrame(rows)


def save_current_odds(df: pd.DataFrame, processed_dir: Path) -> Path:
    processed_dir.mkdir(parents=True, exist_ok=True)
    path = processed_dir / "current_odds.parquet"
    df.to_parquet(path, index=False)
    return path
