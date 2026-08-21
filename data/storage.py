"""Local persistence for match and odds data."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd


def save_matches(df: pd.DataFrame, processed_dir: Path, storage: str = "parquet") -> Path:
    processed_dir.mkdir(parents=True, exist_ok=True)
    if storage == "parquet":
        path = processed_dir / "historical_matches.parquet"
        df.to_parquet(path, index=False)
        return path

    if storage == "sqlite":
        db_path = processed_dir / "betting_study.db"
        with sqlite3.connect(db_path) as conn:
            df.to_sql("historical_matches", conn, if_exists="replace", index=False)
        return db_path

    raise ValueError(f"Unknown storage backend: {storage!r}")


def load_matches(processed_dir: Path, storage: str = "parquet") -> pd.DataFrame:
    if storage == "parquet":
        path = processed_dir / "historical_matches.parquet"
        if not path.exists():
            raise FileNotFoundError(f"No cached matches at {path}")
        return pd.read_parquet(path)

    if storage == "sqlite":
        db_path = processed_dir / "betting_study.db"
        if not db_path.exists():
            raise FileNotFoundError(f"No SQLite database at {db_path}")
        with sqlite3.connect(db_path) as conn:
            return pd.read_sql("SELECT * FROM historical_matches", conn)

    raise ValueError(f"Unknown storage backend: {storage!r}")


def add_devigged_probabilities(df: pd.DataFrame) -> pd.DataFrame:
    """Add de-vigged market probabilities from decimal odds columns."""
    from models.devig import devig_probabilities

    out = df.copy()
    probs_home = []
    probs_draw = []
    probs_away = []

    for _, row in out.iterrows():
        odds = [row["odds_home"], row["odds_draw"], row["odds_away"]]
        if any(pd.isna(o) or o <= 1.0 for o in odds):
            probs_home.append(pd.NA)
            probs_draw.append(pd.NA)
            probs_away.append(pd.NA)
            continue
        p_home, p_draw, p_away = devig_probabilities(odds)
        probs_home.append(p_home)
        probs_draw.append(p_draw)
        probs_away.append(p_away)

    out["market_prob_home"] = probs_home
    out["market_prob_draw"] = probs_draw
    out["market_prob_away"] = probs_away
    return out
