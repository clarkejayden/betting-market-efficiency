"""Fetch historical match results and closing odds from football-data.co.uk."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

BASE_URL = "https://www.football-data.co.uk/mmz4281"

# Map config season strings like "2020-21" to football-data filename suffix
SEASON_PATTERN = re.compile(r"^(\d{4})-(\d{2})$")


def season_to_filename_candidates(season: str, division_code: str) -> list[str]:
    """
    Return candidate football-data.co.uk paths for a season.

    The site uses `{end_year}/{code}.csv` for older seasons and
    `{start_yy}{end_yy}/{code}.csv` (e.g. 2122) for newer ones.
    """
    match = SEASON_PATTERN.match(season)
    if not match:
        raise ValueError(f"Invalid season format: {season!r}. Expected e.g. '2020-21'")
    start_year = int(match.group(1))
    end_year = start_year + 1
    short_end = match.group(2)
    expected_short = str(end_year)[-2:]
    if short_end != expected_short:
        raise ValueError(f"Season {season!r} has inconsistent years")

    start_yy = str(start_year)[-2:]
    end_yy = short_end
    return [
        f"{end_year}/{division_code}.csv",
        f"{start_yy}{end_yy}/{division_code}.csv",
    ]


def season_to_filename(season: str, division_code: str) -> str:
    """Primary filename candidate (kept for backwards compatibility)."""
    return season_to_filename_candidates(season, division_code)[0]


def _is_valid_match_csv(content: bytes) -> bool:
    """Reject HTML/error responses masquerading as CSV downloads."""
    head = content[:500].decode("latin-1", errors="ignore")
    if head.lstrip().startswith("<!DOCTYPE") or head.lstrip().startswith("<html"):
        return False
    required = {"HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "Date"}
    header = head.splitlines()[0] if head else ""
    columns = {col.strip() for col in header.split(",")}
    return required.issubset(columns)


def download_season_csv(
    season: str,
    division_code: str,
    raw_dir: Path,
    timeout: int = 30,
    force: bool = False,
) -> Path:
    """Download a single season CSV to raw_dir and return local path."""
    candidates = season_to_filename_candidates(season, division_code)
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Stable cache filename regardless of which URL variant succeeded
    local_path = raw_dir / f"{season.replace('-', '')}_{division_code}.csv"
    if local_path.exists() and not force:
        if _is_valid_match_csv(local_path.read_bytes()):
            return local_path
        local_path.unlink()

    last_error: Optional[Exception] = None
    for rel_path in candidates:
        url = f"{BASE_URL}/{rel_path}"
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            if not _is_valid_match_csv(response.content):
                continue
            local_path.write_bytes(response.content)
            return local_path
        except Exception as exc:
            last_error = exc

    msg = f"Could not download valid CSV for season {season!r} ({division_code})"
    if last_error:
        raise ValueError(msg) from last_error
    raise ValueError(msg)


def list_seasons(start_season: str, end_season: str) -> list[str]:
    """Generate inclusive list of seasons from start to end."""
    start_match = SEASON_PATTERN.match(start_season)
    end_match = SEASON_PATTERN.match(end_season)
    if not start_match or not end_match:
        raise ValueError("Seasons must look like '2020-21'")

    start_year = int(start_match.group(1))
    end_year = int(end_match.group(1))
    if start_year > end_year:
        raise ValueError("start_season must be <= end_season")

    seasons = []
    for year in range(start_year, end_year + 1):
        short = str(year + 1)[-2:]
        seasons.append(f"{year}-{short}")
    return seasons


def _parse_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, dayfirst=True, errors="coerce")


def normalize_match_dataframe(df: pd.DataFrame, bookmaker_prefix: str = "B365") -> pd.DataFrame:
    """Standardize football-data.co.uk columns for downstream analysis."""
    required = {"HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")

    odds_cols = {
        "odds_home": f"{bookmaker_prefix}H",
        "odds_draw": f"{bookmaker_prefix}D",
        "odds_away": f"{bookmaker_prefix}A",
    }
    for std_name, src in odds_cols.items():
        if src not in df.columns:
            df[std_name] = pd.NA
        else:
            df[std_name] = pd.to_numeric(df[src], errors="coerce")

    date_col = "Date" if "Date" in df.columns else None
    if date_col is None:
        raise ValueError("CSV missing Date column")

    out = pd.DataFrame(
        {
            "date": _parse_date(df[date_col]),
            "home_team": df["HomeTeam"].astype(str),
            "away_team": df["AwayTeam"].astype(str),
            "home_goals": pd.to_numeric(df["FTHG"], errors="coerce").astype("Int64"),
            "away_goals": pd.to_numeric(df["FTAG"], errors="coerce").astype("Int64"),
            "result": df["FTR"].astype(str),
            "odds_home": df["odds_home"],
            "odds_draw": df["odds_draw"],
            "odds_away": df["odds_away"],
        }
    )
    out = out.dropna(subset=["date", "home_goals", "away_goals", "result"])
    out["home_goals"] = out["home_goals"].astype(int)
    out["away_goals"] = out["away_goals"].astype(int)
    return out.sort_values("date").reset_index(drop=True)


def load_historical_matches(
    start_season: str,
    end_season: str,
    division_code: str,
    raw_dir: Path,
    bookmaker_prefix: str = "B365",
    force_download: bool = False,
) -> pd.DataFrame:
    """Download and concatenate historical match data for a league."""
    frames = []
    for season in list_seasons(start_season, end_season):
        path = download_season_csv(
            season,
            division_code,
            raw_dir,
            force=force_download,
        )
        df = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip")
        normalized = normalize_match_dataframe(df, bookmaker_prefix=bookmaker_prefix)
        normalized["season"] = season
        frames.append(normalized)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values("date").drop_duplicates(
        subset=["date", "home_team", "away_team"], keep="last"
    )
    return combined.reset_index(drop=True)


def result_to_class_index(result: str) -> int:
    """Map FTR code to class index: 0=home, 1=draw, 2=away."""
    mapping = {"H": 0, "D": 1, "A": 2}
    if result not in mapping:
        raise ValueError(f"Unknown result code: {result!r}")
    return mapping[result]
