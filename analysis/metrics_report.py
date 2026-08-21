"""Compare model and market scoring metrics."""

from __future__ import annotations

import pandas as pd

from models.metrics import multiclass_brier_score, multiclass_log_loss


def compare_model_market_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Brier score and log-loss for model vs market on rows with full probs.

    df must contain model_prob_{home,draw,away}, market_prob_{home,draw,away}, result.
    """
    required = [
        "model_prob_home",
        "model_prob_draw",
        "model_prob_away",
        "market_prob_home",
        "market_prob_draw",
        "market_prob_away",
        "result",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    valid = df.dropna(subset=required).copy()
    if valid.empty:
        return pd.DataFrame(
            {
                "source": ["model", "market"],
                "brier_score": [float("nan"), float("nan")],
                "log_loss": [float("nan"), float("nan")],
                "n_matches": [0, 0],
            }
        )

    class_map = {"H": 0, "D": 1, "A": 2}
    labels = valid["result"].map(class_map).to_numpy(dtype=int)

    model_probs = valid[
        ["model_prob_home", "model_prob_draw", "model_prob_away"]
    ].to_numpy(dtype=float)
    market_probs = valid[
        ["market_prob_home", "market_prob_draw", "market_prob_away"]
    ].to_numpy(dtype=float)

    rows = [
        {
            "source": "model",
            "brier_score": multiclass_brier_score(model_probs, labels),
            "log_loss": multiclass_log_loss(model_probs, labels),
            "n_matches": len(valid),
        },
        {
            "source": "market",
            "brier_score": multiclass_brier_score(market_probs, labels),
            "log_loss": multiclass_log_loss(market_probs, labels),
            "n_matches": len(valid),
        },
    ]
    return pd.DataFrame(rows)
