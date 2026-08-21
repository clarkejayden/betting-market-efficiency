"""Calibration plots and probability bucket analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def calibration_buckets(
    predicted: np.ndarray,
    outcomes: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """
    Bin predicted probabilities and compute observed frequency per bin.

    predicted: probability of the event occurring
    outcomes: binary 1 if event occurred, 0 otherwise (same length)
    """
    predicted = np.asarray(predicted, dtype=float)
    outcomes = np.asarray(outcomes, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bucket_idx = np.digitize(predicted, bins) - 1
    bucket_idx = np.clip(bucket_idx, 0, n_bins - 1)

    rows = []
    for i in range(n_bins):
        mask = bucket_idx == i
        count = int(mask.sum())
        if count == 0:
            rows.append(
                {
                    "bin": i,
                    "bin_start": bins[i],
                    "bin_end": bins[i + 1],
                    "count": 0,
                    "mean_predicted": np.nan,
                    "observed_frequency": np.nan,
                }
            )
            continue
        rows.append(
            {
                "bin": i,
                "bin_start": bins[i],
                "bin_end": bins[i + 1],
                "count": count,
                "mean_predicted": float(predicted[mask].mean()),
                "observed_frequency": float(outcomes[mask].mean()),
            }
        )
    return pd.DataFrame(rows)


def plot_calibration_comparison(
    model_probs: np.ndarray,
    market_probs: np.ndarray,
    realized_binary: np.ndarray,
    output_path: Path,
    title: str = "Calibration: Model vs Market",
    n_bins: int = 10,
) -> Path:
    """Save calibration plot comparing model and market against realized outcomes."""
    model_buckets = calibration_buckets(model_probs, realized_binary, n_bins=n_bins)
    market_buckets = calibration_buckets(market_probs, realized_binary, n_bins=n_bins)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration", linewidth=1)

    valid_model = model_buckets["count"] > 0
    valid_market = market_buckets["count"] > 0

    ax.plot(
        model_buckets.loc[valid_model, "mean_predicted"],
        model_buckets.loc[valid_model, "observed_frequency"],
        "o-",
        label="Model",
    )
    ax.plot(
        market_buckets.loc[valid_market, "mean_predicted"],
        market_buckets.loc[valid_market, "observed_frequency"],
        "s-",
        label="Market (de-vigged)",
    )

    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def build_outcome_probability_frame(
    df: pd.DataFrame,
    prob_cols: tuple[str, str, str],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Expand 1X2 predictions into binary calibration rows.

    Each match contributes three rows (home/draw/away). For each row,
    predicted is P(outcome) and realized is 1 if that outcome occurred else 0.
    """
    class_map = {"H": 0, "D": 1, "A": 2}
    probs = df[list(prob_cols)].to_numpy(dtype=float)
    class_idx = df["result"].map(class_map).to_numpy(dtype=int)

    n_matches = len(df)
    predicted = probs.reshape(n_matches * 3)
    realized = np.zeros(n_matches * 3, dtype=float)
    for outcome_idx in range(3):
        realized[outcome_idx::3] = (class_idx == outcome_idx).astype(float)

    return predicted, realized
