"""Calibration and scoring metrics."""

from __future__ import annotations

import numpy as np


def brier_score(predicted: np.ndarray, outcome: np.ndarray) -> float:
    """Binary Brier score for vectors of equal length."""
    p = np.asarray(predicted, dtype=float)
    o = np.asarray(outcome, dtype=float)
    if p.shape != o.shape:
        raise ValueError("predicted and outcome must have the same shape")
    return float(np.mean((p - o) ** 2))


def log_loss_binary(predicted: np.ndarray, outcome: np.ndarray, eps: float = 1e-15) -> float:
    """Binary log-loss with clipping to avoid log(0)."""
    p = np.clip(np.asarray(predicted, dtype=float), eps, 1.0 - eps)
    o = np.asarray(outcome, dtype=float)
    if p.shape != o.shape:
        raise ValueError("predicted and outcome must have the same shape")
    return float(-np.mean(o * np.log(p) + (1.0 - o) * np.log(1.0 - p)))


def multiclass_brier_score(probs: np.ndarray, class_index: np.ndarray) -> float:
    """
    Multiclass Brier score.

    probs: (N, K) predicted probabilities
    class_index: (N,) integer class labels 0..K-1
    """
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(class_index, dtype=int)
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(labels)), labels] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def multiclass_log_loss(probs: np.ndarray, class_index: np.ndarray, eps: float = 1e-15) -> float:
    """Multiclass log-loss."""
    probs = np.clip(np.asarray(probs, dtype=float), eps, 1.0 - eps)
    labels = np.asarray(class_index, dtype=int)
    selected = probs[np.arange(len(labels)), labels]
    return float(-np.mean(np.log(selected)))
