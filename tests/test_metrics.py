"""Tests for Brier score and log-loss."""

import numpy as np
import pytest

from models.metrics import brier_score, log_loss_binary, multiclass_brier_score, multiclass_log_loss


def test_brier_score_perfect():
    p = np.array([1.0, 0.0, 1.0])
    o = np.array([1.0, 0.0, 1.0])
    assert brier_score(p, o) == pytest.approx(0.0)


def test_brier_score_known():
    p = np.array([0.8, 0.2])
    o = np.array([1.0, 0.0])
    assert brier_score(p, o) == pytest.approx(0.04)


def test_multiclass_brier():
    probs = np.array([[0.7, 0.2, 0.1], [0.3, 0.4, 0.3]])
    labels = np.array([0, 1])
    score = multiclass_brier_score(probs, labels)
    expected = np.mean([(0.7 - 1) ** 2 + 0.2**2 + 0.1**2, 0.3**2 + (0.4 - 1) ** 2 + 0.3**2])
    assert score == pytest.approx(expected)


def test_log_loss_binary():
    p = np.array([0.9, 0.1])
    o = np.array([1.0, 0.0])
    loss = log_loss_binary(p, o)
    expected = -np.mean([np.log(0.9), np.log(0.9)])
    assert loss == pytest.approx(expected)


def test_multiclass_log_loss():
    probs = np.array([[0.8, 0.1, 0.1], [0.2, 0.5, 0.3]])
    labels = np.array([0, 1])
    loss = multiclass_log_loss(probs, labels)
    expected = -np.mean([np.log(0.8), np.log(0.5)])
    assert loss == pytest.approx(expected)
