"""Tests for Dixon-Coles model components."""

import numpy as np
import pytest

from models.dixon_coles import (
    DixonColesParams,
    dixon_coles_log_likelihood,
    fit_dixon_coles,
    outcome_probabilities,
    score_matrix,
    tau,
)


def test_tau_low_scores():
    lam, mu, rho = 1.4, 1.1, -0.1
    assert tau(0, 0, lam, mu, rho) == pytest.approx(1.0 - lam * mu * rho)
    assert tau(0, 1, lam, mu, rho) == pytest.approx(1.0 + lam * rho)
    assert tau(1, 0, lam, mu, rho) == pytest.approx(1.0 + mu * rho)
    assert tau(1, 1, lam, mu, rho) == pytest.approx(1.0 - rho)
    assert tau(2, 0, lam, mu, rho) == pytest.approx(1.0)


def test_score_matrix_sums_to_one():
    matrix = score_matrix(lambda_home=1.3, mu_away=1.1, rho=-0.05, max_goals=10)
    assert matrix.sum() == pytest.approx(1.0, rel=1e-3)


def test_outcome_probabilities_sum_to_one():
    home, draw, away = outcome_probabilities(1.3, 1.1, -0.05, max_goals=10)
    assert home + draw + away == pytest.approx(1.0, rel=1e-3)
    assert all(p > 0 for p in (home, draw, away))


def test_fit_increases_likelihood_on_synthetic_data():
    np.random.seed(42)
    teams = ["A", "B", "C", "D"]
    matches = []
    for i in range(200):
        home, away = teams[i % 4], teams[(i + 1) % 4]
        hg = np.random.poisson(1.5)
        ag = np.random.poisson(1.2)
        matches.append(
            {
                "home_team": home,
                "away_team": away,
                "home_goals": int(hg),
                "away_goals": int(ag),
                "days_ago": i,
            }
        )

    params = fit_dixon_coles(matches, xi=0.0)
    ll = dixon_coles_log_likelihood(matches, params, xi=0.0)

    naive = DixonColesParams(
        attack={t: 0.0 for t in teams},
        defense={t: 0.0 for t in teams},
        home_advantage=0.0,
        rho=0.0,
        teams=teams,
    )
    ll_naive = dixon_coles_log_likelihood(matches, naive, xi=0.0)
    assert ll > ll_naive
