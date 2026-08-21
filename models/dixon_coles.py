"""Dixon-Coles Poisson goal-scoring model for football match outcomes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import poisson


@dataclass
class DixonColesParams:
    """Fitted model parameters."""

    attack: dict[str, float] = field(default_factory=dict)
    defense: dict[str, float] = field(default_factory=dict)
    home_advantage: float = 0.0
    rho: float = 0.0
    teams: list[str] = field(default_factory=list)


def tau(x: int, y: int, lambda_home: float, mu_away: float, rho: float) -> float:
    """
    Dixon-Coles correction factor for low-score outcomes.

    Reference: Dixon & Coles (1997), Journal of the Royal Statistical Society C.
    """
    if x > 1 or y > 1:
        return 1.0
    if x == 0 and y == 0:
        return 1.0 - lambda_home * mu_away * rho
    if x == 0 and y == 1:
        return 1.0 + lambda_home * rho
    if x == 1 and y == 0:
        return 1.0 + mu_away * rho
    if x == 1 and y == 1:
        return 1.0 - rho
    return 1.0


def score_matrix(
    lambda_home: float,
    mu_away: float,
    rho: float,
    max_goals: int = 10,
) -> np.ndarray:
    """Return (max_goals+1 x max_goals+1) joint score probability matrix."""
    matrix = np.zeros((max_goals + 1, max_goals + 1), dtype=float)
    for x in range(max_goals + 1):
        for y in range(max_goals + 1):
            matrix[x, y] = (
                tau(x, y, lambda_home, mu_away, rho)
                * poisson.pmf(x, lambda_home)
                * poisson.pmf(y, mu_away)
            )
    return matrix


def outcome_probabilities(
    lambda_home: float,
    mu_away: float,
    rho: float,
    max_goals: int = 10,
) -> tuple[float, float, float]:
    """Return (P(home win), P(draw), P(away win))."""
    matrix = score_matrix(lambda_home, mu_away, rho, max_goals=max_goals)
    home_win = float(np.tril(matrix, k=-1).sum())
    draw = float(np.trace(matrix))
    away_win = float(np.triu(matrix, k=1).sum())
    return home_win, draw, away_win


def _expected_rates(
    home_team: str,
    away_team: str,
    params: DixonColesParams,
) -> tuple[float, float]:
    home_attack = params.attack.get(home_team, 0.0)
    home_defense = params.defense.get(home_team, 0.0)
    away_attack = params.attack.get(away_team, 0.0)
    away_defense = params.defense.get(away_team, 0.0)

    log_lambda = home_attack + away_defense + params.home_advantage
    log_mu = away_attack + home_defense
    return float(np.exp(log_lambda)), float(np.exp(log_mu))


def predict_match(
    home_team: str,
    away_team: str,
    params: DixonColesParams,
    max_goals: int = 10,
) -> tuple[float, float, float]:
    """Predict 1X2 probabilities for a single match."""
    lambda_home, mu_away = _expected_rates(home_team, away_team, params)
    return outcome_probabilities(lambda_home, mu_away, params.rho, max_goals=max_goals)


def _match_log_likelihood(
    home_goals: int,
    away_goals: int,
    lambda_home: float,
    mu_away: float,
    rho: float,
) -> float:
    t = tau(home_goals, away_goals, lambda_home, mu_away, rho)
    if t <= 0:
        return -np.inf
    return (
        np.log(t)
        + poisson.logpmf(home_goals, lambda_home)
        + poisson.logpmf(away_goals, mu_away)
    )


def _time_weight(days_ago: float, xi: float) -> float:
    if xi <= 0:
        return 1.0
    return float(np.exp(-xi * days_ago))


def fit_dixon_coles(
    matches: list[dict],
    xi: float = 0.0,
    reference_team: Optional[str] = None,
) -> DixonColesParams:
    """
    Fit Dixon-Coles parameters via maximum likelihood.

    Each match dict must contain:
      home_team, away_team, home_goals, away_goals, days_ago (optional)
    """
    if not matches:
        raise ValueError("Cannot fit Dixon-Coles model with zero matches")

    teams = sorted({m["home_team"] for m in matches} | {m["away_team"] for m in matches})
    if reference_team is None:
        reference_team = teams[0]
    fit_indices = [i for i, team in enumerate(teams) if team != reference_team]
    n_fit = len(fit_indices)

    home_idx = np.fromiter(
        (teams.index(m["home_team"]) for m in matches), dtype=np.int32, count=len(matches)
    )
    away_idx = np.fromiter(
        (teams.index(m["away_team"]) for m in matches), dtype=np.int32, count=len(matches)
    )
    home_goals = np.fromiter(
        (int(m["home_goals"]) for m in matches), dtype=np.int32, count=len(matches)
    )
    away_goals = np.fromiter(
        (int(m["away_goals"]) for m in matches), dtype=np.int32, count=len(matches)
    )
    weights = np.fromiter(
        (_time_weight(float(m.get("days_ago", 0.0)), xi) for m in matches),
        dtype=float,
        count=len(matches),
    )

    fit_index_array = np.array(fit_indices, dtype=np.int32)

    def unpack(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        attack = np.zeros(len(teams), dtype=float)
        defense = np.zeros(len(teams), dtype=float)
        attack[fit_index_array] = theta[:n_fit]
        defense[fit_index_array] = theta[n_fit : 2 * n_fit]
        home_adv = theta[-2]
        rho = theta[-1]
        return attack, defense, home_adv, rho

    def neg_log_likelihood(theta: np.ndarray) -> float:
        attack, defense, home_adv, rho = unpack(theta)
        log_lambda = attack[home_idx] + defense[away_idx] + home_adv
        log_mu = attack[away_idx] + defense[home_idx]
        lambda_home = np.exp(log_lambda)
        mu_away = np.exp(log_mu)

        ll = (
            home_goals * log_lambda
            - lambda_home
            - gammaln(home_goals + 1)
            + away_goals * log_mu
            - mu_away
            - gammaln(away_goals + 1)
        )

        tau_vals = np.ones(len(matches), dtype=float)
        mask_00 = (home_goals == 0) & (away_goals == 0)
        mask_01 = (home_goals == 0) & (away_goals == 1)
        mask_10 = (home_goals == 1) & (away_goals == 0)
        mask_11 = (home_goals == 1) & (away_goals == 1)
        tau_vals[mask_00] = 1.0 - lambda_home[mask_00] * mu_away[mask_00] * rho
        tau_vals[mask_01] = 1.0 + lambda_home[mask_01] * rho
        tau_vals[mask_10] = 1.0 + mu_away[mask_10] * rho
        tau_vals[mask_11] = 1.0 - rho

        if np.any(tau_vals <= 0):
            return 1e12

        ll += np.log(tau_vals)
        return float(-np.sum(weights * ll))

    x0 = np.zeros(2 * n_fit + 2)
    x0[-2] = 0.2
    bounds = [(None, None)] * (2 * n_fit + 1) + [(-0.5, 0.5)]

    result = minimize(
        neg_log_likelihood,
        x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 200},
    )
    attack, defense, home_adv, rho = unpack(result.x)

    params = DixonColesParams(
        home_advantage=float(home_adv),
        rho=float(rho),
        teams=teams,
    )
    for team, value in enumerate(attack):
        params.attack[teams[team]] = float(value)
    for team, value in enumerate(defense):
        params.defense[teams[team]] = float(value)

    return params


def dixon_coles_log_likelihood(
    matches: list[dict],
    params: DixonColesParams,
    xi: float = 0.0,
) -> float:
    """Total weighted log-likelihood for known parameters (used in tests)."""
    total = 0.0
    for match in matches:
        home = match["home_team"]
        away = match["away_team"]
        hg = int(match["home_goals"])
        ag = int(match["away_goals"])
        days_ago = float(match.get("days_ago", 0.0))
        weight = _time_weight(days_ago, xi)

        lambda_home, mu_away = _expected_rates(home, away, params)
        ll = _match_log_likelihood(hg, ag, lambda_home, mu_away, params.rho)
        total += weight * ll
    return float(total)
